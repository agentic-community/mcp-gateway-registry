#!/bin/bash
# End-to-end validation of a deployed MCP Gateway Registry. Run after
# ./deploy.sh (or post-deploy.sh) to confirm the stack is healthy and the
# admin user can register/manage agents.
#
# Exit codes:
#   0 — all checks passed
#   1 — at least one check failed (details printed)
#
# Tests cleanup after themselves (registers + deletes a test agent).

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INFRA_DIR="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/_lib.sh"
[ -f "$SCRIPT_DIR/set-env.sh" ] && source "$SCRIPT_DIR/set-env.sh"
AWS_REGION="${AWS_REGION:-us-east-1}"

OUTPUTS="$INFRA_DIR/cdk-outputs.json"
[ -f "$OUTPUTS" ] || { _log_error "$OUTPUTS not found — deploy first"; exit 1; }

REGISTRY_URL=$(jq -r '."Registry-Service".RegistryUrl // empty' "$OUTPUTS")
AUTH_PROVIDER=$(jq -r '."Registry-Service".AuthProvider // "keycloak"' "$OUTPUTS")
KEYCLOAK_URL=$(jq -r '."Registry-Service".KeycloakUrl // ."Registry-Auth".KeycloakUrl // empty' "$OUTPUTS")
[ -n "$REGISTRY_URL" ] \
  || { _log_error "Could not read Registry URL from $OUTPUTS"; exit 1; }
if [ "$AUTH_PROVIDER" = "keycloak" ]; then
  [ -n "$KEYCLOAK_URL" ] || { _log_error "Could not read Keycloak URL from $OUTPUTS"; exit 1; }
else
  KEYCLOAK_URL=""
fi

PASS=0 FAIL=0
_check() {
  local label="$1" exit_code="$2" detail="${3:-}"
  if [ "$exit_code" -eq 0 ]; then
    echo -e "  ${GREEN}[PASS]${NC} $label"
    PASS=$((PASS + 1))
  else
    echo -e "  ${RED}[FAIL]${NC} $label${detail:+ — $detail}"
    FAIL=$((FAIL + 1))
  fi
}

# Probe an HTTP endpoint; pass if status is in the allow-list (default 200).
_http() {
  local label="$1" url="$2" allow="${3:-200}"
  local code
  # -k: REGISTRY_URL/KEYCLOAK_URL are CloudFront https:// endpoints; -L: follow
  # the HTTP->HTTPS redirect CloudFront/ALB issues. Matches post-deploy.sh.
  code=$(curl -skL -o /dev/null -w "%{http_code}" "$url" 2>/dev/null || echo "000")
  if echo " $allow " | grep -q " $code "; then
    _check "$label ($code)" 0
  else
    _check "$label" 1 "got $code, want $allow"
  fi
}

echo
echo "============================================"
echo "  MCP Gateway Registry — validation"
echo "============================================"
_log_info "Registry: $REGISTRY_URL"
_log_info "Keycloak: $KEYCLOAK_URL"

# ----------------------------------------------------------------------
# 1. Stack-level: all CFN stacks COMPLETE
# ----------------------------------------------------------------------
echo
_log_info "Stacks"
bad_stacks=$(aws cloudformation list-stacks --region "$AWS_REGION" \
  --query 'StackSummaries[?starts_with(StackName, `Registry-`) && StackStatus != `CREATE_COMPLETE` && StackStatus != `UPDATE_COMPLETE` && StackStatus != `DELETE_COMPLETE`].StackName' \
  --output text 2>/dev/null)
_check "All Registry-* stacks COMPLETE" "$([ -z "$bad_stacks" ] && echo 0 || echo 1)" "$bad_stacks"

# ----------------------------------------------------------------------
# 2. ECS services: desired==running, rollout completed
# ----------------------------------------------------------------------
echo
_log_info "ECS services"
for svc in mcp-gateway-registry mcp-gateway-auth-server; do
  status=$(aws ecs describe-services --region "$AWS_REGION" \
    --cluster mcp-gateway-ecs-cluster --services "$svc" \
    --query 'services[0].[runningCount,desiredCount,deployments[0].rolloutState]' \
    --output text 2>/dev/null)
  read -r running desired rollout <<< "$status"
  if [ "$running" = "$desired" ] && [ "$rollout" = "COMPLETED" ]; then
    _check "$svc ($running/$desired, $rollout)" 0
  else
    _check "$svc" 1 "$running/$desired $rollout"
  fi
done
if [ "$AUTH_PROVIDER" = "keycloak" ]; then
  kc_status=$(aws ecs describe-services --region "$AWS_REGION" \
    --cluster keycloak --services keycloak \
    --query 'services[0].[runningCount,desiredCount,deployments[0].rolloutState]' \
    --output text 2>/dev/null)
  read -r kr kd kroll <<< "$kc_status"
  if [ "$kr" = "$kd" ] && [ "$kroll" = "COMPLETED" ]; then
    _check "keycloak ($kr/$kd, $kroll)" 0
  else
    _check "keycloak" 1 "$kr/$kd $kroll"
  fi
fi

# ----------------------------------------------------------------------
# 3. HTTP endpoints
# ----------------------------------------------------------------------
echo
_log_info "HTTP endpoints"
_http "Registry /health" "$REGISTRY_URL/health"
# Auth-server has no direct ALB listener (:8888 dropped for TF parity) and no
# plain probe endpoint through nginx; it is proxied at /oauth2/* via Service
# Connect. A successful OAuth token flow (section 4 below) is its real
# integration test, so there is no standalone auth-server /health probe here.
if [ "$AUTH_PROVIDER" = "keycloak" ]; then
  _http "Keycloak /" "$KEYCLOAK_URL/" "200 302 303"
  _http "Keycloak realm OIDC" "$KEYCLOAK_URL/realms/mcp-gateway/.well-known/openid-configuration"
fi
_http ".well-known/ai-catalog" "$REGISTRY_URL/.well-known/ai-catalog.json"
_http ".well-known/oauth-auth-server" "$REGISTRY_URL/.well-known/oauth-authorization-server"

if [ "$AUTH_PROVIDER" != "keycloak" ]; then
  _log_warn "Skipping Keycloak OAuth and authenticated CRUD checks for $AUTH_PROVIDER."
  echo "$PASS infrastructure checks passed, $FAIL failed. Validate provider login separately."
  exit "$FAIL"
fi

# ----------------------------------------------------------------------
# 4. Keycloak admin OAuth + token claims
# ----------------------------------------------------------------------
echo
_log_info "Auth"
WEB_SECRET=$(aws secretsmanager get-secret-value --region "$AWS_REGION" \
  --secret-id mcp-gateway-keycloak-client-secret --query SecretString --output text 2>/dev/null \
  | jq -r '.client_secret // empty')
if [ -z "$WEB_SECRET" ] || [ "$WEB_SECRET" = "placeholder-will-be-updated-by-init-script" ]; then
  _check "mcp-gateway-web client secret in SM" 1 "secret missing/placeholder"
else
  _check "mcp-gateway-web client secret in SM" 0
fi

# The realm refuses the password grant for every client (the mcp-reject-implicit-ropc
# client policy), so this script cannot sign in as admin itself. Sign in to the
# registry UI as admin, use "Get JWT Token", and export the access token:
#   export VALIDATE_ADMIN_TOKEN=<access_token>
TOKEN="${VALIDATE_ADMIN_TOKEN:-}"
if [ -z "$TOKEN" ]; then
  _log_info "VALIDATE_ADMIN_TOKEN not set: skipping the token and agent CRUD checks"
fi

if [ -n "$TOKEN" ]; then
  # Decode JWT payload (base64-url, padded)
  payload=$(echo "$TOKEN" | cut -d. -f2)
  pad=$(( 4 - ${#payload} % 4 ))
  [ $pad -ne 4 ] && payload="${payload}$(printf '=%.0s' $(seq 1 $pad))"
  groups=$(echo "$payload" | base64 -d 2>/dev/null | jq -r '.groups // [] | join(",")')
  case "$groups" in
    *mcp-registry-admin*) _check "Token includes mcp-registry-admin group" 0 ;;
    *) _check "Token includes mcp-registry-admin group" 1 "got: $groups" ;;
  esac
fi

# ----------------------------------------------------------------------
# 5. End-to-end agent CRUD (catches DocumentDB/scope wiring issues)
# ----------------------------------------------------------------------
echo
_log_info "Agent CRUD"
if [ -n "$TOKEN" ]; then
  H="Authorization: Bearer $TOKEN"
  TEST_AGENT="validate-test-agent"
  PAYLOAD="{\"name\":\"$TEST_AGENT\",\"url\":\"http://example.com\",\"supportedProtocol\":\"a2a\",\"visibility\":\"public\",\"description\":\"validate.sh smoke test\",\"version\":\"1.0.0\"}"

  # Best-effort cleanup of any leftover test agent before we start.
  curl -s -o /dev/null -X DELETE "$REGISTRY_URL/api/agents/$TEST_AGENT" -H "$H"

  reg_code=$(curl -s -o /tmp/.validate.body -w "%{http_code}" -X POST "$REGISTRY_URL/api/agents/register" \
    -H "$H" -H "Content-Type: application/json" -d "$PAYLOAD")
  if [ "$reg_code" = "201" ]; then
    _check "POST /api/agents/register" 0
  else
    _check "POST /api/agents/register" 1 "$reg_code: $(awk 'NR==1 {print substr($0,1,120)}' /tmp/.validate.body)"
  fi

  if [ "$reg_code" = "201" ]; then
    list_count=$(curl -s "$REGISTRY_URL/api/agents" -H "$H" | jq -r --arg n "$TEST_AGENT" '[.agents[] | select(.name==$n)] | length')
    _check "GET /api/agents lists test agent" "$([ "$list_count" = "1" ] && echo 0 || echo 1)"

    get_code=$(curl -s -o /dev/null -w "%{http_code}" "$REGISTRY_URL/api/agents/$TEST_AGENT" -H "$H")
    _check "GET /api/agents/{path}" "$([ "$get_code" = "200" ] && echo 0 || echo 1)" "$get_code"

    toggle_code=$(curl -s -o /dev/null -w "%{http_code}" -X POST "$REGISTRY_URL/api/agents/$TEST_AGENT/toggle?enabled=true" -H "$H")
    _check "POST .../toggle?enabled=true" "$([ "$toggle_code" = "200" ] && echo 0 || echo 1)" "$toggle_code"

    rate_code=$(curl -s -o /dev/null -w "%{http_code}" -X POST "$REGISTRY_URL/api/agents/$TEST_AGENT/rate" \
      -H "$H" -H "Content-Type: application/json" -d '{"rating":5}')
    _check "POST .../rate" "$([ "$rate_code" = "200" ] && echo 0 || echo 1)" "$rate_code"

    del_code=$(curl -s -o /dev/null -w "%{http_code}" -X DELETE "$REGISTRY_URL/api/agents/$TEST_AGENT" -H "$H")
    _check "DELETE /api/agents/{path}" "$([ "$del_code" = "204" ] && echo 0 || echo 1)" "$del_code"
  fi
else
  _log_info "Skipped: no VALIDATE_ADMIN_TOKEN"
fi

# ----------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------
echo
echo "============================================"
if [ "$FAIL" -eq 0 ]; then
  echo -e "  ${GREEN}All $PASS checks passed${NC}"
else
  echo -e "  ${YELLOW}$PASS passed, ${RED}$FAIL failed${NC}"
fi
echo "============================================"
echo

rm -f /tmp/.validate.body /tmp/.validate.lambda
exit "$FAIL"
