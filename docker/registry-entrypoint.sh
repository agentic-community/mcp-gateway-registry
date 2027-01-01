#!/bin/bash
set -e # Exit immediately if a command exits with a non-zero status.

echo "Starting Registry Service Setup..."

# --- DocumentDB CA Bundle Download (needed for both init mode and normal mode) ---
if [[ "${DOCUMENTDB_HOST}" == *"docdb-elastic.amazonaws.com"* ]]; then
    echo "Detected DocumentDB Elastic cluster"
    echo "Downloading DocumentDB Elastic CA bundle..."
    CA_BUNDLE_URL="https://www.amazontrust.com/repository/SFSRootCAG2.pem"
    CA_BUNDLE_PATH="/app/certs/global-bundle.pem"
    if [ ! -f "$CA_BUNDLE_PATH" ]; then
        curl -fsSL "$CA_BUNDLE_URL" -o "$CA_BUNDLE_PATH"
        echo "DocumentDB Elastic CA bundle (SFSRootCAG2.pem) downloaded successfully to $CA_BUNDLE_PATH"
    fi
elif [[ "${DOCUMENTDB_HOST}" == *"docdb.amazonaws.com"* ]]; then
    echo "Detected regular DocumentDB cluster"
    echo "Downloading regular DocumentDB CA bundle..."
    # The commercial "global" bundle carries no GovCloud roots.
    DOCDB_REGION="${DOCUMENTDB_HOST%.docdb.amazonaws.com}"
    DOCDB_REGION="${DOCDB_REGION##*.}"
    if [[ "${DOCDB_REGION}" == us-gov-* ]]; then
        CA_BUNDLE_URL="https://truststore.pki.${DOCDB_REGION}.rds.amazonaws.com/${DOCDB_REGION}/${DOCDB_REGION}-bundle.pem"
    else
        CA_BUNDLE_URL="https://truststore.pki.rds.amazonaws.com/global/global-bundle.pem"
    fi
    CA_BUNDLE_PATH="/app/certs/global-bundle.pem"
    if [ ! -f "$CA_BUNDLE_PATH" ]; then
        curl -fsSL "$CA_BUNDLE_URL" -o "$CA_BUNDLE_PATH"
        echo "DocumentDB CA bundle (global-bundle.pem) downloaded successfully to $CA_BUNDLE_PATH"
    fi
fi

# Check if we're in init mode (for running DocumentDB initialization scripts)
if [ "$RUN_INIT_SCRIPTS" = "true" ]; then
    echo "Running in init mode - executing initialization scripts..."
    exec "$@"
fi

# --- Wait for MongoDB ---
if [ -n "$MONGODB_CONNECTION_STRING" ] || [ -n "$DOCUMENTDB_HOST" ]; then
    if [ -n "$MONGODB_CONNECTION_STRING" ]; then
        echo "Waiting for MongoDB via connection string override..."
    else
        echo "Waiting for MongoDB replica set at ${DOCUMENTDB_HOST}:${DOCUMENTDB_PORT:-27017}..."
    fi
    source /app/.venv/bin/activate
    python3 -c "
import pymongo, os, re, time
from urllib.parse import urlsplit, quote_plus

override = os.getenv('MONGODB_CONNECTION_STRING', '')
if override:
    uri = override
    tls_options = {}
    # URI owns TLS; skip replica-set check (caller owns the topology)
    skip_replset_check = True
    display_host = urlsplit(uri).hostname or '(override)'
else:
    host = os.getenv('DOCUMENTDB_HOST', 'mongodb')
    port = int(os.getenv('DOCUMENTDB_PORT', '27017'))
    user = os.getenv('DOCUMENTDB_USERNAME', '')
    pwd = os.getenv('DOCUMENTDB_PASSWORD', '')
    backend = os.getenv('STORAGE_BACKEND', 'mongodb-ce')
    use_tls = os.getenv('DOCUMENTDB_USE_TLS', 'true').lower() == 'true'
    ca_file = os.getenv('DOCUMENTDB_TLS_CA_FILE', '/app/certs/global-bundle.pem')
    auth = 'SCRAM-SHA-256' if backend == 'mongodb-ce' else 'SCRAM-SHA-1'
    if user and pwd:
        # Escape credentials per RFC 3986 so passwords with reserved
        # characters (e.g. after a Secrets Manager rotation) do not break
        # the connection URI. Mirrors scripts/_mongo_conn_args.py.
        uri = f'mongodb://{quote_plus(user)}:{quote_plus(pwd)}@{host}:{port}/?authMechanism={auth}&authSource=admin'
    else:
        uri = f'mongodb://{host}:{port}/'
    tls_options = {}
    if use_tls:
        tls_options['tls'] = True
        tls_options['tlsCAFile'] = ca_file
    skip_replset_check = False
    display_host = f'{host}:{port}'

def _redact(msg):
    # Strip any mongodb://user:pass@... substrings that pymongo may echo in errors
    return re.sub(r'mongodb(?:\+srv)?://[^\s]*', '<redacted-uri>', str(msg))

while True:
    try:
        c = pymongo.MongoClient(uri, serverSelectionTimeoutMS=5000, connectTimeoutMS=5000, **tls_options)
        c.admin.command('ping')
        if skip_replset_check:
            print(f'MongoDB is ready ({display_host})')
            c.close()
            break
        try:
            st = c.admin.command('replSetGetStatus')
            ready = [m for m in st['members'] if m['state'] in [1, 2]]
            total = len(st['members'])
            if st['ok'] == 1 and len(ready) == total:
                print(f'MongoDB replica set ready ({len(ready)}/{total} members)')
                c.close()
                break
            print(f'Waiting for replica set: {len(ready)}/{total} ready')
        except pymongo.errors.OperationFailure:
            # Standalone mode (no replica set) - ping succeeded so we're good
            print('MongoDB is ready (standalone mode)')
            c.close()
            break
    except Exception as e:
        print(f'MongoDB not ready yet: {_redact(e)}')
    time.sleep(5)
"
    deactivate
    echo "MongoDB is ready."
fi

# --- Environment Variable Setup ---
echo "Setting up environment variables..."

# Get deployment mode (default: with-gateway)
DEPLOYMENT_MODE="${DEPLOYMENT_MODE:-with-gateway}"
REGISTRY_MODE="${REGISTRY_MODE:-full}"

echo "============================================================"
echo "Starting MCP Gateway Registry"
echo "  DEPLOYMENT_MODE: ${DEPLOYMENT_MODE}"
echo "  REGISTRY_MODE: ${REGISTRY_MODE}"
if [ "$DEPLOYMENT_MODE" = "registry-only" ]; then
    echo "  Note: Dynamic MCP server location blocks will NOT be generated"
fi
echo "============================================================"

# SECRET_KEY is required. Auto-generating it per replica caused cross-replica
# BadSignature errors (auth_server signed with key A, registry verified with
# key B). Fail fast with a clear message so the operator does not chase a
# Python traceback.
if [ -z "$SECRET_KEY" ]; then
    echo "ERROR: SECRET_KEY environment variable is required but not set." >&2
    echo "  Set it to a value at least 32 bytes long, identical across all" >&2
    echo "  auth_server and registry replicas. Generate one with:" >&2
    echo "    python3 -c 'import secrets; print(secrets.token_urlsafe(32))'" >&2
    exit 1
fi

# Create .env file for registry
REGISTRY_ENV_FILE="/app/registry/.env"
echo "Creating Registry .env file..."
echo "SECRET_KEY=${SECRET_KEY}" > "$REGISTRY_ENV_FILE"
echo "Registry .env created."

# DocumentDB CA Bundle already downloaded at the beginning of this script

# --- SSL Certificate Check ---
# These paths match REGISTRY_CONSTANTS.SSL_CERT_PATH and SSL_KEY_PATH in registry/constants.py
SSL_CERT_PATH="/etc/ssl/certs/fullchain.pem"
SSL_KEY_PATH="/etc/ssl/private/privkey.pem"

echo "Checking for SSL certificates..."
if [ ! -f "$SSL_CERT_PATH" ] || [ ! -f "$SSL_KEY_PATH" ]; then
    echo "=========================================="
    echo "SSL certificates not found - HTTPS will not be available"
    echo "=========================================="
    echo ""
    echo "To enable HTTPS, mount your certificates to:"
    echo "  - $SSL_CERT_PATH"
    echo "  - $SSL_KEY_PATH"
    echo ""
    echo "Example for docker-compose.yml:"
    echo "  volumes:"
    echo "    - /path/to/fullchain.pem:/etc/ssl/certs/fullchain.pem:ro"
    echo "    - /path/to/privkey.pem:/etc/ssl/private/privkey.pem:ro"
    echo ""
    echo "HTTP server will be available on port 80"
    echo "=========================================="
else
    echo "=========================================="
    echo "SSL certificates found - HTTPS enabled"
    echo "=========================================="
    echo "Certificate: $SSL_CERT_PATH"
    echo "Private key: $SSL_KEY_PATH"
    echo "HTTPS server will be available on port 443"
    echo "=========================================="
fi

# --- Lua Module Setup ---
echo "Setting up Lua support for nginx..."
LUA_SCRIPTS_DIR="/etc/nginx/lua"
mkdir -p "$LUA_SCRIPTS_DIR"
mkdir -p "$LUA_SCRIPTS_DIR/virtual_mappings"

# Copy Lua scripts from the docker/lua directory (standalone files, not heredocs)
LUA_SOURCE_DIR="/app/docker/lua"
cp "$LUA_SOURCE_DIR/capture_body.lua" "$LUA_SCRIPTS_DIR/capture_body.lua"
cp "$LUA_SOURCE_DIR/virtual_router.lua" "$LUA_SCRIPTS_DIR/virtual_router.lua"

cp "$LUA_SOURCE_DIR/emit_metrics.lua" "$LUA_SCRIPTS_DIR/emit_metrics.lua"
cp "$LUA_SOURCE_DIR/flush_metrics.lua" "$LUA_SCRIPTS_DIR/flush_metrics.lua"

# A2A reverse-proxy filter
cp "$LUA_SOURCE_DIR/agent_card_rewrite.lua" "$LUA_SCRIPTS_DIR/agent_card_rewrite.lua"

echo "Lua scripts copied from $LUA_SOURCE_DIR to $LUA_SCRIPTS_DIR."

# --- Nginx Configuration ---
echo "Preparing Nginx configuration..."

# Pass environment variables through to Lua workers (nginx strips them by default).
# SECRET_KEY is needed by the /_internal/sessions/ location's set_by_lua_block,
# which injects it as the X-Internal-Secret header so the FastAPI session
# endpoints can verify the request came through the trusted internal subrequest.
for envvar in METRICS_API_KEY METRICS_SERVICE_URL SECRET_KEY; do
    grep -q "^env ${envvar};" /etc/nginx/nginx.conf 2>/dev/null || \
        sed -i "1i env ${envvar};" /etc/nginx/nginx.conf
done

# Raise main-context error_log to 'warn' so Lua init_worker/timer messages
# (e.g. flush_metrics.lua startup confirmation and connection errors) are visible.
# The default nginx.conf ships with 'error' level which suppresses WARN/INFO.
sed -i 's|error_log /var/log/nginx/error.log;|error_log /var/log/nginx/error.log warn;|' /etc/nginx/nginx.conf

# Remove default nginx site to prevent conflicts with our config
echo "Removing default nginx site configuration..."
rm -f /etc/nginx/sites-enabled/default
rm -f /etc/nginx/sites-available/default

# Template paths matching REGISTRY_CONSTANTS in registry/constants.py
NGINX_TEMPLATE_HTTP_ONLY="/app/docker/nginx_rev_proxy_http_only.conf"
NGINX_TEMPLATE_HTTP_AND_HTTPS="/app/docker/nginx_rev_proxy_http_and_https.conf"
NGINX_CONFIG_PATH="/etc/nginx/conf.d/nginx_rev_proxy.conf"

# Optionally add IPv6 listeners for IPv6-only / dual-stack clusters (opt-in).
# The conf templates ship IPv4-only listen directives so they keep working on
# IPv4-only hosts where binding [::] would fail. Operators on IPv6-only or
# dual-stack Kubernetes clusters set NGINX_ENABLE_IPV6=true so the load
# balancer and kubelet readiness probe can reach the pod over IPv6. This is
# the nginx counterpart to the app's BIND_HOST=:: support.
#
# Patch the *templates*, not the rendered $NGINX_CONFIG_PATH: the registry
# re-renders the active config from these templates at startup and on every
# server change (see registry/core/nginx_service.py::_render_config_impl).
# Patching the rendered file is overwritten by the first render, dropping the
# IPv6 listeners. The grep guards keep this idempotent across restarts.
if [ "${NGINX_ENABLE_IPV6:-false}" = "true" ]; then
    echo "NGINX_ENABLE_IPV6=true: adding IPv6 listen directives to nginx templates..."
    for nginx_template in "$NGINX_TEMPLATE_HTTP_ONLY" "$NGINX_TEMPLATE_HTTP_AND_HTTPS"; do
        [ -f "$nginx_template" ] || continue
        if ! grep -q 'listen \[::\]:8080;' "$nginx_template"; then
            sed -i 's|listen 8080;|listen 8080;\
    listen [::]:8080;|' "$nginx_template"
        fi
        if ! grep -q 'listen \[::\]:8091;' "$nginx_template"; then
            sed -i 's|listen 8091;|listen 8091;\
    listen [::]:8091;|' "$nginx_template"
        fi
        if grep -q 'listen 8443 ssl;' "$nginx_template" && ! grep -q 'listen \[::\]:8443 ssl;' "$nginx_template"; then
            sed -i 's|listen 8443 ssl;|listen 8443 ssl;\
    listen [::]:8443 ssl;|' "$nginx_template"
        fi
    done
fi

# Check if SSL certificates exist and use appropriate config
if [ ! -f "$SSL_CERT_PATH" ] || [ ! -f "$SSL_KEY_PATH" ]; then
    echo "Using HTTP-only Nginx configuration (no SSL certificates)..."
    cp "$NGINX_TEMPLATE_HTTP_ONLY" "$NGINX_CONFIG_PATH"
    echo "HTTP-only Nginx configuration installed."
else
    echo "Using HTTP + HTTPS Nginx configuration (SSL certificates found)..."
    cp "$NGINX_TEMPLATE_HTTP_AND_HTTPS" "$NGINX_CONFIG_PATH"
    echo "HTTP + HTTPS Nginx configuration installed."
fi

# --- Embeddings Configuration ---
# Get embeddings configuration from environment or use defaults
EMBEDDINGS_PROVIDER="${EMBEDDINGS_PROVIDER:-sentence-transformers}"
EMBEDDINGS_MODEL_NAME="${EMBEDDINGS_MODEL_NAME:-all-MiniLM-L6-v2}"
EMBEDDINGS_MODEL_DIMENSIONS="${EMBEDDINGS_MODEL_DIMENSIONS:-384}"

echo "Embeddings Configuration:"
echo "  Provider: $EMBEDDINGS_PROVIDER"
echo "  Model: $EMBEDDINGS_MODEL_NAME"
echo "  Dimensions: $EMBEDDINGS_MODEL_DIMENSIONS"

# Only check for local model if using sentence-transformers
if [ "$EMBEDDINGS_PROVIDER" = "sentence-transformers" ]; then
    EMBEDDINGS_MODEL_DIR="/app/registry/models/$EMBEDDINGS_MODEL_NAME"

    echo "Checking for sentence-transformers model..."
    if [ ! -d "$EMBEDDINGS_MODEL_DIR" ] || [ -z "$(ls -A "$EMBEDDINGS_MODEL_DIR")" ]; then
        echo "=========================================="
        echo "WARNING: Embeddings model not found!"
        echo "=========================================="
        echo ""
        echo "The registry requires the sentence-transformers model to function properly."
        echo "Please download the model to: $EMBEDDINGS_MODEL_DIR"
        echo ""
        echo "Run this command to download the model:"
        echo "  docker run --rm -v \$(pwd)/models:/models huggingface/transformers-pytorch-cpu python -c \"from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/$EMBEDDINGS_MODEL_NAME').save('/models/$EMBEDDINGS_MODEL_NAME')\""
        echo ""
        echo "Or see the README for alternative download methods."
        echo "=========================================="
    else
        echo "Embeddings model found at $EMBEDDINGS_MODEL_DIR"
    fi
elif [ "$EMBEDDINGS_PROVIDER" = "litellm" ]; then
    echo "Using remote embeddings API provider - no local model download required"
    echo "Model: $EMBEDDINGS_MODEL_NAME"
    if [[ "$EMBEDDINGS_MODEL_NAME" == bedrock/* ]]; then
        echo "Bedrock model will use AWS credential chain for authentication"
    elif [ ! -z "$EMBEDDINGS_API_KEY" ]; then
        echo "API key configured for cloud embeddings"
    else
        echo "WARNING: No EMBEDDINGS_API_KEY set for cloud provider"
    fi
fi

# --- Environment Variable Substitution for MCP Server Auth Tokens ---
echo "Processing MCP Server configuration files..."
for i in $(seq 1 99); do
    env_var_name="MCP_SERVER${i}_AUTH_TOKEN"
    env_var_value=$(eval echo \$$env_var_name)

    if [ ! -z "$env_var_value" ]; then
        echo "Found $env_var_name, substituting in server JSON files..."
        # Replace the literal environment variable name with its value in all JSON files
        find /app/registry/servers -name "*.json" -type f -exec sed -i "s|$env_var_name|$env_var_value|g" {} \;
    fi
done
echo "MCP Server configuration processing completed."

# --- Optional customer RUM (Real User Monitoring) snippet ---
# RUM_SNIPPET_B64 holds a base64-encoded HTML snippet (vendor <script> tags).
# The resolver decodes it and, when RUM_ALLOWED_HOSTS is set, rejects any snippet
# that references a host outside the allowlist. It always writes a valid file
# (empty/invalid stub on failure) so /rum.js is a valid 200 and container startup
# never fails on a bad value (set -e is on). RUM_SNIPPET_B64 / RUM_ALLOWED_HOSTS
# are read from the environment by the resolver, never passed on argv (a secret
# on argv is world-readable via ps).
RUM_JS_PATH="/app/frontend/build/rum.js"
if [ -d "/app/frontend/build" ]; then
    /app/.venv/bin/python -m registry.utils.rum_snippet_writer "${RUM_JS_PATH}" \
        || echo "RUM: resolver failed unexpectedly; leaving existing/stub rum.js" >&2
fi

# --- Optional UI branding archive ---
# UI_BRANDING_ARCHIVE_B64 holds a base64-encoded .tar.gz of the flat branding
# folder (logos, favicon, manifest.json, theme.css). The writer validates every
# member and extracts it into UI_BRANDING_DIR (default /app/branding), which the
# registry serves at {ROOT_PATH}/branding/<name>. Unlike RUM this step is not
# advisory: an archive that cannot be applied is a configuration error, so
# startup fails with the writer's message. Both variables are read from the
# environment by the writer, never passed on argv.
if [ -n "${UI_BRANDING_ARCHIVE_B64}" ]; then
    if ! /app/.venv/bin/python -m registry.utils.branding_writer; then
        echo "ERROR: UI_BRANDING_ARCHIVE_B64 could not be applied (see the message above). Fix or unset it." >&2
        exit 1
    fi
fi

# --- Start Background Services ---
# Export embeddings configuration for the registry service
export EMBEDDINGS_PROVIDER=$EMBEDDINGS_PROVIDER
export EMBEDDINGS_MODEL_NAME=$EMBEDDINGS_MODEL_NAME
export EMBEDDINGS_MODEL_DIMENSIONS=$EMBEDDINGS_MODEL_DIMENSIONS

# Default binds to loopback only: nginx (the only client) reaches uvicorn over
# 127.0.0.1 inside this same container, and the in-container HEALTHCHECK curls
# localhost:7860. Binding loopback means the raw app port is NOT reachable on the
# pod/container IP, closing the network path to the auth-bypassing raw app
# (defense-in-depth for the header-forgery fix; the signed-token check is the
# primary, topology-independent closure).
#
# Operators who need IPv6 dual-stack can set BIND_HOST=:: — but note that ::
# binds ALL IPv6 interfaces (loopback is ::1), so it RE-EXPOSES the raw app port
# pod-IP-wide; use it only when you understand that trade-off. See
# docs/TELEMETRY.md for the net.ipv6.bindv6only=0 host-side requirement.
BIND_HOST="${BIND_HOST:-127.0.0.1}"

# Only trust proxy headers (X-Forwarded-For / X-Forwarded-Proto) when the peer is
# loopback. nginx is the sole client and reaches uvicorn over 127.0.0.1:7860 in
# this same container. Scope of this setting: it governs ONLY whether uvicorn
# overwrites request.client from a forwarded header. Using "*" made uvicorn set
# request.client from the left-most (client-controlled) X-Forwarded-For entry;
# loopback-only stops that. It is NOT what makes get_client_ip() safe — that
# resolver reads X-Real-IP / X-Forwarded-For from the request headers directly
# (tiers 1-2, whose trustworthiness depends on nginx overwriting those headers,
# not on this flag) and only falls back to request.client as tier 3. So this is
# a narrow hardening of that tier-3 fallback, not the primary control. ::1
# covers the BIND_HOST=:: dual-stack case.
#
# NOTE: assumes nginx shares this container's network namespace (reaches uvicorn
# over loopback). If nginx is ever run in a separate pod/container, its peer is
# no longer loopback: request.client reverts to the nginx peer (still not
# client-controlled) and uvicorn drops --proxy-headers scheme handling, but the
# audit IP survives via X-Real-IP and scheme via the X-Forwarded-Proto header,
# so it degrades gracefully. Revisit this value if that topology is adopted.
FORWARDED_ALLOW_IPS="127.0.0.1,::1"

echo "Starting MCP Registry in the background..."
cd /app
source /app/.venv/bin/activate
if [ -n "${OTEL_EXPORTER_OTLP_ENDPOINT}" ] && command -v opentelemetry-instrument >/dev/null 2>&1; then
    echo "Using OTEL_EXPORTER_OTLP_ENDPOINT at ${OTEL_EXPORTER_OTLP_ENDPOINT}"
    UVICORN_CMD="opentelemetry-instrument uvicorn registry.main:app --host $BIND_HOST --port 7860 --proxy-headers --forwarded-allow-ips=$FORWARDED_ALLOW_IPS"
else
    echo "OTEL_EXPORTER_OTLP_ENDPOINT not found, not using OTEL"
    UVICORN_CMD="uvicorn registry.main:app --host $BIND_HOST --port 7860 --proxy-headers --forwarded-allow-ips=$FORWARDED_ALLOW_IPS"
fi
$UVICORN_CMD &
UVICORN_PID=$!
echo "MCP Registry started (PID=$UVICORN_PID, host=$BIND_HOST)."

# Wait for nginx config to be generated (check that placeholders are replaced)
echo "Waiting for nginx configuration to be generated..."
WAIT_TIME=0
MAX_WAIT=120
while [ $WAIT_TIME -lt $MAX_WAIT ]; do
    if [ -f "/etc/nginx/conf.d/nginx_rev_proxy.conf" ]; then
        # Check if placeholders have been replaced. Keep this list in sync with
        # _UNRENDERED_TEMPLATE_MARKERS in registry/core/nginx_service.py.
        if ! grep -q "{{ADDITIONAL_SERVER_NAMES}}" "/etc/nginx/conf.d/nginx_rev_proxy.conf" && \
           ! grep -q "{{ANTHROPIC_API_VERSION}}" "/etc/nginx/conf.d/nginx_rev_proxy.conf" && \
           ! grep -q "{{LOCATION_BLOCKS}}" "/etc/nginx/conf.d/nginx_rev_proxy.conf" && \
           ! grep -q "{{VIRTUAL_SERVER_BLOCKS}}" "/etc/nginx/conf.d/nginx_rev_proxy.conf" && \
           ! grep -q "{{MCP_RESOURCE_METADATA_URL}}" "/etc/nginx/conf.d/nginx_rev_proxy.conf" && \
           ! grep -q "{{NGINX_MARKER_SECRET}}" "/etc/nginx/conf.d/nginx_rev_proxy.conf"; then
            echo "Nginx configuration generated successfully"
            break
        fi
    fi
    sleep 2
    WAIT_TIME=$((WAIT_TIME + 2))
done

if [ $WAIT_TIME -ge $MAX_WAIT ]; then
    echo "WARNING: Timeout waiting for nginx configuration. Starting nginx anyway..."
    echo "WARNING: The registry did not produce a rendered nginx config. If nginx -t rejected it,"
    echo "WARNING: the registry log has the reason: search it for 'Rejected nginx config candidate'."
fi

# Resolve METRICS_SERVICE_URL hostname to IPv4 before nginx starts.
# Lua cosockets use the nginx resolver (VPC DNS 169.254.169.253), which cannot
# resolve Service Connect names (only the Envoy sidecar can).  By substituting
# the hostname with its IPv4 Service Connect VIP (127.255.0.x) in the env var,
# flush_metrics.lua connects directly to the IP, bypassing DNS entirely.
if [ -n "$METRICS_SERVICE_URL" ]; then
    metrics_host=$(echo "$METRICS_SERVICE_URL" | sed 's|http://||;s|:.*||')
    if ! echo "$metrics_host" | grep -qE '^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$'; then
        resolved=$(getent ahostsv4 "$metrics_host" 2>/dev/null | head -1 | awk '{print $1}')
        if [ -n "$resolved" ]; then
            export METRICS_SERVICE_URL=$(echo "$METRICS_SERVICE_URL" | sed "s|$metrics_host|$resolved|")
            echo "Resolved METRICS_SERVICE_URL: $metrics_host -> $resolved ($METRICS_SERVICE_URL)"
        else
            echo "WARNING: Could not resolve $metrics_host to IPv4 -- metrics flush may fail"
        fi
    fi
fi

# Add FQDN aliases for Service Connect entries in /etc/hosts.
# Service Connect only registers short names (e.g., "auth-server"), but servers
# may be registered with Cloud Map FQDNs (e.g., "auth-server.mcp-gateway.local").
# The Python health checker resolves proxy_pass_url hostnames via system DNS,
# which only finds /etc/hosts entries.  Adding FQDN aliases ensures both short
# names and FQDNs resolve to the IPv4 Service Connect VIP.
# Gated on SERVICE_CONNECT_NAMESPACE -- only set in ECS Terraform deployments.
if [ -n "${SERVICE_CONNECT_NAMESPACE:-}" ]; then
    if [ -w /etc/hosts ]; then
        fqdn_count=0
        grep '^127\.255\.0\.' /etc/hosts | while read -r ip name _rest; do
            echo "$ip ${name}.${SERVICE_CONNECT_NAMESPACE}" >> /etc/hosts
            fqdn_count=$((fqdn_count + 1))
        done
        echo "Added FQDN aliases for Service Connect entries (namespace: ${SERVICE_CONNECT_NAMESPACE})"
    else
        echo "INFO: /etc/hosts not writable (ECS Fargate), FQDN aliases skipped"
        echo "      Short names and IPs will still work via Service Connect"
    fi
fi

echo "Starting Nginx..."
# Create /run/nginx directory for pid file (tmpfs mount overwrites Dockerfile creation)
mkdir -p /run/nginx
# Change pid file location to writable directory for non-root user. The same
# rewrite is also done at image-build time (see Dockerfile.registry) so that
# the pid directive is correct before uvicorn starts and registers any servers
# that trigger nginx -t. The sed below is idempotent and harmless if already
# applied at build time.
sed -i 's|pid /run/nginx.pid;|pid /run/nginx/nginx.pid;|' /etc/nginx/nginx.conf
nginx

echo "Registry service fully started. Keeping container alive..."

# --- Nginx log rotation loop (Issue #987) ---
# Rotate /var/log/containers/ai-registry/nginx-*.log daily. logrotate is
# invoked once per 24h in the background so we don't need cron.
if [ -f /etc/logrotate.d/nginx-mcp ] && command -v logrotate > /dev/null 2>&1; then
    (
        while true; do
            sleep 86400
            logrotate /etc/logrotate.d/nginx-mcp || echo "WARN: logrotate run failed"
        done
    ) &
    echo "Nginx log-rotation loop started (daily)."
else
    echo "WARN: /etc/logrotate.d/nginx-mcp missing or logrotate not installed; nginx logs will grow unbounded."
fi

# Keep the container running indefinitely
tail -f /dev/null
