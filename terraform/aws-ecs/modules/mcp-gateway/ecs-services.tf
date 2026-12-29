# ECS Services for MCP Gateway Registry

# ECS Service: Auth Server
module "ecs_service_auth" {
  #checkov:skip=CKV_TF_1:Module version is pinned via version constraint
  source  = "terraform-aws-modules/ecs/aws//modules/service"
  version = "~> 6.0"

  name                     = "${local.name_prefix}-auth"
  cluster_arn              = var.ecs_cluster_arn
  cpu                      = tonumber(var.cpu)
  memory                   = tonumber(var.memory)
  desired_count            = var.enable_autoscaling ? var.autoscaling_min_capacity : var.auth_replicas
  enable_autoscaling       = var.enable_autoscaling
  autoscaling_min_capacity = var.autoscaling_min_capacity
  autoscaling_max_capacity = var.autoscaling_max_capacity
  autoscaling_policies = var.enable_autoscaling ? {
    cpu = {
      policy_type = "TargetTrackingScaling"
      target_tracking_scaling_policy_configuration = {
        predefined_metric_specification = {
          predefined_metric_type = "ECSServiceAverageCPUUtilization"
        }
        target_value = var.autoscaling_target_cpu
      }
    }
    memory = {
      policy_type = "TargetTrackingScaling"
      target_tracking_scaling_policy_configuration = {
        predefined_metric_specification = {
          predefined_metric_type = "ECSServiceAverageMemoryUtilization"
        }
        target_value = var.autoscaling_target_memory
      }
    }
  } : {}

  enable_execute_command = true

  requires_compatibilities = ["FARGATE", "EC2"]
  capacity_provider_strategy = {
    FARGATE = {
      capacity_provider = "FARGATE"
      weight            = 100
      base              = 1
    }
  }

  # Task roles
  create_task_exec_iam_role = true
  task_exec_iam_role_policies = {
    SecretsManagerAccess = aws_iam_policy.ecs_secrets_access.arn
    EcsExecTaskExecution = aws_iam_policy.ecs_exec_task_execution.arn
  }
  create_tasks_iam_role = true
  tasks_iam_role_policies = merge(
    {
      SecretsManagerAccess = aws_iam_policy.ecs_secrets_access.arn
      EcsExecTask          = aws_iam_policy.ecs_exec_task.arn
    },
    var.enable_observability ? {
      AMPRemoteWrite = aws_iam_policy.adot_amp_write[0].arn
    } : {},
    # The OBO exchanged-token cache makes the auth-server a
    # SecretStore client, but ONLY for its reserved "obo-cache" namespace. Attach
    # the scoped policy (NOT the registry's full egress-vault grant) and only when
    # the cache is enabled on the secrets-manager backend.
    var.egress_auth_enabled && var.egress_obo_cache_enabled && var.egress_secret_store_backend == "secrets-manager" ? {
      OboCacheVaultAccess = aws_iam_policy.ecs_auth_server_obo_cache_vault_access[0].arn
    } : {}
  )

  # Enable Service Connect
  service_connect_configuration = {
    namespace = aws_service_discovery_private_dns_namespace.mcp.arn
    service = [{
      client_alias = {
        port     = 8888
        dns_name = "auth-server"
      }
      port_name      = "auth-server"
      discovery_name = "auth-server"
    }]
  }

  # Container definitions
  container_definitions = merge({
    auth-server = {
      cpu                    = var.enable_observability ? tonumber(var.cpu) - local.adot_sidecar_cpu : tonumber(var.cpu)
      memory                 = var.enable_observability ? tonumber(var.memory) - local.adot_sidecar_memory : tonumber(var.memory)
      essential              = true
      image                  = var.auth_server_image_uri
      versionConsistency     = "disabled"
      readonlyRootFilesystem = false

      portMappings = [
        {
          name          = "auth-server"
          containerPort = 18888
          protocol      = "tcp"
        }
      ]

      environment = concat([
        {
          name  = "REGISTRY_URL"
          value = "https://${var.domain_name}"
        },
        {
          name  = "BIND_HOST"
          value = var.bind_host
        },
        {
          name  = "AUTH_LISTEN_PORT"
          value = "18888"
        },
        {
          name  = "AUTH_SERVER_URL"
          value = var.auth_server_url
        },
        {
          name  = "AUTH_SERVER_EXTERNAL_URL"
          value = "https://${var.domain_name}"
        },
        {
          name  = "AWS_REGION"
          value = data.aws_region.current.id
        },
        {
          name  = "AUTH_PROVIDER"
          value = local.auth_provider
        },
        # Amazon Cognito configuration (COGNITO_CLIENT_SECRET via Secrets Manager below)
        {
          name  = "COGNITO_ENABLED"
          value = tostring(var.cognito_enabled)
        },
        {
          name  = "COGNITO_USER_POOL_ID"
          value = var.cognito_user_pool_id
        },
        {
          name  = "COGNITO_CLIENT_ID"
          value = var.cognito_client_id
        },
        {
          name  = "COGNITO_DOMAIN"
          value = var.cognito_domain
        },
        # Cognito M2M (client_credentials) app-client id allowlist. Comma/space-
        # separated; the auth-server accepts machine access tokens from these
        # clients (their client_id claim). Default-empty = fail closed. Not a secret.
        {
          name  = "COGNITO_M2M_CLIENT_IDS"
          value = var.cognito_m2m_client_ids
        },
        # IDE OAuth login public client_id (PR #1224). The auth-server accepts
        # access tokens from this client (e.g. Cognito allowlist). Not a secret.
        {
          name  = "IDE_OAUTH_CLIENT_ID"
          value = var.ide_oauth_client_id
        },
        {
          name  = "KEYCLOAK_URL"
          value = local.keycloak_selected ? "https://${var.keycloak_domain}" : ""
        },
        {
          name  = "KEYCLOAK_EXTERNAL_URL"
          value = local.keycloak_selected ? "https://${var.keycloak_domain}" : ""
        },
        {
          name  = "KEYCLOAK_REALM"
          value = "mcp-gateway"
        },
        {
          name  = "KEYCLOAK_CLIENT_ID"
          value = "mcp-gateway-web"
        },
        {
          name  = "KEYCLOAK_M2M_CLIENT_ID"
          value = "mcp-gateway-m2m"
        },
        {
          name  = "ENTRA_ENABLED"
          value = tostring(var.entra_enabled)
        },
        {
          name  = "ENTRA_TENANT_ID"
          value = var.entra_tenant_id
        },
        {
          name  = "ENTRA_CLIENT_ID"
          value = var.entra_client_id
        },
        {
          name  = "ENTRA_LOGIN_BASE_URL"
          value = var.entra_login_base_url
        },
        {
          name  = "ENTRA_GRAPH_BASE_URL"
          value = var.entra_graph_base_url
        },
        {
          name  = "ENTRA_GRAPH_RESOURCE_URL"
          value = var.entra_graph_resource_url
        },
        {
          name  = "ENTRA_BROWSER_USER_READ_ENABLED"
          value = tostring(var.entra_browser_user_read_enabled)
        },
        {
          name  = "ENTRA_GROUP_RECOVERY_ENABLED"
          value = tostring(var.entra_group_recovery_enabled)
        },
        {
          name  = "ENTRA_GROUP_CACHE_TTL_SECONDS"
          value = tostring(var.entra_group_cache_ttl_seconds)
        },
        {
          name  = "ENTRA_SCOPE_FORMAT"
          value = var.entra_scope_format
        },
        {
          name  = "ENTRA_APPLICATION_ID_URI"
          value = var.entra_application_id_uri
        },
        {
          name  = "IDP_GROUP_FILTER_PREFIX"
          value = var.idp_group_filter_prefix
        },
        {
          name  = "ALLOWED_IDP_GROUPS"
          value = var.allowed_idp_groups
        },
        {
          name  = "IDP_USER_GROUP_FALLBACK_ENABLED_PROVIDERS"
          value = var.idp_user_group_fallback_enabled_providers
        },
        # Okta configuration
        {
          name  = "OKTA_ENABLED"
          value = tostring(var.okta_enabled)
        },
        {
          name  = "OKTA_DOMAIN"
          value = var.okta_domain
        },
        {
          name  = "OKTA_CLIENT_ID"
          value = var.okta_client_id
        },
        {
          name  = "OKTA_M2M_CLIENT_ID"
          value = var.okta_m2m_client_id
        },
        {
          name  = "OKTA_AUTH_SERVER_ID"
          value = var.okta_auth_server_id
        },
        {
          name  = "OKTA_M2M_ALLOWED_AUDIENCES"
          value = var.okta_m2m_allowed_audiences
        },
        {
          name  = "OKTA_M2M_CLIENT_GROUPS"
          value = var.okta_m2m_client_groups
        },
        {
          name  = "AUTH0_DOMAIN"
          value = var.auth0_domain
        },
        {
          name  = "AUTH0_CLIENT_ID"
          value = var.auth0_client_id
        },
        {
          name  = "AUTH0_AUDIENCE"
          value = var.auth0_audience
        },
        {
          name  = "AUTH0_GROUPS_CLAIM"
          value = var.auth0_groups_claim
        },
        {
          name  = "AUTH0_M2M_CLIENT_ID"
          value = var.auth0_m2m_client_id
        },
        {
          name  = "AUTH0_M2M_CLIENT_GROUPS"
          value = var.auth0_m2m_client_groups
        },
        {
          name  = "AUTH0_ENABLED"
          value = tostring(var.auth0_enabled)
        },
        # PingFederate configuration
        {
          name  = "PINGFEDERATE_ENABLED"
          value = tostring(var.pingfederate_enabled)
        },
        {
          name  = "PINGFEDERATE_BASE_URL"
          value = var.pingfederate_base_url
        },
        {
          name  = "PINGFEDERATE_EXTERNAL_URL"
          value = var.pingfederate_external_url
        },
        {
          name  = "PINGFEDERATE_CLIENT_ID"
          value = var.pingfederate_client_id
        },
        {
          name  = "PINGFEDERATE_M2M_CLIENT_ID"
          value = var.pingfederate_m2m_client_id
        },
        {
          name  = "PINGFEDERATE_APPLICATION_ID_URI"
          value = var.pingfederate_application_id_uri
        },
        {
          name  = "PINGFEDERATE_GROUPS_CLAIM"
          value = var.pingfederate_groups_claim
        },
        {
          name  = "PINGFEDERATE_M2M_ALLOWED_AUDIENCES"
          value = var.pingfederate_m2m_allowed_audiences
        },
        {
          name  = "SESSION_COOKIE_SECURE"
          value = tostring(var.session_cookie_secure)
        },
        {
          name  = "SESSION_MAX_AGE_SECONDS"
          value = tostring(var.session_max_age_seconds)
        },
        {
          name  = "SESSION_COOKIE_DOMAIN"
          value = var.session_cookie_domain
        },
        {
          name  = "SESSION_COOKIE_HOST_PREFIX"
          value = tostring(var.session_cookie_host_prefix)
        },
        {
          # Exact-match allowlist of OAuth login/logout redirect URIs
          # (open-redirect hardening). Empty falls back to the weaker
          # cookie-domain heuristic.
          name  = "OAUTH2_ALLOWED_REDIRECT_URIS"
          value = var.oauth2_allowed_redirect_uris
        },
        # The auth server mints MCP access tokens, so it reads the same TTL
        # settings as the registry (auth_server/server.py).
        {
          name  = "MCP_TOKEN_DEFAULT_TTL_HOURS"
          value = tostring(var.mcp_token_default_ttl_hours)
        },
        {
          name  = "MCP_TOKEN_MAX_TTL_HOURS"
          value = tostring(var.mcp_token_max_ttl_hours)
        },
        {
          name  = "TRUSTED_PROXY_HOPS"
          value = tostring(var.trusted_proxy_hops)
        },
        {
          name  = "TRUSTED_EXTERNAL_HOSTS"
          value = var.trusted_external_hosts
        },
        {
          name  = "REGISTRY_STATIC_TOKEN_AUTH_ENABLED"
          value = tostring(var.registry_static_token_auth_enabled)
        },
        # M2M direct client registration (issue #851)
        {
          name  = "M2M_DIRECT_REGISTRATION_ENABLED"
          value = tostring(var.m2m_direct_registration_enabled)
        },
        # Federation configuration (peer-to-peer registry sync)
        {
          name  = "REGISTRY_ID"
          value = var.registry_id
        },
        {
          name  = "FEDERATION_STATIC_TOKEN_AUTH_ENABLED"
          value = tostring(var.federation_static_token_auth_enabled)
        },
        {
          name  = "ANS_INTEGRATION_ENABLED"
          value = tostring(var.ans_integration_enabled)
        },
        {
          name  = "ANS_API_ENDPOINT"
          value = var.ans_api_endpoint
        },
        {
          name  = "ANS_API_TIMEOUT_SECONDS"
          value = tostring(var.ans_api_timeout_seconds)
        },
        {
          name  = "ANS_SYNC_INTERVAL_HOURS"
          value = tostring(var.ans_sync_interval_hours)
        },
        {
          name  = "ANS_VERIFICATION_CACHE_TTL_SECONDS"
          value = tostring(var.ans_verification_cache_ttl_seconds)
        },
        {
          name  = "STORAGE_BACKEND"
          value = var.storage_backend
        },
        {
          name  = "DOCUMENTDB_HOST"
          value = var.documentdb_endpoint
        },
        {
          name  = "DOCUMENTDB_PORT"
          value = "27017"
        },
        {
          name  = "DOCUMENTDB_DATABASE"
          value = var.documentdb_database
        },
        {
          name  = "DOCUMENTDB_NAMESPACE"
          value = var.documentdb_namespace
        },
        {
          name  = "RATE_LIMITING_ENABLED"
          value = tostring(var.rate_limiting_enabled)
        },
        {
          name  = "RATE_LIMIT_BACKEND"
          value = var.rate_limit_backend
        },
        {
          name  = "RATE_LIMIT_FAIL_OPEN"
          value = tostring(var.rate_limit_fail_open)
        },
        {
          name  = "RATE_LIMIT_QUARANTINE_FAIL_CLOSED"
          value = tostring(var.rate_limit_quarantine_fail_closed)
        },
        {
          name  = "RATE_LIMIT_DEFINITIONS_CACHE_TTL_SECONDS"
          value = tostring(var.rate_limit_definitions_cache_ttl_seconds)
        },
        {
          name  = "RATE_LIMIT_BACKEND_TIMEOUT_MS"
          value = tostring(var.rate_limit_backend_timeout_ms)
        },
        # NOTE: the RATE_LIMIT_*_FLOOR_PER_MIN vars are intentionally NOT set on the
        # auth-server -- only the registry reads them (it validates group definitions
        # at config time). They are set on the registry container instead, matching
        # the Helm chart (charts/registry only).
        {
          name  = "DOCUMENTDB_USE_TLS"
          value = tostring(var.documentdb_use_tls)
        },
        {
          name  = "DOCUMENTDB_USE_IAM"
          value = tostring(var.documentdb_use_iam)
        },
        {
          name  = "DOCUMENTDB_TLS_CA_FILE"
          value = "/app/certs/global-bundle.pem"
        },
        {
          name  = "AUDIT_LOG_ENABLED"
          value = tostring(var.audit_log_enabled)
        },
        {
          name  = "AUDIT_LOG_MONGODB_TTL_DAYS"
          value = tostring(var.audit_log_ttl_days)
        },
        {
          name  = "AUDIT_LOG_REQUIRE_DURABLE"
          value = tostring(var.audit_log_require_durable)
        },
        {
          name  = "APP_LOG_CENTRALIZED_ENABLED"
          value = tostring(var.app_log_centralized_enabled)
        },
        {
          name  = "APP_LOG_CENTRALIZED_TTL_DAYS"
          value = tostring(var.app_log_centralized_ttl_days)
        },
        {
          name  = "APP_LOG_LEVEL"
          value = var.app_log_level
        },
        {
          name  = "APP_LOG_EXCLUDED_LOGGERS"
          value = var.app_log_excluded_loggers
        },
        {
          name  = "APP_LOG_DIR"
          value = var.app_log_dir
        },
        {
          name  = "APP_LOG_FILE_FORMAT"
          value = var.app_log_file_format
        },
        {
          name  = "APP_LOG_CONSOLE_FORMAT"
          value = var.app_log_console_format
        },
        # Tool-level access control (issue #1026)
        {
          name  = "MCP_TOOLS_LIST_FILTER_ENABLED"
          value = tostring(var.mcp_tools_list_filter_enabled)
        },
        {
          name  = "MCP_PROXY_MAX_BODY_BYTES"
          value = tostring(var.mcp_proxy_max_body_bytes)
        },
        {
          name  = "MCP_PROXY_TIMEOUT"
          value = tostring(var.mcp_proxy_timeout)
        },
        {
          name  = "PROPAGATE_TRACE_CONTEXT_TO_BACKENDS"
          value = tostring(var.propagate_trace_context_to_backends)
        },
        {
          name  = "TOOL_FILTER_AUDIT_LOG_LEVEL"
          value = var.tool_filter_audit_log_level
        },
        {
          name  = "INTERNAL_TOKEN_TTL_SECONDS"
          value = tostring(var.internal_token_ttl_seconds)
        },
        {
          name  = "INTERNAL_TOKEN_LEEWAY_SECONDS"
          value = tostring(var.internal_token_leeway_seconds)
        },
        # Prevent AWS SDKs from falling back to EC2 IMDS. ECS task-role
        # credentials remain available through the container credential URI.
        {
          name  = "AWS_EC2_METADATA_DISABLED"
          value = "true"
        },
        # Gateway generic-proxy feature (ships disabled by default)
        {
          name  = "GATEWAY_GENERIC_PROXY_ENABLED"
          value = tostring(var.gateway_generic_proxy_enabled)
        },
        {
          name  = "GENERIC_PROXY_TOKEN_TTL_SECONDS"
          value = tostring(var.generic_proxy_token_ttl_seconds)
        },
        {
          name  = "GENERIC_PROXY_MAX_BODY_BYTES"
          value = tostring(var.generic_proxy_max_body_bytes)
        },
        {
          name  = "GATEWAY_GENERIC_REQUIRE_BEARER_FOR_WRITES"
          value = tostring(var.gateway_generic_require_bearer_for_writes)
        },
        {
          name  = "GATEWAY_EGRESS_SELFCHECK_ENABLED"
          value = tostring(var.gateway_egress_selfcheck_enabled)
        },
        {
          name  = "GATEWAY_GENERIC_TLS_VERIFY"
          value = tostring(var.gateway_generic_tls_verify)
        },
        {
          name  = "GATEWAY_GENERIC_MAX_CONCURRENCY"
          value = tostring(var.gateway_generic_max_concurrency)
        },
        {
          name  = "GATEWAY_GENERIC_STREAM_MAX_CONCURRENCY"
          value = tostring(var.gateway_generic_stream_max_concurrency)
        },
        {
          name  = "GATEWAY_GENERIC_ACQUIRE_TIMEOUT_SECONDS"
          value = tostring(var.gateway_generic_acquire_timeout_seconds)
        },
        {
          name  = "GATEWAY_GENERIC_STREAM_MAX_DURATION_SECONDS"
          value = tostring(var.gateway_generic_stream_max_duration_seconds)
        },
        {
          name  = "GATEWAY_GENERIC_STREAM_MAX_BYTES"
          value = tostring(var.gateway_generic_stream_max_bytes)
        },
        {
          name  = "METRICS_LEGACY_HTTP_POST"
          value = "false"
        },
        {
          name  = "OTEL_METRIC_EXPORT_INTERVAL_MS"
          value = "15000"
        },
        {
          name  = "OTEL_EXPORTER_PROMETHEUS_HOST"
          value = "0.0.0.0"
        },
        {
          name  = "OTEL_EXPORTER_PROMETHEUS_PORT"
          value = "9464"
        },
        {
          name  = "OTEL_EXPORTER_OTLP_ENDPOINT"
          value = var.enable_observability ? "http://localhost:4317" : ""
        },
        {
          name  = "OTEL_EXPORTER_OTLP_PROTOCOL"
          value = "grpc"
        },
        # Per-user egress credential vault: auth-server needs the feature flag
        # and the internal vend URL, plus  the secret-store backend
        # env below once the OBO exchanged-token cache is enabled.
        # AUTH_SERVER_NGINX_MARKER_SECRET is injected via secrets/valueFrom below
        # (required unconditionally, not just for egress).
        {
          name  = "EGRESS_AUTH_ENABLED"
          value = tostring(var.egress_auth_enabled)
        },
        {
          name  = "EGRESS_REGISTRY_INTERNAL_URL"
          value = var.egress_registry_internal_url
        },
        {
          # OBO (same-IdP) token exchange against a self-hosted IdP: allowlist its
          # private-resolving token endpoint. Mirrors the registry container.
          name  = "EGRESS_OAUTH_TRUSTED_IDP_HOSTS"
          value = var.egress_oauth_trusted_idp_hosts
        },
        # Egress httpx client connection pooling (shared by url_guard). Keep the
        # keepalive expiry below the shortest upstream/LB idle timeout.
        {
          name  = "EGRESS_HTTP_POOL_MAX_CONNECTIONS"
          value = tostring(var.egress_http_pool_max_connections)
        },
        {
          name  = "EGRESS_HTTP_POOL_MAX_KEEPALIVE"
          value = tostring(var.egress_http_pool_max_keepalive)
        },
        {
          name  = "EGRESS_HTTP_POOL_KEEPALIVE_EXPIRY_SECONDS"
          value = tostring(var.egress_http_pool_keepalive_expiry_seconds)
        },
        {
          name  = "EGRESS_HTTP_POOL_CONNECT_RETRIES"
          value = tostring(var.egress_http_pool_connect_retries)
        },
        # SSRF allowlist for PROXY_PROFILE, which pins the MCP proxy hop and the
        # generic proxy. Same variables as the registry, whose health check and
        # registration guard use the same profile, so a private upstream that
        # passes there passes here. An operator CIDR may also admit a reserved
        # IPv4 address (e.g. Istio 240.240.0.0/16, #2018). Metadata and
        # workload-credential endpoints stay blocked regardless.
        {
          name  = "SSRF_ALLOWED_HOSTS"
          value = var.ssrf_allowed_hosts
        },
        {
          name  = "SSRF_ALLOWED_CIDRS"
          value = var.ssrf_allowed_cidrs
        },
        # Query parameter names the built-in proxy profiles ignore when
        # matching an outbound URL against their exact identity. Same value as
        # the registry, whose health check makes the same comparison.
        {
          name  = "BUILTIN_PROXY_ALLOWED_QUERY_PARAMS"
          value = var.builtin_proxy_allowed_query_params
        },
        {
          name  = "GATEWAY_PROXY_ALLOW_PRIVATE_TARGETS"
          value = tostring(var.gateway_proxy_allow_private_targets)
        },
        # Forward-proxy egress for the SSRF-guarded clients (issue #1832). OFF by
        # default. HTTP_PROXY / HTTPS_PROXY / NO_PROXY are passed through the
        # *_extra_env variables, not here, because they are standard environment
        # variables rather than chart-managed ones.
        {
          name  = "EGRESS_FORWARD_PROXY_ENABLED"
          value = tostring(var.egress_forward_proxy_enabled)
        },
        {
          name  = "EGRESS_FORWARD_PROXY_CA_BUNDLE"
          value = var.egress_forward_proxy_ca_bundle
        },
        # Enabling the OBO exchanged-token cache makes the
        # auth-server a SecretStore client (previously only the registry was),
        # so it now carries the same secret-store backend env as the registry.
        {
          name  = "SECRET_STORE_BACKEND"
          value = var.egress_secret_store_backend
        },
        {
          name  = "SECRETS_MANAGER_KMS_KEY_ID"
          value = var.egress_secrets_manager_kms_key_id
        },
        {
          name  = "SECRETS_MANAGER_PATH_PREFIX"
          value = var.egress_secrets_manager_path_prefix
        },
        # Opt-in OBO exchanged-token cache. Default off keeps the
        # stateless per-request exchange. Mirrors the registry container.
        {
          name  = "EGRESS_OBO_CACHE_ENABLED"
          value = tostring(var.egress_obo_cache_enabled)
        },
        {
          name  = "EGRESS_OBO_CACHE_MAX_TTL_SECONDS"
          value = tostring(var.egress_obo_cache_max_ttl_seconds)
        },
        {
          name  = "EGRESS_OBO_CACHE_EXPIRY_SKEW_SECONDS"
          value = tostring(var.egress_obo_cache_expiry_skew_seconds)
        },
        # OpenAPI MCP servers (issue #2022). The mcp-proxy hop forwards
        # per-user-credential calls to the openapi-mcp container. The auth
        # server never receives OPENAPI_MCP_SYNC_SECRET: the registry signs
        # the per-user credential envelope.
        {
          name  = "OPENAPI_MCP_ENABLED"
          value = tostring(var.openapi_mcp_enabled)
        },
        {
          name  = "OPENAPI_MCP_INTERNAL_URL"
          value = local.openapi_mcp_internal_url
        }
        ],
        # Per-server PRM for every provider: the auth-server accepts the
        # path-bound per-server audience the registry then advertises. Same
        # value as the registry task. Only emitted when true, so a default
        # deployment keeps its task definition unchanged.
        var.per_server_prm_all_providers ? [
          {
            name  = "PER_SERVER_PRM_ALL_PROVIDERS"
            value = "true"
          }
        ] : [],
        # Extra environment variables from user (Issue #1000)
        var.auth_server_extra_env
      )

      secrets = concat(
        [
          {
            name      = "SECRET_KEY"
            valueFrom = aws_secretsmanager_secret.secret_key.arn
          },
          {
            name      = "AUTH_SERVER_NGINX_MARKER_SECRET"
            valueFrom = aws_secretsmanager_secret.nginx_marker_secret.arn
          },
          {
            name      = "DOCUMENTDB_USERNAME"
            valueFrom = "${var.documentdb_credentials_secret_arn}:username::"
          },
          {
            name      = "DOCUMENTDB_PASSWORD"
            valueFrom = "${var.documentdb_credentials_secret_arn}:password::"
          }
        ],
        local.keycloak_selected ? [
          {
            name      = "KEYCLOAK_CLIENT_SECRET"
            valueFrom = "${aws_secretsmanager_secret.keycloak_client_secret.arn}:client_secret::"
          },
          {
            name      = "KEYCLOAK_M2M_CLIENT_SECRET"
            valueFrom = "${aws_secretsmanager_secret.keycloak_m2m_client_secret.arn}:client_secret::"
          },
        ] : [],
        # PR #947: MongoDB connection string override (Secrets Manager variant).
        # Preferred when the URI contains credentials (avoids plain text in state).
        var.mongodb_connection_string_secret_arn != "" ? [
          {
            name      = "MONGODB_CONNECTION_STRING"
            valueFrom = var.mongodb_connection_string_secret_arn
          }
        ] : [],
        # Operator-supplied credentials, including the plain-text
        # mongodb_connection_string, which secrets.tf stores in Secrets Manager
        # rather than placing in the task definition. Empty values inject
        # nothing.
        [
          for name in local.auth_server_container_secret_names : {
            name      = name
            valueFrom = aws_secretsmanager_secret.container_secret[name].arn
          } if contains(local.container_secret_names, name)
        ],
        var.entra_enabled ? [
          {
            name      = "ENTRA_CLIENT_SECRET"
            valueFrom = aws_secretsmanager_secret.entra_client_secret[0].arn
          }
        ] : [],
        var.cognito_enabled ? [
          {
            name      = "COGNITO_CLIENT_SECRET"
            valueFrom = aws_secretsmanager_secret.cognito_client_secret[0].arn
          }
        ] : [],
        var.okta_enabled ? [
          {
            name      = "OKTA_CLIENT_SECRET"
            valueFrom = aws_secretsmanager_secret.okta_client_secret[0].arn
          },
          {
            name      = "OKTA_M2M_CLIENT_SECRET"
            valueFrom = aws_secretsmanager_secret.okta_m2m_client_secret[0].arn
          },
          {
            name      = "OKTA_API_TOKEN"
            valueFrom = aws_secretsmanager_secret.okta_api_token[0].arn
          }
        ] : [],
        var.auth0_enabled ? [
          {
            name      = "AUTH0_CLIENT_SECRET"
            valueFrom = aws_secretsmanager_secret.auth0_client_secret[0].arn
          },
          {
            name      = "AUTH0_M2M_CLIENT_SECRET"
            valueFrom = aws_secretsmanager_secret.auth0_m2m_client_secret[0].arn
          }
        ] : [],
        var.pingfederate_enabled ? [
          {
            name      = "PINGFEDERATE_CLIENT_SECRET"
            valueFrom = aws_secretsmanager_secret.pingfederate_client_secret[0].arn
          },
          {
            name      = "PINGFEDERATE_M2M_CLIENT_SECRET"
            valueFrom = aws_secretsmanager_secret.pingfederate_m2m_client_secret[0].arn
          },
        ] : [],
        var.enable_observability ? [
          {
            name      = "METRICS_API_KEY"
            valueFrom = aws_secretsmanager_secret.metrics_api_key[0].arn
          }
        ] : [],
        # Application-layer encryption of cached OBO tokens: the same key the
        # registry uses, injected only when an operator supplied one AND the OBO
        # exchanged-token cache is enabled (the auth-server stores nothing
        # otherwise). The auth task execution role already reads this secret via
        # ecs_secrets_access.
        var.egress_credential_encryption_key != "" && var.egress_obo_cache_enabled ? [
          {
            name      = "EGRESS_CREDENTIAL_ENCRYPTION_KEY"
            valueFrom = aws_secretsmanager_secret.egress_credential_encryption_key[0].arn
          }
        ] : []
      )

      mountPoints = [
        {
          sourceVolume  = "mcp-logs"
          containerPath = "/app/logs"
          readOnly      = false
        },
        {
          sourceVolume  = "auth-config"
          containerPath = "/efs/auth_config"
          readOnly      = false
        }
      ]

      enable_cloudwatch_logging              = true
      cloudwatch_log_group_name              = "/ecs/${local.name_prefix}-auth-server"
      cloudwatch_log_group_retention_in_days = 30

      healthCheck = {
        command     = ["CMD-SHELL", "curl -f http://localhost:18888/health || exit 1"]
        interval    = 30
        timeout     = 5
        retries     = 3
        startPeriod = 60
      }
    }
    },
    var.enable_observability ? {
      adot-collector = {
        cpu                    = local.adot_sidecar_cpu
        memory                 = local.adot_sidecar_memory
        essential              = false
        image                  = "public.ecr.aws/aws-observability/aws-otel-collector:latest"
        versionConsistency     = "disabled"
        readonlyRootFilesystem = false

        command = ["--config=env:AOT_CONFIG_CONTENT"]

        environment = [
          {
            name  = "AOT_CONFIG_CONTENT"
            value = local.adot_otlp_to_amp_config
          },
          {
            name  = "AWS_REGION"
            value = data.aws_region.current.id
          }
        ]

        enable_cloudwatch_logging              = true
        cloudwatch_log_group_name              = "/ecs/${local.name_prefix}-auth-adot"
        cloudwatch_log_group_retention_in_days = 30

        dependencies = [{
          containerName = "auth-server"
          condition     = "START"
        }]
      }
    } : {}
  )

  volume = {
    mcp-logs = {
      efs_volume_configuration = {
        file_system_id     = module.efs.id
        access_point_id    = module.efs.access_points["logs"].id
        transit_encryption = "ENABLED"
      }
    }
    auth-config = {
      efs_volume_configuration = {
        file_system_id     = module.efs.id
        access_point_id    = module.efs.access_points["auth_config"].id
        transit_encryption = "ENABLED"
      }
    }
  }

  # No ALB attachment: the public auth (:8888) listener/target-group was removed
  # (registry internal-auth hardening). The auth-server is reached only via
  # Service Connect (auth-server:8888 -> container 18888); external OAuth URLs
  # resolve to the nginx-fronted :443/:80.

  subnet_ids = var.private_subnet_ids
  # No ALB ingress rule needed: Service Connect proxy-to-proxy traffic is allowed
  # by the registry->auth rule defined separately below.
  #
  # The generic proxy may target operator-approved Internet endpoints, so this
  # service needs broad egress. Security groups are allow-only and cannot express
  # "0.0.0.0/0 except link-local". Fargate does not expose EC2 IMDS; the task's
  # 169.254.170.2 container-credential endpoint must remain reachable for its IAM
  # role. The auth task disables SDK EC2-IMDS fallback, and the proxy URL guard
  # hard-denies 169.254.169.254, 169.254.170.2, 169.254.170.23,
  # fd00:ec2::254, and fd00:ec2::23 before any allowlist relaxation. Deploy an
  # AWS Network Firewall/NACL equivalent when network-layer deny rules are
  # required for an EC2-backed capacity provider.
  security_group_egress_rules = {
    all = {
      ip_protocol = "-1"
      cidr_ipv4   = "0.0.0.0/0"
    }
  }

  tags = local.common_tags
}

# ECS Service: Registry (Main service with nginx, SSL, FAISS, models)
module "ecs_service_registry" {
  #checkov:skip=CKV_TF_1:Module version is pinned via version constraint
  source  = "terraform-aws-modules/ecs/aws//modules/service"
  version = "~> 6.0"

  name                              = "${local.name_prefix}-registry"
  cluster_arn                       = var.ecs_cluster_arn
  cpu                               = tonumber(var.cpu)
  memory                            = tonumber(var.memory)
  desired_count                     = var.enable_autoscaling ? var.autoscaling_min_capacity : var.registry_replicas
  health_check_grace_period_seconds = 900
  enable_autoscaling                = var.enable_autoscaling
  autoscaling_min_capacity          = var.autoscaling_min_capacity
  autoscaling_max_capacity          = var.autoscaling_max_capacity
  autoscaling_policies = var.enable_autoscaling ? {
    cpu = {
      policy_type = "TargetTrackingScaling"
      target_tracking_scaling_policy_configuration = {
        predefined_metric_specification = {
          predefined_metric_type = "ECSServiceAverageCPUUtilization"
        }
        target_value = var.autoscaling_target_cpu
      }
    }
    memory = {
      policy_type = "TargetTrackingScaling"
      target_tracking_scaling_policy_configuration = {
        predefined_metric_specification = {
          predefined_metric_type = "ECSServiceAverageMemoryUtilization"
        }
        target_value = var.autoscaling_target_memory
      }
    }
  } : {}

  enable_execute_command = true

  requires_compatibilities = ["FARGATE", "EC2"]
  capacity_provider_strategy = {
    FARGATE = {
      capacity_provider = "FARGATE"
      weight            = 100
      base              = 1
    }
  }

  # Task roles
  create_task_exec_iam_role = true
  task_exec_iam_role_policies = merge(
    {
      SecretsManagerAccess = aws_iam_policy.ecs_secrets_access.arn
      EcsExecTaskExecution = aws_iam_policy.ecs_exec_task_execution.arn
    },
    # OpenAPI MCP sync secret (issue #2022): registry and openapi-mcp only.
    var.openapi_mcp_enabled ? {
      OpenapiMcpSyncSecret = aws_iam_policy.openapi_mcp_sync_secret_access[0].arn
    } : {}
  )
  create_tasks_iam_role = true
  tasks_iam_role_policies = merge(
    {
      SecretsManagerAccess = aws_iam_policy.ecs_secrets_access.arn
      EcsExecTask          = aws_iam_policy.ecs_exec_task.arn
    },
    var.aws_registry_federation_enabled ? {
      BedrockAgentCoreAccess = aws_iam_policy.bedrock_agentcore_access[0].arn
    } : {},
    # Cognito read-only access for the registry IAM management UI (list groups/users)
    var.cognito_enabled ? {
      CognitoIamRead = aws_iam_policy.cognito_iam_read[0].arn
    } : {},
    # Per-user egress credential vault: runtime CRUD on per-user secrets under
    # the egress path prefix (+ CMK KMS when configured). Registry only.
    var.egress_auth_enabled && var.egress_secret_store_backend == "secrets-manager" ? {
      EgressVaultAccess = aws_iam_policy.ecs_egress_vault_access[0].arn
    } : {},
    # Issue #1122: per-task ADOT sidecar needs AMP remote-write permission
    var.enable_observability ? {
      AMPRemoteWrite = aws_iam_policy.adot_amp_write[0].arn
    } : {}
  )

  # Enable Service Connect
  service_connect_configuration = {
    namespace = aws_service_discovery_private_dns_namespace.mcp.arn
    service = [
      {
        client_alias = {
          port     = 8080 # Non-root nginx listens on 8080
          dns_name = "registry"
        }
        port_name      = "http"
        discovery_name = "registry"
      },
      {
        # Dedicated internal egress-token vend listener (nginx :8091). Advertised
        # so the auth-server reaches it as registry:8091; never ALB-fronted.
        client_alias = {
          port     = 8091
          dns_name = "registry"
        }
        port_name      = "egress-internal"
        discovery_name = "registry-egress-internal"
      }
    ]
  }

  # Container definitions
  container_definitions = merge({
    registry = {
      # Issue #1122: leave room for the ADOT sidecar so per-container cpu/memory
      # sums stay within the task-level limit when observability is enabled.
      cpu                    = var.enable_observability ? tonumber(var.cpu) - local.adot_sidecar_cpu : tonumber(var.cpu)
      memory                 = var.enable_observability ? tonumber(var.memory) - local.adot_sidecar_memory : tonumber(var.memory)
      essential              = true
      image                  = var.registry_image_uri
      versionConsistency     = "disabled"
      readonlyRootFilesystem = false

      portMappings = [
        {
          name          = "http"
          containerPort = 8080 # Non-root nginx listens on 8080
          protocol      = "tcp"
        },
        {
          name          = "https"
          containerPort = 8443 # Non-root nginx listens on 8443
          protocol      = "tcp"
        },
        {
          name          = "registry"
          containerPort = 7860
          protocol      = "tcp"
        },
        {
          name          = "egress-internal"
          containerPort = 8091 # dedicated internal egress-token vend listener
          protocol      = "tcp"
        }
      ]

      environment = concat([
        {
          name  = "REGISTRY_URL"
          value = var.domain_name != "" ? "https://${var.domain_name}" : "http://${module.alb.dns_name}"
        },
        {
          name  = "BIND_HOST"
          value = var.bind_host
        },
        {
          name  = "GATEWAY_ADDITIONAL_SERVER_NAMES"
          value = join(" ", compact([var.domain_name, var.additional_server_names]))
        },
        {
          name  = "EC2_PUBLIC_DNS"
          value = var.domain_name != "" ? var.domain_name : module.alb.dns_name
        },
        {
          name  = "AUTH_SERVER_URL"
          value = var.auth_server_url
        },
        {
          name  = "AUTH_SERVER_EXTERNAL_URL"
          value = var.domain_name != "" ? "https://${var.domain_name}" : "http://${module.alb.dns_name}"
        },
        {
          name  = "KEYCLOAK_URL"
          value = local.keycloak_selected ? "https://${var.keycloak_domain}" : ""
        },
        {
          # nginx verifies the https Keycloak upstream against this bundle and
          # refuses to start when the file is missing (fail closed).
          name  = "KEYCLOAK_CA_BUNDLE"
          value = local.keycloak_selected ? local.keycloak_ca_bundle : ""
        },
        {
          name  = "KEYCLOAK_EXTERNAL_URL"
          value = local.keycloak_selected ? "https://${var.keycloak_domain}" : ""
        },
        {
          name  = "KEYCLOAK_ENABLED"
          value = local.keycloak_selected ? "true" : "false"
        },
        {
          name  = "KEYCLOAK_REALM"
          value = "mcp-gateway"
        },
        {
          name  = "KEYCLOAK_CLIENT_ID"
          value = "mcp-gateway-web"
        },
        {
          name  = "AUTH_PROVIDER"
          value = local.auth_provider
        },
        # Amazon Cognito configuration (COGNITO_CLIENT_SECRET via Secrets Manager below)
        {
          name  = "COGNITO_ENABLED"
          value = tostring(var.cognito_enabled)
        },
        {
          name  = "COGNITO_USER_POOL_ID"
          value = var.cognito_user_pool_id
        },
        {
          name  = "COGNITO_CLIENT_ID"
          value = var.cognito_client_id
        },
        {
          name  = "COGNITO_DOMAIN"
          value = var.cognito_domain
        },
        {
          name  = "ENTRA_ENABLED"
          value = tostring(var.entra_enabled)
        },
        {
          name  = "ENTRA_TENANT_ID"
          value = var.entra_tenant_id
        },
        {
          name  = "ENTRA_CLIENT_ID"
          value = var.entra_client_id
        },
        {
          name  = "ENTRA_LOGIN_BASE_URL"
          value = var.entra_login_base_url
        },
        {
          name  = "ENTRA_GRAPH_BASE_URL"
          value = var.entra_graph_base_url
        },
        {
          name  = "ENTRA_SCOPE_FORMAT"
          value = var.entra_scope_format
        },
        {
          name  = "ENTRA_APPLICATION_ID_URI"
          value = var.entra_application_id_uri
        },
        {
          name  = "IDP_GROUP_FILTER_PREFIX"
          value = var.idp_group_filter_prefix
        },
        {
          name  = "ALLOWED_IDP_GROUPS"
          value = var.allowed_idp_groups
        },
        {
          name  = "IDP_USER_GROUP_FALLBACK_ENABLED_PROVIDERS"
          value = var.idp_user_group_fallback_enabled_providers
        },
        # Okta configuration
        {
          name  = "OKTA_ENABLED"
          value = tostring(var.okta_enabled)
        },
        {
          name  = "OKTA_DOMAIN"
          value = var.okta_domain
        },
        {
          name  = "OKTA_CLIENT_ID"
          value = var.okta_client_id
        },
        {
          name  = "OKTA_M2M_CLIENT_ID"
          value = var.okta_m2m_client_id
        },
        {
          name  = "OKTA_AUTH_SERVER_ID"
          value = var.okta_auth_server_id
        },
        {
          name  = "OKTA_M2M_ALLOWED_AUDIENCES"
          value = var.okta_m2m_allowed_audiences
        },
        {
          name  = "OKTA_M2M_CLIENT_GROUPS"
          value = var.okta_m2m_client_groups
        },
        {
          name  = "AUTH0_ENABLED"
          value = tostring(var.auth0_enabled)
        },
        {
          name  = "AUTH0_DOMAIN"
          value = var.auth0_domain
        },
        {
          name  = "AUTH0_CLIENT_ID"
          value = var.auth0_client_id
        },
        {
          name  = "AUTH0_AUDIENCE"
          value = var.auth0_audience
        },
        {
          name  = "AUTH0_GROUPS_CLAIM"
          value = var.auth0_groups_claim
        },
        {
          name  = "AUTH0_M2M_CLIENT_ID"
          value = var.auth0_m2m_client_id
        },
        {
          name  = "AUTH0_M2M_CLIENT_GROUPS"
          value = var.auth0_m2m_client_groups
        },
        # PingFederate configuration
        {
          name  = "PINGFEDERATE_ENABLED"
          value = tostring(var.pingfederate_enabled)
        },
        {
          name  = "PINGFEDERATE_BASE_URL"
          value = var.pingfederate_base_url
        },
        {
          name  = "PINGFEDERATE_EXTERNAL_URL"
          value = var.pingfederate_external_url
        },
        {
          name  = "PINGFEDERATE_CLIENT_ID"
          value = var.pingfederate_client_id
        },
        {
          name  = "PINGFEDERATE_M2M_CLIENT_ID"
          value = var.pingfederate_m2m_client_id
        },
        {
          name  = "PINGFEDERATE_APPLICATION_ID_URI"
          value = var.pingfederate_application_id_uri
        },
        {
          name  = "PINGFEDERATE_GROUPS_CLAIM"
          value = var.pingfederate_groups_claim
        },
        {
          name  = "PINGFEDERATE_M2M_ALLOWED_AUDIENCES"
          value = var.pingfederate_m2m_allowed_audiences
        },
        # PingFederate Admin API (registry only; PF_ADMIN_PASS via Secrets Manager below)
        {
          name  = "PF_ADMIN_URL"
          value = var.pf_admin_url
        },
        {
          name  = "PF_ADMIN_USER"
          value = var.pf_admin_user
        },
        {
          name  = "AWS_REGION"
          value = data.aws_region.current.id
        },
        {
          name  = "EMBEDDINGS_PROVIDER"
          value = var.embeddings_provider
        },
        {
          name  = "EMBEDDINGS_MODEL_NAME"
          value = var.embeddings_model_name
        },
        {
          name  = "EMBEDDINGS_MODEL_DIMENSIONS"
          value = tostring(var.embeddings_model_dimensions)
        },
        {
          name  = "EMBEDDINGS_AWS_REGION"
          value = var.embeddings_aws_region
        },
        {
          name  = "EMBEDDINGS_AUTH_MODE"
          value = var.embeddings_auth_mode
        },
        {
          name  = "EMBEDDINGS_IDP_TOKEN_ENDPOINT"
          value = var.embeddings_idp_token_endpoint
        },
        {
          name  = "EMBEDDINGS_IDP_CLIENT_ID"
          value = var.embeddings_idp_client_id
        },
        {
          name  = "EMBEDDINGS_IDP_SCOPE"
          value = var.embeddings_idp_scope
        },
        {
          name  = "EMBEDDINGS_IDP_TIMEOUT_SECONDS"
          value = tostring(var.embeddings_idp_timeout_seconds)
        },
        {
          name  = "EMBEDDINGS_IDP_ALLOW_INSECURE"
          value = tostring(var.embeddings_idp_allow_insecure)
        },
        {
          name  = "EMBEDDINGS_RESPONSE_FORMAT"
          value = var.embeddings_response_format
        },
        {
          name  = "EMBEDDINGS_REQUEST_TIMEOUT_SECONDS"
          value = tostring(var.embeddings_request_timeout_seconds)
        },
        {
          name  = "EMBEDDINGS_MAX_RETRIES"
          value = tostring(var.embeddings_max_retries)
        },
        {
          # Empty when unset: the registry then uses the per-model default.
          name  = "EMBEDDINGS_RETRY_MAX_INPUT_CHARS"
          value = var.embeddings_retry_max_input_chars == null ? "" : tostring(var.embeddings_retry_max_input_chars)
        },
        # Registration deduplication. Advisory check; never blocks
        # registration. Reuses the embeddings model above.
        {
          name  = "DEDUP_REGISTRATION_HINT_ENABLED"
          value = tostring(var.dedup_registration_hint_enabled)
        },
        {
          # Empty when unset: the registry then picks the default calibrated for
          # the configured embeddings model rather than a global guess.
          name  = "DEDUP_SCORE_THRESHOLD"
          value = var.dedup_score_threshold == null ? "" : tostring(var.dedup_score_threshold)
        },
        {
          name  = "DEDUP_MAX_SUGGESTIONS"
          value = tostring(var.dedup_max_suggestions)
        },
        {
          name  = "SESSION_COOKIE_SECURE"
          value = tostring(var.session_cookie_secure)
        },
        {
          name  = "SESSION_MAX_AGE_SECONDS"
          value = tostring(var.session_max_age_seconds)
        },
        {
          name  = "SESSION_COOKIE_DOMAIN"
          value = var.session_cookie_domain
        },
        {
          name  = "SESSION_COOKIE_HOST_PREFIX"
          value = tostring(var.session_cookie_host_prefix)
        },
        {
          name  = "TRUSTED_PROXY_HOPS"
          value = tostring(var.trusted_proxy_hops)
        },
        {
          name  = "TRUSTED_EXTERNAL_HOSTS"
          value = var.trusted_external_hosts
        },
        {
          # Trusted proxy CIDRs for nginx real-IP recovery (set_real_ip_from).
          # nginx runs in the registry container, so this is registry-only. Empty
          # by default; set to the VPC CIDR when behind an ALB to record the real
          # client IP instead of the load balancer's internal address.
          name  = "TRUSTED_REAL_IP_CIDRS"
          value = var.trusted_real_ip_cidrs
        },
        {
          name  = "CORS_ALLOWED_ORIGINS"
          value = var.cors_allowed_origins
        },
        {
          # Debug only: writes raw user search queries to the logs. Defaults to
          # false; the registry warns at startup while it is on.
          name  = "SEARCH_LOG_QUERY_TEXT"
          value = tostring(var.search_log_query_text)
        },
        {
          name  = "SECURITY_SCAN_ENABLED"
          value = tostring(var.security_scan_enabled)
        },
        {
          name  = "SECURITY_SCAN_ON_REGISTRATION"
          value = tostring(var.security_scan_on_registration)
        },
        {
          name  = "SECURITY_BLOCK_UNSAFE_SERVERS"
          value = tostring(var.security_block_unsafe_servers)
        },
        {
          name  = "SECURITY_ALLOW_UNSAFE_SERVERS"
          value = tostring(var.security_allow_unsafe_servers)
        },
        {
          name  = "SECURITY_BLOCK_ON_SCAN_FAILURE"
          value = tostring(var.security_block_on_scan_failure)
        },
        {
          name  = "SECURITY_ANALYZERS"
          value = var.security_analyzers
        },
        {
          name  = "SECURITY_SCAN_TIMEOUT"
          value = tostring(var.security_scan_timeout)
        },
        {
          name  = "SECURITY_ADD_PENDING_TAG"
          value = tostring(var.security_add_pending_tag)
        },
        {
          name  = "KEYCLOAK_ADMIN"
          value = "admin"
        },
        {
          name  = "STORAGE_BACKEND"
          value = var.storage_backend
        },
        {
          name  = "DOCUMENTDB_HOST"
          value = var.documentdb_endpoint
        },
        {
          name  = "DOCUMENTDB_PORT"
          value = "27017"
        },
        {
          name  = "DOCUMENTDB_DATABASE"
          value = var.documentdb_database
        },
        {
          name  = "DOCUMENTDB_NAMESPACE"
          value = var.documentdb_namespace
        },
        {
          name  = "RATE_LIMITING_ENABLED"
          value = tostring(var.rate_limiting_enabled)
        },
        {
          name  = "RATE_LIMIT_BACKEND"
          value = var.rate_limit_backend
        },
        {
          name  = "RATE_LIMIT_FAIL_OPEN"
          value = tostring(var.rate_limit_fail_open)
        },
        {
          name  = "RATE_LIMIT_QUARANTINE_FAIL_CLOSED"
          value = tostring(var.rate_limit_quarantine_fail_closed)
        },
        {
          name  = "RATE_LIMIT_DEFINITIONS_CACHE_TTL_SECONDS"
          value = tostring(var.rate_limit_definitions_cache_ttl_seconds)
        },
        {
          name  = "RATE_LIMIT_BACKEND_TIMEOUT_MS"
          value = tostring(var.rate_limit_backend_timeout_ms)
        },
        # Floors are read by the REGISTRY (it validates group definitions at config
        # time); the auth-server does not read them. Registry-only, matching the
        # Helm chart (charts/registry only).
        {
          name  = "RATE_LIMIT_USER_FLOOR_PER_MIN"
          value = tostring(var.rate_limit_user_floor_per_min)
        },
        {
          name  = "RATE_LIMIT_AGENT_FLOOR_PER_MIN"
          value = tostring(var.rate_limit_agent_floor_per_min)
        },
        {
          name  = "DOCUMENTDB_USE_TLS"
          value = tostring(var.documentdb_use_tls)
        },
        {
          name  = "DOCUMENTDB_USE_IAM"
          value = tostring(var.documentdb_use_iam)
        },
        {
          name  = "DOCUMENTDB_TLS_CA_FILE"
          value = "/app/certs/global-bundle.pem"
        },
        {
          name  = "REGISTRY_ID"
          value = var.registry_id
        },
        {
          name  = "REGISTRY_NAME"
          value = var.registry_name
        },
        {
          name  = "REGISTRY_ORGANIZATION_NAME"
          value = var.registry_organization_name
        },
        {
          name  = "REGISTRY_DESCRIPTION"
          value = var.registry_description
        },
        {
          name  = "REGISTRY_CONTACT_EMAIL"
          value = var.registry_contact_email
        },
        {
          name  = "REGISTRY_CONTACT_URL"
          value = var.registry_contact_url
        },
        {
          name  = "FEDERATION_STATIC_TOKEN_AUTH_ENABLED"
          value = tostring(var.federation_static_token_auth_enabled)
        },
        # AWS Agent Registry federation configuration
        {
          name  = "AWS_REGISTRY_FEDERATION_ENABLED"
          value = tostring(var.aws_registry_federation_enabled)
        },
        {
          name  = "ANS_INTEGRATION_ENABLED"
          value = tostring(var.ans_integration_enabled)
        },
        {
          name  = "ANS_API_ENDPOINT"
          value = var.ans_api_endpoint
        },
        {
          name  = "ANS_API_TIMEOUT_SECONDS"
          value = tostring(var.ans_api_timeout_seconds)
        },
        {
          name  = "ANS_SYNC_INTERVAL_HOURS"
          value = tostring(var.ans_sync_interval_hours)
        },
        {
          name  = "ANS_VERIFICATION_CACHE_TTL_SECONDS"
          value = tostring(var.ans_verification_cache_ttl_seconds)
        },
        {
          name  = "AUDIT_LOG_ENABLED"
          value = tostring(var.audit_log_enabled)
        },
        {
          name  = "AUDIT_LOG_MONGODB_TTL_DAYS"
          value = tostring(var.audit_log_ttl_days)
        },
        {
          name  = "AUDIT_LOG_REQUIRE_DURABLE"
          value = tostring(var.audit_log_require_durable)
        },
        {
          name  = "APP_LOG_CENTRALIZED_ENABLED"
          value = tostring(var.app_log_centralized_enabled)
        },
        {
          name  = "APP_LOG_CENTRALIZED_TTL_DAYS"
          value = tostring(var.app_log_centralized_ttl_days)
        },
        {
          name  = "APP_LOG_LEVEL"
          value = var.app_log_level
        },
        {
          name  = "APP_LOG_EXCLUDED_LOGGERS"
          value = var.app_log_excluded_loggers
        },
        {
          name  = "APP_LOG_DIR"
          value = var.app_log_dir
        },
        {
          name  = "APP_LOG_FILE_FORMAT"
          value = var.app_log_file_format
        },
        {
          name  = "APP_LOG_CONSOLE_FORMAT"
          value = var.app_log_console_format
        },
        # Tool-level access control (issue #1026)
        {
          name  = "MCP_TOOLS_LIST_FILTER_ENABLED"
          value = tostring(var.mcp_tools_list_filter_enabled)
        },
        # Health checks and tool list refresh (issue #2050)
        {
          name  = "HEALTH_CHECK_INTERVAL_SECONDS"
          value = tostring(var.health_check_interval_seconds)
        },
        {
          name  = "TOOL_REFRESH_ENABLED"
          value = tostring(var.tool_refresh_enabled)
        },
        {
          name  = "TOOL_ACCESS_OWNER_VIEW"
          value = var.tool_access_owner_view
        },
        {
          name  = "TOOL_REFRESH_EVERY_CYCLES"
          value = tostring(var.tool_refresh_every_cycles)
        },
        {
          name  = "TOOL_FETCH_MAX_CONCURRENCY"
          value = tostring(var.tool_fetch_max_concurrency)
        },
        {
          name  = "TOOL_FILTER_AUDIT_LOG_LEVEL"
          value = var.tool_filter_audit_log_level
        },
        # Registry-UI internal token verification (the /api/ hop; minted by auth-server)
        {
          name  = "INTERNAL_TOKEN_TTL_SECONDS"
          value = tostring(var.internal_token_ttl_seconds)
        },
        {
          name  = "INTERNAL_TOKEN_LEEWAY_SECONDS"
          value = tostring(var.internal_token_leeway_seconds)
        },
        # Custom entity types (admin-defined, schema-driven catalog types)
        {
          name  = "CUSTOM_ENTITY_TYPES_ENABLED"
          value = tostring(var.custom_entity_types_enabled)
        },
        {
          name  = "CUSTOM_TYPE_CACHE_TTL_SECONDS"
          value = tostring(var.custom_type_cache_ttl_seconds)
        },
        {
          name  = "MAX_CUSTOM_RECORDS_PER_TYPE"
          value = tostring(var.max_custom_records_per_type)
        },
        {
          name  = "MAX_CUSTOM_TYPES"
          value = tostring(var.max_custom_types)
        },
        # OpenAPI MCP servers (issue #2022). OPENAPI_MCP_SYNC_SECRET is injected
        # via secrets/valueFrom below, never here.
        {
          name  = "OPENAPI_MCP_ENABLED"
          value = tostring(var.openapi_mcp_enabled)
        },
        {
          name  = "OPENAPI_MCP_INTERNAL_URL"
          value = local.openapi_mcp_internal_url
        },
        {
          name  = "OPENAPI_MCP_MAX_SERVERS"
          value = tostring(var.openapi_mcp_max_servers)
        },
        {
          name  = "OPENAPI_MCP_MAX_TARGETS_PER_SERVER"
          value = tostring(var.openapi_mcp_max_targets_per_server)
        },
        {
          name  = "OPENAPI_MCP_MAX_TOOLS_PER_TARGET"
          value = tostring(var.openapi_mcp_max_tools_per_target)
        },
        {
          name  = "OPENAPI_MCP_SPEC_MAX_BYTES"
          value = tostring(var.openapi_mcp_spec_max_bytes)
        },
        {
          name  = "OPENAPI_MCP_RECONCILE_INTERVAL_SECONDS"
          value = tostring(var.openapi_mcp_reconcile_interval_seconds)
        },
        # Update check (admin "newer release available" banner)
        {
          name  = "UPDATE_CHECK_ENABLED"
          value = tostring(var.update_check_enabled)
        },
        {
          name  = "UPDATE_CHECK_INTERVAL_HOURS"
          value = tostring(var.update_check_interval_hours)
        },
        # Override the scopes_supported array advertised in the gateway's
        # /.well-known/oauth-protected-resource document. Required when the
        # IdP's RFC 7591 DCR rejects scopes that don't exist as client-scope
        # objects in the realm — e.g. Keycloak rejects 'mcp-registry-admin'
        # because that name is a logical group in DocumentDB, not a Keycloak
        # client-scope. Defaults to standard OIDC scopes that always exist.
        {
          name  = "MCP_ADVERTISED_SCOPES"
          value = var.mcp_advertised_scopes
        },
        # Public OAuth client_id advertised in Connect configs for IDE login
        # (PR #1224). Public, not a secret; empty = static-token Connect config.
        {
          name  = "IDE_OAUTH_CLIENT_ID"
          value = var.ide_oauth_client_id
        },
        # Fixed OAuth callback port for IdPs that match redirect_uri literally
        # (Okta/Entra/Cognito). 0 = let the IDE pick (Keycloak/DCR).
        {
          name  = "IDE_OAUTH_CALLBACK_PORT"
          value = tostring(var.ide_oauth_callback_port)
        },
        # Optional Claude Code Connect snippet scope (local|project|user). Empty
        # (default) omits --scope. Display-only; registry-read.
        {
          name  = "IDE_CONNECT_SCOPE"
          value = var.ide_connect_scope
        },
        {
          name  = "DEPLOYMENT_MODE"
          value = var.deployment_mode
        },
        {
          name  = "REGISTRY_MODE"
          value = var.registry_mode
        },
        # A2A reverse-proxy gateway (opt-in; default off). When true, each enabled
        # A2A agent gets nginx location blocks proxying its card + JSON-RPC.
        {
          name  = "A2A_REVERSE_PROXY_ENABLED"
          value = tostring(var.a2a_reverse_proxy_enabled)
        },
        # SSRF guard bypass for internal upstreams at private IPs. The health
        # checker and proxy validate each MCP-server / A2A-agent upstream URL
        # through the SSRF guard, which blocks private IPs by default. List exact
        # hosts or CIDR ranges; the cloud metadata address is never permitted.
        {
          name  = "SSRF_ALLOWED_HOSTS"
          value = var.ssrf_allowed_hosts
        },
        {
          name  = "SSRF_ALLOWED_CIDRS"
          value = var.ssrf_allowed_cidrs
        },
        # Query parameter names the built-in proxy profiles ignore when
        # matching an outbound URL against their exact identity (e.g.
        # "codemode"). Same value as the auth-server MCP proxy hop.
        {
          name  = "BUILTIN_PROXY_ALLOWED_QUERY_PARAMS"
          value = var.builtin_proxy_allowed_query_params
        },
        # CIMD (Client ID Metadata Document) publisher (ships disabled by default)
        {
          name  = "CIMD_PUBLISHER_ENABLED"
          value = tostring(var.cimd_publisher_enabled)
        },
        {
          name  = "CIMD_CACHE_TTL"
          value = tostring(var.cimd_cache_ttl)
        },
        {
          name  = "CIMD_CLIENT_NAME"
          value = var.cimd_client_name
        },
        {
          name  = "CIMD_REDIRECT_URIS"
          value = var.cimd_redirect_uris
        },
        {
          name  = "CIMD_SCOPE"
          value = var.cimd_scope
        },
        {
          name  = "CIMD_LOGO_URI"
          value = var.cimd_logo_uri
        },
        {
          name  = "CIMD_CONTACTS"
          value = var.cimd_contacts
        },
        # Gateway generic-proxy feature (ships disabled by default)
        {
          name  = "GATEWAY_GENERIC_PROXY_ENABLED"
          value = tostring(var.gateway_generic_proxy_enabled)
        },
        {
          name  = "GATEWAY_CANONICAL_NAMESPACE_ENABLED"
          value = tostring(var.gateway_canonical_namespace_enabled)
        },
        {
          name  = "GATEWAY_PROXY_ALLOW_PRIVATE_TARGETS"
          value = tostring(var.gateway_proxy_allow_private_targets)
        },
        {
          name  = "GATEWAY_GENERIC_CLIENT_MAX_BODY_SIZE"
          value = tostring(var.gateway_generic_client_max_body_size)
        },
        {
          name  = "GATEWAY_PROXY_PREFIX"
          value = tostring(var.gateway_proxy_prefix)
        },
        {
          name  = "GATEWAY_GENERIC_STREAM_READ_TIMEOUT_SECONDS"
          value = tostring(var.gateway_generic_stream_read_timeout_seconds)
        },
        # Internal/workshop deployment classification (telemetry labels; issue #1216)
        {
          name  = "INTERNAL_ONLY_DEPLOYMENT"
          value = tostring(var.internal_only_deployment)
        },
        {
          name  = "INTERNAL_DEPLOYMENT_TYPE"
          value = var.internal_deployment_type
        },
        {
          name  = "SHOW_SERVERS_TAB"
          value = tostring(var.show_servers_tab)
        },
        {
          name  = "SHOW_VIRTUAL_SERVERS_TAB"
          value = tostring(var.show_virtual_servers_tab)
        },
        {
          name  = "SHOW_SKILLS_TAB"
          value = tostring(var.show_skills_tab)
        },
        {
          name  = "SHOW_AGENTS_TAB"
          value = tostring(var.show_agents_tab)
        },
        {
          name  = "UI_TITLE"
          value = var.ui_title
        },
        {
          name  = "REGISTRY_STATIC_TOKEN_AUTH_ENABLED"
          value = tostring(var.registry_static_token_auth_enabled)
        },
        {
          name  = "MAX_TOKENS_PER_USER_PER_HOUR"
          value = tostring(var.max_tokens_per_user_per_hour)
        },
        {
          name  = "MCP_TOKEN_DEFAULT_TTL_HOURS"
          value = tostring(var.mcp_token_default_ttl_hours)
        },
        {
          name  = "MCP_TOKEN_MAX_TTL_HOURS"
          value = tostring(var.mcp_token_max_ttl_hours)
        },
        # M2M direct client registration (issue #851)
        {
          name  = "M2M_DIRECT_REGISTRATION_ENABLED"
          value = tostring(var.m2m_direct_registration_enabled)
        },
        # Registration webhook (issue #742)
        {
          name  = "REGISTRATION_WEBHOOK_URL"
          value = var.registration_webhook_url
        },
        {
          name  = "REGISTRATION_WEBHOOK_AUTH_HEADER"
          value = var.registration_webhook_auth_header
        },
        {
          name  = "REGISTRATION_WEBHOOK_TIMEOUT_SECONDS"
          value = tostring(var.registration_webhook_timeout_seconds)
        },
        # Lifecycle workflow webhooks (issue #1330)
        {
          name  = "REGISTRATION_ENFORCED_STATUS"
          value = var.registration_enforced_status
        },
        # Agent batch API (issue #956)
        {
          name  = "BATCH_WORKER_ENABLED"
          value = tostring(var.batch_worker_enabled)
        },
        {
          name  = "BATCH_MAX_OPERATIONS_PER_JOB"
          value = tostring(var.batch_max_operations_per_job)
        },
        {
          name  = "BATCH_MAX_CONCURRENT_JOBS_PER_USER"
          value = tostring(var.batch_max_concurrent_jobs_per_user)
        },
        {
          name  = "BATCH_JOB_RETENTION_DAYS"
          value = tostring(var.batch_job_retention_days)
        },
        {
          name  = "BATCH_WORKER_POLL_INTERVAL_SECONDS"
          value = tostring(var.batch_worker_poll_interval_seconds)
        },
        {
          name  = "BATCH_MAX_REQUEST_BYTES"
          value = tostring(var.batch_max_request_bytes)
        },
        {
          name  = "BATCH_WORKER_LEASE_TTL_SECONDS"
          value = tostring(var.batch_worker_lease_ttl_seconds)
        },
        {
          name  = "BATCH_WORKER_LEASE_HEARTBEAT_SECONDS"
          value = tostring(var.batch_worker_lease_heartbeat_seconds)
        },
        # Caller-supplied asset id (issue #1276)
        {
          name  = "ALLOW_CALLER_SUPPLIED_ASSET_ID"
          value = tostring(var.allow_caller_supplied_asset_id)
        },
        # SKILL.md frontmatter validation on skill register and update
        {
          name  = "SKILL_FRONTMATTER_VALIDATION_ENABLED"
          value = tostring(var.skill_frontmatter_validation_enabled)
        },
        {
          name  = "SKILL_UPDATE_REFETCH_ENABLED"
          value = tostring(var.skill_update_refetch_enabled)
        },
        # Search: exact matches for hyphenated and dotted query terms first (issue #2184)
        {
          name  = "SEARCH_EXACT_TERM_FIRST_ENABLED"
          value = tostring(var.search_exact_term_first_enabled)
        },
        # Registration gate / admission control (issue #809)
        {
          name  = "REGISTRATION_GATE_ENABLED"
          value = tostring(var.registration_gate_enabled)
        },
        {
          name  = "REGISTRATION_GATE_URL"
          value = var.registration_gate_url
        },
        {
          name  = "REGISTRATION_GATE_AUTH_TYPE"
          value = var.registration_gate_auth_type
        },
        {
          name  = "REGISTRATION_GATE_AUTH_HEADER_NAME"
          value = var.registration_gate_auth_header_name
        },
        {
          name  = "REGISTRATION_GATE_TIMEOUT_SECONDS"
          value = tostring(var.registration_gate_timeout_seconds)
        },
        {
          name  = "REGISTRATION_GATE_MAX_RETRIES"
          value = tostring(var.registration_gate_max_retries)
        },
        {
          name  = "REGISTRATION_GATE_OAUTH2_TOKEN_URL"
          value = var.registration_gate_oauth2_token_url
        },
        {
          name  = "REGISTRATION_GATE_OAUTH2_CLIENT_ID"
          value = var.registration_gate_oauth2_client_id
        },
        {
          name  = "REGISTRATION_GATE_OAUTH2_SCOPE"
          value = var.registration_gate_oauth2_scope
        },
        # Telemetry configuration
        {
          name  = "MCP_TELEMETRY_DISABLED"
          value = var.mcp_telemetry_disabled
        },
        {
          name  = "MCP_TELEMETRY_OPT_OUT"
          value = var.mcp_telemetry_opt_out
        },
        {
          name  = "MCP_TELEMETRY_HEARTBEAT_INTERVAL_MINUTES"
          value = var.mcp_telemetry_heartbeat_interval_minutes
        },
        {
          name  = "TELEMETRY_DEBUG"
          value = var.telemetry_debug
        },
        {
          name  = "MCP_TELEMETRY_IMDS_PROBE_DISABLED"
          value = var.mcp_telemetry_imds_probe_disabled
        },
        {
          name  = "MCP_CLOUD_PROVIDER"
          value = var.mcp_cloud_provider
        },
        # Demo server configuration
        {
          name  = "DISABLE_AI_REGISTRY_TOOLS_SERVER"
          value = var.disable_ai_registry_tools_server
        },
        # Metrics pipeline (only wired when observability is enabled)
        {
          name  = "METRICS_SERVICE_URL"
          value = var.enable_observability ? "http://metrics-service:8890" : ""
        },
        # OTel-native metrics emission (Issue #1122)
        {
          name  = "METRICS_LEGACY_HTTP_POST"
          value = "false"
        },
        {
          name  = "OTEL_METRIC_EXPORT_INTERVAL_MS"
          value = "15000"
        },
        {
          name  = "OTEL_EXPORTER_OTLP_ENDPOINT"
          value = var.enable_observability ? "http://localhost:4317" : ""
        },
        {
          name  = "OTEL_EXPORTER_OTLP_PROTOCOL"
          value = "grpc"
        },
        {
          # Without an explicit service.name, the OTLP push path lands in AMP as
          # job="unknown_service" and the Grafana panels/job filters miss it
          # (issue #1326). Match the name used on Compose/Helm so all surfaces
          # agree.
          name  = "OTEL_SERVICE_NAME"
          value = "mcp-gateway-registry"
        },
        {
          # The ADOT sidecar pipeline is metrics-only, so exported traces are
          # rejected with UNIMPLEMENTED (hundreds of errors/run). Disable the
          # traces exporter; metrics still flow. Issue #1326.
          name  = "OTEL_TRACES_EXPORTER"
          value = "none"
        },
        # Service Connect namespace for FQDN alias injection in entrypoint.
        # Enables Python health checker to resolve both short names and FQDNs.
        {
          name  = "SERVICE_CONNECT_NAMESPACE"
          value = aws_service_discovery_private_dns_namespace.mcp.name
        },
        # GitHub private repo auth (SKILL.md fetching)
        {
          name  = "GITHUB_APP_ID"
          value = var.github_app_id
        },
        {
          name  = "GITHUB_APP_INSTALLATION_ID"
          value = var.github_app_installation_id
        },
        {
          name  = "GITHUB_EXTRA_HOSTS"
          value = var.github_extra_hosts
        },
        {
          name  = "GITHUB_API_BASE_URL"
          value = var.github_api_base_url
        },
        # Per-user egress credential vault (third-party OBO). Registry owns the
        # full set (secret store + OAuth engine). secrets-manager is the natural
        # backend on ECS; the task role grants are added in iam.tf when enabled.
        {
          name  = "EGRESS_AUTH_ENABLED"
          value = tostring(var.egress_auth_enabled)
        },
        {
          name  = "SECRET_STORE_BACKEND"
          value = var.egress_secret_store_backend
        },
        {
          name  = "EGRESS_OAUTH_CALLBACK_BASE_URL"
          value = var.egress_oauth_callback_base_url
        },
        {
          name  = "EGRESS_TOKEN_REFRESH_SKEW_SECONDS"
          value = tostring(var.egress_token_refresh_skew_seconds)
        },
        {
          name  = "EGRESS_STATE_TTL_SECONDS"
          value = tostring(var.egress_state_ttl_seconds)
        },
        {
          name  = "EGRESS_PAT_MAX_TTL_DAYS"
          value = tostring(var.egress_pat_max_ttl_days)
        },
        # Egress httpx client connection pooling (shared by url_guard). Keep the
        # keepalive expiry below the shortest upstream/LB idle timeout.
        {
          name  = "EGRESS_HTTP_POOL_MAX_CONNECTIONS"
          value = tostring(var.egress_http_pool_max_connections)
        },
        {
          name  = "EGRESS_HTTP_POOL_MAX_KEEPALIVE"
          value = tostring(var.egress_http_pool_max_keepalive)
        },
        {
          name  = "EGRESS_HTTP_POOL_KEEPALIVE_EXPIRY_SECONDS"
          value = tostring(var.egress_http_pool_keepalive_expiry_seconds)
        },
        {
          name  = "EGRESS_HTTP_POOL_CONNECT_RETRIES"
          value = tostring(var.egress_http_pool_connect_retries)
        },
        # Forward-proxy egress for the SSRF-guarded clients (issue #1832). OFF by
        # default. HTTP_PROXY / HTTPS_PROXY / NO_PROXY are passed through the
        # *_extra_env variables, not here, because they are standard environment
        # variables rather than chart-managed ones.
        {
          name  = "EGRESS_FORWARD_PROXY_ENABLED"
          value = tostring(var.egress_forward_proxy_enabled)
        },
        {
          name  = "EGRESS_FORWARD_PROXY_CA_BUNDLE"
          value = var.egress_forward_proxy_ca_bundle
        },
        # obo_exchange target_audience allowlist (whitespace-separated). When set,
        # the authoritative positive control; when empty a shape rule applies
        # (api:// App ID URI / bare client-id only, no https host URLs), so shared
        # first-party APIs (Graph/ARM/Key Vault) are rejected at registration.
        {
          name  = "EGRESS_OBO_ALLOWED_AUDIENCES"
          value = var.egress_obo_allowed_audiences
        },
        # Opt-in OBO exchanged-token cache in the per-user
        # SecretStore. Default off keeps the stateless per-request exchange.
        {
          name  = "EGRESS_OBO_CACHE_ENABLED"
          value = tostring(var.egress_obo_cache_enabled)
        },
        {
          name  = "EGRESS_OBO_CACHE_MAX_TTL_SECONDS"
          value = tostring(var.egress_obo_cache_max_ttl_seconds)
        },
        {
          name  = "EGRESS_OBO_CACHE_EXPIRY_SKEW_SECONDS"
          value = tostring(var.egress_obo_cache_expiry_skew_seconds)
        },
        # Hosts whose OAuth token endpoints may resolve to private addresses, for a
        # self-hosted IdP (Keycloak, Entra over Private Link). Exact hostnames only;
        # does not inherit ssrf_allowed_hosts, so a proxy-target bypass can never
        # relax a token POST. Empty by default, which permits none.
        {
          name  = "EGRESS_OAUTH_TRUSTED_IDP_HOSTS"
          value = var.egress_oauth_trusted_idp_hosts
        },
        # AUTH_SERVER_NGINX_MARKER_SECRET is injected via secrets/valueFrom below
        # (required unconditionally, not just for egress).
        {
          name  = "SECRETS_MANAGER_KMS_KEY_ID"
          value = var.egress_secrets_manager_kms_key_id
        },
        {
          name  = "SECRETS_MANAGER_PATH_PREFIX"
          value = var.egress_secrets_manager_path_prefix
        },
        # Prevent AWS SDKs from falling back to EC2 IMDS. ECS delivers task-role
        # credentials through the container-credentials provider
        # (AWS_CONTAINER_CREDENTIALS_RELATIVE_URI -> 169.254.170.2) on BOTH the
        # Fargate and EC2 launch types; only the IMDS provider
        # (169.254.169.254) is disabled. So task-role creds survive regardless
        # of launch type — this cannot strip the registry's credentials. That is
        # why there is no operator opt-out here (unlike the Helm charts, where an
        # EKS node-instance-profile-only setup can legitimately need IMDS): on
        # ECS the credential-only-via-IMDS footgun structurally cannot occur.
        # The registry uses boto3 for Secrets Manager, DocumentDB IAM, Cognito,
        # and AgentCore.
        #
        # This is NOT redundant with the url_guard egress SSRF check: boto3 uses
        # its own urllib3 stack and never passes through GuardedTransport. The
        # url_guard blocks the app being tricked into *fetching* a URL that
        # redirects to IMDS; this env var closes boto3's own IMDS credential
        # provider, a vector the url_guard structurally cannot see.
        {
          name  = "AWS_EC2_METADATA_DISABLED"
          value = "true"
        },
        ],
        # Feature #1471: RUM snippet served as /rum.js (plain-text variant).
        # Only emitted when var.registry_rum_snippet_b64 is non-empty and a
        # Secrets Manager ARN was not provided. When empty, RUM is disabled.
        var.registry_rum_snippet_b64 != "" && var.registry_rum_snippet_secret_arn == "" ? [
          {
            name  = "RUM_SNIPPET_B64"
            value = var.registry_rum_snippet_b64
          }
        ] : [],
        # Feature #1471: RUM host allowlist (plain text, not secret). Only
        # emitted when non-empty; when set the snippet is rejected at startup
        # (fail closed) if it references a host outside the list.
        var.registry_rum_allowed_hosts != "" ? [
          {
            name  = "RUM_ALLOWED_HOSTS"
            value = var.registry_rum_allowed_hosts
          }
        ] : [],
        # Runtime UI branding archive (base64 .tar.gz), extracted into
        # /app/branding by the registry entrypoint. Only emitted when set, so
        # a default deployment keeps the stock branding.
        var.ui_branding_archive_b64 != "" ? [
          {
            name  = "UI_BRANDING_ARCHIVE_B64"
            value = var.ui_branding_archive_b64
          }
        ] : [],
        # Serve a per-server RFC 9728 PRM for every enabled server on every auth
        # provider (default off). The auth task gets the same value. Only
        # emitted when true, so a default deployment keeps its task definition
        # unchanged.
        var.per_server_prm_all_providers ? [
          {
            name  = "PER_SERVER_PRM_ALL_PROVIDERS"
            value = "true"
          }
        ] : [],
        # Issue #1819: extra embeddings request headers. Empty list when the
        # map is unset, so a default deployment gets no new variables.
        local.embeddings_extra_header_env,
        # Extra environment variables from user (Issue #1000)
        var.registry_extra_env
      )

      secrets = concat(
        [
          {
            name      = "SECRET_KEY"
            valueFrom = aws_secretsmanager_secret.secret_key.arn
          },
          {
            name      = "AUTH_SERVER_NGINX_MARKER_SECRET"
            valueFrom = aws_secretsmanager_secret.nginx_marker_secret.arn
          },
          {
            name      = "EMBEDDINGS_API_KEY"
            valueFrom = aws_secretsmanager_secret.embeddings_api_key.arn
          },
          {
            name      = "EMBEDDINGS_IDP_CLIENT_SECRET"
            valueFrom = aws_secretsmanager_secret.embeddings_idp_client_secret.arn
          }
        ],
        local.keycloak_selected ? [
          {
            name      = "KEYCLOAK_CLIENT_SECRET"
            valueFrom = "${aws_secretsmanager_secret.keycloak_client_secret.arn}:client_secret::"
          },
          {
            name      = "KEYCLOAK_M2M_CLIENT_SECRET"
            valueFrom = "${aws_secretsmanager_secret.keycloak_m2m_client_secret.arn}:client_secret::"
          },
          {
            name      = "KEYCLOAK_ADMIN_PASSWORD"
            valueFrom = aws_secretsmanager_secret.keycloak_admin_password.arn
          },
        ] : [],
        # Per-user egress credential vault encryption key (registry-only,
        # optional). Injected as a true secret via Secrets Manager valueFrom;
        # only present when an operator supplied a value (empty => feature off).
        var.egress_credential_encryption_key != "" ? [
          {
            name      = "EGRESS_CREDENTIAL_ENCRYPTION_KEY"
            valueFrom = aws_secretsmanager_secret.egress_credential_encryption_key[0].arn
          }
        ] : [],
        # PR #947: MongoDB connection string override (Secrets Manager variant).
        # Preferred when the URI contains credentials (avoids plain text in state).
        var.mongodb_connection_string_secret_arn != "" ? [
          {
            name      = "MONGODB_CONNECTION_STRING"
            valueFrom = var.mongodb_connection_string_secret_arn
          }
        ] : [],
        # Operator-supplied credentials, including the plain-text
        # mongodb_connection_string, which secrets.tf stores in Secrets Manager
        # rather than placing in the task definition. Empty values inject
        # nothing.
        [
          for name in local.registry_container_secret_names : {
            name      = name
            valueFrom = aws_secretsmanager_secret.container_secret[name].arn
          } if contains(local.container_secret_names, name)
        ],
        # Feature #1471: RUM snippet served as /rum.js (Secrets Manager variant).
        # Preferred when the snippet contains a vendor token (avoids plain text
        # in state). The operator supplies the ARN of their own secret.
        var.registry_rum_snippet_secret_arn != "" ? [
          {
            name      = "RUM_SNIPPET_B64"
            valueFrom = var.registry_rum_snippet_secret_arn
          }
        ] : [],
        var.storage_backend == "documentdb" ? [
          {
            name      = "DOCUMENTDB_USERNAME"
            valueFrom = "${var.documentdb_credentials_secret_arn}:username::"
          },
          {
            name      = "DOCUMENTDB_PASSWORD"
            valueFrom = "${var.documentdb_credentials_secret_arn}:password::"
          }
        ] : [],
        var.entra_enabled ? [
          {
            name      = "ENTRA_CLIENT_SECRET"
            valueFrom = aws_secretsmanager_secret.entra_client_secret[0].arn
          }
        ] : [],
        var.cognito_enabled ? [
          {
            name      = "COGNITO_CLIENT_SECRET"
            valueFrom = aws_secretsmanager_secret.cognito_client_secret[0].arn
          }
        ] : [],
        var.okta_enabled ? [
          {
            name      = "OKTA_CLIENT_SECRET"
            valueFrom = aws_secretsmanager_secret.okta_client_secret[0].arn
          },
          {
            name      = "OKTA_M2M_CLIENT_SECRET"
            valueFrom = aws_secretsmanager_secret.okta_m2m_client_secret[0].arn
          },
          {
            name      = "OKTA_API_TOKEN"
            valueFrom = aws_secretsmanager_secret.okta_api_token[0].arn
          }
        ] : [],
        var.auth0_enabled ? [
          {
            name      = "AUTH0_CLIENT_SECRET"
            valueFrom = aws_secretsmanager_secret.auth0_client_secret[0].arn
          },
          {
            name      = "AUTH0_M2M_CLIENT_SECRET"
            valueFrom = aws_secretsmanager_secret.auth0_m2m_client_secret[0].arn
          }
        ] : [],
        var.pingfederate_enabled ? [
          {
            name      = "PINGFEDERATE_CLIENT_SECRET"
            valueFrom = aws_secretsmanager_secret.pingfederate_client_secret[0].arn
          },
          {
            name      = "PINGFEDERATE_M2M_CLIENT_SECRET"
            valueFrom = aws_secretsmanager_secret.pingfederate_m2m_client_secret[0].arn
          },
          {
            name      = "PF_ADMIN_PASS"
            valueFrom = aws_secretsmanager_secret.pf_admin_pass[0].arn
          },
        ] : [],
        var.enable_observability ? [
          {
            name      = "METRICS_API_KEY"
            valueFrom = aws_secretsmanager_secret.metrics_api_key[0].arn
          }
        ] : [],
        # OpenAPI MCP sync secret (issue #2022), shared with the openapi-mcp task.
        var.openapi_mcp_enabled ? [
          {
            name      = "OPENAPI_MCP_SYNC_SECRET"
            valueFrom = aws_secretsmanager_secret.openapi_mcp_sync_secret[0].arn
          }
        ] : []
      )

      # EFS volumes removed - registry now uses ephemeral storage and DocumentDB for persistence
      # Logs go to CloudWatch only
      mountPoints = []

      enable_cloudwatch_logging              = true
      cloudwatch_log_group_name              = "/ecs/${local.name_prefix}-registry"
      cloudwatch_log_group_retention_in_days = 30

      healthCheck = {
        command     = ["CMD-SHELL", "curl -f http://localhost:7860/health || exit 1"]
        interval    = 30
        timeout     = 5
        retries     = 3
        startPeriod = 60
      }
    }
    },
    # Issue #1122: per-task ADOT collector sidecar for the registry service.
    var.enable_observability ? {
      adot-collector = {
        cpu                    = local.adot_sidecar_cpu
        memory                 = local.adot_sidecar_memory
        essential              = false
        image                  = "public.ecr.aws/aws-observability/aws-otel-collector:latest"
        versionConsistency     = "disabled"
        readonlyRootFilesystem = false

        command = ["--config=env:AOT_CONFIG_CONTENT"]

        environment = [
          {
            name  = "AOT_CONFIG_CONTENT"
            value = local.adot_otlp_to_amp_config
          },
          {
            name  = "AWS_REGION"
            value = data.aws_region.current.id
          }
        ]

        enable_cloudwatch_logging              = true
        cloudwatch_log_group_name              = "/ecs/${local.name_prefix}-registry-adot"
        cloudwatch_log_group_retention_in_days = 30

        dependencies = [{
          containerName = "registry"
          condition     = "START"
        }]
      }
    } : {}
  )

  # EFS volumes removed - registry uses ephemeral storage and DocumentDB for persistence
  volume = {}

  load_balancer = {
    http = {
      target_group_arn = module.alb.target_groups["registry"].arn
      container_name   = "registry"
      container_port   = 8080 # Non-root nginx listens on 8080
    }
    # The "gradio" (:7860) raw-app ALB attachment was removed (registry
    # internal-auth hardening). nginx (:8080) is the only ALB-fronted port; the
    # registry app is loopback-bound and reached over loopback inside the pod.
  }

  subnet_ids = var.private_subnet_ids
  security_group_ingress_rules = {
    alb_8080 = {
      description                  = "HTTP port (non-root nginx)"
      from_port                    = 8080
      to_port                      = 8080
      ip_protocol                  = "tcp"
      referenced_security_group_id = module.alb.security_group_id
    }
    alb_8443 = {
      description                  = "HTTPS port (non-root nginx)"
      from_port                    = 8443
      to_port                      = 8443
      ip_protocol                  = "tcp"
      referenced_security_group_id = module.alb.security_group_id
    }
    # The ALB->registry:7860 (gradio) ingress rule was removed with its listener.
    mcpgw_internal = {
      description                  = "HTTP from mcpgw for internal API calls (non-root nginx)"
      from_port                    = 8080
      to_port                      = 8080
      ip_protocol                  = "tcp"
      referenced_security_group_id = module.ecs_service_mcpgw.security_group_id
    }
    # Egress credential vault: the auth-server mcp_proxy calls the registry's
    # DEDICATED INTERNAL egress-token vend listener (auth -> registry:8091 ->
    # /_egress_internal/egress-token) to fetch a user's vaulted upstream token
    # before proxying an MCP call. The vend is served on nginx :8091 (never
    # ALB-fronted), reached task-to-task via Service Connect (registry:8091).
    # Without this the vend hop times out ("egress vend: registry unreachable"),
    # no token is injected, and the upstream 3rd-party server 401s (surfacing in
    # the client as "Protected resource ... does not match").
    auth_internal = {
      # AWS restricts rule descriptions to "a-zA-Z0-9. _-:/()#,@[]+=&;{}!$*", so no
      # ">" here. An arrow makes AuthorizeSecurityGroupIngress fail the whole apply
      # with "InvalidParameterValue: Invalid rule description".
      description                  = "auth-server to registry:8091 egress-token vend hop (dedicated internal nginx listener)"
      from_port                    = 8091
      to_port                      = 8091
      ip_protocol                  = "tcp"
      referenced_security_group_id = module.ecs_service_auth.security_group_id
    }
  }
  security_group_egress_rules = {
    all = {
      ip_protocol = "-1"
      cidr_ipv4   = "0.0.0.0/0"
    }
  }

  tags = local.common_tags

}


# NOTE: the mcpgw->registry:7860 rule was removed (registry internal-auth
# hardening). mcpgw reaches the registry via nginx at registry:8080 (see the
# registry SG's mcpgw_internal rule); the raw app port 7860 is loopback-bound
# and no longer reachable cross-container.


# Allow registry to communicate with auth server on port 18888
# Service Connect proxy-to-proxy traffic uses containerPort (18888),
# not client_alias.port (8888).
resource "aws_vpc_security_group_ingress_rule" "registry_to_auth" {
  security_group_id            = module.ecs_service_auth.security_group_id
  referenced_security_group_id = module.ecs_service_registry.security_group_id
  from_port                    = 18888
  to_port                      = 18888
  ip_protocol                  = "tcp"
  description                  = "Allow registry to access auth server"

  tags = local.common_tags
}


# Allow auth server to communicate with mcpgw on port 8003
# Required for the mcp-proxy hop (PR #1026): auth server intercepts MCP
# requests to filter tools/list responses, then forwards to the upstream.
resource "aws_vpc_security_group_ingress_rule" "auth_to_mcpgw" {
  security_group_id            = module.ecs_service_mcpgw.security_group_id
  referenced_security_group_id = module.ecs_service_auth.security_group_id
  from_port                    = 8003
  to_port                      = 8003
  ip_protocol                  = "tcp"
  description                  = "Allow auth server mcp-proxy to reach mcpgw"

  tags = local.common_tags
}


# ECS Service: CurrentTime MCP Server (demo, opt-in via enable_demo_servers)
module "ecs_service_currenttime" {
  #checkov:skip=CKV_TF_1:Module version is pinned via version constraint
  source  = "terraform-aws-modules/ecs/aws//modules/service"
  version = "~> 6.0"
  count   = var.enable_demo_servers ? 1 : 0

  name                     = "${local.name_prefix}-currenttime"
  cluster_arn              = var.ecs_cluster_arn
  cpu                      = "512"
  memory                   = "1024"
  desired_count            = var.enable_autoscaling ? var.autoscaling_min_capacity : var.currenttime_replicas
  enable_autoscaling       = var.enable_autoscaling
  autoscaling_min_capacity = var.autoscaling_min_capacity
  autoscaling_max_capacity = var.autoscaling_max_capacity
  autoscaling_policies = var.enable_autoscaling ? {
    cpu = {
      policy_type = "TargetTrackingScaling"
      target_tracking_scaling_policy_configuration = {
        predefined_metric_specification = {
          predefined_metric_type = "ECSServiceAverageCPUUtilization"
        }
        target_value = var.autoscaling_target_cpu
      }
    }
  } : {}

  enable_execute_command = true

  requires_compatibilities = ["FARGATE", "EC2"]
  capacity_provider_strategy = {
    FARGATE = {
      capacity_provider = "FARGATE"
      weight            = 100
      base              = 1
    }
  }

  create_task_exec_iam_role = true
  task_exec_iam_role_policies = {
    EcsExecTaskExecution = aws_iam_policy.ecs_exec_task_execution.arn
  }
  create_tasks_iam_role = true
  tasks_iam_role_policies = {
    EcsExecTask = aws_iam_policy.ecs_exec_task.arn
  }

  service_connect_configuration = {
    namespace = aws_service_discovery_private_dns_namespace.mcp.arn
    service = [{
      client_alias = {
        port     = 8000
        dns_name = "currenttime-server"
      }
      port_name      = "currenttime"
      discovery_name = "currenttime-server"
    }]
  }

  container_definitions = {
    currenttime-server = {
      cpu                    = 512
      memory                 = 1024
      essential              = true
      image                  = var.currenttime_image_uri
      versionConsistency     = "disabled"
      readonlyRootFilesystem = false

      portMappings = [
        {
          name          = "currenttime"
          containerPort = 8000
          protocol      = "tcp"
        }
      ]

      environment = [
        {
          name  = "PORT"
          value = "8000"
        },
        {
          name  = "HOST"
          value = var.bind_host
        },
        {
          name  = "MCP_TRANSPORT"
          value = "streamable-http"
        }
      ]

      enable_cloudwatch_logging              = true
      cloudwatch_log_group_name              = "/ecs/${local.name_prefix}-currenttime"
      cloudwatch_log_group_retention_in_days = 30

      healthCheck = {
        command     = ["CMD-SHELL", "nc -z localhost 8000 || exit 1"]
        interval    = 30
        timeout     = 5
        retries     = 3
        startPeriod = 30
      }
    }
  }

  subnet_ids = var.private_subnet_ids
  security_group_ingress_rules = {
    service_connect = {
      description                  = "Service Connect from registry"
      from_port                    = 8000
      to_port                      = 8000
      ip_protocol                  = "tcp"
      referenced_security_group_id = module.ecs_service_registry.security_group_id
    }
  }
  security_group_egress_rules = {
    all = {
      ip_protocol = "-1"
      cidr_ipv4   = "0.0.0.0/0"
    }
  }

  tags = local.common_tags

}


# ECS Service: MCPGW MCP Server
module "ecs_service_mcpgw" {
  #checkov:skip=CKV_TF_1:Module version is pinned via version constraint
  source  = "terraform-aws-modules/ecs/aws//modules/service"
  version = "~> 6.0"

  name                     = "${local.name_prefix}-mcpgw"
  cluster_arn              = var.ecs_cluster_arn
  cpu                      = "512"
  memory                   = "1024"
  desired_count            = var.mcpgw_replicas
  enable_autoscaling       = var.enable_autoscaling
  autoscaling_min_capacity = var.autoscaling_min_capacity
  autoscaling_max_capacity = var.autoscaling_max_capacity
  autoscaling_policies = var.enable_autoscaling ? {
    cpu = {
      policy_type = "TargetTrackingScaling"
      target_tracking_scaling_policy_configuration = {
        predefined_metric_specification = {
          predefined_metric_type = "ECSServiceAverageCPUUtilization"
        }
        target_value = var.autoscaling_target_cpu
      }
    }
  } : {}

  enable_execute_command = true

  requires_compatibilities = ["FARGATE", "EC2"]
  capacity_provider_strategy = {
    FARGATE = {
      capacity_provider = "FARGATE"
      weight            = 100
      base              = 1
    }
  }

  create_task_exec_iam_role = true
  task_exec_iam_role_policies = {
    SecretsManagerAccess = aws_iam_policy.ecs_secrets_access.arn
    EcsExecTaskExecution = aws_iam_policy.ecs_exec_task_execution.arn
  }
  create_tasks_iam_role = true
  tasks_iam_role_policies = merge(
    {
      SecretsManagerAccess = aws_iam_policy.ecs_secrets_access.arn
      EcsExecTask          = aws_iam_policy.ecs_exec_task.arn
    },
    # Issue #1122: per-task ADOT sidecar needs AMP remote-write permission
    var.enable_observability ? {
      AMPRemoteWrite = aws_iam_policy.adot_amp_write[0].arn
    } : {}
  )

  service_connect_configuration = {
    namespace = aws_service_discovery_private_dns_namespace.mcp.arn
    service = [{
      client_alias = {
        port     = 8003
        dns_name = "mcpgw-server"
      }
      port_name      = "mcpgw"
      discovery_name = "mcpgw-server"
    }]
  }

  container_definitions = merge({
    mcpgw-server = {
      # Issue #1122: leave room for the ADOT sidecar (cpu/memory sums must
      # not exceed the task-level limit of 512/1024).
      cpu                    = var.enable_observability ? 512 - local.adot_sidecar_cpu : 512
      memory                 = var.enable_observability ? 1024 - local.adot_sidecar_memory : 1024
      essential              = true
      image                  = var.mcpgw_image_uri
      versionConsistency     = "disabled"
      readonlyRootFilesystem = false

      portMappings = [
        {
          name          = "mcpgw"
          containerPort = 8003
          protocol      = "tcp"
        }
      ]

      environment = concat([
        {
          name  = "PORT"
          value = "8003"
        },
        {
          name  = "HOST"
          value = var.bind_host
        },
        {
          name  = "REGISTRY_BASE_URL"
          value = "http://registry:8080"
        },
        {
          name  = "REGISTRY_EXTERNAL_URL"
          value = "https://${var.domain_name}"
        },
        {
          name  = "REGISTRY_USERNAME"
          value = "admin"
        },
        # Application log configuration (issue #987). Matches the Docker
        # Compose wiring for the mcpgw container; keeps behavior consistent
        # across deployment surfaces. Values are consumed by
        # servers/mcpgw/logging_setup.py.
        {
          name  = "APP_LOG_DIR"
          value = var.app_log_dir
        },
        {
          name  = "APP_LOG_FILE_FORMAT"
          value = var.app_log_file_format
        },
        {
          name  = "APP_LOG_CONSOLE_FORMAT"
          value = var.app_log_console_format
        },
        {
          name  = "APP_LOG_LEVEL"
          value = var.app_log_level
        },
        # OTel-native metrics emission (Issue #1122)
        {
          name  = "METRICS_LEGACY_HTTP_POST"
          value = "false"
        },
        {
          name  = "OTEL_METRIC_EXPORT_INTERVAL_MS"
          value = "15000"
        },
        {
          name  = "OTEL_EXPORTER_OTLP_ENDPOINT"
          value = var.enable_observability ? "http://localhost:4317" : ""
        },
        {
          name  = "OTEL_EXPORTER_OTLP_PROTOCOL"
          value = "grpc"
        },
        {
          # Without an explicit service.name, the OTLP push path lands in AMP as
          # job="unknown_service" (issue #1326). Match the name used on
          # Compose/Helm so all surfaces agree.
          name  = "OTEL_SERVICE_NAME"
          value = "mcp-mcpgw"
        },
        {
          # The ADOT sidecar pipeline is metrics-only; exported traces are
          # rejected with UNIMPLEMENTED. Disable the traces exporter. Issue #1326.
          name  = "OTEL_TRACES_EXPORTER"
          value = "none"
        },
        {
          # Debug only: writes raw user search queries to the logs. Same variable
          # the registry reads, so both containers agree. Issue #1752.
          name  = "SEARCH_LOG_QUERY_TEXT"
          value = tostring(var.search_log_query_text)
        },
        {
          # Serve the MCP Skills extension (skills/list, skills/get, skill://).
          # Off by default. See docs/skills-over-mcp.md. Issue #1989.
          name  = "MCPGW_SKILLS_EXTENSION_ENABLED"
          value = tostring(var.mcpgw_skills_extension_enabled)
        },
        # Egress httpx client connection pooling (mcpgw registry API + Keycloak
        # M2M hops). Keep the keepalive expiry below the shortest upstream/LB idle timeout.
        {
          name  = "EGRESS_HTTP_POOL_MAX_CONNECTIONS"
          value = tostring(var.egress_http_pool_max_connections)
        },
        {
          name  = "EGRESS_HTTP_POOL_MAX_KEEPALIVE"
          value = tostring(var.egress_http_pool_max_keepalive)
        },
        {
          name  = "EGRESS_HTTP_POOL_KEEPALIVE_EXPIRY_SECONDS"
          value = tostring(var.egress_http_pool_keepalive_expiry_seconds)
        },
        {
          name  = "EGRESS_HTTP_POOL_CONNECT_RETRIES"
          value = tostring(var.egress_http_pool_connect_retries)
        },
        # SSRF guard: an operator CIDR may admit a reserved address (e.g. Istio
        # ServiceEntry VIPs in 240.240.0.0/16). Same value as the registry. #2018
        {
          name  = "SSRF_ALLOWED_CIDRS"
          value = var.ssrf_allowed_cidrs
        }
        ],
        # Extra environment variables from user (Issue #1000)
        [
          for env in var.mcpgw_extra_env : {
            name  = env.name
            value = env.value
          }
        ]
      )

      secrets = []

      mountPoints = [
        {
          sourceVolume  = "mcpgw-data"
          containerPath = "/app/data"
          readOnly      = false
        }
      ]

      enable_cloudwatch_logging              = true
      cloudwatch_log_group_name              = "/ecs/${local.name_prefix}-mcpgw"
      cloudwatch_log_group_retention_in_days = 30

      healthCheck = {
        command     = ["CMD-SHELL", "nc -z localhost 8003 || exit 1"]
        interval    = 30
        timeout     = 5
        retries     = 3
        startPeriod = 30
      }
    }
    },
    # Issue #1122: per-task ADOT collector sidecar for the mcpgw service.
    var.enable_observability ? {
      adot-collector = {
        cpu                    = local.adot_sidecar_cpu
        memory                 = local.adot_sidecar_memory
        essential              = false
        image                  = "public.ecr.aws/aws-observability/aws-otel-collector:latest"
        versionConsistency     = "disabled"
        readonlyRootFilesystem = false

        command = ["--config=env:AOT_CONFIG_CONTENT"]

        environment = [
          {
            name  = "AOT_CONFIG_CONTENT"
            value = local.adot_otlp_to_amp_config
          },
          {
            name  = "AWS_REGION"
            value = data.aws_region.current.id
          }
        ]

        enable_cloudwatch_logging              = true
        cloudwatch_log_group_name              = "/ecs/${local.name_prefix}-mcpgw-adot"
        cloudwatch_log_group_retention_in_days = 30

        dependencies = [{
          containerName = "mcpgw-server"
          condition     = "START"
        }]
      }
    } : {}
  )

  volume = {
    mcpgw-data = {
      efs_volume_configuration = {
        file_system_id     = module.efs.id
        access_point_id    = module.efs.access_points["mcpgw_data"].id
        transit_encryption = "ENABLED"
      }
    }
  }

  subnet_ids = var.private_subnet_ids
  security_group_ingress_rules = {
    service_connect = {
      description                  = "Service Connect from registry"
      from_port                    = 8003
      to_port                      = 8003
      ip_protocol                  = "tcp"
      referenced_security_group_id = module.ecs_service_registry.security_group_id
    }
  }
  security_group_egress_rules = {
    all = {
      ip_protocol = "-1"
      cidr_ipv4   = "0.0.0.0/0"
    }
  }

  tags = local.common_tags

}


# ECS Service: openapi-mcp (issue #2022, opt-in via openapi_mcp_enabled)
#
# Serves REST APIs described by OpenAPI specs as MCP servers. The registry pushes
# each server's state to this task, and nginx inside the registry container
# proxies MCP traffic to it, so the only ingress is from the registry security
# group. It runs as a single task: Service Connect hides replicas behind one
# name, and every replica would need every push (openapi_mcp_replicas is
# validated to 1).
#
# Memory: a load test of 10 servers x 10 targets (one 4.4 MB spec) peaked at
# 293 MiB (2026-11-13). That plus 50% is about 440 MiB; 1024 MiB is the smallest
# Fargate size for 0.5 vCPU, which spec conversion (CPU-bound) needs.
module "ecs_service_openapi_mcp" {
  #checkov:skip=CKV_TF_1:Module version is pinned via version constraint
  source  = "terraform-aws-modules/ecs/aws//modules/service"
  version = "~> 6.0"
  count   = var.openapi_mcp_enabled ? 1 : 0

  name          = "${local.name_prefix}-openapi-mcp"
  cluster_arn   = var.ecs_cluster_arn
  cpu           = "512"
  memory        = "1024"
  desired_count = var.openapi_mcp_replicas

  # One task only, so no autoscaling.
  enable_autoscaling = false

  # Stop the old task before starting the new one. The module defaults (200%
  # max, 66% min healthy) run two tasks during a deploy, and Service Connect
  # would split registry pushes and /health polls between them, so one task
  # serves stale tools. Matches the Helm chart's Recreate strategy.
  deployment_maximum_percent         = 100
  deployment_minimum_healthy_percent = 0

  enable_execute_command = true

  requires_compatibilities = ["FARGATE", "EC2"]
  capacity_provider_strategy = {
    FARGATE = {
      capacity_provider = "FARGATE"
      weight            = 100
      base              = 1
    }
  }

  # The execution role reads only the sync secret. The task role carries no
  # Secrets Manager grant: the container calls third-party APIs, not AWS.
  create_task_exec_iam_role = true
  task_exec_iam_role_policies = {
    OpenapiMcpSyncSecret = aws_iam_policy.openapi_mcp_sync_secret_access[0].arn
    EcsExecTaskExecution = aws_iam_policy.ecs_exec_task_execution.arn
  }
  create_tasks_iam_role = true
  tasks_iam_role_policies = {
    EcsExecTask = aws_iam_policy.ecs_exec_task.arn
  }

  service_connect_configuration = {
    namespace = aws_service_discovery_private_dns_namespace.mcp.arn
    service = [{
      client_alias = {
        port     = local.openapi_mcp_port
        dns_name = "openapi-mcp"
      }
      port_name      = "openapi-mcp"
      discovery_name = "openapi-mcp"
    }]
  }

  container_definitions = {
    openapi-mcp = {
      cpu                    = 512
      memory                 = 1024
      essential              = true
      image                  = var.openapi_mcp_image_uri
      versionConsistency     = "disabled"
      readonlyRootFilesystem = false

      # The empty lists below are what ECS stores for this container. With a
      # linuxParameters block present the provider compares the definition
      # strictly, so leaving them unset made every plan replace the task
      # definition and restart the service.
      linuxParameters = {
        capabilities = {
          add  = []
          drop = ["ALL"]
        }
      }
      mountPoints    = []
      volumesFrom    = []
      systemControls = []

      portMappings = [
        {
          name          = "openapi-mcp"
          containerPort = local.openapi_mcp_port
          # ECS stores hostPort equal to containerPort in awsvpc mode; see the
          # note on linuxParameters above.
          hostPort = local.openapi_mcp_port
          protocol = "tcp"
        }
      ]

      environment = concat([
        {
          name  = "HOST"
          value = var.bind_host
        },
        {
          name  = "PORT"
          value = tostring(local.openapi_mcp_port)
        },
        {
          name  = "OPENAPI_MCP_BACKEND_TIMEOUT_SECONDS"
          value = tostring(var.openapi_mcp_backend_timeout_seconds)
        },
        {
          name  = "OPENAPI_MCP_MAX_RESPONSE_BYTES"
          value = tostring(var.openapi_mcp_max_response_bytes)
        },
        {
          name  = "OPENAPI_MCP_CONVERSION_TIMEOUT_SECONDS"
          value = tostring(var.openapi_mcp_conversion_timeout_seconds)
        },
        # Application logs (docs/logging-standard.md), the same four settings
        # the mcpgw task gets. Read by servers/openapi-mcp/logging_setup.py.
        {
          name  = "APP_LOG_DIR"
          value = var.app_log_dir
        },
        {
          name  = "APP_LOG_FILE_FORMAT"
          value = var.app_log_file_format
        },
        {
          name  = "APP_LOG_CONSOLE_FORMAT"
          value = var.app_log_console_format
        },
        {
          name  = "APP_LOG_LEVEL"
          value = var.app_log_level
        },
        # SSRF guard: the same values the registry gets, so the guard in this
        # container applies the registry's PROXY_PROFILE policy unchanged.
        {
          name  = "SSRF_ALLOWED_HOSTS"
          value = var.ssrf_allowed_hosts
        },
        {
          name  = "SSRF_ALLOWED_CIDRS"
          value = var.ssrf_allowed_cidrs
        },
        {
          name  = "GATEWAY_PROXY_ALLOW_PRIVATE_TARGETS"
          value = tostring(var.gateway_proxy_allow_private_targets)
        },
        {
          name  = "GITHUB_EXTRA_HOSTS"
          value = var.github_extra_hosts
        },
        {
          name  = "EGRESS_OAUTH_TRUSTED_IDP_HOSTS"
          value = var.egress_oauth_trusted_idp_hosts
        },
        {
          name  = "EGRESS_HTTP_POOL_MAX_CONNECTIONS"
          value = tostring(var.egress_http_pool_max_connections)
        },
        {
          name  = "EGRESS_HTTP_POOL_MAX_KEEPALIVE"
          value = tostring(var.egress_http_pool_max_keepalive)
        },
        {
          name  = "EGRESS_HTTP_POOL_KEEPALIVE_EXPIRY_SECONDS"
          value = tostring(var.egress_http_pool_keepalive_expiry_seconds)
        },
        {
          name  = "EGRESS_HTTP_POOL_CONNECT_RETRIES"
          value = tostring(var.egress_http_pool_connect_retries)
        },
        # Forward-proxy egress (issue #1832). HTTP_PROXY / HTTPS_PROXY / NO_PROXY
        # are copied from registry_extra_env by local.openapi_mcp_forward_proxy_env.
        {
          name  = "EGRESS_FORWARD_PROXY_ENABLED"
          value = tostring(var.egress_forward_proxy_enabled)
        },
        {
          name  = "EGRESS_FORWARD_PROXY_CA_BUNDLE"
          value = var.egress_forward_proxy_ca_bundle
        }
        ],
        local.openapi_mcp_forward_proxy_env,
        var.openapi_mcp_extra_env
      )

      # The sync secret comes from Secrets Manager, never from environment.
      secrets = [
        {
          name      = "OPENAPI_MCP_SYNC_SECRET"
          valueFrom = aws_secretsmanager_secret.openapi_mcp_sync_secret[0].arn
        }
      ]

      enable_cloudwatch_logging              = true
      cloudwatch_log_group_name              = "/ecs/${local.name_prefix}-openapi-mcp"
      cloudwatch_log_group_retention_in_days = 30

      healthCheck = {
        command     = ["CMD-SHELL", "curl -fsS http://127.0.0.1:${local.openapi_mcp_port}/health || exit 1"]
        interval    = 30
        timeout     = 5
        retries     = 3
        startPeriod = 30
      }
    }
  }

  subnet_ids = var.private_subnet_ids
  security_group_ingress_rules = {
    registry = {
      description                  = "openapi-mcp from the registry (sync pushes and nginx MCP proxy)"
      from_port                    = local.openapi_mcp_port
      to_port                      = local.openapi_mcp_port
      ip_protocol                  = "tcp"
      referenced_security_group_id = module.ecs_service_registry.security_group_id
    }
    auth_server = {
      description                  = "openapi-mcp from the auth server (mcp-proxy hop for per-user credentials)"
      from_port                    = local.openapi_mcp_port
      to_port                      = local.openapi_mcp_port
      ip_protocol                  = "tcp"
      referenced_security_group_id = module.ecs_service_auth.security_group_id
    }
  }
  # Egress to any address: the container calls operator-registered REST APIs.
  # The SSRF guard inside the container decides which destinations are allowed.
  security_group_egress_rules = {
    all = {
      ip_protocol = "-1"
      cidr_ipv4   = "0.0.0.0/0"
    }
  }

  tags = local.common_tags
}


# ECS Service: RealServerFakeTools MCP Server (demo, opt-in via enable_demo_servers)
module "ecs_service_realserverfaketools" {
  #checkov:skip=CKV_TF_1:Module version is pinned via version constraint
  source  = "terraform-aws-modules/ecs/aws//modules/service"
  version = "~> 6.0"
  count   = var.enable_demo_servers ? 1 : 0

  name                     = "${local.name_prefix}-realserverfaketools"
  cluster_arn              = var.ecs_cluster_arn
  cpu                      = "512"
  memory                   = "1024"
  desired_count            = var.enable_autoscaling ? var.autoscaling_min_capacity : var.realserverfaketools_replicas
  enable_autoscaling       = var.enable_autoscaling
  autoscaling_min_capacity = var.autoscaling_min_capacity
  autoscaling_max_capacity = var.autoscaling_max_capacity
  autoscaling_policies = var.enable_autoscaling ? {
    cpu = {
      policy_type = "TargetTrackingScaling"
      target_tracking_scaling_policy_configuration = {
        predefined_metric_specification = {
          predefined_metric_type = "ECSServiceAverageCPUUtilization"
        }
        target_value = var.autoscaling_target_cpu
      }
    }
  } : {}

  enable_execute_command = true

  requires_compatibilities = ["FARGATE", "EC2"]
  capacity_provider_strategy = {
    FARGATE = {
      capacity_provider = "FARGATE"
      weight            = 100
      base              = 1
    }
  }

  create_task_exec_iam_role = true
  task_exec_iam_role_policies = {
    EcsExecTaskExecution = aws_iam_policy.ecs_exec_task_execution.arn
  }
  create_tasks_iam_role = true
  tasks_iam_role_policies = {
    EcsExecTask = aws_iam_policy.ecs_exec_task.arn
  }

  service_connect_configuration = {
    namespace = aws_service_discovery_private_dns_namespace.mcp.arn
    service = [{
      client_alias = {
        port     = 8002
        dns_name = "realserverfaketools-server"
      }
      port_name      = "realserverfaketools"
      discovery_name = "realserverfaketools-server"
    }]
  }

  container_definitions = {
    realserverfaketools-server = {
      cpu                    = 512
      memory                 = 1024
      essential              = true
      image                  = var.realserverfaketools_image_uri
      versionConsistency     = "disabled"
      readonlyRootFilesystem = false

      portMappings = [
        {
          name          = "realserverfaketools"
          containerPort = 8002
          protocol      = "tcp"
        }
      ]

      environment = [
        {
          name  = "PORT"
          value = "8002"
        },
        {
          name  = "MCP_TRANSPORT"
          value = "streamable-http"
        }
      ]

      enable_cloudwatch_logging              = true
      cloudwatch_log_group_name              = "/ecs/${local.name_prefix}-realserverfaketools"
      cloudwatch_log_group_retention_in_days = 30

      healthCheck = {
        command     = ["CMD-SHELL", "nc -z localhost 8002 || exit 1"]
        interval    = 30
        timeout     = 5
        retries     = 3
        startPeriod = 30
      }
    }
  }

  subnet_ids = var.private_subnet_ids
  security_group_ingress_rules = {
    service_connect = {
      description                  = "Service Connect from registry"
      from_port                    = 8002
      to_port                      = 8002
      ip_protocol                  = "tcp"
      referenced_security_group_id = module.ecs_service_registry.security_group_id
    }
  }
  security_group_egress_rules = {
    all = {
      ip_protocol = "-1"
      cidr_ipv4   = "0.0.0.0/0"
    }
  }

  tags = local.common_tags

}


# ECS Service: Flight Booking A2A Agent (demo, opt-in via enable_demo_servers)
module "ecs_service_flight_booking_agent" {
  #checkov:skip=CKV_TF_1:Module version is pinned via version constraint
  source  = "terraform-aws-modules/ecs/aws//modules/service"
  version = "~> 6.0"
  count   = var.enable_demo_servers ? 1 : 0

  name                     = "${local.name_prefix}-flight-booking-agent"
  cluster_arn              = var.ecs_cluster_arn
  cpu                      = "512"
  memory                   = "1024"
  desired_count            = var.enable_autoscaling ? var.autoscaling_min_capacity : var.flight_booking_agent_replicas
  enable_autoscaling       = var.enable_autoscaling
  autoscaling_min_capacity = var.autoscaling_min_capacity
  autoscaling_max_capacity = var.autoscaling_max_capacity
  autoscaling_policies = var.enable_autoscaling ? {
    cpu = {
      policy_type = "TargetTrackingScaling"
      target_tracking_scaling_policy_configuration = {
        predefined_metric_specification = {
          predefined_metric_type = "ECSServiceAverageCPUUtilization"
        }
        target_value = var.autoscaling_target_cpu
      }
    }
  } : {}

  enable_execute_command = true

  requires_compatibilities = ["FARGATE", "EC2"]
  capacity_provider_strategy = {
    FARGATE = {
      capacity_provider = "FARGATE"
      weight            = 100
      base              = 1
    }
  }

  create_task_exec_iam_role = true
  task_exec_iam_role_policies = {
    EcsExecTaskExecution = aws_iam_policy.ecs_exec_task_execution.arn
  }
  create_tasks_iam_role = true
  tasks_iam_role_policies = {
    EcsExecTask = aws_iam_policy.ecs_exec_task.arn
  }

  service_connect_configuration = {
    namespace = aws_service_discovery_private_dns_namespace.mcp.arn
    service = [{
      client_alias = {
        port     = 9000
        dns_name = "flight-booking-agent"
      }
      port_name      = "flight-booking"
      discovery_name = "flight-booking-agent"
    }]
  }

  container_definitions = {
    flight-booking-agent = {
      cpu                    = 512
      memory                 = 1024
      essential              = true
      image                  = var.flight_booking_agent_image_uri
      versionConsistency     = "disabled"
      readonlyRootFilesystem = false

      portMappings = [
        {
          name          = "flight-booking"
          containerPort = 9000
          protocol      = "tcp"
        }
      ]

      environment = [
        {
          name  = "KEYCLOAK_URL"
          value = local.keycloak_selected ? "https://${var.keycloak_domain}" : ""
        },
        {
          name  = "KEYCLOAK_EXTERNAL_URL"
          value = local.keycloak_selected ? "https://${var.keycloak_domain}" : ""
        },
        {
          name  = "KEYCLOAK_REALM"
          value = "mcp-gateway"
        },
        {
          name  = "AWS_REGION"
          value = data.aws_region.current.id
        },
        {
          name  = "AWS_DEFAULT_REGION"
          value = data.aws_region.current.id
        }
      ]

      enable_cloudwatch_logging              = true
      cloudwatch_log_group_name              = "/ecs/${local.name_prefix}-flight-booking-agent"
      cloudwatch_log_group_retention_in_days = 30

      healthCheck = {
        command     = ["CMD-SHELL", "curl -f http://localhost:9000/ping || exit 1"]
        interval    = 30
        timeout     = 5
        retries     = 3
        startPeriod = 60
      }
    }
  }

  subnet_ids = var.private_subnet_ids
  security_group_ingress_rules = {
    service_connect = {
      description = "Service Connect - A2A protocol"
      from_port   = 9000
      to_port     = 9000
      ip_protocol = "tcp"
      cidr_ipv4   = data.aws_vpc.vpc.cidr_block
    }
  }
  security_group_egress_rules = {
    all = {
      ip_protocol = "-1"
      cidr_ipv4   = "0.0.0.0/0"
    }
  }

  tags = local.common_tags

}


# ECS Service: Travel Assistant A2A Agent (demo, opt-in via enable_demo_servers)
module "ecs_service_travel_assistant_agent" {
  #checkov:skip=CKV_TF_1:Module version is pinned via version constraint
  source  = "terraform-aws-modules/ecs/aws//modules/service"
  version = "~> 6.0"
  count   = var.enable_demo_servers ? 1 : 0

  name                     = "${local.name_prefix}-travel-assistant-agent"
  cluster_arn              = var.ecs_cluster_arn
  cpu                      = "512"
  memory                   = "1024"
  desired_count            = var.enable_autoscaling ? var.autoscaling_min_capacity : var.travel_assistant_agent_replicas
  enable_autoscaling       = var.enable_autoscaling
  autoscaling_min_capacity = var.autoscaling_min_capacity
  autoscaling_max_capacity = var.autoscaling_max_capacity
  autoscaling_policies = var.enable_autoscaling ? {
    cpu = {
      policy_type = "TargetTrackingScaling"
      target_tracking_scaling_policy_configuration = {
        predefined_metric_specification = {
          predefined_metric_type = "ECSServiceAverageCPUUtilization"
        }
        target_value = var.autoscaling_target_cpu
      }
    }
  } : {}

  enable_execute_command = true

  requires_compatibilities = ["FARGATE", "EC2"]
  capacity_provider_strategy = {
    FARGATE = {
      capacity_provider = "FARGATE"
      weight            = 100
      base              = 1
    }
  }

  create_task_exec_iam_role = true
  task_exec_iam_role_policies = {
    EcsExecTaskExecution = aws_iam_policy.ecs_exec_task_execution.arn
  }
  create_tasks_iam_role = true
  tasks_iam_role_policies = {
    EcsExecTask = aws_iam_policy.ecs_exec_task.arn
  }

  service_connect_configuration = {
    namespace = aws_service_discovery_private_dns_namespace.mcp.arn
    service = [{
      client_alias = {
        port     = 9000
        dns_name = "travel-assistant-agent"
      }
      port_name      = "travel-assistant"
      discovery_name = "travel-assistant-agent"
    }]
  }

  container_definitions = {
    travel-assistant-agent = {
      cpu                    = 512
      memory                 = 1024
      essential              = true
      image                  = var.travel_assistant_agent_image_uri
      versionConsistency     = "disabled"
      readonlyRootFilesystem = false

      portMappings = [
        {
          name          = "travel-assistant"
          containerPort = 9000
          protocol      = "tcp"
        }
      ]

      environment = [
        {
          name  = "KEYCLOAK_URL"
          value = local.keycloak_selected ? "https://${var.keycloak_domain}" : ""
        },
        {
          name  = "KEYCLOAK_EXTERNAL_URL"
          value = local.keycloak_selected ? "https://${var.keycloak_domain}" : ""
        },
        {
          name  = "KEYCLOAK_REALM"
          value = "mcp-gateway"
        },
        {
          name  = "AWS_REGION"
          value = data.aws_region.current.id
        },
        {
          name  = "AWS_DEFAULT_REGION"
          value = data.aws_region.current.id
        }
      ]

      enable_cloudwatch_logging              = true
      cloudwatch_log_group_name              = "/ecs/${local.name_prefix}-travel-assistant-agent"
      cloudwatch_log_group_retention_in_days = 30

      healthCheck = {
        command     = ["CMD-SHELL", "curl -f http://localhost:9000/ping || exit 1"]
        interval    = 30
        timeout     = 5
        retries     = 3
        startPeriod = 60
      }
    }
  }

  subnet_ids = var.private_subnet_ids
  security_group_ingress_rules = {
    service_connect = {
      description = "Service Connect - A2A protocol"
      from_port   = 9000
      to_port     = 9000
      ip_protocol = "tcp"
      cidr_ipv4   = data.aws_vpc.vpc.cidr_block
    }
  }
  security_group_egress_rules = {
    all = {
      ip_protocol = "-1"
      cidr_ipv4   = "0.0.0.0/0"
    }
  }

  tags = local.common_tags

}
