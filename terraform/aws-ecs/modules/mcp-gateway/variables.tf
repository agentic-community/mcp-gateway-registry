# MCP Gateway Registry Module Variables

# Required Variables - Shared Resources
variable "name" {
  description = "Name prefix for MCP Gateway Registry resources"
  type        = string
}

variable "vpc_id" {
  description = "ID of the VPC where resources will be created"
  type        = string
}

variable "private_subnet_ids" {
  description = "List of private subnet IDs for ECS services"
  type        = list(string)
}

variable "public_subnet_ids" {
  description = "List of public subnet IDs for ALB"
  type        = list(string)
}

variable "ecs_cluster_arn" {
  description = "ARN of the existing ECS cluster"
  type        = string
}

variable "ecs_cluster_name" {
  description = "Name of the existing ECS cluster"
  type        = string
}

variable "task_execution_role_arn" {
  description = "ARN of the task execution IAM role (DEPRECATED: Module now creates its own task execution roles)"
  type        = string
  default     = ""
}

# Container Image URIs (pre-built images from public ECR)
variable "registry_image_uri" {
  description = "Container image URI for registry service (defaults to pre-built image from public ECR)"
  type        = string
  default     = "public.ecr.aws/p3v1o3c6/registry:1.41.0"
}

variable "auth_server_image_uri" {
  description = "Container image URI for auth server service (defaults to pre-built image from public ECR)"
  type        = string
  default     = "public.ecr.aws/p3v1o3c6/auth-server:1.41.0"
}

variable "mcpgw_image_uri" {
  description = "Container image URI for mcpgw service (defaults to pre-built image from public ECR)"
  type        = string
  default     = "public.ecr.aws/p3v1o3c6/mcpgw:1.41.0"
}

variable "enable_demo_servers" {
  description = "Deploy demo MCP servers and A2A agents (currenttime, realserverfaketools, flight-booking-agent, travel-assistant-agent). Requires setting the corresponding image URIs."
  type        = bool
  default     = false
}

variable "currenttime_image_uri" {
  description = "Container image URI for currenttime MCP server (only used when enable_demo_servers is true)"
  type        = string
  default     = ""
}

variable "realserverfaketools_image_uri" {
  description = "Container image URI for realserverfaketools MCP server (only used when enable_demo_servers is true)"
  type        = string
  default     = ""
}

variable "flight_booking_agent_image_uri" {
  description = "Container image URI for flight booking A2A agent (only used when enable_demo_servers is true)"
  type        = string
  default     = ""
}

variable "travel_assistant_agent_image_uri" {
  description = "Container image URI for travel assistant A2A agent (only used when enable_demo_servers is true)"
  type        = string
  default     = ""
}

variable "dockerhub_org" {
  description = "DEPRECATED: Docker Hub organization. No longer used; images default to public ECR."
  type        = string
  default     = "mcpgateway"
}


# Resource Configuration
variable "cpu" {
  description = "CPU allocation for MCP Gateway Registry containers (in vCPU units: 256, 512, 1024, 2048, 4096)"
  type        = string
  default     = "1024"
  validation {
    condition     = contains(["256", "512", "1024", "2048", "4096"], var.cpu)
    error_message = "CPU must be one of: 256, 512, 1024, 2048, 4096"
  }
}

variable "memory" {
  description = "Memory allocation for MCP Gateway Registry containers (in MB, must be compatible with CPU)"
  type        = string
  default     = "2048"
}

variable "registry_replicas" {
  description = "Number of replicas for MCP Gateway Registry main service"
  type        = number
  default     = 1
  validation {
    condition     = var.registry_replicas > 0
    error_message = "Registry replicas must be greater than 0."
  }
}

variable "auth_replicas" {
  description = "Number of replicas for MCP Gateway Auth service"
  type        = number
  default     = 1
  validation {
    condition     = var.auth_replicas > 0
    error_message = "Auth replicas must be greater than 0."
  }
}

variable "currenttime_replicas" {
  description = "Number of replicas for CurrentTime MCP server (only used when enable_demo_servers is true)"
  type        = number
  default     = 1
  validation {
    condition     = var.currenttime_replicas >= 0
    error_message = "CurrentTime replicas must be 0 or greater."
  }
}

variable "mcpgw_replicas" {
  description = "Number of replicas for MCPGW MCP server"
  type        = number
  default     = 1
  validation {
    condition     = var.mcpgw_replicas > 0
    error_message = "MCPGW replicas must be greater than 0."
  }
}

variable "realserverfaketools_replicas" {
  description = "Number of replicas for RealServerFakeTools MCP server (only used when enable_demo_servers is true)"
  type        = number
  default     = 1
  validation {
    condition     = var.realserverfaketools_replicas >= 0
    error_message = "RealServerFakeTools replicas must be 0 or greater."
  }
}

variable "flight_booking_agent_replicas" {
  description = "Number of replicas for Flight Booking A2A agent (only used when enable_demo_servers is true)"
  type        = number
  default     = 1
  validation {
    condition     = var.flight_booking_agent_replicas >= 0
    error_message = "Flight Booking agent replicas must be 0 or greater."
  }
}

variable "travel_assistant_agent_replicas" {
  description = "Number of replicas for Travel Assistant A2A agent (only used when enable_demo_servers is true)"
  type        = number
  default     = 1
  validation {
    condition     = var.travel_assistant_agent_replicas >= 0
    error_message = "Travel Assistant agent replicas must be 0 or greater."
  }
}

# ALB Configuration
variable "alb_scheme" {
  description = "Scheme for the ALB (internal or internet-facing)"
  type        = string
  default     = "internet-facing"
  validation {
    condition     = contains(["internal", "internet-facing"], var.alb_scheme)
    error_message = "ALB scheme must be either 'internal' or 'internet-facing'."
  }
}

variable "alb_logs_bucket" {
  description = "S3 bucket for ALB access logs"
  type        = string
}

variable "ingress_cidr_blocks" {
  description = "List of CIDR blocks allowed to access the ALB (main ALB + auth server + registry)"
  type        = list(string)
}

variable "certificate_arn" {
  description = "ARN of ACM certificate for HTTPS (optional)"
  type        = string
  default     = ""
}

variable "keycloak_domain" {
  description = "Domain name for Keycloak (e.g., kc.mycorp.click)"
  type        = string
  default     = ""
}

variable "enable_autoscaling" {
  description = "Whether to enable auto-scaling for ECS services"
  type        = bool
  default     = true
}

variable "autoscaling_min_capacity" {
  description = "Minimum number of tasks for auto-scaling"
  type        = number
  default     = 2
}

variable "autoscaling_max_capacity" {
  description = "Maximum number of tasks for auto-scaling"
  type        = number
  default     = 4
}

variable "autoscaling_target_cpu" {
  description = "Target CPU utilization percentage for auto-scaling"
  type        = number
  default     = 70
}

variable "autoscaling_target_memory" {
  description = "Target memory utilization percentage for auto-scaling"
  type        = number
  default     = 80
}

variable "enable_monitoring" {
  description = "Whether to enable CloudWatch monitoring and alarms"
  type        = bool
  default     = true
}

variable "alarm_email" {
  description = "Email address for CloudWatch alarm notifications"
  type        = string
  default     = ""
}

# EFS Configuration
variable "efs_throughput_mode" {
  description = "Throughput mode for EFS (bursting or provisioned)"
  type        = string
  default     = "bursting"
  validation {
    condition     = contains(["bursting", "provisioned"], var.efs_throughput_mode)
    error_message = "EFS throughput mode must be either 'bursting' or 'provisioned'."
  }
}

variable "efs_provisioned_throughput" {
  description = "Provisioned throughput in MiB/s for EFS (only used if throughput_mode is provisioned)"
  type        = number
  default     = 100
}

variable "additional_tags" {
  description = "Additional tags to apply to all resources"
  type        = map(string)
  default     = {}
}


# Domain Configuration (Optional)
variable "domain_name" {
  description = "Domain name for the MCP Gateway Registry (optional)"
  type        = string
  default     = ""
}

variable "auth_server_url" {
  description = "Internal URL the registry/nginx use to reach the auth-server. Set to a Cloud Map / Service Connect FQDN (e.g. http://auth-server.<namespace>.local:8888) for deployments where only FQDNs resolve. Defaults to the Compose-style service name for backward compatibility."
  type        = string
  default     = "http://auth-server:8888"
}

variable "create_route53_record" {
  description = "Whether to create Route53 DNS record for the domain"
  type        = bool
  default     = false
}

variable "route53_zone_id" {
  description = "Route53 hosted zone ID (required if create_route53_record is true)"
  type        = string
  default     = ""
}


# Embeddings Configuration
variable "embeddings_provider" {
  description = "Embeddings provider: 'sentence-transformers' for local models or 'litellm' for API-based models"
  type        = string
  default     = "sentence-transformers"
  validation {
    condition     = contains(["sentence-transformers", "litellm"], var.embeddings_provider)
    error_message = "Embeddings provider must be either 'sentence-transformers' or 'litellm'."
  }
}

variable "embeddings_model_name" {
  description = "Name of the embeddings model to use (e.g., 'all-MiniLM-L6-v2' for sentence-transformers, 'openai/text-embedding-ada-002' for litellm)"
  type        = string
  default     = "all-MiniLM-L6-v2"
}

variable "embeddings_model_dimensions" {
  description = "Dimension of the embeddings model (e.g., 384 for MiniLM, 1536 for OpenAI/Titan)"
  type        = number
  default     = 384
  validation {
    condition     = var.embeddings_model_dimensions > 0
    error_message = "Embeddings model dimensions must be greater than 0."
  }
}

variable "embeddings_aws_region" {
  description = "AWS region for Bedrock embeddings (only used when embeddings_provider is 'litellm' with Bedrock)"
  type        = string
  default     = "us-east-1"
}

variable "embeddings_api_key" {
  description = "API key for embeddings provider (OpenAI, Anthropic, etc.). Only used when embeddings_provider is 'litellm'. Leave empty for Bedrock (uses IAM)."
  type        = string
  default     = ""
  sensitive   = true
}

variable "embeddings_auth_mode" {
  description = "Auth strategy for the litellm embeddings provider. '' or 'static' = current behavior. 'idp' = fetch bearer via OAuth2 client credentials."
  type        = string
  default     = ""
}

variable "embeddings_idp_token_endpoint" {
  description = "OAuth2 token endpoint URL (must be https://). Required when embeddings_auth_mode=idp."
  type        = string
  default     = ""
}

variable "embeddings_idp_client_id" {
  description = "OAuth2 client id for embeddings IdP auth. Required when embeddings_auth_mode=idp."
  type        = string
  default     = ""
}

variable "embeddings_idp_client_secret" {
  description = "OAuth2 client secret for embeddings IdP auth. Required when embeddings_auth_mode=idp."
  type        = string
  default     = ""
  sensitive   = true
}

variable "embeddings_idp_scope" {
  description = "OAuth2 scope for embeddings IdP auth (e.g. 'api://<app-id>/.default'). Optional."
  type        = string
  default     = ""
}

variable "embeddings_idp_timeout_seconds" {
  description = "HTTP timeout in seconds for the IdP token request."
  type        = number
  default     = 30
}

variable "embeddings_idp_allow_insecure" {
  description = "Local dev only: permit an http:// (loopback) IdP token endpoint. Default false (https required)."
  type        = bool
  default     = false
}

variable "embeddings_response_format" {
  description = "Response shape of the litellm embeddings endpoint. 'openai' (default) = standard envelope; 'raw_array' = endpoint returns a bare [[float]] array."
  type        = string
  default     = ""
}

variable "embeddings_request_timeout_seconds" {
  description = "Timeout in seconds for each remote embeddings request (litellm provider only)."
  type        = number
  default     = 30

  validation {
    condition     = var.embeddings_request_timeout_seconds >= 1 && var.embeddings_request_timeout_seconds <= 600
    error_message = "embeddings_request_timeout_seconds must be between 1 and 600."
  }
}

variable "embeddings_max_retries" {
  description = "Retries for transient remote embeddings failures (HTTP 429, 5xx, connection errors)."
  type        = number
  default     = 2

  validation {
    condition     = var.embeddings_max_retries >= 0 && var.embeddings_max_retries <= 10
    error_message = "embeddings_max_retries must be between 0 and 10."
  }
}

variable "embeddings_retry_max_input_chars" {
  description = "Trim target in characters for the one retry after a failed embedding call. null uses the per-model default (2048 for Cohere on Amazon Bedrock, 28000 otherwise)."
  type        = number
  default     = null

  validation {
    condition     = var.embeddings_retry_max_input_chars == null ? true : (var.embeddings_retry_max_input_chars >= 256 && var.embeddings_retry_max_input_chars <= 200000)
    error_message = "embeddings_retry_max_input_chars must be null or between 256 and 200000."
  }
}

variable "embeddings_extra_headers" {
  description = "Extra HTTP headers sent on every embeddings request (litellm provider only), as a map of header name to value. Expanded into the EMBEDDINGS_EXTRA_HEADER_1..5 env vars. Stored in clear text: never put a credential here."
  type        = map(string)
  default     = {}

  validation {
    condition     = length(var.embeddings_extra_headers) <= 5
    error_message = "embeddings_extra_headers supports at most 5 entries (EMBEDDINGS_EXTRA_HEADER_1..5)."
  }
}


# Registration Deduplication. Advisory only; reuses the embeddings
# model above. The /api/<entity>/check-duplicates endpoints are always
# available; the hint flag only governs whether the registration UI
# pre-flights the check. The check never blocks registration.
variable "dedup_registration_hint_enabled" {
  description = "When true, registration UI pre-flights /check-duplicates and shows a hint modal. Endpoints remain available regardless."
  type        = bool
  default     = true
}

variable "dedup_score_threshold" {
  description = "Minimum cosine similarity (0.0..1.0) for an advisory duplicate match. Leave null to use the default calibrated for the configured embeddings model: 0.45 for all-MiniLM-L6-v2, 0.85 for openai/text-embedding-ada-002, 0.6 for anything else. Cosine scales are model-specific, so a number tuned for one model is noise on another. Set a value only to override the per-model default."
  type        = number
  default     = null
  validation {
    condition     = coalesce(var.dedup_score_threshold, 0.0) >= 0.0 && coalesce(var.dedup_score_threshold, 0.0) <= 1.0
    error_message = "dedup_score_threshold must be null or between 0.0 and 1.0."
  }
}

variable "dedup_max_suggestions" {
  description = "Cap on duplicate suggestions returned per request. Default 3."
  type        = number
  default     = 3
  validation {
    condition     = var.dedup_max_suggestions >= 1 && var.dedup_max_suggestions <= 10
    error_message = "dedup_max_suggestions must be between 1 and 10."
  }
}


# Keycloak Admin Credentials (for Management API)
variable "keycloak_admin_password" {
  description = "Keycloak admin password for Management API user/group operations"
  type        = string
  sensitive   = true
}

# =============================================================================
# SESSION COOKIE SECURITY CONFIGURATION
# =============================================================================

variable "session_cookie_secure" {
  description = "Enable secure flag on session cookies (HTTPS-only transmission). Set to true in production with HTTPS."
  type        = bool
  default     = true
}

variable "session_cookie_domain" {
  description = "Domain for session cookies (e.g., '.example.com' for cross-subdomain sharing). Leave empty for single-domain deployments (cookie scoped to exact host only)."
  type        = string
  default     = ""
}

variable "session_cookie_host_prefix" {
  description = "Name the session cookie __Host-<name> (Secure, Path=/, no Domain). Requires session_cookie_secure = true and an empty session_cookie_domain."
  type        = bool
  default     = false
}

variable "session_max_age_seconds" {
  description = "Browser session lifetime in seconds: the auth server's session store TTL, the session cookie's Max-Age, and the registry's cookie signature max age. Rendered into both the registry and auth-server task definitions so the two always match."
  type        = number
  default     = 28800

  validation {
    condition     = var.session_max_age_seconds > 0 && floor(var.session_max_age_seconds) == var.session_max_age_seconds
    error_message = "session_max_age_seconds must be a positive whole number of seconds (for example 28800 for 8 hours); the registry and auth-server refuse to start on 0 or a negative value."
  }
}

variable "oauth2_allowed_redirect_uris" {
  description = "Comma-separated exact-match allowlist of OAuth login/logout redirect URIs (open-redirect hardening). When set, an absolute redirect_uri is accepted only if it exactly matches an entry; relative paths are always allowed. Empty falls back to the weaker cookie-domain heuristic."
  type        = string
  default     = ""
}

variable "cors_allowed_origins" {
  description = "Comma-separated exact browser origins allowed to make credentialed cross-origin requests to the registry API (e.g. 'https://app.example.com,https://admin.example.com'). The registry's own origin is always trusted. Empty means same-origin only; there is no wildcard fallback."
  type        = string
  default     = ""
}

variable "trusted_proxy_hops" {
  description = "Number of trusted reverse-proxy hops in front of the app. The audit client IP is taken from the Nth-from-the-right X-Forwarded-For entry, never the client-controlled left-most one. Default 1 (the bundled nginx). Raise it when additional trusted proxies (e.g. ALB + CloudFront) sit in front."
  type        = number
  default     = 1
}

variable "trusted_external_hosts" {
  description = "ADDITIONAL hostnames (optionally host:port) trusted in the inbound Host header when building OAuth external URLs. The primary domain is already covered automatically (the allowlist always includes the registry URL host), so leave empty for a single-domain deployment. Only list extra hostnames the app is also reached at but that differ from the registry URL host (e.g. a CloudFront domain alongside a custom domain). A Host not on the allowlist falls back to the configured host (prevents host-header injection / open redirect)."
  type        = string
  default     = ""
}

variable "trusted_real_ip_cidrs" {
  description = "Comma-separated CIDRs (or bare IPs) of the trusted proxy hop(s) directly in front of the bundled nginx, used for nginx's set_real_ip_from so the audited client IP is the real end user rather than the load balancer's internal IP. Leave empty (default) for edge deployments where nginx is reached directly. Behind an ALB (EC2/ECS/EKS) set your VPC CIDR (e.g. 10.0.0.0/16); for CloudFront in front of an ALB list the VPC CIDR AND CloudFront's origin-facing ranges. Malformed entries are dropped (fail closed) and a spoofed left-most X-Forwarded-For is always ignored. Note: the ECS root module (terraform/aws-ecs/main.tf) defaults this to the VPC CIDR when unset, since ECS is always behind an ALB."
  type        = string
  default     = ""
}

variable "bind_host" {
  description = "Network bind address for registry and gateway services. Default '0.0.0.0' (IPv4) works on all hosts. Set to '::' only for IPv6-only deployments (requires net.ipv6.bindv6only=0 on the host)."
  type        = string
  default     = "0.0.0.0"
}

# Debug only: log the raw user search query at INFO. Queries can carry PII, so
# this defaults to false and both the registry and mcpgw warn at startup when on.
variable "search_log_query_text" {
  description = "Log the raw user search query at INFO in the registry and mcpgw (debug only)"
  type        = bool
  default     = false
}

# Serve the MCP Skills extension (SEP-2640) from mcpgw: skills/list, skills/get,
# and skill:// resources. Off by default. See docs/skills-over-mcp.md.
variable "mcpgw_skills_extension_enabled" {
  description = "Serve the MCP Skills extension (skills/list, skills/get, skill:// resources) from the mcpgw server"
  type        = bool
  default     = false
}

# Security Scanning Configuration
variable "security_scan_enabled" {
  description = "Enable/disable security scanning for MCP servers during registration"
  type        = bool
  default     = true
}

variable "security_scan_on_registration" {
  description = "Automatically scan servers when they are registered"
  type        = bool
  default     = true
}

variable "security_block_unsafe_servers" {
  description = "Block (disable) servers that fail security scans"
  type        = bool
  default     = true
}

variable "security_allow_unsafe_servers" {
  description = "Keep a server that fails its scan enabled with only its HIGH/CRITICAL tools blocked. Requires security_block_unsafe_servers=true"
  type        = bool
  default     = false
}

variable "security_block_on_scan_failure" {
  description = "Treat a scan that could not complete as unsafe (servers, agents and skills). Set false to keep an unassessed asset enabled and tagged security-pending, e.g. for endpoints that cannot be scanned anonymously"
  type        = bool
  default     = true
}

variable "security_analyzers" {
  description = "Comma-separated list of analyzers to use for security scanning (available: yara, llm, api)"
  type        = string
  default     = "yara"
}

variable "security_scan_timeout" {
  description = "Security scan timeout in seconds"
  type        = number
  default     = 60
}

variable "security_add_pending_tag" {
  description = "Add 'security-pending' tag to servers that fail security scan"
  type        = bool
  default     = true
}

# =============================================================================
# DOCUMENTDB CONFIGURATION (from upstream v1.0.9)
# =============================================================================

variable "storage_backend" {
  description = <<-DESC
    Storage backend. Accepted values (mirrors root variables.tf and
    registry/core/config.py ALLOWED_STORAGE_BACKENDS): file, documentdb,
    mongodb-ce, mongodb, mongodb-atlas. mongodb and mongodb-atlas are
    aliases for mongodb-ce at the Python repository layer.
  DESC
  type        = string
  default     = "file"
  validation {
    condition = contains(
      ["file", "documentdb", "mongodb-ce", "mongodb", "mongodb-atlas"],
      var.storage_backend,
    )
    error_message = "Storage backend must be one of: file, documentdb, mongodb-ce, mongodb, mongodb-atlas."
  }
}

variable "documentdb_endpoint" {
  description = "DocumentDB cluster endpoint (required when storage_backend is 'documentdb')"
  type        = string
  default     = ""
}

variable "documentdb_database" {
  description = "DocumentDB database name"
  type        = string
  default     = "mcp_registry"
}

variable "documentdb_namespace" {
  description = "DocumentDB namespace for collections"
  type        = string
  default     = "default"
}

# Rate Limiting (issue #295)
variable "rate_limiting_enabled" {
  description = "Master switch for application-level rate limiting"
  type        = bool
  default     = false
}

variable "rate_limit_backend" {
  description = "Rate-limit counter backend (only 'documentdb' is implemented in v1)"
  type        = string
  default     = "documentdb"
}

variable "rate_limit_fail_open" {
  description = "Global fail-open on rate-limit backend error (per-limit fail_closed overrides)"
  type        = bool
  default     = true
}

variable "rate_limit_quarantine_fail_closed" {
  description = "Deny (fail closed) on a backend error reading quarantine membership (default fail-open)"
  type        = bool
  default     = false
}

variable "rate_limit_definitions_cache_ttl_seconds" {
  description = "In-process cache TTL (seconds) for rate-limit definition reads"
  type        = number
  default     = 30
}

variable "rate_limit_backend_timeout_ms" {
  description = "Hard per-op timeout (ms) for each rate-limit counter operation"
  type        = number
  default     = 250
}

variable "rate_limit_user_floor_per_min" {
  description = "Minimum per-minute user limit a group may set on short windows (lockout safeguard)"
  type        = number
  default     = 20
}

variable "rate_limit_agent_floor_per_min" {
  description = "Minimum per-minute agent limit a group may set on short windows (lockout safeguard)"
  type        = number
  default     = 10
}

variable "documentdb_use_tls" {
  description = "Use TLS for DocumentDB connections"
  type        = bool
  default     = true
}

variable "documentdb_use_iam" {
  description = "Use IAM authentication for DocumentDB"
  type        = bool
  default     = false
}

variable "documentdb_credentials_secret_arn" {
  description = "ARN of the Secrets Manager secret containing DocumentDB credentials"
  type        = string
  default     = ""
}

# PR #947: Optional full MongoDB connection string override. When set, takes
# precedence over the documentdb_* variables above. Use for MongoDB Atlas
# (mongodb+srv://), replica sets, or URI-level tuning not expressible via the
# discrete variables. Prefer mongodb_connection_string_secret_arn when the
# URI contains credentials to avoid storing secrets in Terraform state.
variable "mongodb_connection_string" {
  description = "Optional full MongoDB connection string override (plain text). Takes precedence over documentdb_* variables. Leave empty to use documentdb_* variables. The module stores it in Secrets Manager and injects it through the task secrets block, so it does not appear in the task definition; it does still appear in Terraform state."
  type        = string
  default     = ""
  sensitive   = true
}

variable "mongodb_connection_string_secret_arn" {
  description = "Optional Secrets Manager ARN for the full MongoDB connection string. Preferred over mongodb_connection_string when the URI contains credentials."
  type        = string
  default     = ""
}

# Base64-encoded HTML snippet served as /rum.js for frontend Real User
# Monitoring (RUM). Empty disables RUM. Prefer registry_rum_snippet_secret_arn
# when the snippet carries a vendor token, to avoid storing secrets in
# Terraform state (mirrors the mongodb_connection_string plaintext-or-secret
# pattern).
variable "registry_rum_snippet_b64" {
  description = "Optional base64-encoded HTML snippet served as /rum.js for frontend RUM (plain text). Empty disables RUM. Prefer registry_rum_snippet_secret_arn when the snippet contains a vendor token."
  type        = string
  default     = ""
  sensitive   = true
}

variable "registry_rum_snippet_secret_arn" {
  description = "Optional Secrets Manager ARN for the base64-encoded RUM snippet. Preferred over registry_rum_snippet_b64 when the snippet contains a vendor token."
  type        = string
  default     = ""
}

variable "registry_rum_allowed_hosts" {
  description = "Optional comma-separated allowlist of hosts the RUM snippet may reference (script src and beacon). When set, a snippet referencing any host not on the list is rejected at startup (fail closed). Empty disables the check."
  type        = string
  default     = ""
}

# Base64 .tar.gz of the UI branding folder, rendered as UI_BRANDING_ARCHIVE_B64
# on the registry container only. Validated (format and 48 KiB cap) at the root
# module; see terraform/aws-ecs/variables.tf.
variable "ui_branding_archive_b64" {
  description = "Optional base64-encoded .tar.gz of the UI branding folder, extracted into /app/branding by the registry at startup. Empty disables it."
  type        = string
  default     = ""
}

# =============================================================================
# CLOUDFRONT CONFIGURATION (CloudFront HTTPS Support feature)
# =============================================================================

variable "enable_cloudfront" {
  description = "Whether CloudFront is enabled (adds CloudFront prefix list to ALB security group)"
  type        = bool
  default     = false
}

variable "cloudfront_prefix_list_name" {
  description = "Name of the managed prefix list for CloudFront origin-facing IPs"
  type        = string
  default     = "com.amazonaws.global.cloudfront.origin-facing"
}

variable "additional_server_names" {
  description = "Additional server names for nginx (space-separated). Used in dual-mode to accept both CloudFront and custom domain requests."
  type        = string
  default     = ""
}


# HTTPS Configuration
variable "enable_https" {
  description = "Whether to enable HTTPS listener on ALB. Set to true when certificate_arn is provided."
  type        = bool
  default     = false
}

# =============================================================================
# MICROSOFT ENTRA ID CONFIGURATION
# =============================================================================

variable "entra_enabled" {
  description = "Enable Microsoft Entra ID as authentication provider"
  type        = bool
  default     = false
}

variable "entra_tenant_id" {
  description = "Azure AD Tenant ID (Directory/tenant ID from Azure Portal)"
  type        = string
  default     = ""
}

variable "entra_client_id" {
  description = "Entra ID Application (client) ID"
  type        = string
  default     = ""
}

variable "entra_client_secret" {
  description = "Entra ID Client Secret (Application secret value)"
  type        = string
  default     = ""
  sensitive   = true
}

variable "entra_login_base_url" {
  description = "Entra ID login base URL. Override only for sovereign clouds. Empty default uses public cloud."
  type        = string
  default     = ""
}

variable "entra_graph_base_url" {
  description = "Microsoft Graph base URL override. Leave empty on standard deployments — auto-inferred from entra_login_base_url."
  type        = string
  default     = ""
}

variable "entra_graph_resource_url" {
  description = "Native Microsoft Graph OAuth resource URL. Leave empty for known Entra clouds; set to the official Graph resource for the target cloud when entra_login_base_url uses a custom proxy. This is not the Graph fetch proxy URL."
  type        = string
  default     = ""
}

variable "entra_browser_user_read_enabled" {
  description = "Request Microsoft Graph User.Read on Entra browser login. Graph lookup also requires entra_group_recovery_enabled."
  type        = bool
  default     = false
}

variable "entra_group_recovery_enabled" {
  description = "Enable Microsoft Graph recovery for Entra group overage (eligible bearer tokens and browser sessions consented to User.Read)."
  type        = bool
  default     = true
}

variable "entra_group_cache_ttl_seconds" {
  description = "Positive Microsoft Graph group-result cache lifetime in seconds."
  type        = number
  default     = 300

  validation {
    condition     = var.entra_group_cache_ttl_seconds >= 30 && var.entra_group_cache_ttl_seconds <= 3600 && floor(var.entra_group_cache_ttl_seconds) == var.entra_group_cache_ttl_seconds
    error_message = "entra_group_cache_ttl_seconds must be a whole number between 30 and 3600."
  }
}

variable "entra_scope_format" {
  description = "Entra PRM scope form: 'v1' (api://<app-id>/<scope>) or 'v2' (bare, default). Set 'v1' only if the Entra app exposes v1-style api:// scopes (issue #990). Empty uses the app default (v2)."
  type        = string
  default     = ""
}

variable "entra_application_id_uri" {
  description = "Application ID URI (e.g. api://<app-id>) registered on the Entra app. Used as the v1 scope prefix and accepted as a token audience. Empty defaults to api://<entra_client_id>."
  type        = string
  default     = ""
}

variable "idp_group_filter_prefix" {
  description = "Comma-separated list of prefixes to filter IdP groups in IAM > Groups page (e.g., 'mcp-,registry-'). Applies to all identity providers."
  type        = string
  default     = ""
}

variable "allowed_idp_groups" {
  description = "Comma-separated EXACT IdP group names/IDs to keep in a user's session at login. Empty means auto-derive from scope mappings (recommended). Applies to all identity providers."
  type        = string
  default     = ""
}

variable "idp_user_group_fallback_enabled_providers" {
  description = "Comma-separated list of IdP providers (e.g. pingfederate) for which the registry's local idp_user_groups collection is consulted to populate empty JWT groups claims. Empty list disables the fallback for all providers. Default: pingfederate."
  type        = string
  default     = "pingfederate"
}

# =============================================================================
# AMAZON COGNITO CONFIGURATION
# =============================================================================

variable "cognito_enabled" {
  description = "Enable Amazon Cognito as the authentication provider"
  type        = bool
  default     = false
}

variable "cognito_user_pool_id" {
  description = "Cognito User Pool ID (e.g. us-east-1_XXXXXXXXX)"
  type        = string
  default     = ""
}

variable "cognito_client_id" {
  description = "Cognito App Client ID for web login"
  type        = string
  default     = ""
}

variable "cognito_client_secret" {
  description = "Cognito App Client secret for web login"
  type        = string
  default     = ""
  sensitive   = true
}

variable "cognito_domain" {
  description = "Optional Cognito hosted-UI domain PREFIX (for example \"mcp-gw\"), not a hostname: the auth server appends \".auth.<region>.amazoncognito.com\", so a custom domain is not supported. Leave empty to derive it from the User Pool ID (us-east-1_KmP5A3La3 becomes us-east-1kmp5a3la3). That works only if the pool's domain uses that prefix, so set it explicitly otherwise."
  type        = string
  default     = ""
}

variable "cognito_m2m_client_ids" {
  description = "Optional comma/space-separated allowlist of Cognito app-client ids that mint machine (client_credentials) access tokens the gateway should accept. Use \"*\" to accept any M2M (no-username) client in the pool without listing each. Default-empty = fail closed (no M2M client accepted)."
  type        = string
  default     = ""
}

# =============================================================================
# OKTA CONFIGURATION
# =============================================================================

variable "okta_enabled" {
  description = "Enable Okta as authentication provider"
  type        = bool
  default     = false
}

variable "okta_domain" {
  description = "Okta domain (e.g., your-org.okta.com)"
  type        = string
  default     = ""
}

variable "okta_client_id" {
  description = "Okta Application (client) ID"
  type        = string
  default     = ""
}

variable "okta_client_secret" {
  description = "Okta Client Secret (Application secret value)"
  type        = string
  default     = ""
  sensitive   = true
}

variable "okta_m2m_client_id" {
  description = "Okta M2M client ID for service account operations"
  type        = string
  default     = ""
}

variable "okta_m2m_client_secret" {
  description = "Okta M2M client secret for service account operations"
  type        = string
  default     = ""
  sensitive   = true
}

variable "okta_api_token" {
  description = "Okta API token for management operations"
  type        = string
  default     = ""
  sensitive   = true
}

variable "okta_auth_server_id" {
  description = "Okta Custom Authorization Server ID (for M2M tokens). Leave empty to use default Org Authorization Server."
  type        = string
  default     = ""
}

variable "okta_m2m_allowed_audiences" {
  description = "Comma/space-separated allowlist of accepted Okta M2M token audiences (e.g. api://ai-registry). Empty accepts only the configured client ids (fail closed)."
  type        = string
  default     = ""
}

variable "okta_m2m_client_groups" {
  description = "JSON object mapping Okta M2M client_id to a list of group names for RBAC sync, e.g. {\"0oaEXAMPLECLIENTID\":[\"public-mcp-users\"]}. Empty assigns no groups (fail closed)."
  type        = string
  default     = ""
}

# =============================================================================
# AUTH0 CONFIGURATION
# =============================================================================

variable "auth0_enabled" {
  description = "Enable Auth0 as authentication provider"
  type        = bool
  default     = false
}

variable "auth0_domain" {
  description = "Auth0 domain (e.g., your-tenant.us.auth0.com)"
  type        = string
  default     = ""
}

variable "auth0_client_id" {
  description = "Auth0 Application (client) ID"
  type        = string
  default     = ""
}

variable "auth0_client_secret" {
  description = "Auth0 Client Secret"
  type        = string
  default     = ""
  sensitive   = true
}

variable "auth0_audience" {
  description = "Auth0 API audience for M2M tokens"
  type        = string
  default     = ""
}

variable "auth0_groups_claim" {
  description = "Custom namespaced claim for groups in Auth0 tokens"
  type        = string
  default     = "https://mcp-gateway/groups"
}

variable "auth0_m2m_client_id" {
  description = "Auth0 M2M client ID for IAM Management operations"
  type        = string
  default     = ""
}

variable "auth0_m2m_client_secret" {
  description = "Auth0 M2M client secret for IAM Management operations"
  type        = string
  default     = ""
  sensitive   = true
}

variable "auth0_m2m_client_groups" {
  description = "JSON object mapping Auth0 M2M client_id to a list of group names for RBAC sync, e.g. {\"abc123clientid\":[\"public-mcp-users\"]}. Empty assigns no groups (fail closed)."
  type        = string
  default     = ""
}

variable "auth0_management_api_token" {
  description = "Auth0 Management API token (alternative to M2M credentials, expires after 24h)"
  type        = string
  default     = ""
  sensitive   = true
}

# =============================================================================
# PINGFEDERATE CONFIGURATION
# =============================================================================

variable "pingfederate_enabled" {
  description = "Enable PingFederate as authentication provider"
  type        = bool
  default     = false
}

variable "pingfederate_base_url" {
  description = "PingFederate runtime base URL (internal, server-to-server), e.g. https://pf.example.com:9031"
  type        = string
  default     = ""
}

variable "pingfederate_external_url" {
  description = "PingFederate external URL (browser-facing, for auth redirects)"
  type        = string
  default     = ""
}

variable "pingfederate_client_id" {
  description = "PingFederate OAuth client ID for the gateway web app"
  type        = string
  default     = ""
}

variable "pingfederate_client_secret" {
  description = "PingFederate OAuth client secret"
  type        = string
  default     = ""
  sensitive   = true
}

variable "pingfederate_m2m_client_id" {
  description = "PingFederate M2M client ID (defaults to web client if empty)"
  type        = string
  default     = ""
}

variable "pingfederate_m2m_client_secret" {
  description = "PingFederate M2M client secret (defaults to web client secret if empty)"
  type        = string
  default     = ""
  sensitive   = true
}

variable "pingfederate_application_id_uri" {
  description = "Optional resource-server identifier accepted as the JWT aud claim"
  type        = string
  default     = ""
}

variable "pingfederate_groups_claim" {
  description = "JWT claim name carrying group memberships (default: groups)"
  type        = string
  default     = "groups"
}

variable "pingfederate_m2m_allowed_audiences" {
  description = "Comma/space-separated allowlist of accepted PingFederate M2M token audiences. Empty accepts only the configured client ids / application id URI (fail closed)."
  type        = string
  default     = ""
}

# -----------------------------------------------------------------------------
# PINGFEDERATE ADMIN API (registry only)
# -----------------------------------------------------------------------------

variable "pf_admin_url" {
  description = "PingFederate admin API URL (used by registry to create OAuth clients and PCV users)"
  type        = string
  default     = "https://pingfederate:9999"
}

variable "pf_admin_user" {
  description = "PingFederate admin API username"
  type        = string
  default     = "administrator"
}

variable "pf_admin_pass" {
  description = "PingFederate admin API password (sensitive). Wired through AWS Secrets Manager in production. No default: supply a strong value when pingfederate_enabled is true."
  type        = string
  default     = ""
  sensitive   = true

  validation {
    condition     = var.pf_admin_pass != "2FederateM0re"
    error_message = "pf_admin_pass must not be the well-known development default. Set a strong, unique PingFederate admin password."
  }
}

variable "registry_static_token_auth_enabled" {
  description = "Enable static token auth for Registry API (IdP-independent access using REGISTRY_API_TOKEN)"
  type        = bool
  default     = false
}

variable "registry_api_token" {
  description = "Static API key for network-trusted mode. Must match the Bearer token value sent by clients."
  type        = string
  default     = ""
  sensitive   = true
}

variable "registry_api_keys" {
  description = "JSON string configuring multiple static API keys with per-key group assignments."
  type        = string
  default     = ""
  sensitive   = true
}

variable "max_tokens_per_user_per_hour" {
  description = "Maximum JWT tokens that can be vended per user per hour."
  type        = number
  default     = 100
}

variable "mcp_token_default_ttl_hours" {
  description = "Default TTL (hours) for minted MCP tokens when the caller does not request one."
  type        = number
  default     = 8
}

variable "mcp_token_max_ttl_hours" {
  description = "Maximum TTL (hours) a caller may request for a minted MCP token."
  type        = number
  default     = 24
}

# Registration webhook (issue #742)
variable "registration_webhook_url" {
  description = "Webhook URL to POST to on successful registration or deletion. Disabled if empty."
  type        = string
  default     = ""
}

variable "registration_webhook_auth_header" {
  description = "Auth header name for webhook requests."
  type        = string
  default     = "Authorization"
}

variable "registration_webhook_auth_token" {
  description = "Auth token for webhook requests."
  type        = string
  default     = ""
  sensitive   = true
}

variable "registration_webhook_timeout_seconds" {
  description = "Timeout for webhook HTTP calls in seconds."
  type        = number
  default     = 10
}

variable "registration_webhook_signing_secret" {
  description = "Shared secret for HMAC-SHA256 signing of outbound webhook payloads."
  type        = string
  default     = ""
  sensitive   = true
}

variable "registration_enforced_status" {
  description = "Mandated initial lifecycle status for new registrations (e.g. 'draft'). Empty = default 'active'."
  type        = string
  default     = ""
}

# Agent batch API (issue #956)
variable "batch_worker_enabled" {
  description = "Enable the in-process agent batch worker loop. v1 single-worker constraint."
  type        = bool
  default     = true
}

variable "batch_max_operations_per_job" {
  description = "Maximum number of items allowed in a single agent batch submission."
  type        = number
  default     = 1000
}

variable "batch_max_concurrent_jobs_per_user" {
  description = "Maximum number of active batch jobs per submitter."
  type        = number
  default     = 3
}

variable "batch_job_retention_days" {
  description = "Retention window for agent batch jobs in MongoDB (TTL on updated_at)."
  type        = number
  default     = 7
}

variable "batch_worker_poll_interval_seconds" {
  description = "How often the batch worker polls MongoDB for queued jobs."
  type        = number
  default     = 1.0
}

variable "batch_max_request_bytes" {
  description = "Maximum request body size (bytes) accepted by POST /api/agents/batch."
  type        = number
  default     = 4194304
}

variable "batch_worker_lease_ttl_seconds" {
  description = "How long a claimed batch job stays owned before its lease expires and another worker may reclaim it."
  type        = number
  default     = 60
}

variable "batch_worker_lease_heartbeat_seconds" {
  description = "Interval at which a worker renews the lease on its in-flight job. Should be below batch_worker_lease_ttl_seconds."
  type        = number
  default     = 15
}

# Caller-supplied asset id (issue #1276)
variable "allow_caller_supplied_asset_id" {
  description = "Allow callers to supply their own asset id on public registration routes. Fail-closed: OFF by default. Federation is not affected. Default: false."
  type        = bool
  default     = false
}

# Search: exact matches for hyphenated and dotted query terms first (issue #2184)
variable "search_exact_term_first_enabled" {
  description = "List search results holding a hyphenated or dotted query term in their name, path, tags or metadata first. false restores the previous ranking. Default: true."
  type        = bool
  default     = true
}

variable "skill_search_max_tools" {
  description = "Most tools a skill search result lists in allowed_tools (0 to 100). Opening the skill always gives the whole list. 0 returns an empty list in search results. Default: 10."
  type        = number
  default     = 10

  validation {
    condition     = var.skill_search_max_tools >= 0 && var.skill_search_max_tools <= 100
    error_message = "skill_search_max_tools must be between 0 and 100."
  }
}

# SKILL.md frontmatter validation on skill register and update
variable "skill_frontmatter_validation_enabled" {
  description = "Reject a skill registration (or a URL-changing update) with 400 when the SKILL.md frontmatter name differs from its folder or the registry name, the description is empty, or the MCP Skills extension could not list it. OFF by default. Default: false."
  type        = bool
  default     = false
}

# Accept new skill content at an unchanged URL (issue #2200)
variable "skill_update_refetch_enabled" {
  description = "Allow a skill update with accept_new_content=true to fetch the skill's files again at an unchanged URL, record them as the new baseline and clear drift; the content is withheld until a scan of those bytes passes. false makes such a request fail with 400. Default: true."
  type        = bool
  default     = true
}

# Registration gate / admission control (issue #809)
variable "registration_gate_enabled" {
  description = "Enable registration gate (admission control). Default: false."
  type        = bool
  default     = false
}

variable "registration_gate_url" {
  description = "URL of the registration gate endpoint."
  type        = string
  default     = ""
}

variable "registration_gate_auth_type" {
  description = "Auth type for gate: none, api_key, or bearer."
  type        = string
  default     = "none"
}

variable "registration_gate_auth_credential" {
  description = "Auth credential for the gate endpoint."
  type        = string
  default     = ""
  sensitive   = true
}

variable "registration_gate_auth_header_name" {
  description = "Header name when auth_type=api_key."
  type        = string
  default     = "X-Api-Key"
}

variable "registration_gate_timeout_seconds" {
  description = "HTTP timeout per gate attempt in seconds."
  type        = number
  default     = 5
}

variable "registration_gate_max_retries" {
  description = "Retries after first gate attempt."
  type        = number
  default     = 2
}

variable "registration_gate_oauth2_token_url" {
  description = "OAuth2 token endpoint URL for gate client credentials flow."
  type        = string
  default     = ""
}

variable "registration_gate_oauth2_client_id" {
  description = "OAuth2 client ID for gate client credentials flow."
  type        = string
  default     = ""
}

variable "registration_gate_oauth2_client_secret" {
  description = "OAuth2 client secret for gate client credentials flow."
  type        = string
  default     = ""
  sensitive   = true
}

variable "registration_gate_oauth2_scope" {
  description = "OAuth2 scope parameter for gate client credentials flow."
  type        = string
  default     = ""
}

variable "m2m_direct_registration_enabled" {
  description = "Enable the admin API at /api/iam/m2m-clients for direct M2M client registration (issue #851). Default: true."
  type        = bool
  default     = true
}

# =============================================================================
# FEDERATION CONFIGURATION (Peer-to-Peer Registry Sync)
# =============================================================================

variable "registry_id" {
  description = "Unique identifier for this registry instance in federation."
  type        = string
  default     = ""
}

variable "federation_static_token_auth_enabled" {
  description = "Enable static token auth for Federation API endpoints."
  type        = bool
  default     = false
}

variable "federation_static_token" {
  description = "Static token for Federation API access."
  type        = string
  default     = ""
  sensitive   = true
}

variable "federation_encryption_key" {
  description = "Fernet encryption key for storing federation tokens in MongoDB."
  type        = string
  default     = ""
  sensitive   = true
}

# =============================================================================
# AWS AGENT REGISTRY FEDERATION CONFIGURATION
# =============================================================================

variable "aws_registry_federation_enabled" {
  description = "Enable AWS Agent Registry federation."
  type        = bool
  default     = false
}

variable "aws_registry_federation_assume_role_arns" {
  description = <<-EOT
    IAM role ARNs the registry task may assume for cross-account AWS Agent
    Registry federation. Each ARN corresponds to a registry configured with an
    assume_role_arn. Leave empty (the default) to disable cross-account access:
    the sts:AssumeRole grant is then omitted entirely and only same-account
    (default-client) federation works. Fail-closed: an unset list grants nothing.
  EOT
  type        = list(string)
  default     = []

  validation {
    condition = alltrue([
      for arn in var.aws_registry_federation_assume_role_arns :
      can(regex("^arn:aws[a-z-]*:iam::[0-9]{12}:role/.+$", arn))
    ])
    error_message = "Each entry must be a full IAM role ARN (arn:aws:iam::<account-id>:role/<name>)."
  }
}

# =============================================================================
# ANS (AGENT NAMING SERVICE) CONFIGURATION
# =============================================================================

variable "ans_integration_enabled" {
  description = "Enable ANS integration for agent identity verification."
  type        = bool
  default     = false
}

variable "ans_api_endpoint" {
  description = "ANS API endpoint URL."
  type        = string
  default     = "https://api.godaddy.com"
}

variable "ans_api_key" {
  description = "ANS API key for authentication."
  type        = string
  default     = ""
  sensitive   = true
}

variable "ans_api_secret" {
  description = "ANS API secret for authentication."
  type        = string
  default     = ""
  sensitive   = true
}

variable "ans_api_timeout_seconds" {
  description = "ANS API request timeout in seconds."
  type        = number
  default     = 30
}

variable "ans_sync_interval_hours" {
  description = "How often to re-sync ANS verification status (in hours)."
  type        = number
  default     = 6
}

variable "ans_verification_cache_ttl_seconds" {
  description = "Cache TTL for ANS verification results (in seconds)."
  type        = number
  default     = 3600
}

# =============================================================================
# REGISTRY CARD CONFIGURATION (Federation Metadata)
# =============================================================================

variable "registry_name" {
  description = "Human-readable registry name for federation and discovery. If not set, a random Docker-style name will be generated."
  type        = string
  default     = ""
}

variable "registry_organization_name" {
  description = "Organization that operates this registry. Defaults to 'ACME Inc.' if not set."
  type        = string
  default     = ""
}

variable "registry_description" {
  description = "Registry description for federation discovery."
  type        = string
  default     = ""
}

variable "registry_contact_email" {
  description = "Contact email for registry administrators. Leave empty if not publicly shared."
  type        = string
  default     = ""
}

variable "registry_contact_url" {
  description = "Documentation or support URL for this registry. Leave empty if not available."
  type        = string
  default     = ""
}

# =============================================================================
# AUDIT LOGGING CONFIGURATION
# =============================================================================

variable "audit_log_enabled" {
  description = "Enable audit logging for all API and MCP requests."
  type        = bool
  default     = true
}

variable "audit_log_ttl_days" {
  description = "Audit log retention period in days."
  type        = number
  default     = 7
}

variable "audit_log_require_durable" {
  description = "Require a durable audit sink (fail closed). When true (default), the registry refuses to start if audit logging is enabled but no durable store (MongoDB/DocumentDB) is available, instead of silently degrading to non-durable JSON log lines. Set to false only where a non-durable audit trail is acceptable."
  type        = bool
  default     = true
}

# =============================================================================
# APPLICATION LOG CONFIGURATION
# =============================================================================

variable "app_log_centralized_enabled" {
  description = "Write application logs to a centralized store for cross-pod retrieval."
  type        = bool
  default     = true
}

variable "app_log_centralized_ttl_days" {
  description = "Days to retain centralized application logs (TTL index)."
  type        = number
  default     = 1
}

variable "app_log_level" {
  description = "Application log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)."
  type        = string
  default     = "INFO"
}

variable "app_log_excluded_loggers" {
  description = "Comma-separated logger names to exclude from MongoDB log writes."
  type        = string
  default     = "uvicorn.access,httpx,pymongo,motor"
}

variable "app_log_dir" {
  description = "Directory where service log files are written (issue #987). Empty string means use the backend default (/var/log/containers/ai-registry)."
  type        = string
  default     = ""
}

variable "app_log_file_format" {
  description = "On-disk format for service .log files: 'json' (default) or 'text' (legacy). Console format is unaffected (issue #987)."
  type        = string
  default     = "json"
}

variable "app_log_console_format" {
  description = "STDOUT/console format: 'json' (default, JSONL stdout for log-agent scraping) or 'text' (human-readable)."
  type        = string
  default     = "json"
}

# =============================================================================
# TOOL-LEVEL ACCESS CONTROL (Issue #1026)
# =============================================================================

variable "mcp_tools_list_filter_enabled" {
  description = "Enable filtering of MCP tools/list JSON-RPC responses against the per-user tool allowlist. Set to false to revert to pre-fix behavior on the MCP protocol path only. REST endpoints always filter regardless of this flag."
  type        = bool
  default     = true
}

variable "health_check_interval_seconds" {
  description = "How often the registry health-checks every enabled server, in seconds. Also the length of one tool refresh cycle. Default 300."
  type        = number
  default     = 300

  validation {
    condition     = var.health_check_interval_seconds >= 1
    error_message = "health_check_interval_seconds must be at least 1."
  }
}

variable "tool_access_owner_view" {
  description = "What a server owner who is not an admin sees on the Tool access page and GET /api/tool-access: none (nothing; only admins and read-only admins see the listing) or owned (the tools on the servers they registered). Default none."
  type        = string
  default     = "none"

  validation {
    condition     = contains(["none", "owned"], var.tool_access_owner_view)
    error_message = "tool_access_owner_view must be none or owned."
  }
}

variable "ownership_id_match_mode" {
  description = "How the registry matches records and ratings that have no owner account id (created before account ids were recorded) to their owners: legacy (by owner name, no log), warn (by owner name, and every match is logged and counted) or strict (only admins can change them, and only admins and read-only admins see the private ones, until an admin sets an owner id). A record with an owner id is always compared by account id. Default warn; the default becomes strict no earlier than 1.43.0."
  type        = string
  default     = "warn"

  validation {
    condition     = contains(["legacy", "warn", "strict"], var.ownership_id_match_mode)
    error_message = "ownership_id_match_mode must be legacy, warn or strict."
  }
}

variable "tool_refresh_enabled" {
  description = "Fetch tools again from servers that stay healthy, on a schedule, so the stored tool list picks up description and input schema changes. Each registry task refreshes on its own, so upstream servers see one refresh per task per period. Default false."
  type        = bool
  default     = false
}

variable "tool_refresh_every_cycles" {
  description = "Fetch each healthy server once every this many health cycles (1 to 1000). The period is at least this value times health_check_interval_seconds, because a cycle also includes the time the checks take. Default 3."
  type        = number
  default     = 3

  validation {
    condition     = var.tool_refresh_every_cycles >= 1 && var.tool_refresh_every_cycles <= 1000
    error_message = "tool_refresh_every_cycles must be between 1 and 1000."
  }
}

variable "tool_fetch_max_concurrency" {
  description = "Most background tool fetches one registry task runs at once (1 to 100). Default 5."
  type        = number
  default     = 5

  validation {
    condition     = var.tool_fetch_max_concurrency >= 1 && var.tool_fetch_max_concurrency <= 100
    error_message = "tool_fetch_max_concurrency must be between 1 and 100."
  }
}

variable "mcp_proxy_max_body_bytes" {
  description = "Upper bound on a tools/list upstream response body (in bytes) that the auth-server proxy hop will buffer for filtering. Responses exceeding this return HTTP 413. Default 2097152 (2 MiB)."
  type        = number
  default     = 2097152
}

variable "propagate_trace_context_to_backends" {
  description = "Send the gateway's W3C trace context on requests the auth server proxies to a backend (MCP servers, and skills, agents and custom entities on the generic proxy), so a backend that exports spans appears under the gateway's trace. Off by default: a trace id tells a third-party backend that the call exists in your tracing system. Calls the registry makes by itself (health checks, tool discovery, fetches) never send trace context. No effect without a tracer provider. Default false."
  type        = bool
  default     = false
}

variable "mcp_proxy_timeout" {
  description = "Timeout (seconds) for the auth-server proxy hop's upstream MCP request. Raise for servers with long-running tools. Minimum 1. Default 30. Values above 60 also require raising proxy_read_timeout on the generated /mcp-proxy/ nginx blocks (they inherit nginx's 60s default)."
  type        = number
  default     = 30
}

variable "tool_filter_audit_log_level" {
  description = "Log level for tool-pruning audit lines during the launch window. Valid values: DEBUG, INFO, WARNING."
  type        = string
  default     = "INFO"
}

variable "internal_token_ttl_seconds" {
  description = "Lifetime (seconds) of the /validate-minted /mcp-proxy internal token; the replay-window cap. Minimum 5. Default 30."
  type        = number
  default     = 30
}

variable "internal_token_leeway_seconds" {
  description = "Clock-skew leeway (seconds) on the /mcp-proxy internal token exp/iat checks. Default 5."
  type        = number
  default     = 5
}

variable "custom_entity_types_enabled" {
  description = "Main switch for the custom-entity-types feature (dynamic tabs + endpoints). Off by default = no behavior change for existing deployments."
  type        = bool
  default     = false
}

variable "custom_type_cache_ttl_seconds" {
  description = "TTL (seconds) for the in-process custom-type descriptor cache used by the config tab list and default search scope."
  type        = number
  default     = 60
}

variable "max_custom_records_per_type" {
  description = "Soft cap on records per custom type (0 = unlimited). When non-zero, record creation is rejected with HTTP 409 once a type reaches the cap. Best-effort (concurrent creates may overshoot slightly)."
  type        = number
  default     = 1000
}

variable "max_custom_types" {
  description = "Cap on the number of custom entity types an admin can define (0 = unlimited). When non-zero, type creation is rejected with HTTP 409 once the limit is reached."
  type        = number
  default     = 50
}

variable "update_check_enabled" {
  description = "Enable background polling of the GitHub Releases API to surface newer registry versions in an admin-only banner. Fail-silent and air-gap safe. Set false for air-gapped deployments or to silence the banner."
  type        = bool
  default     = true
}

variable "update_check_interval_hours" {
  description = "Polling interval in hours for the update-check background task."
  type        = number
  default     = 24
}

variable "mcp_advertised_scopes" {
  description = <<-EOT
    Space-separated override for the `scopes_supported` array in the gateway's
    /.well-known/oauth-protected-resource document. Required when the IdP's
    RFC 7591 DCR rejects scopes that don't exist as client-scope objects in
    the realm. Default ("profile email offline_access") is the safe set of
    OIDC scopes that all major IdPs ship with by default. Set to "" to fall
    back to scope names from the registry's scopes config (which advertises
    DocumentDB group names — Keycloak / Auth0 / Okta will reject those
    during DCR unless they are also defined as client-scopes in the realm).
  EOT
  type        = string
  default     = "profile email offline_access"
}

variable "per_server_prm_all_providers" {
  description = <<-EOT
    Serve a per-server RFC 9728 protected-resource metadata document for every
    enabled server on every auth provider, and point the 401 `resource_metadata`
    of every server at it. Default false keeps the historical gating
    (obo_exchange servers on any provider, every server on Entra). Clients then
    send resource=<server URL> to the IdP. Both the registry and auth-server
    tasks get the setting, and the auth server then also accepts a token whose
    audience is that server's URL, so sign-in works whether the IdP honors
    `resource` or ignores it. An IdP that rejects a `resource` value it does not
    know fails the sign-in, so test with yours first.
  EOT
  type        = bool
  default     = false
}

variable "ide_oauth_client_id" {
  description = <<-EOT
    Pre-registered PUBLIC OAuth client_id that IDEs (Cursor, Claude Code, Codex)
    use to start the gateway login flow. When set, a server's Connect config
    advertises this client_id and omits the static gateway token, so the IDE
    shows a login button and runs the OAuth/PKCE flow. Use when anonymous
    Dynamic Client Registration is disabled and a fixed public client is
    registered instead. Empty (default) keeps the static-token Connect config.
    This is a public client identifier, NOT a secret.
  EOT
  type        = string
  default     = ""
}

variable "ide_oauth_callback_port" {
  description = <<-EOT
    Fixed loopback callback port the IDE uses for the OAuth login redirect
    (http://localhost:<port>/callback). Needed for IdPs that match the
    redirect_uri literally including the port (Okta, Entra, Cognito): register
    http://localhost:<port>/callback on the public client and set the same value
    here so the Connect dialog emits --callback-port. 0 (default) lets the IDE
    pick a port, which is correct for Keycloak (wildcard loopback redirect).
  EOT
  type        = number
  default     = 0
}

variable "ide_connect_scope" {
  description = <<-EOT
    Optional install scope for the Claude Code Connect snippet: local, project,
    or user. When set, the generated `claude mcp add` command emits
    `--scope <value>`. Empty (default) omits the flag. Invalid values are
    ignored by the registry (flag omitted). Display-only; no gateway behaviour
    change. Registry-read.
  EOT
  type        = string
  default     = ""
}

# =============================================================================
# DEPLOYMENT MODE CONFIGURATION
# =============================================================================

variable "deployment_mode" {
  description = "Controls how the registry integrates with the gateway/nginx. 'with-gateway' for full integration, 'registry-only' for catalog-only mode."
  type        = string
  default     = "with-gateway"
}

variable "registry_mode" {
  description = "Controls which features are enabled (informational - for UI feature flags). Options: 'full', 'skills-only', 'mcp-servers-only', 'agents-only'."
  type        = string
  default     = "full"
}

variable "a2a_reverse_proxy_enabled" {
  description = "Enable A2A agent reverse-proxy generation (opt-in). When true, each enabled A2A agent gets nginx location blocks proxying its card + JSON-RPC through the gateway for centralized auth and metrics."
  type        = bool
  default     = false
}

variable "ssrf_allowed_hosts" {
  description = "Comma-separated hostnames (or literal IPs) that may resolve to private addresses and still be accepted by the SSRF guard for MCP-server proxy_pass_url / A2A-agent URLs. Applied in the registry (registration, health check) and the auth-server (MCP proxy hop, generic proxy), so both make the same decision. The cloud metadata endpoint is never permitted."
  type        = string
  default     = ""
}

variable "ssrf_allowed_cidrs" {
  description = "Comma-separated CIDR ranges the SSRF guard accepts for MCP-server / A2A-agent upstreams even though they are private (e.g. an internal service subnet). A listed range also admits the reserved IPv4 addresses it contains (e.g. Istio ServiceEntry VIPs in 240.240.0.0/16), in the registry, the auth-server generic proxy and mcpgw. Cloud metadata/credential, link-local, unspecified and multicast addresses are never permitted."
  type        = string
  default     = ""
}

variable "egress_forward_proxy_enabled" {
  description = "Route SSRF-guarded egress through the forward proxy named in HTTPS_PROXY / HTTP_PROXY, for targets that resolve exclusively to public addresses. Needed where the tasks have no direct internet egress. Internal targets stay direct and IP-pinned. Relaxes DNS-rebinding protection for public destinations only, so it is opt-in. See docs/forward-proxy-egress.md."
  type        = bool
  default     = false
}

variable "egress_forward_proxy_ca_bundle" {
  description = "Path INSIDE the container to a PEM CA bundle the SSRF-guarded egress clients trust in addition to the default roots, for a forward proxy that terminates TLS and re-signs with an internal CA. Bake the bundle into the image or mount it from EFS; this variable only names the path. A missing or malformed file fails the task at startup."
  type        = string
  default     = ""
}

variable "cimd_publisher_enabled" {
  description = "Serve the registry's CIMD at GET /oauth/client-metadata.json (describes the registry as an OAuth client for external CIMD-aware IdPs). Default off; 404 when off."
  type        = bool
  default     = false
}

variable "cimd_cache_ttl" {
  description = "Public Cache-Control max-age (seconds) for the CIMD document."
  type        = number
  default     = 3600
}

variable "cimd_client_name" {
  description = "Human-readable client_name in the CIMD document."
  type        = string
  default     = "AI Registry Tools"
}

variable "cimd_redirect_uris" {
  description = "CSV of allowed callback redirect URIs; default {EGRESS_OAUTH_CALLBACK_BASE_URL or REGISTRY_URL}/oauth2/egress/callback."
  type        = string
  default     = ""
}

variable "cimd_scope" {
  description = "Space-separated OAuth scopes the client requests; default the advertised OIDC scopes."
  type        = string
  default     = ""
}

variable "cimd_logo_uri" {
  description = "Optional logo URI in the CIMD document; omitted when empty."
  type        = string
  default     = ""
}

variable "cimd_contacts" {
  description = "CSV of operator contact emails; optional; omitted when empty."
  type        = string
  default     = ""
}

variable "internal_only_deployment" {
  description = "Marks an internal/workshop deployment (telemetry label; issue #1216). Does not change access control."
  type        = bool
  default     = false
}

variable "internal_deployment_type" {
  description = "Internal deployment classification: 'none', 'dev', 'workshop', or 'other' (telemetry label; issue #1216)."
  type        = string
  default     = "none"
}

variable "show_servers_tab" {
  description = "Show the MCP Servers tab in the UI. AND-ed with registry_mode."
  type        = bool
  default     = true
}

variable "show_virtual_servers_tab" {
  description = "Show the Virtual MCP Servers tab in the UI."
  type        = bool
  default     = true
}

variable "show_skills_tab" {
  description = "Show the Skills tab in the UI. AND-ed with registry_mode."
  type        = bool
  default     = true
}

variable "show_agents_tab" {
  description = "Show the Agents tab in the UI. AND-ed with registry_mode."
  type        = bool
  default     = true
}

variable "ui_title" {
  description = "Override for the UI title. Empty string defers to the deployment-mode default ('AI Gateway & Registry' for with-gateway, 'AI Registry' for registry-only)."
  type        = string
  default     = ""
}

# =============================================================================
# OBSERVABILITY CONFIGURATION (Metrics Pipeline)
# =============================================================================

variable "enable_observability" {
  description = "Enable full observability pipeline (AMP, metrics-service, ADOT collector, Grafana). When false, no observability resources are created."
  type        = bool
  default     = true
}

variable "metrics_service_image_uri" {
  description = "Container image URI for metrics-service. Required when enable_observability is true."
  type        = string
  default     = ""
}

variable "grafana_image_uri" {
  description = "Container image URI for Grafana OSS (custom image with baked-in provisioning). Required when enable_observability is true."
  type        = string
  default     = ""
}

variable "grafana_admin_password" {
  description = "Admin password for Grafana. Must be set when enable_observability is true."
  type        = string
  sensitive   = true
  default     = ""
}

variable "otel_otlp_endpoint" {
  description = "OTLP endpoint for pushing metrics to an external platform (e.g., Datadog). Leave empty to disable."
  type        = string
  default     = ""
}

variable "otel_exporter_otlp_headers" {
  description = "Headers for OTLP exporter (e.g., 'dd-api-key=YOUR_KEY' for Datadog). Stored in Secrets Manager. Leave empty if not needed."
  type        = string
  sensitive   = true
  default     = ""
}

variable "otel_otlp_export_interval_ms" {
  description = "OTLP export interval in milliseconds. Default 30000 (30 seconds)."
  type        = number
  default     = 30000
}

variable "otel_exporter_otlp_metrics_temporality_preference" {
  description = "OTLP metrics temporality preference. Datadog requires delta. Default cumulative."
  type        = string
  default     = "cumulative"
}

# Telemetry configuration
variable "mcp_telemetry_disabled" {
  description = "Disable anonymous startup telemetry. Set to '1' to opt out."
  type        = string
  default     = ""
}

variable "mcp_telemetry_opt_out" {
  description = "Disable daily heartbeat telemetry only. Set to '1' to opt out (startup ping still sent)."
  type        = string
  default     = ""
}

variable "mcp_telemetry_heartbeat_interval_minutes" {
  description = "Heartbeat telemetry interval in minutes. Default: 1440 (24 hours)."
  type        = string
  default     = "1440"
}

variable "telemetry_debug" {
  description = "Enable telemetry debug mode (logs payload instead of sending). Set to 'true' to enable."
  type        = string
  default     = "false"
}

variable "mcp_telemetry_imds_probe_disabled" {
  description = "Disable IMDS probing in cloud detection (issue #986). Set to '1' to opt out. Env-var, DMI, ECS-metadata, and k8s heuristics still run."
  type        = string
  default     = ""
}

variable "mcp_cloud_provider" {
  description = "Override the cloud auto-detection cascade (issue #1120). Allowed: aws, azure, gcp, on_premises, other. Leave empty to let the cascade run."
  type        = string
  default     = ""
}

variable "disable_ai_registry_tools_server" {
  description = "Disable auto-registration of the built-in airegistry-tools server on startup. Set to 'true' for GitOps/production deployments."
  type        = string
  default     = "false"
}

# =============================================================================
# GITHUB PRIVATE REPO AUTH (Issue #814)
# =============================================================================

variable "github_pat" {
  description = "GitHub Personal Access Token for private repo SKILL.md access."
  type        = string
  default     = ""
  sensitive   = true
}

variable "github_app_id" {
  description = "GitHub App ID for installation-based auth."
  type        = string
  default     = ""
}

variable "github_app_installation_id" {
  description = "GitHub App Installation ID."
  type        = string
  default     = ""
}

variable "github_app_private_key" {
  description = "GitHub App private key (PEM format)."
  type        = string
  default     = ""
  sensitive   = true
}

variable "github_extra_hosts" {
  description = "Comma-separated extra GitHub hosts for enterprise instances."
  type        = string
  default     = ""
}

variable "github_api_base_url" {
  description = "GitHub API base URL. For GitHub Enterprise Server use https://<hostname>/api/v3."
  type        = string
  default     = "https://api.github.com"
}

# =============================================================================
# EXTRA ENVIRONMENT VARIABLES (Issue #1000)
# =============================================================================

variable "registry_extra_env" {
  description = "Extra environment variables for registry service. List of objects with 'name' and 'value' string fields. Terraform-managed generic-proxy names cannot be overridden here; AWS_EC2_METADATA_DISABLED and comprehensive reserved-name validation are enforced at the root module (see terraform/aws-ecs/variables.tf)."
  type        = list(object({ name = string, value = string }))
  default     = []
  sensitive   = true

  validation {
    condition = alltrue([
      for entry in var.registry_extra_env : !contains([
        "GATEWAY_GENERIC_PROXY_ENABLED",
        "GATEWAY_CANONICAL_NAMESPACE_ENABLED",
        "GATEWAY_PROXY_ALLOW_PRIVATE_TARGETS",
        "GATEWAY_GENERIC_CLIENT_MAX_BODY_SIZE",
        "GATEWAY_PROXY_PREFIX",
        "GATEWAY_GENERIC_STREAM_READ_TIMEOUT_SECONDS",
        "SSRF_ALLOWED_CIDRS",
      ], upper(trimspace(entry.name)))
    ])
    error_message = "registry_extra_env must not override Terraform-managed generic-proxy variables or SSRF_ALLOWED_CIDRS."
  }
}

variable "auth_server_extra_env" {
  description = "Extra environment variables for auth-server service. Terraform-managed generic-proxy and metadata-hardening names cannot be overridden."
  type        = list(object({ name = string, value = string }))
  default     = []
  sensitive   = true

  validation {
    condition = alltrue([
      for entry in var.auth_server_extra_env : !contains([
        "GATEWAY_GENERIC_PROXY_ENABLED",
        "GENERIC_PROXY_TOKEN_TTL_SECONDS",
        "GENERIC_PROXY_MAX_BODY_BYTES",
        "GATEWAY_GENERIC_REQUIRE_BEARER_FOR_WRITES",
        "GATEWAY_EGRESS_SELFCHECK_ENABLED",
        "GATEWAY_GENERIC_TLS_VERIFY",
        "GATEWAY_GENERIC_MAX_CONCURRENCY",
        "GATEWAY_GENERIC_STREAM_MAX_CONCURRENCY",
        "GATEWAY_GENERIC_ACQUIRE_TIMEOUT_SECONDS",
        "GATEWAY_GENERIC_STREAM_MAX_DURATION_SECONDS",
        "GATEWAY_GENERIC_STREAM_MAX_BYTES",
        "AWS_EC2_METADATA_DISABLED",
        "SSRF_ALLOWED_HOSTS",
        "SSRF_ALLOWED_CIDRS",
        "GATEWAY_PROXY_ALLOW_PRIVATE_TARGETS",
      ], upper(trimspace(entry.name)))
    ])
    error_message = "auth_server_extra_env must not override Terraform-managed generic-proxy, metadata-hardening or SSRF allowlist variables (SSRF_ALLOWED_HOSTS, SSRF_ALLOWED_CIDRS, GATEWAY_PROXY_ALLOW_PRIVATE_TARGETS); use the canonical variables instead."
  }
}

variable "mcpgw_extra_env" {
  description = "Extra environment variables for mcpgw service. List of objects with 'name' and 'value' string fields. Comprehensive reserved-name validation is performed at the root module; the SSRF guard's SSRF_ALLOWED_CIDRS is also refused here so a direct module caller cannot override it."
  type        = list(object({ name = string, value = string }))
  default     = []
  sensitive   = true

  validation {
    condition = alltrue([
      for entry in var.mcpgw_extra_env : !contains([
        "SSRF_ALLOWED_CIDRS",
      ], upper(trimspace(entry.name)))
    ])
    error_message = "mcpgw_extra_env must not override SSRF_ALLOWED_CIDRS; use the ssrf_allowed_cidrs variable instead."
  }
}

# ---------------------------------------------------------------------------
# Per-user egress credential vault (third-party OBO support).
# On ECS the natural secret store is AWS Secrets Manager (OpenBao is the EKS
# path), so only the secrets-manager vars are wired here. iam.tf grants the
# task role secretsmanager + kms access (scoped to the path prefix) when
# egress_auth_enabled.
# ---------------------------------------------------------------------------

variable "egress_auth_enabled" {
  description = "Enable the per-user egress credential vault. Default: false."
  type        = bool
  default     = false
}

variable "egress_secret_store_backend" {
  description = "Egress secret store backend: secrets-manager (openbao is the EKS/Helm path)."
  type        = string
  default     = "secrets-manager"
}

variable "egress_oauth_callback_base_url" {
  description = "Public base URL for the egress OAuth callback ({base}/oauth2/egress/callback)."
  type        = string
  default     = ""
}

variable "egress_token_refresh_skew_seconds" {
  description = "Refresh a vaulted token this many seconds before expiry."
  type        = number
  default     = 300
}

variable "egress_state_ttl_seconds" {
  description = "TTL for the AEAD-encrypted egress OAuth state blob."
  type        = number
  default     = 600
}

variable "egress_pat_max_ttl_days" {
  description = "Longest lifetime, in days (1-365), a user may choose when storing a personal access token (pat egress mode)."
  type        = number
  default     = 30

  validation {
    condition     = var.egress_pat_max_ttl_days >= 1 && var.egress_pat_max_ttl_days <= 365 && floor(var.egress_pat_max_ttl_days) == var.egress_pat_max_ttl_days
    error_message = "egress_pat_max_ttl_days must be an integer between 1 and 365."
  }
}

variable "egress_http_pool_max_connections" {
  description = "Max total connections per egress httpx client pool (shared by url_guard)."
  type        = number
  default     = 100
}

variable "egress_http_pool_max_keepalive" {
  description = "Max idle keepalive connections kept warm per egress httpx client pool."
  type        = number
  default     = 20
}

variable "egress_http_pool_keepalive_expiry_seconds" {
  description = "Seconds an idle keepalive egress connection survives; keep below the shortest upstream/LB idle timeout."
  type        = number
  default     = 30
}

variable "egress_http_pool_connect_retries" {
  description = "Connection-establishment retries for egress httpx clients on failure."
  type        = number
  default     = 1
}

variable "egress_obo_allowed_audiences" {
  description = <<-EOT
    Optional allowlist (whitespace-separated) for obo_exchange target_audience
    values. When set, an obo server may only use a listed audience (authoritative
    positive control). When empty, a shape rule applies: the target must be an
    internal app audience (api:// App ID URI or bare client-id/GUID), never an
    https host URL, so shared first-party APIs (Graph/ARM/Key Vault) are rejected.
  EOT
  type        = string
  default     = ""
}

variable "egress_obo_cache_enabled" {
  description = <<-EOT
    Opt-in: cache exchanged OBO tokens in the per-user SecretStore so repeated
    calls by the same principal to the same audience reuse a still-valid token
    instead of re-exchanging. Default off preserves the stateless per-request
    exchange.
  EOT
  type        = bool
  default     = false
}

variable "egress_obo_cache_max_ttl_seconds" {
  description = "Hard cap (seconds) on the OBO cache reuse window, applied below the token's real expiry. Bounds revocation/conditional-access re-evaluation latency on cache hits."
  type        = number
  default     = 300
}

variable "egress_obo_cache_expiry_skew_seconds" {
  description = "Never reuse a cached OBO token within this many seconds of its expiry. Must be < EGRESS_OBO_CACHE_MAX_TTL_SECONDS."
  type        = number
  default     = 30
}

variable "egress_oauth_trusted_idp_hosts" {
  description = <<-EOT
    Optional comma-separated hostnames of operator-controlled OAuth/OIDC identity
    providers whose token endpoints may resolve to private addresses. Empty (the
    default) means the credentialed-OAuth SSRF profile permits no private-resolving
    token endpoint. Set this when the IdP is self-hosted (Keycloak, or Entra reached
    over Private Link), where the token endpoint legitimately resolves to RFC1918
    and egress consent would otherwise fail as blocked by security policy. Exact
    hostnames only: no CIDRs, no wildcards, and this does not inherit
    ssrf_allowed_hosts, so a proxy-target bypass can never relax a token POST.
    HTTPS stays required and metadata/link-local addresses stay denied. Entries
    receive client secrets, refresh tokens and user assertions, so keep it tight.
  EOT
  type        = string
  default     = ""
}

variable "egress_registry_internal_url" {
  description = "URL the auth-server uses to reach the registry internal vend endpoint."
  type        = string
  default     = "http://registry:8080"
}

variable "egress_nginx_marker_secret" {
  description = "Optional override for the nginx marker secret shared by registry + auth-server. Empty auto-generates a strong value (stored in Secrets Manager). The marker is required unconditionally; both services refuse to start without it. It must contain only printable ASCII characters other than '$' (no spaces), because the registry renders it into the nginx config and nginx sends it as a header."
  type        = string
  default     = ""
  sensitive   = true

  validation {
    condition     = var.egress_nginx_marker_secret == "" || can(regex("^[!-#%-~]+$", var.egress_nginx_marker_secret))
    error_message = "egress_nginx_marker_secret must contain only printable ASCII characters other than '$' (no spaces): the registry renders it into the nginx config and nginx sends it as a header."
  }
}

variable "egress_secrets_manager_kms_key_id" {
  description = "Optional KMS CMK id/ARN for the egress Secrets Manager secrets. Empty uses the AWS-managed key."
  type        = string
  default     = ""
}

variable "egress_secrets_manager_path_prefix" {
  description = "Secrets Manager name prefix for the egress vault (also scopes the task IAM grant)."
  type        = string
  default     = "mcp/egress"
}

variable "egress_credential_encryption_key" {
  description = "Optional AES-256-GCM key used to encrypt per-user egress credentials at rest before they reach Secrets Manager / OpenBao. Injected into the registry task, and also into the auth-server task when egress_obo_cache_enabled is true (encrypts cached OBO tokens). Empty disables encryption (legacy plaintext); existing deployments keep working unchanged. Never auto-generated."
  type        = string
  default     = ""
  sensitive   = true
}

# =============================================================================
# GATEWAY GENERIC-PROXY FEATURE (ships disabled by default)
# =============================================================================

# Registry container settings
variable "gateway_generic_proxy_enabled" {
  description = "Master switch for the gateway generic-proxy feature (proxying arbitrary resources). Off by default = no behavior change for existing deployments."
  type        = bool
  default     = false
}

variable "gateway_canonical_namespace_enabled" {
  description = "Enable canonical namespace handling for generic-proxied entities. Off by default."
  type        = bool
  default     = false
}

variable "gateway_proxy_allow_private_targets" {
  description = "Allow private/internal network targets through the SSRF guard's PROXY_PROFILE: registration and health checks in the registry, the MCP proxy hop and the generic proxy in the auth-server. Metadata endpoints stay denied. Off by default to keep the SSRF egress guard fail-closed; prefer ssrf_allowed_hosts / ssrf_allowed_cidrs."
  type        = bool
  default     = false
}

variable "gateway_generic_client_max_body_size" {
  description = "Maximum client request body size accepted by the generic-proxy nginx location (nginx client_max_body_size syntax, e.g. '1m')."
  type        = string
  default     = "1m"
}

variable "gateway_proxy_prefix" {
  description = "URL path prefix for auto-generated client-facing proxy routes (/{prefix}/{entity_type}/{name}). Single URL-safe path segment; the registry derives the client path automatically."
  type        = string
  default     = "gateway"
}

variable "gateway_generic_stream_read_timeout_seconds" {
  description = "nginx proxy_read_timeout (seconds) for generic-proxy routes whose entity has proxy_streaming=true (SSE / token streams). Only affects streaming routes."
  type        = number
  default     = 3600
}

# Auth-server container settings
variable "generic_proxy_token_ttl_seconds" {
  description = "Lifetime (seconds) of the auth-server-minted generic-proxy internal token; the replay-window cap."
  type        = number
  default     = 30
}

variable "generic_proxy_max_body_bytes" {
  description = "Upper bound (in bytes) on a generic-proxy upstream response body that the auth-server hop will buffer. Default 10485760 (10 MiB)."
  type        = number
  default     = 10485760
}

variable "gateway_generic_require_bearer_for_writes" {
  description = "Require a bearer token for write (non-GET) requests through the generic proxy. On by default (fail-closed)."
  type        = bool
  default     = true
}

variable "gateway_egress_selfcheck_enabled" {
  description = "Enable the egress self-check that validates outbound connectivity before enabling generic-proxy targets. On by default (fail-closed)."
  type        = bool
  default     = true
}

variable "gateway_generic_tls_verify" {
  description = "Whether the generic proxy verifies upstream TLS certificates. Defaults to 'true'; set to 'false' only for trusted internal targets with self-signed certs."
  type        = string
  default     = "true"
}

variable "gateway_generic_max_concurrency" {
  description = "Maximum number of concurrent buffered generic-proxy requests handled by the auth-server."
  type        = number
  default     = 32

  validation {
    condition     = var.gateway_generic_max_concurrency >= 1
    error_message = "gateway_generic_max_concurrency must be at least 1."
  }
}

variable "gateway_generic_stream_max_concurrency" {
  description = "Maximum number of concurrent long-lived generic-proxy streams; isolated from buffered request capacity."
  type        = number
  default     = 8

  validation {
    condition     = var.gateway_generic_stream_max_concurrency >= 1
    error_message = "gateway_generic_stream_max_concurrency must be at least 1."
  }
}

variable "gateway_generic_acquire_timeout_seconds" {
  description = "Maximum seconds a generic request waits for either concurrency pool before returning 503."
  type        = number
  default     = 5

  validation {
    condition     = var.gateway_generic_acquire_timeout_seconds > 0
    error_message = "gateway_generic_acquire_timeout_seconds must be greater than 0."
  }
}

variable "gateway_generic_stream_max_duration_seconds" {
  description = "Absolute lifetime in seconds for one generic-proxy stream, even while chunks continue to arrive."
  type        = number
  default     = 3600

  validation {
    condition     = var.gateway_generic_stream_max_duration_seconds >= 1
    error_message = "gateway_generic_stream_max_duration_seconds must be at least 1."
  }
}

variable "gateway_generic_stream_max_bytes" {
  description = "Maximum raw response bytes forwarded by one generic-proxy stream."
  type        = number
  default     = 104857600

  validation {
    condition     = var.gateway_generic_stream_max_bytes >= 1024
    error_message = "gateway_generic_stream_max_bytes must be at least 1024."
  }
}

# =============================================================================
# OPENAPI MCP SERVERS (issue #2022, ships disabled by default)
# =============================================================================
# Serves REST APIs described by OpenAPI specs as MCP servers. When enabled, the
# registry gets the OPENAPI_MCP_* settings and an openapi-mcp ECS service is
# deployed behind Service Connect as openapi-mcp:9876. Only the registry security
# group can reach it. The sync secret both tasks share is generated here.

variable "openapi_mcp_enabled" {
  description = "Deploy the openapi-mcp service and turn on OpenAPI MCP servers in the registry. Requires openapi_mcp_image_uri."
  type        = bool
  default     = false
}

variable "openapi_mcp_image_uri" {
  description = "Container image URI for the openapi-mcp service, with a pinned version tag or digest (never :latest). Required when openapi_mcp_enabled is true."
  type        = string
  default     = ""

  validation {
    condition     = !var.openapi_mcp_enabled || trimspace(var.openapi_mcp_image_uri) != ""
    error_message = "openapi_mcp_image_uri must be set when openapi_mcp_enabled is true."
  }

  validation {
    condition     = !endswith(var.openapi_mcp_image_uri, ":latest")
    error_message = "openapi_mcp_image_uri must use a pinned version tag or digest, not :latest."
  }
}

variable "openapi_mcp_replicas" {
  description = "Number of openapi-mcp tasks. Must be 1: the registry pushes each server's state to one address, and Service Connect hides individual replicas behind it, so a second replica would serve stale tools."
  type        = number
  default     = 1

  validation {
    condition     = var.openapi_mcp_replicas == 1
    error_message = "openapi_mcp_replicas must be 1. The registry cannot push state to each replica behind Service Connect."
  }
}

variable "openapi_mcp_max_servers" {
  description = "Most OpenAPI MCP servers a deployment can have (1 to 100)."
  type        = number
  default     = 10

  validation {
    condition     = var.openapi_mcp_max_servers >= 1 && var.openapi_mcp_max_servers <= 100
    error_message = "openapi_mcp_max_servers must be between 1 and 100."
  }
}

variable "openapi_mcp_max_targets_per_server" {
  description = "Most REST targets one OpenAPI MCP server can have (1 to 50)."
  type        = number
  default     = 10

  validation {
    condition     = var.openapi_mcp_max_targets_per_server >= 1 && var.openapi_mcp_max_targets_per_server <= 50
    error_message = "openapi_mcp_max_targets_per_server must be between 1 and 50."
  }
}

variable "openapi_mcp_max_tools_per_target" {
  description = "Most tools one target may produce after its filters (1 to 500)."
  type        = number
  default     = 100

  validation {
    condition     = var.openapi_mcp_max_tools_per_target >= 1 && var.openapi_mcp_max_tools_per_target <= 500
    error_message = "openapi_mcp_max_tools_per_target must be between 1 and 500."
  }
}

variable "openapi_mcp_spec_max_bytes" {
  description = "Largest OpenAPI spec, in bytes, the registry will fetch (1024 to 20971520)."
  type        = number
  default     = 5242880

  validation {
    condition     = var.openapi_mcp_spec_max_bytes >= 1024 && var.openapi_mcp_spec_max_bytes <= 20971520
    error_message = "openapi_mcp_spec_max_bytes must be between 1024 and 20971520."
  }
}

variable "openapi_mcp_reconcile_interval_seconds" {
  description = "How often, in seconds, the registry compares stored and running OpenAPI MCP state (10 to 3600)."
  type        = number
  default     = 60

  validation {
    condition     = var.openapi_mcp_reconcile_interval_seconds >= 10 && var.openapi_mcp_reconcile_interval_seconds <= 3600
    error_message = "openapi_mcp_reconcile_interval_seconds must be between 10 and 3600."
  }
}

variable "openapi_mcp_backend_timeout_seconds" {
  description = "Timeout, in seconds, for each backend REST call the openapi-mcp container makes (above 0, at most 300)."
  type        = number
  default     = 30

  validation {
    condition     = var.openapi_mcp_backend_timeout_seconds > 0 && var.openapi_mcp_backend_timeout_seconds <= 300
    error_message = "openapi_mcp_backend_timeout_seconds must be above 0 and at most 300."
  }
}

variable "openapi_mcp_max_response_bytes" {
  description = "Largest backend response, in bytes, the openapi-mcp container passes to the agent (1024 to 104857600). Larger ones become a tool error."
  type        = number
  default     = 2097152

  validation {
    condition     = var.openapi_mcp_max_response_bytes >= 1024 && var.openapi_mcp_max_response_bytes <= 104857600
    error_message = "openapi_mcp_max_response_bytes must be between 1024 and 104857600."
  }
}

variable "openapi_mcp_conversion_timeout_seconds" {
  description = "Longest one spec conversion may take in the openapi-mcp container, in seconds (above 0, at most 120)."
  type        = number
  default     = 10

  validation {
    condition     = var.openapi_mcp_conversion_timeout_seconds > 0 && var.openapi_mcp_conversion_timeout_seconds <= 120
    error_message = "openapi_mcp_conversion_timeout_seconds must be above 0 and at most 120."
  }
}

variable "openapi_mcp_extra_env" {
  description = "Extra environment variables for the openapi-mcp service. List of objects with 'name' and 'value' fields. The forward-proxy variables (HTTP_PROXY, HTTPS_PROXY, NO_PROXY) are copied from registry_extra_env automatically, so both apply one egress policy. Reserved names (listed in charts/openapi-mcp/reserved-env-names.txt) are refused."
  type        = list(object({ name = string, value = string }))
  default     = []
  sensitive   = true

  validation {
    condition = alltrue([
      for entry in var.openapi_mcp_extra_env : !contains([
        "OPENAPI_MCP_SYNC_SECRET",
        "OPENAPI_MCP_BACKEND_TIMEOUT_SECONDS",
        "OPENAPI_MCP_MAX_RESPONSE_BYTES",
        "OPENAPI_MCP_CONVERSION_TIMEOUT_SECONDS",
        "APP_LOG_DIR",
        "APP_LOG_FILE_FORMAT",
        "APP_LOG_CONSOLE_FORMAT",
        "APP_LOG_LEVEL",
        "APP_LOG_MAX_BYTES",
        "APP_LOG_BACKUP_COUNT",
        "HOST",
        "PORT",
        "BUILD_VERSION",
        "SSRF_ALLOWED_HOSTS",
        "SSRF_ALLOWED_CIDRS",
        "GATEWAY_PROXY_ALLOW_PRIVATE_TARGETS",
        "GITHUB_EXTRA_HOSTS",
        "EGRESS_OAUTH_TRUSTED_IDP_HOSTS",
        "EGRESS_FORWARD_PROXY_ENABLED",
        "EGRESS_FORWARD_PROXY_CA_BUNDLE",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
      ], upper(trimspace(entry.name)))
    ])
    error_message = "openapi_mcp_extra_env must not override Terraform-managed variables (the OPENAPI_MCP_* container settings, the APP_LOG_* settings, HOST, PORT, BUILD_VERSION, the SSRF guard variables, or the forward-proxy variables, which come from registry_extra_env)."
  }
}
