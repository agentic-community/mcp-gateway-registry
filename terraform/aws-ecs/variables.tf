variable "name" {
  description = "Name of the deployment"
  type        = string
  default     = "mcp-gateway"
}

variable "aws_region" {
  description = "AWS region for deployment. Can be set via TF_VAR_aws_region environment variable or terraform.tfvars"
  type        = string
  default     = "us-west-2"
}

variable "vpc_cidr" {
  description = "CIDR block for VPC"
  type        = string
  default     = "10.0.0.0/16"
}

variable "use_existing_vpc" {
  description = "Use an existing VPC and subnet IDs instead of creating a new VPC for this deployment."
  type        = bool
  default     = false
}

variable "existing_vpc_id" {
  description = "Existing VPC ID to use when use_existing_vpc is true."
  type        = string
  default     = ""
}

variable "existing_public_subnet_ids" {
  description = "Existing public subnet IDs for internet-facing ALBs when use_existing_vpc is true."
  type        = list(string)
  default     = []
}

variable "existing_private_subnet_ids" {
  description = "Existing private subnet IDs for ECS tasks, databases, Lambda functions, and EFS when use_existing_vpc is true."
  type        = list(string)
  default     = []
}

variable "existing_private_route_table_ids" {
  description = "Existing private route table IDs used for VPC gateway endpoints when use_existing_vpc is true and create_vpc_endpoints is true."
  type        = list(string)
  default     = []
}

variable "existing_nat_public_ips" {
  description = "Optional public NAT or firewall egress IPs for existing-VPC deployments, used to allow private tasks to reach the Keycloak ALB via its public URL."
  type        = list(string)
  default     = []
}

variable "create_vpc_endpoints" {
  description = "Create STS and S3 VPC endpoints. Set false when using an existing VPC that already provides endpoint, firewall, or internet egress routing."
  type        = bool
  default     = true
}

variable "ingress_cidr_blocks" {
  description = "List of CIDR blocks allowed to access the ALB (main ALB + auth server + registry)"
  type        = list(string)
  default     = ["203.0.113.10/32"]
}

variable "keycloak_admin_cidr_blocks" {
  description = <<-EOT
    Source CIDR blocks allowed to reach Keycloak's admin paths (/admin, /admin/*,
    /realms/master, /realms/master/*) through the Keycloak ALB. Null (the default)
    uses ingress_cidr_blocks. The NAT gateway egress IPs (local.selected_nat_public_ips)
    are always added, because the registry calls the Keycloak admin API through the
    public Keycloak URL. The post-deployment setup scripts also use that URL, so the
    machine running them must be inside these CIDRs.

    The ALB sees CloudFront edge IPs when enable_cloudfront = true, so the restriction
    cannot apply there: admin paths are forwarded without a source-IP check, and
    `terraform plan` fails if this is set to anything other than ingress_cidr_blocks.
  EOT
  type        = list(string)
  default     = null
}

variable "auth_server_url" {
  description = "Internal URL the registry/nginx use to reach the auth-server. Set to a Cloud Map / Service Connect FQDN (e.g. http://auth-server.<namespace>.local:8888) for deployments where only FQDNs resolve. Defaults to the Compose-style service name for backward compatibility."
  type        = string
  default     = "http://auth-server:8888"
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

variable "alarm_sns_topic_arn" {
  description = "SNS topic ARN for CloudWatch alarm notifications. Leave empty to disable SNS notifications."
  type        = string
  default     = ""
}

#
# Keycloak Configuration Variables
#

variable "use_regional_domains" {
  description = "Use region-based domains (e.g., kc.us-west-2.mycorp.click). If false, uses keycloak_domain and root_domain directly"
  type        = bool
  default     = true
}

variable "base_domain" {
  description = "Base domain for regional domains (e.g., mycorp.click). Used when use_regional_domains is true"
  type        = string
  default     = "mycorp.click"
}

variable "certificate_arn" {
  description = "ARN of ACM certificate for HTTPS. Leave empty to disable HTTPS"
  type        = string
  default     = ""
}

variable "keycloak_domain" {
  description = "Full domain for Keycloak (e.g., kc.example.com). Used when use_regional_domains is false"
  type        = string
  default     = ""
}

variable "root_domain" {
  description = "Root domain with Route53 hosted zone. Used when use_regional_domains is false"
  type        = string
  default     = ""
}

variable "keycloak_admin" {
  description = "Keycloak admin username"
  type        = string
  sensitive   = true
  default     = "admin"
}

variable "keycloak_admin_password" {
  description = "Keycloak admin password"
  type        = string
  sensitive   = true
}

variable "keycloak_database_username" {
  description = "Keycloak database username"
  type        = string
  sensitive   = true
  default     = "keycloak"
}

variable "allow_unsafe_password_chars" {
  description = <<-EOT
    Escape hatch for the URI/RDS-safe password character validation added in
    #1354. Default false: keycloak_database_password and documentdb_admin_password
    are rejected if they contain / @ " ' + : ? # & ! = % or spaces (these break
    RDS/DocumentDB, connection-string/URI parsing, or curl form-encoding).

    Set true ONLY for an EXISTING install whose databases were already created
    with such a password (rotating a live master password is avoidable churn).
    This does NOT make those characters safe; it suppresses the fail-fast check
    so an existing deployment can keep applying without a forced password change.
    New installs should leave this false and choose a compliant password.
  EOT
  type        = bool
  default     = false
}

variable "keycloak_database_password" {
  description = "Keycloak database password"
  type        = string
  sensitive   = true

  validation {
    # Reject URI/RDS-unsafe characters (#1354) unless the operator explicitly
    # opts out via allow_unsafe_password_chars (for existing installs already
    # running such a password). Safe by default.
    condition     = var.allow_unsafe_password_chars || !can(regex("[/ @\"'+:?#&!=%]", var.keycloak_database_password))
    error_message = "Password cannot contain URI-reserved or RDS-rejected characters: / @ \" ' + : ? # & ! = % or spaces. Set allow_unsafe_password_chars=true to override for an existing install."
  }
}

variable "keycloak_database_min_acu" {
  description = "Minimum Aurora Capacity Units"
  type        = number
  default     = 0.5
}

variable "keycloak_database_max_acu" {
  description = "Maximum Aurora Capacity Units"
  type        = number
  default     = 2
}

variable "keycloak_log_level" {
  description = "Keycloak log level"
  type        = string
  default     = "INFO"
}

#
# MCP Gateway Services - Container Images
# Core services default to pre-built images from public ECR (no build required).
# Override these only if deploying custom-built images from a private ECR.
#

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

variable "keycloak_image_uri" {
  description = <<-EOT
    Container image URI for Keycloak, defaulting to the official non-optimized 26.8.2 image.
    Use a fixed version tag or digest; no custom build or private ECR push is required.
    The task supplies the database and hostname configuration at runtime.
  EOT
  type        = string
  default     = "quay.io/keycloak/keycloak:26.8.2"
}

#
# Demo Servers (disabled by default)
#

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

#
# MCP Gateway Services - Replica Counts
#

variable "currenttime_replicas" {
  description = "Number of replicas for CurrentTime MCP server"
  type        = number
  default     = 1
}

variable "mcpgw_replicas" {
  description = "Number of replicas for MCPGW MCP server"
  type        = number
  default     = 1
}

variable "realserverfaketools_replicas" {
  description = "Number of replicas for RealServerFakeTools MCP server"
  type        = number
  default     = 1
}

variable "flight_booking_agent_replicas" {
  description = "Number of replicas for Flight Booking A2A agent"
  type        = number
  default     = 1
}

variable "travel_assistant_agent_replicas" {
  description = "Number of replicas for Travel Assistant A2A agent"
  type        = number
  default     = 1
}


#
# Embeddings Configuration
#

variable "embeddings_provider" {
  description = "Embeddings provider: 'sentence-transformers' for local models or 'litellm' for API-based models"
  type        = string
  default     = "sentence-transformers"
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


#
# Registration Deduplication Configuration
#
# Advisory checks that surface likely-duplicate entities (servers, agents,
# skills) during registration. Reuses the embeddings model above. The
# /api/<entity>/check-duplicates endpoints are always available; the hint
# flag only governs whether the registration UI pre-flights the check.
# This feature is purely advisory and never blocks registration.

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
    condition     = coalesce(var.dedup_score_threshold, 0) >= 0 && coalesce(var.dedup_score_threshold, 0) <= 1
    error_message = "dedup_score_threshold must be null or between 0.0 and 1.0."
  }
}

variable "dedup_max_suggestions" {
  description = "Cap on the number of advisory suggestions returned per request."
  type        = number
  default     = 3

  validation {
    condition     = var.dedup_max_suggestions >= 1 && var.dedup_max_suggestions <= 10
    error_message = "dedup_max_suggestions must be between 1 and 10."
  }
}


# =============================================================================
# SESSION COOKIE SECURITY CONFIGURATION
# =============================================================================

variable "session_cookie_secure" {
  description = "Enable secure flag on session cookies (HTTPS-only transmission). Set to true in production with HTTPS."
  type        = bool
  default     = true
}

variable "cors_allowed_origins" {
  description = "Comma-separated exact browser origins allowed to make credentialed cross-origin requests to the registry API (e.g. 'https://app.example.com,https://admin.example.com'). The registry's own origin is always trusted. Empty means same-origin only; there is no wildcard fallback."
  type        = string
  default     = ""
}

variable "session_cookie_domain" {
  description = "Domain for session cookies (e.g., '.example.com' for cross-subdomain sharing). Leave empty for single-domain deployments (cookie scoped to exact host only)."
  type        = string
  default     = ""
}

variable "session_cookie_host_prefix" {
  description = "Name the session cookie __Host-<name> (Secure, Path=/, no Domain) so no sibling subdomain can set or overwrite it. Requires session_cookie_secure = true and an empty session_cookie_domain; terraform plan fails otherwise, as do the registry and auth-server at startup. Turning it on signs every user out once."
  type        = bool
  default     = false
}

variable "session_max_age_seconds" {
  description = "Browser session lifetime in seconds. It sets the auth server's session store TTL, the session cookie's Max-Age, and the registry's cookie signature max age, so it must be the same on the registry and the auth server; this module renders the one value into both task definitions. Default 28800 (8 hours)."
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
  description = "Comma-separated CIDRs (or bare IPs) of the trusted proxy hop(s) directly in front of the bundled nginx, used for nginx's set_real_ip_from so the audited client IP is the real end user rather than the load balancer's internal IP AND so the inbound rate-limit zones throttle per real client IP instead of collapsing to one global bucket at the ALB's IP. Leave EMPTY (the default) to auto-populate with this stack's VPC CIDR: ECS is always behind an ALB, so the module defaults set_real_ip_from to the VPC CIDR for you. Set it explicitly only to override (e.g. CloudFront in front of an ALB: list the VPC CIDR AND CloudFront's origin-facing ranges), or to a narrower range. Malformed entries are dropped (fail closed) and a spoofed left-most X-Forwarded-For is always ignored."
  type        = string
  default     = ""
}

variable "bind_host" {
  description = "Network bind address for registry and gateway services. Default '0.0.0.0' (IPv4) works on all hosts. Set to '::' only for IPv6-only deployments (requires net.ipv6.bindv6only=0 on the host)."
  type        = string
  default     = "0.0.0.0"
}

# =============================================================================
# DOCUMENTDB CONFIGURATION (from upstream v1.0.9)
# =============================================================================

variable "documentdb_admin_username" {
  description = "DocumentDB Elastic Cluster admin username"
  type        = string
  sensitive   = true
  default     = "docdbadmin"
}

variable "documentdb_admin_password" {
  description = "DocumentDB Elastic Cluster admin password (minimum 8 characters). Only required when storage_backend is 'documentdb'."
  type        = string
  sensitive   = true
  default     = ""

  validation {
    # Reject URI/RDS-unsafe characters (#1354) unless the operator explicitly
    # opts out via allow_unsafe_password_chars (for existing installs already
    # running such a password). Empty is allowed (only required for documentdb
    # storage backend). Safe by default.
    condition     = var.allow_unsafe_password_chars || var.documentdb_admin_password == "" || !can(regex("[/ @\"'+:?#&!=%]", var.documentdb_admin_password))
    error_message = "Password cannot contain URI-reserved or RDS-rejected characters: / @ \" ' + : ? # & ! = % or spaces. Set allow_unsafe_password_chars=true to override for an existing install."
  }
}

variable "documentdb_shard_capacity" {
  description = "vCPU capacity per shard (2, 4, 8, 16, 32, or 64)"
  type        = number
  default     = 2

  validation {
    condition     = contains([2, 4, 8, 16, 32, 64], var.documentdb_shard_capacity)
    error_message = "Shard capacity must be one of: 2, 4, 8, 16, 32, 64"
  }
}

variable "documentdb_shard_count" {
  description = "Number of shards (1-32). Start with 1, scale as needed."
  type        = number
  default     = 1

  validation {
    condition     = var.documentdb_shard_count >= 1 && var.documentdb_shard_count <= 32
    error_message = "Shard count must be between 1 and 32"
  }
}

variable "documentdb_instance_class" {
  description = "Instance class for DocumentDB cluster instances (e.g., db.t3.medium, db.r5.large)"
  type        = string
  default     = "db.t3.medium"

  validation {
    condition     = can(regex("^db\\.(t3|t4g|r5|r6g)\\.(medium|large|xlarge|2xlarge|4xlarge|8xlarge|12xlarge|16xlarge)$", var.documentdb_instance_class))
    error_message = "Instance class must be a valid DocumentDB instance type (e.g., db.t3.medium, db.r5.large)"
  }
}

variable "documentdb_replica_count" {
  description = "Number of read replica instances (0-15). Start with 0, add replicas for HA."
  type        = number
  default     = 0

  validation {
    condition     = var.documentdb_replica_count >= 0 && var.documentdb_replica_count <= 15
    error_message = "Replica count must be between 0 and 15"
  }
}


# Storage Backend Configuration
variable "storage_backend" {
  description = <<-DESC
    Storage backend selection. Must match the Python-side allowlist in
    registry/core/config.py ALLOWED_STORAGE_BACKENDS (issue #954). Accepted
    values:
      "documentdb"    - Provision AWS DocumentDB cluster in this Terraform
                        state and use SCRAM-SHA-1 auth.
      "mongodb-ce"    - Connect to an externally-provisioned MongoDB CE via
                        mongodb_connection_string / _secret_arn. No AWS
                        DocumentDB provisioned.
      "mongodb"       - Alias for mongodb-ce.
      "mongodb-atlas" - Alias for mongodb-ce (intended for MongoDB Atlas).

    For non-"documentdb" MongoDB backends, mongodb_connection_string or
    mongodb_connection_string_secret_arn must be set. Enforced at
    `terraform plan` time via a precondition on the mcp_gateway module.
  DESC
  type        = string
  default     = "documentdb"

  validation {
    condition = contains(
      ["documentdb", "mongodb-ce", "mongodb", "mongodb-atlas"],
      var.storage_backend,
    )
    error_message = "Storage backend must be one of: documentdb, mongodb-ce, mongodb, mongodb-atlas."
  }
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

# Rate Limiting (issue #295). Application-level, identity/target-aware limits
# enforced at the auth-server /validate hop. Off by default.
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

# PR #947: Optional full MongoDB connection string override. When set, takes
# precedence over the documentdb_* variables above. Use for MongoDB Atlas
# (mongodb+srv://), replica sets, or URI-level tuning not expressible via the
# discrete variables. Prefer mongodb_connection_string_secret_arn when the
# URI contains credentials to avoid storing secrets in Terraform state.
variable "mongodb_connection_string" {
  description = "Optional full MongoDB connection string override (plain text). Takes precedence over documentdb_* variables. Leave empty to use documentdb_* variables."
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

# Runtime UI branding archive: base64 of a .tar.gz of the branding folder
# (manifest.json, theme.css, logos, favicon, .woff2 fonts). The registry
# entrypoint extracts it into /app/branding at startup, so an ECS deployment can
# reskin the UI without a custom image. Not a secret, so it is a plain env
# value. Capped at 48 KiB of base64 text (about 36 KiB of compressed archive):
# ECS limits a whole task definition to 64 KiB, and this value shares that
# budget with every other registry environment variable.
variable "ui_branding_archive_b64" {
  description = "Optional base64-encoded .tar.gz of the UI branding folder, extracted into /app/branding by the registry at startup. Empty (default) keeps the stock branding. At most 49152 characters (48 KiB) so the registry task definition stays under the ECS 64 KiB limit. Produce it with: tar -czf - -C ./branding . | base64 | tr -d '\\n'"
  type        = string
  default     = ""

  validation {
    condition = var.ui_branding_archive_b64 == "" || (
      length(var.ui_branding_archive_b64) <= 49152
      && length(var.ui_branding_archive_b64) % 4 == 0
      && can(regex("^[A-Za-z0-9+/]+={0,2}$", var.ui_branding_archive_b64))
    )
    error_message = "ui_branding_archive_b64 must be empty or single-line standard base64 (A-Z, a-z, 0-9, +, /, up to two trailing =, length a multiple of 4) of at most 49152 characters (48 KiB). Build it with: tar -czf - -C ./branding . | base64 | tr -d '\\n'. If the archive is too large, shrink or drop images and fonts."
  }
}

# =============================================================================
# CLOUDFRONT CONFIGURATION (CloudFront HTTPS Support feature)
# =============================================================================

variable "enable_cloudfront" {
  description = "Enable CloudFront distributions for HTTPS without custom domain. Uses default *.cloudfront.net certificates."
  type        = bool
  default     = false
}

variable "cloudfront_prefix_list_name" {
  description = "Name of the managed prefix list for ALB ingress (e.g., CloudFront origin-facing IPs). Leave empty to disable prefix list rule. Default is AWS CloudFront prefix list."
  type        = string
  default     = "" # Set to "com.amazonaws.global.cloudfront.origin-facing" when enable_cloudfront=true
}

variable "enable_route53_dns" {
  description = "Enable Route53 DNS records and ACM certificates for custom domain. Set to false when using CloudFront-only deployment."
  type        = bool
  default     = true
}

# =============================================================================
# SEARCH QUERY LOGGING
# =============================================================================

variable "search_log_query_text" {
  description = "Debug only: log the raw user search query at INFO in the registry and mcpgw. A query is free text a user typed and can carry PII, so this defaults to false. Both services log a startup warning while it is enabled."
  type        = bool
  default     = false
}

# =============================================================================
# MCP SKILLS EXTENSION (mcpgw)
# =============================================================================

variable "mcpgw_skills_extension_enabled" {
  description = "Serve the MCP Skills extension (SEP-2640) from the AI Registry tools server (mcpgw): skills/list, skills/get, and skill:// resources. Run scripts/backfill-skills-mcp-methods.py and scripts/backfill-skill-mcp-baselines.py before turning it on, and leave it off with REGISTRY_MODE=MCP_SERVERS_ONLY. See docs/skills-over-mcp.md."
  type        = bool
  default     = false
}

# =============================================================================
# SECURITY SCANNING CONFIGURATION
# =============================================================================

variable "security_scan_enabled" {
  description = "Enable security scanning for MCP servers"
  type        = bool
  default     = false
}

variable "security_scan_on_registration" {
  description = "Automatically scan servers when they are registered"
  type        = bool
  default     = false
}

variable "security_block_unsafe_servers" {
  description = "Block (disable) servers that fail security scans"
  type        = bool
  default     = false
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
  description = "Analyzers to use for security scanning (comma-separated: yara, llm, api)"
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
  description = "Entra ID login base URL. Override only for sovereign clouds (e.g. https://login.microsoftonline.us for US Gov). Empty default uses public cloud."
  type        = string
  default     = ""
}

variable "entra_graph_base_url" {
  description = "Microsoft Graph base URL override. Leave empty on standard deployments — auto-inferred from entra_login_base_url. Set only for proxied or air-gapped deployments."
  type        = string
  default     = ""
}

variable "entra_graph_resource_url" {
  description = "Native Microsoft Graph OAuth resource URL. Leave empty for known Entra clouds; set to the official Graph resource for the target cloud when entra_login_base_url uses a custom proxy. This is not the Graph fetch proxy URL."
  type        = string
  default     = ""
}

variable "entra_browser_user_read_enabled" {
  description = "Request Microsoft Graph User.Read on Entra browser login. Default false keeps OIDC-only login; Graph lookup also requires entra_group_recovery_enabled."
  type        = bool
  default     = false
}

variable "entra_group_recovery_enabled" {
  description = "Enable Microsoft Graph recovery for Entra group overage (eligible bearer tokens and browser sessions consented to User.Read)."
  type        = bool
  default     = true
}

variable "entra_group_cache_ttl_seconds" {
  description = "Positive Microsoft Graph group-result cache lifetime in seconds; group removals can remain cached for this interval."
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
# Bring-your-own User Pool: create the User Pool and App Client in the Cognito
# console (or separately), then pass the values below. This module does not
# create the User Pool. AWS_REGION is already injected into both containers and
# is reused as the Cognito region.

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
  description = "Optional comma/space-separated allowlist of Cognito app-client ids that mint machine (client_credentials) access tokens the gateway should accept (COGNITO_M2M_CLIENT_IDS). Default-empty = fail closed."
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
  description = "Okta domain (e.g., dev-12345678.okta.com or your-org.okta.com)"
  type        = string
  default     = ""
}

variable "okta_client_id" {
  description = "Okta Web Application (client) ID"
  type        = string
  default     = ""
}

variable "okta_client_secret" {
  description = "Okta Client Secret"
  type        = string
  default     = ""
  sensitive   = true
}

variable "okta_m2m_client_id" {
  description = "Okta M2M Client ID (for service account operations)"
  type        = string
  default     = ""
}

variable "okta_m2m_client_secret" {
  description = "Okta M2M Client Secret"
  type        = string
  default     = ""
  sensitive   = true
}

variable "okta_api_token" {
  description = "Okta API Token (for IAM management operations)"
  type        = string
  default     = ""
  sensitive   = true
}

variable "okta_auth_server_id" {
  description = "Okta Custom Authorization Server ID (optional - for M2M tokens)"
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
  description = "Auth0 Web Application (client) ID"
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
  description = "Auth0 API Audience (optional - for API access tokens)"
  type        = string
  default     = ""
}

variable "auth0_groups_claim" {
  description = "Auth0 custom claim for group memberships (must be namespaced URI)"
  type        = string
  default     = "https://mcp-gateway/groups"
}

variable "auth0_m2m_client_id" {
  description = "Auth0 M2M Client ID (for IAM Management - user/role administration)"
  type        = string
  default     = ""
}

variable "auth0_m2m_client_secret" {
  description = "Auth0 M2M Client Secret"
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
  description = "Auth0 Management API Token (alternative to M2M credentials)"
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

# =============================================================================
# PINGFEDERATE ADMIN API (registry only)
# =============================================================================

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

# =============================================================================
# REGISTRY STATIC TOKEN AUTH (IdP-independent API access)
# =============================================================================

variable "registry_static_token_auth_enabled" {
  description = "Enable static token auth for Registry API endpoints (/api/*, /v0.1/*). MCP Gateway endpoints still require full IdP authentication."
  type        = bool
  default     = false
}

variable "registry_api_token" {
  description = "Static API key for Registry API. Clients send: Authorization: Bearer <token>. Generate with: python3 -c \"import secrets; print(secrets.token_urlsafe(32))\""
  type        = string
  default     = ""
  sensitive   = true
}

variable "registry_api_keys" {
  description = "JSON string configuring multiple static API keys with per-key group assignments. Example: '{\"monitoring\":{\"key\":\"<token>\",\"groups\":[\"mcp-readonly\"]}}'"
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

  validation {
    condition     = var.mcp_token_default_ttl_hours >= 1
    error_message = "mcp_token_default_ttl_hours must be at least 1"
  }
}

variable "mcp_token_max_ttl_hours" {
  description = "Maximum TTL (hours) a caller may request for a minted MCP token."
  type        = number
  default     = 24

  validation {
    condition     = var.mcp_token_max_ttl_hours >= 1
    error_message = "mcp_token_max_ttl_hours must be at least 1"
  }
}

# =============================================================================
# REGISTRATION WEBHOOK (Issue #742)
# =============================================================================

variable "registration_webhook_url" {
  description = "Webhook URL to POST to on successful registration or deletion. Disabled if empty."
  type        = string
  default     = ""
}

variable "registration_webhook_auth_header" {
  description = "Auth header name for webhook requests (e.g. Authorization, X-API-Key). If Authorization, Bearer is auto-prepended."
  type        = string
  default     = "Authorization"
}

variable "registration_webhook_auth_token" {
  description = "Auth token for webhook requests. Leave empty for unauthenticated webhooks."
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
  description = "Shared secret for HMAC-SHA256 signing of outbound webhook payloads (X-Registry-Signature). Leave empty to disable signing."
  type        = string
  default     = ""
  sensitive   = true
}

variable "registration_enforced_status" {
  description = "When set (e.g. 'draft'), mandates the initial lifecycle status for new asset registrations; mismatched registrations fail with 4xx. Empty = default 'active'."
  type        = string
  default     = ""
}

# =============================================================================
# AGENT BATCH API (Issue #956)
# =============================================================================

variable "batch_worker_enabled" {
  description = "Enable the in-process agent batch worker loop. v1 single-worker constraint: exactly one task should set this to true."
  type        = bool
  default     = true
}

variable "batch_max_operations_per_job" {
  description = "Maximum number of items allowed in a single agent batch submission."
  type        = number
  default     = 1000
}

variable "batch_max_concurrent_jobs_per_user" {
  description = "Maximum number of active (queued or running) batch jobs per submitter."
  type        = number
  default     = 3
}

variable "batch_job_retention_days" {
  description = "Retention window for agent batch jobs in MongoDB (TTL index on updated_at)."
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

# =============================================================================
# CALLER-SUPPLIED ASSET ID (Issue #1276)
# =============================================================================

variable "allow_caller_supplied_asset_id" {
  description = "Allow callers to supply their own asset id on the public server/agent/skill registration routes. Fail-closed: OFF by default (supplied id rejected, ids auto-generate). Federation is not affected. Default: false."
  type        = bool
  default     = false
}

# =============================================================================
# SKILL.MD FRONTMATTER VALIDATION
# =============================================================================

variable "search_exact_term_first_enabled" {
  description = "List search results whose name, path, tags or metadata contain a hyphenated or dotted query term (for example ABCASD-S1) as a whole word before other results. Set false to restore the previous ranking exactly. Default: true."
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

variable "skill_frontmatter_validation_enabled" {
  description = "Reject a skill registration (or a URL-changing update) with 400 when the SKILL.md frontmatter name differs from its folder or the registry name, the description is empty, or the MCP Skills extension could not list it. OFF by default. Default: false."
  type        = bool
  default     = false
}

variable "skill_update_refetch_enabled" {
  description = "Allow a skill update with accept_new_content=true to fetch the skill's files again at an unchanged URL, record them as the new baseline and clear drift; the content is withheld until a scan of those bytes passes. false makes such a request fail with 400. Default: true."
  type        = bool
  default     = true
}

# =============================================================================
# REGISTRATION GATE / ADMISSION CONTROL (Issue #809)
# =============================================================================

variable "registration_gate_enabled" {
  description = "Enable the registration gate (admission control). When enabled, an external endpoint must approve registrations and updates before they are persisted. Default: false."
  type        = bool
  default     = false
}

variable "registration_gate_url" {
  description = "URL of the registration gate endpoint. Must be set when gate is enabled."
  type        = string
  default     = ""
}

variable "registration_gate_auth_type" {
  description = "Auth type for the gate endpoint: none, api_key, or bearer. Default: none."
  type        = string
  default     = "none"
}

variable "registration_gate_auth_credential" {
  description = "Auth credential for the gate endpoint (used with api_key or bearer auth types)."
  type        = string
  default     = ""
  sensitive   = true
}

variable "registration_gate_auth_header_name" {
  description = "Header name when auth_type=api_key. Default: X-Api-Key."
  type        = string
  default     = "X-Api-Key"
}

variable "registration_gate_timeout_seconds" {
  description = "HTTP timeout per gate request attempt in seconds. Default: 5."
  type        = number
  default     = 5
}

variable "registration_gate_max_retries" {
  description = "Number of retries after the first gate attempt. Uses exponential backoff. Default: 2."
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

# =============================================================================
# M2M DIRECT CLIENT REGISTRATION (Issue #851)
# =============================================================================

variable "m2m_direct_registration_enabled" {
  description = "Enable the admin API at /api/iam/m2m-clients that writes M2M client_ids and groups directly to the idp_m2m_clients collection without an IdP Admin API token. Default: true."
  type        = bool
  default     = true
}

# =============================================================================
# FEDERATION CONFIGURATION (Peer-to-Peer Registry Sync)
# =============================================================================

variable "registry_id" {
  description = "Unique identifier for this registry instance in federation. Used to identify the source of synced items."
  type        = string
  default     = ""
}

variable "federation_static_token_auth_enabled" {
  description = "Enable static token auth for Federation API endpoints (/api/federation/*, /api/peers/*). When enabled, peer registries can authenticate using FEDERATION_STATIC_TOKEN."
  type        = bool
  default     = false
}

variable "federation_static_token" {
  description = "Static token for Federation API access. Peer registries use this as Bearer token. Generate with: python3 -c \"import secrets; print(secrets.token_urlsafe(32))\""
  type        = string
  default     = ""
  sensitive   = true
}

variable "federation_encryption_key" {
  description = "Fernet encryption key for storing federation tokens in MongoDB. Required on importing registry. Generate with: python3 -c \"from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())\""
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
    Registry federation. Leave empty (the default) to disable cross-account
    access: the sts:AssumeRole grant is omitted entirely and only same-account
    federation works. Fail-closed: an unset list grants no cross-account trust.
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
# AUDIT LOGGING CONFIGURATION
# =============================================================================

variable "audit_log_enabled" {
  description = "Enable audit logging for all API and MCP requests. Logs are stored in DocumentDB with automatic TTL-based retention."
  type        = bool
  default     = true
}

variable "audit_log_ttl_days" {
  description = "Audit log retention period in days. Logs older than this are automatically deleted via DocumentDB TTL index. Common values: 7 (dev), 30 (standard), 90 (compliance)."
  type        = number
  default     = 7

  validation {
    condition     = var.audit_log_ttl_days >= 1 && var.audit_log_ttl_days <= 365
    error_message = "Audit log TTL must be between 1 and 365 days"
  }
}

variable "audit_log_require_durable" {
  description = "Require a durable audit sink (fail closed). When true (default), the registry refuses to start if audit logging is enabled but no durable store (MongoDB/DocumentDB) is available, instead of silently degrading to non-durable JSON log lines that can be lost on restart and are not queryable for forensics. Set to false only in environments where a non-durable audit trail is acceptable."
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
  description = "Days to retain centralized application logs (TTL index). Common values: 1 (dev), 3 (staging), 7 (production)."
  type        = number
  default     = 1

  validation {
    condition     = var.app_log_centralized_ttl_days >= 1 && var.app_log_centralized_ttl_days <= 365
    error_message = "Application log TTL must be between 1 and 365 days"
  }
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
  description = "Directory where service log files are written. Defaults to /var/log/containers/ai-registry when empty. Must be an absolute path; '..' segments are rejected by the backend (issue #987). ECS tasks write to task-ephemeral storage, so this is mainly a code-path toggle on ECS."
  type        = string
  default     = ""

  validation {
    condition     = var.app_log_dir == "" || (startswith(var.app_log_dir, "/") && !strcontains(var.app_log_dir, ".."))
    error_message = "app_log_dir must be empty (use default) or an absolute path without '..' segments"
  }
}

variable "app_log_file_format" {
  description = "On-disk format for service .log files: 'json' (default, JSON Lines per docs/logging-standard.md) or 'text' (legacy comma-separated). Console/stdout format is unaffected (issue #987)."
  type        = string
  default     = "json"

  validation {
    condition     = contains(["json", "text"], var.app_log_file_format)
    error_message = "app_log_file_format must be one of: 'json', 'text'"
  }
}

variable "app_log_console_format" {
  description = "STDOUT/console format: 'json' (default, structured JSON Lines, same schema as app_log_file_format=json) or 'text' (human-readable comma-separated). JSON is the default since log agents / sidecars typically scrape container stdout."
  type        = string
  default     = "json"

  validation {
    condition     = contains(["json", "text"], var.app_log_console_format)
    error_message = "app_log_console_format must be one of: 'json', 'text'"
  }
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
  description = "Upper bound on a tools/list upstream response body (in bytes) that the auth-server proxy hop will buffer for filtering. Responses exceeding this return HTTP 413. Default 2097152 (2 MiB); raise only for servers with unusually large tool catalogs."
  type        = number
  default     = 2097152

  validation {
    condition     = var.mcp_proxy_max_body_bytes >= 1024
    error_message = "mcp_proxy_max_body_bytes must be at least 1024"
  }
}

variable "propagate_trace_context_to_backends" {
  description = "Send the gateway's W3C trace context on requests the auth server proxies to a backend (MCP servers, and skills, agents and custom entities on the generic proxy), so a backend that exports spans appears under the gateway's trace. Off by default: a trace id tells a third-party backend that the call exists in your tracing system. Calls the registry makes by itself (health checks, tool discovery, fetches) never send trace context. No effect without a tracer provider. Default false."
  type        = bool
  default     = false
}

variable "mcp_proxy_timeout" {
  description = "Timeout (seconds) for the auth-server proxy hop's upstream MCP request. Raise for servers with long-running tools. Default 30. Values above 60 also require raising proxy_read_timeout on the generated /mcp-proxy/ nginx blocks (they inherit nginx's 60s default)."
  type        = number
  default     = 30

  validation {
    condition     = var.mcp_proxy_timeout >= 1
    error_message = "mcp_proxy_timeout must be at least 1"
  }
}

variable "tool_filter_audit_log_level" {
  description = "Log level for tool-pruning audit lines during the launch window. Valid values: DEBUG, INFO, WARNING. Default INFO during launch; flip to DEBUG after two quiet weeks in production."
  type        = string
  default     = "INFO"

  validation {
    condition     = contains(["DEBUG", "INFO", "WARNING"], var.tool_filter_audit_log_level)
    error_message = "tool_filter_audit_log_level must be one of: DEBUG, INFO, WARNING"
  }
}

variable "internal_token_ttl_seconds" {
  description = "Lifetime (seconds) of the /validate-minted /mcp-proxy internal token; the replay-window cap. Minimum 5. Default 30."
  type        = number
  default     = 30

  validation {
    condition     = var.internal_token_ttl_seconds >= 5
    error_message = "internal_token_ttl_seconds must be at least 5"
  }
}

variable "internal_token_leeway_seconds" {
  description = "Clock-skew leeway (seconds) on the /mcp-proxy internal token exp/iat checks. Default 5."
  type        = number
  default     = 5

  validation {
    condition     = var.internal_token_leeway_seconds >= 0
    error_message = "internal_token_leeway_seconds must be non-negative"
  }
}

# =============================================================================
# CUSTOM ENTITY TYPES (admin-defined, schema-driven catalog types)
# =============================================================================

variable "custom_entity_types_enabled" {
  description = "Main switch for the custom-entity-types feature (dynamic tabs + endpoints). Off by default = no behavior change for existing deployments. When enabled, a registry-admin can define new catalog entity types at runtime."
  type        = bool
  default     = false
}

variable "custom_type_cache_ttl_seconds" {
  description = "TTL (seconds) for the in-process custom-type descriptor cache used by the config tab list and default search scope. Lower for faster cross-replica convergence under bursty admin writes."
  type        = number
  default     = 60

  validation {
    condition     = var.custom_type_cache_ttl_seconds > 0
    error_message = "custom_type_cache_ttl_seconds must be greater than 0"
  }
}

variable "max_custom_records_per_type" {
  description = "Soft cap on records per custom type (0 = unlimited). When non-zero, record creation is rejected with HTTP 409 once a type reaches the cap. Best-effort (concurrent creates may overshoot slightly); guards against runaway imports hitting the embedding-collection scaling ceiling."
  type        = number
  default     = 1000

  validation {
    condition     = var.max_custom_records_per_type >= 0
    error_message = "max_custom_records_per_type must be 0 (unlimited) or a positive integer"
  }
}

variable "max_custom_types" {
  description = "Cap on the number of custom entity types an admin can define (0 = unlimited). When non-zero, type creation is rejected with HTTP 409 once the limit is reached. Each type carries its own embedding collection, so this guards against unbounded type creation."
  type        = number
  default     = 50

  validation {
    condition     = var.max_custom_types >= 0
    error_message = "max_custom_types must be 0 (unlimited) or a positive integer"
  }
}

# =============================================================================
# UPDATE CHECK (admin "newer release available" banner)
# =============================================================================

variable "update_check_enabled" {
  description = "Enable background polling of the GitHub Releases API to surface newer registry versions in an admin-only banner. Fail-silent and air-gap safe. Set false for air-gapped deployments or to silence the banner."
  type        = bool
  default     = true
}

variable "update_check_interval_hours" {
  description = "Polling interval in hours for the update-check background task."
  type        = number
  default     = 24

  validation {
    condition     = var.update_check_interval_hours >= 1
    error_message = "update_check_interval_hours must be 1 or greater"
  }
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
# DEPLOYMENT MODE CONFIGURATION
# =============================================================================

variable "deployment_mode" {
  description = <<-EOT
    Controls how the registry integrates with the gateway/nginx.
    - "with-gateway" (default): Full integration with nginx reverse proxy.
      Nginx config is regenerated when servers are registered/deleted.
      Frontend shows gateway authentication instructions.
    - "registry-only": Registry operates as catalog/discovery service only.
      Nginx config is NOT updated on server changes.
      Frontend shows direct connection mode (proxy_pass_url).
      Use when registry is separate from gateway infrastructure.
  EOT
  type        = string
  default     = "with-gateway"

  validation {
    condition     = contains(["with-gateway", "registry-only"], var.deployment_mode)
    error_message = "deployment_mode must be either 'with-gateway' or 'registry-only'"
  }
}

variable "registry_mode" {
  description = <<-EOT
    Controls which features are enabled (informational - for UI feature flags).
    This setting affects the /api/config response which the frontend can use
    to show/hide navigation elements. Currently informational only - all APIs remain active.
    - "full" (default): All features enabled (mcp_servers, agents, skills, federation)
    - "skills-only": Only skills feature flag enabled
    - "mcp-servers-only": Only MCP server feature flag enabled
    - "agents-only": Only A2A agent feature flag enabled
    Note: with-gateway + skills-only is invalid and auto-corrects to registry-only + skills-only
  EOT
  type        = string
  default     = "full"

  validation {
    condition     = contains(["full", "skills-only", "mcp-servers-only", "agents-only"], var.registry_mode)
    error_message = "registry_mode must be one of: 'full', 'skills-only', 'mcp-servers-only', 'agents-only'"
  }
}

variable "a2a_reverse_proxy_enabled" {
  description = "Enable A2A agent reverse-proxy generation (opt-in; default off). When true, each enabled A2A agent gets nginx location blocks proxying its card + JSON-RPC through the gateway for centralized auth and metrics."
  type        = bool
  default     = false
}

variable "ssrf_allowed_hosts" {
  description = "Comma-separated hostnames (or literal IPs) that may resolve to private addresses and still be accepted by the SSRF guard for MCP-server proxy_pass_url / A2A-agent URLs. Applied in the registry (registration, health check) and the auth-server (MCP proxy hop, generic proxy), so both make the same decision. The cloud metadata endpoint is never permitted."
  type        = string
  default     = ""
}

variable "ssrf_allowed_cidrs" {
  description = "Comma-separated CIDR ranges the SSRF guard accepts for MCP-server / A2A-agent upstreams even though they are private. A listed range also admits the reserved IPv4 addresses it contains (e.g. Istio ServiceEntry VIPs in 240.240.0.0/16), in the registry, the auth-server generic proxy and mcpgw. Cloud metadata/credential, link-local, unspecified and multicast addresses are never permitted."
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
  description = <<-EOT
    Marks this as one of our own internal/workshop deployments (not a community
    install). Telemetry label only (issue #1216); does not change access control.
  EOT
  type        = bool
  default     = false
}

variable "internal_deployment_type" {
  description = <<-EOT
    Classification of an internal deployment: none, dev, workshop, or other.
    Telemetry label only (issue #1216). Forced to "none" when
    internal_only_deployment is false; defaults to "dev" when
    internal_only_deployment is true and left unset.
  EOT
  type        = string
  default     = "none"

  validation {
    condition     = contains(["none", "dev", "workshop", "other"], var.internal_deployment_type)
    error_message = "internal_deployment_type must be one of: 'none', 'dev', 'workshop', 'other'"
  }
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
  description = <<-EOT
    Override for the UI title shown in the header, login, and logout pages.
    When unset (empty string), the title defaults based on deployment_mode:
    - with-gateway  -> "AI Gateway & Registry"
    - registry-only -> "AI Registry"
    Set this to brand the deployment with your organization's product name
    (e.g., "Acme AI Portal").
  EOT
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
  description = "Container image URI for Grafana. Defaults to the stock public Grafana OSS image; provisioning (AMP datasource + dashboards) is applied at runtime by the grafana-config sidecar, so no custom-built image is required. Override with a custom image if desired."
  type        = string
  default     = "grafana/grafana:12.4.3"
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

# =============================================================================
# TELEMETRY CONFIGURATION (Issue #559)
# =============================================================================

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
  description = "Override the cloud auto-detection cascade (issue #1120). Allowed: aws, azure, gcp, on_premises, other. Leave empty to let the cascade run. When set, telemetry reports cloud_detection_method=explicit."
  type        = string
  default     = ""

  validation {
    condition     = var.mcp_cloud_provider == "" || contains(["aws", "azure", "gcp", "on_premises", "other"], var.mcp_cloud_provider)
    error_message = "mcp_cloud_provider must be one of: aws, azure, gcp, on_premises, other (or empty for auto-detection)."
  }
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
  description = "GitHub Personal Access Token for private repo SKILL.md access. Generate at https://github.com/settings/tokens with 'repo' scope."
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
  description = "GitHub App private key (PEM format). Newlines should be encoded as literal \\n."
  type        = string
  default     = ""
  sensitive   = true
}

variable "github_extra_hosts" {
  description = "Comma-separated extra GitHub hosts for enterprise instances (e.g. github.mycompany.com,raw.github.mycompany.com)."
  type        = string
  default     = ""
}

variable "github_api_base_url" {
  description = "GitHub API base URL. For GitHub Enterprise Server use https://<hostname>/api/v3."
  type        = string
  default     = "https://api.github.com"
}

# =============================================================================
# WAF CONFIGURATION (Issue #603 Security Hardening)
# =============================================================================

variable "enable_waf" {
  description = "Enable WAFv2 Web ACLs for ALBs (AWS managed rule sets + WAF-level rate rules) as optional defense-in-depth. NOT required for per-client-IP rate limiting: the container nginx already rate-limits the auth-validation fan-out per real client IP (trusted_real_ip_cidrs defaults to the VPC CIDR, so nginx's realip module rewrites the limit key from the ALB IP to the real client out of the box). Defaults to false as a cost decision (WAFv2 has a per-Web-ACL and per-request cost and requires wafv2:* IAM permissions); set to true for an extra managed-rules layer (see terraform/aws-ecs/README.md)."
  type        = bool
  default     = false
}

# =============================================================================
# EXTRA ENVIRONMENT VARIABLES (Issue #1000)
# =============================================================================

variable "mcp_advertised_scopes" {
  description = <<-EOT
    Space-separated override for the `scopes_supported` array in the gateway's
    /.well-known/oauth-protected-resource document. Default
    ("profile email offline_access") is the safe set of OIDC scopes that all
    major IdPs ship with. Set to "" to fall back to the registry's scope config.
    Passed through to the mcp_gateway module.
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
    Passed through to the mcp_gateway module.
  EOT
  type        = bool
  default     = false
}

variable "ide_oauth_client_id" {
  description = <<-EOT
    Pre-registered PUBLIC OAuth client_id that IDEs (Cursor, Claude Code, Codex)
    use to start the gateway login flow. When set, a server's Connect config
    advertises this client_id and omits the static gateway token. Empty (default)
    keeps the static-token Connect config. Public, NOT a secret. Passed through
    to the mcp_gateway module.
  EOT
  type        = string
  default     = ""
}

variable "ide_oauth_callback_port" {
  description = <<-EOT
    Fixed loopback callback port the IDE uses for the OAuth login redirect.
    Needed for IdPs that match the redirect_uri literally including the port
    (Okta, Entra, Cognito). 0 (default) lets the IDE pick a port, correct for
    Keycloak. Passed through to the mcp_gateway module.
  EOT
  type        = number
  default     = 0
}

variable "ide_connect_scope" {
  description = <<-EOT
    Optional install scope for the Claude Code Connect snippet: local, project,
    or user. When set, the generated `claude mcp add` command emits
    `--scope <value>`. Empty (default) omits the flag. Display-only; passed
    through to the mcp_gateway module.
  EOT
  type        = string
  default     = ""
}

variable "registry_extra_env" {
  description = "Extra environment variables for the registry service. List of objects with 'name' and 'value' fields. AWS_EC2_METADATA_DISABLED is Terraform-managed and cannot be overridden. Reserved names (listed in charts/registry/reserved-env-names.txt) should not be overridden here — use their canonical Terraform variable instead. For secrets, prefer AWS Secrets Manager ARNs wired into the task definition's secrets block (see mongodb_connection_string_secret_arn as a reference pattern)."
  type        = list(object({ name = string, value = string }))
  default     = []
  sensitive   = true

  validation {
    condition = alltrue([
      for entry in var.registry_extra_env : (
        upper(trimspace(entry.name)) != "AWS_EC2_METADATA_DISABLED"
        && !contains([
          "GATEWAY_GENERIC_PROXY_ENABLED",
          "GATEWAY_CANONICAL_NAMESPACE_ENABLED",
          "GATEWAY_PROXY_ALLOW_PRIVATE_TARGETS",
          "GATEWAY_GENERIC_CLIENT_MAX_BODY_SIZE",
          "GATEWAY_PROXY_PREFIX",
          "GATEWAY_GENERIC_STREAM_READ_TIMEOUT_SECONDS",
          "SEARCH_LOG_QUERY_TEXT",
          "SSRF_ALLOWED_CIDRS",
          "SESSION_MAX_AGE_SECONDS",
        ], upper(trimspace(entry.name)))
      )
    ])
    error_message = "registry_extra_env must not override Terraform-managed variables (AWS_EC2_METADATA_DISABLED, the canonical gateway_* generic-proxy variables, SEARCH_LOG_QUERY_TEXT, SSRF_ALLOWED_CIDRS, or SESSION_MAX_AGE_SECONDS; use the matching Terraform variable instead, so the registry and auth-server keep the same session lifetime)."
  }

  # Forward-proxy egress: NO_PROXY must exclude the cloud credential endpoints.
  # Mirrors the startup check in registry/utils/url_guard.py and the Helm chart
  # guard, so a bad combination fails at plan time instead of as a crash-looping
  # task. Setting HTTP_PROXY re-points every proxy-aware SDK in the task, so the
  # AWS SDK would send IAM credential requests to the forward proxy, over plain
  # HTTP and from the proxy's own network position. AWS_EC2_METADATA_DISABLED is
  # NOT a substitute: botocore applies it only to 169.254.169.254, not to the
  # ECS task-credential endpoint. Issue #1832.
  #
  # Exact per-entry comparison, not a substring test: "169.254.170.2" occurs
  # inside "169.254.170.23", so a substring check would pass a config the task
  # then refuses to start with.
  validation {
    condition = (
      !var.egress_forward_proxy_enabled
      || anytrue([
        for entry in var.registry_extra_env : (
          upper(trimspace(entry.name)) == "NO_PROXY"
          && (
            contains([for s in split(",", entry.value) : trimspace(s)], "*")
            || length(setsubtract(
              toset(["169.254.169.254", "169.254.170.2", "169.254.170.23"]),
              toset([for s in split(",", entry.value) : trimspace(s)])
            )) == 0
          )
        )
      ])
    )
    error_message = "egress_forward_proxy_enabled is true, so registry_extra_env must contain a NO_PROXY entry excluding 169.254.169.254, 169.254.170.2 and 169.254.170.23 (or '*'). Without it the AWS SDK would send IAM credential requests to the forward proxy in cleartext, and the task refuses to start. AWS_EC2_METADATA_DISABLED=true is not sufficient. See docs/forward-proxy-egress.md."
  }
}

variable "auth_server_extra_env" {
  description = "Extra environment variables for the auth-server service. AWS_EC2_METADATA_DISABLED is Terraform-managed and cannot be overridden. For secrets, prefer AWS Secrets Manager ARNs wired into the task definition's secrets block."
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
        "SESSION_MAX_AGE_SECONDS",
      ], upper(trimspace(entry.name)))
    ])
    error_message = "auth_server_extra_env must not override Terraform-managed generic-proxy, metadata-hardening, SSRF allowlist (SSRF_ALLOWED_HOSTS, SSRF_ALLOWED_CIDRS, GATEWAY_PROXY_ALLOW_PRIVATE_TARGETS), or session-lifetime (SESSION_MAX_AGE_SECONDS) variables; use the canonical variables instead."
  }

  # Forward-proxy egress: NO_PROXY must exclude the cloud credential endpoints.
  # Mirrors the startup check in registry/utils/url_guard.py and the Helm chart
  # guard, so a bad combination fails at plan time instead of as a crash-looping
  # task. Setting HTTP_PROXY re-points every proxy-aware SDK in the task, so the
  # AWS SDK would send IAM credential requests to the forward proxy, over plain
  # HTTP and from the proxy's own network position. AWS_EC2_METADATA_DISABLED is
  # NOT a substitute: botocore applies it only to 169.254.169.254, not to the
  # ECS task-credential endpoint. Issue #1832.
  #
  # Exact per-entry comparison, not a substring test: "169.254.170.2" occurs
  # inside "169.254.170.23", so a substring check would pass a config the task
  # then refuses to start with.
  validation {
    condition = (
      !var.egress_forward_proxy_enabled
      || anytrue([
        for entry in var.auth_server_extra_env : (
          upper(trimspace(entry.name)) == "NO_PROXY"
          && (
            contains([for s in split(",", entry.value) : trimspace(s)], "*")
            || length(setsubtract(
              toset(["169.254.169.254", "169.254.170.2", "169.254.170.23"]),
              toset([for s in split(",", entry.value) : trimspace(s)])
            )) == 0
          )
        )
      ])
    )
    error_message = "egress_forward_proxy_enabled is true, so auth_server_extra_env must contain a NO_PROXY entry excluding 169.254.169.254, 169.254.170.2 and 169.254.170.23 (or '*'). Without it the AWS SDK would send IAM credential requests to the forward proxy in cleartext, and the task refuses to start. AWS_EC2_METADATA_DISABLED=true is not sufficient. See docs/forward-proxy-egress.md."
  }
}

variable "mcpgw_extra_env" {
  description = "Extra environment variables for the mcpgw service. List of objects with 'name' and 'value' fields. Reserved names (listed in charts/mcpgw/reserved-env-names.txt) should not be overridden here — use their canonical Terraform variable instead. For secrets, prefer AWS Secrets Manager ARNs wired into the task definition's secrets block."
  type        = list(object({ name = string, value = string }))
  default     = []
  sensitive   = true

  validation {
    condition = alltrue([
      for entry in var.mcpgw_extra_env : (
        !contains(["SEARCH_LOG_QUERY_TEXT", "SSRF_ALLOWED_CIDRS", "MCPGW_SKILLS_EXTENSION_ENABLED"], upper(trimspace(entry.name)))
      )
    ])
    error_message = "mcpgw_extra_env must not override Terraform-managed variables (SEARCH_LOG_QUERY_TEXT, SSRF_ALLOWED_CIDRS, MCPGW_SKILLS_EXTENSION_ENABLED; use the search_log_query_text / ssrf_allowed_cidrs / mcpgw_skills_extension_enabled variables instead)."
  }
}

variable "autoscaling_min_capacity" {
  description = "Minimum number of ECS tasks for the registry service (autoscaling floor). Set to 2+ for production workloads with concurrent search traffic."
  type        = number
  default     = 2
}

variable "autoscaling_max_capacity" {
  description = "Maximum number of ECS tasks for the registry service (autoscaling ceiling). The service scales up to this count under sustained CPU/memory pressure."
  type        = number
  default     = 4
}

variable "autoscaling_target_cpu" {
  description = "Target CPU utilization percentage for autoscaling. Scale-up triggers when average CPU exceeds this threshold."
  type        = number
  default     = 70
}

variable "autoscaling_target_memory" {
  description = "Target memory utilization percentage for autoscaling. Scale-up triggers when average memory exceeds this threshold."
  type        = number
  default     = 80
}

# ---------------------------------------------------------------------------
# Per-user egress credential vault (third-party OBO support).
# secrets-manager backend on ECS (openbao is the EKS/Helm path).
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
  description = "URL the auth-server uses to reach the registry's dedicated internal egress-token vend listener. Served on a separate nginx port (8091) that the ALB never fronts; reached task-to-task via Service Connect (registry:8091), gated by the auth-server->registry security-group rule."
  type        = string
  default     = "http://registry:8091"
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
  description = "nginx proxy_read_timeout (seconds) for generic-proxy routes whose entity has proxy_streaming=true (SSE / token streams, e.g. an LLM proxied as a custom type). Only affects streaming routes."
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
    error_message = "openapi_mcp_extra_env must not override Terraform-managed variables (the OPENAPI_MCP_* container settings, HOST, PORT, BUILD_VERSION, the SSRF guard variables, or the forward-proxy variables, which come from registry_extra_env)."
  }
}
