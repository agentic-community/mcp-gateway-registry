# MCP Gateway Registry - AWS ECS Infrastructure

Production-grade infrastructure for the MCP Gateway Registry using AWS ECS Fargate, Aurora Serverless, and Keycloak authentication.

[![Infrastructure](https://img.shields.io/badge/infrastructure-terraform-purple)](https://www.terraform.io/)
[![AWS ECS](https://img.shields.io/badge/compute-ECS%20Fargate-orange)](https://aws.amazon.com/ecs/)
[![Database](https://img.shields.io/badge/database-Aurora%20Serverless%20v2-blue)](https://aws.amazon.com/rds/aurora/)

## Table of Contents

- [Architecture](#architecture)
- [Deployment Modes](#deployment-modes)
- [Quick Start](#quick-start)
- [Post-Deployment](#post-deployment)
- [Operations and Maintenance](#operations-and-maintenance)
- [Troubleshooting](#troubleshooting)
- [Cost Optimization](#cost-optimization)
- [Security](#security-considerations)

## Architecture

![Architecture Diagram](img/architecture-ecs.png)

### Network Architecture

The infrastructure is deployed within a dedicated VPC spanning two availability zones for redundancy. User traffic enters through Route 53 DNS resolution, directing requests to either the Main ALB (for Registry and Auth Server) or the Keycloak ALB (for identity management). AWS Certificate Manager provisions and manages SSL/TLS certificates for secure HTTPS communication.

### Application Load Balancers

**Main ALB (Internet-Facing)**
- Deployed in public subnets across both availability zones
- Routes traffic to Registry and Auth Server tasks
- SSL termination with ACM certificates
- Health checks to ensure task availability
- Target groups with dynamic port mapping

**Keycloak ALB (Private Subnets)***
- Internal load balancer for Keycloak services
- Isolated from direct internet access
- Dedicated SSL certificate for Keycloak domain
- Health check endpoint monitoring

*Currently deployed in public subnets for initial setup and management. Will be updated soon to use internal ALB with a bastion host in the VPC for secure Keycloak admin console access from within the VPC for management purposes.

### ECS Cluster and Services

The infrastructure runs on an ECS cluster with Fargate launch type, eliminating server management. Three primary service types run as containerized tasks:

**Registry Tasks** provide the core MCP server registry and discovery service. An auto-scaling group manages task count based on CPU and memory utilization, with tasks deployed across both availability zones for redundancy. The registry retrieves secrets from AWS Secrets Manager for secure credential management, writes logs to CloudWatch Logs for centralized monitoring, and stores server metadata in DocumentDB for persistent, distributed access with native vector search capabilities.

**Auth Server Tasks** handle OAuth2/OIDC authentication and authorization for the entire platform. These tasks manage user sessions and token validation, integrate with Keycloak for identity federation, and auto-scale based on demand. User data and session information is stored in Aurora PostgreSQL Serverless for reliable, scalable persistence.

**Keycloak Tasks** serve as the identity and access management layer, providing user authentication, single sign-on (SSO), and an admin console for user management. Keycloak connects to Aurora PostgreSQL for data persistence, providing reliable session management and user credential storage.

### Data Layer

**Amazon Aurora PostgreSQL Serverless v2** provides a fully managed, auto-scaling database with capacity ranging from 0.5 to 2 ACUs based on workload demands. The database stores user credentials, session data, and application state with automatic backups and point-in-time recovery capabilities. Deployed in a multi-AZ configuration for redundancy, Aurora uses RDS Proxy for efficient connection pooling and management across ECS tasks.

**Amazon DocumentDB** (MongoDB-compatible) serves as the primary data store for the MCP Gateway Registry. DocumentDB provides distributed, scalable storage for server metadata, agent registrations, scopes, and security scan results. With native HNSW vector search support, DocumentDB enables sub-100ms semantic queries for server and agent discovery. The cluster automatically scales storage and replicates data across multiple availability zones for redundancy and durability.

### Observability

**Amazon Managed Prometheus (AMP) + Grafana** provides an optional metrics pipeline when `enable_observability = true`. A metrics-service container with an AWS Distro for OpenTelemetry (ADOT) sidecar scrapes application metrics and remote-writes them to an AMP workspace. Grafana OSS (pinned to v12.3.1) is deployed as an ECS service with pre-provisioned AMP datasource and dashboards, accessible at `https://<your-domain>/grafana/`. Anonymous access is disabled by default; login requires the admin password configured via `grafana_admin_password` in `terraform.tfvars`. The `aps:*` IAM permission is required for the deploying role when this feature is enabled.

**CloudWatch Logs** provides centralized logging for all ECS tasks with separate log groups created for each service to organize and isolate log streams. Log retention policies automatically expire old logs after a configurable period, and the logs integrate with CloudWatch Alarms to trigger alerts based on specific patterns or error rates found in the log data.

**CloudWatch Alarms** continuously monitor key infrastructure and application metrics including CPU and memory utilization across all ECS tasks, database connection counts and pool exhaustion, and HTTP error rates from the load balancers. When alarm thresholds are breached, notifications are sent through Amazon SNS to configured endpoints such as email, SMS, or other automated incident response systems.

**AWS Secrets Manager** provides secure storage and lifecycle management for sensitive credentials including Keycloak admin passwords, database connection strings, and API keys. ECS tasks retrieve these secrets at runtime as environment variables, eliminating the need to hardcode credentials in container images or configuration files. Secrets Manager supports automatic rotation of credentials on a scheduled basis to enhance security posture.

---

## Deployment Modes

MCP Gateway supports three deployment modes. Choose based on your requirements:

| Mode | Best For | Custom Domain Required? | Configuration (in `terraform.tfvars`) |
|------|----------|------------------------|---------------------------------------|
| **CloudFront Only** | Workshops, demos, evaluations, quick setup | No | `enable_cloudfront=true`, `enable_route53_dns=false` |
| **Custom Domain** | Production with brand consistency | Yes (Route53) | `enable_cloudfront=false`, `enable_route53_dns=true` |
| **CloudFront + Custom Domain** | Production with CDN benefits | Yes (Route53) | `enable_cloudfront=true`, `enable_route53_dns=true` |

### Recommended Deployment Path

**Mode 1: CloudFront Only (Easiest - No Custom Domain Required):**
- No custom domain or Route53 hosted zone required
- Get HTTPS URLs immediately (`https://d1234abcd.cloudfront.net`)
- Perfect for workshops, demos, evaluations, or any deployment where custom DNS isn't available
- Simply set `enable_cloudfront = true` and `enable_route53_dns = false`

**Mode 2: Custom Domain Only:**
- Custom branded URLs without CloudFront
- Direct ALB access with ACM certificates
- Simpler architecture if CDN isn't needed
- Set `enable_cloudfront = false` and `enable_route53_dns = true`

**Mode 3: CloudFront + Custom Domain (Production Recommended):**
- Custom branded URLs (`https://registry.us-east-1.yourdomain.com`)
- CloudFront CDN for global edge caching and DDoS protection
- Requires a Route53 hosted zone for your domain
- Set `enable_cloudfront = true` and `enable_route53_dns = true`

For detailed configuration and troubleshooting, see [Deployment Modes Guide](../../docs/deployment-modes.md).

---

## Quick Start

**Total Time:** ~60-90 minutes for first deployment

> **IMPORTANT:** We recommend running this deployment from an EC2 instance with an IAM instance profile attached (preferably with `AdministratorAccess` policy). This eliminates credential management complexity and ensures all AWS CLI commands work seamlessly. For more restrictive IAM permissions, see [IAM Permissions](#iam-permissions).
>
> While these instructions should work on macOS or other development environments, you will need to have AWS credentials configured via `aws configure` or an AWS profile.

> **Prefer a coding assistant?** These same steps are codified as a skill you can run conversationally through your favorite coding assistant (e.g. Claude Code) — it walks you through prerequisites, configuration, the apply, and post-deployment. See the [`terraform-setup` skill](https://github.com/agentic-community/mcp-gateway-registry/blob/main/.claude/skills/terraform-setup/SKILL.md). Following this README by hand works exactly the same.

> **Pre-built images vs. building your own — you do NOT need to build anything to use this out of the box.** By default the stack pulls **pre-built public images** with no build step:
> - registry / auth-server / mcpgw → `public.ecr.aws/p3v1o3c6/...`
> - Keycloak uses `quay.io/keycloak/keycloak:26.8.2` (public).
> - Grafana → the stock public Grafana image (provisioned at runtime)
>
> You only need `make build-push` (and Docker) if you want to run your **own** modified images. If you just want to use the solution as-is, skip building entirely and the defaults below pick up the public images. See [Using Custom Images](#using-custom-images) for the build path.

### Step 1: Prerequisites

#### Step 1.1: Domain Configuration

You need a domain with a Route53 hosted zone for SSL certificates and DNS routing. The domain can be registered with **any registrar** (GoDaddy, Namecheap, Google Domains, Cloudflare, etc.) - you just need to create a hosted zone in Route53 and point your domain's nameservers to Route53.

**Option A: Domain registered with Route53**

If you register your domain directly through Route53, a hosted zone is created automatically.

```bash
# Go to Route53 console > Registered domains > Register domain
# The hosted zone will be created automatically
```

**Option B: Domain registered with another provider (GoDaddy, Namecheap, Cloudflare, etc.)**

If your domain is registered elsewhere, create a hosted zone in Route53 and update your registrar's nameservers:

```bash
# 1. Create hosted zone in Route53
aws route53 create-hosted-zone \
  --name your.domain \
  --caller-reference $(date +%s)

# 2. Get the nameservers assigned by Route53
aws route53 list-hosted-zones --query 'HostedZones[?Name==`your.domain.`]'

# The output will show the hosted zone ID. Get the nameservers:
aws route53 get-hosted-zone --id <HOSTED_ZONE_ID> --query 'DelegationSet.NameServers'

# Example output:
# [
#     "ns-1234.awsdns-12.org",
#     "ns-567.awsdns-34.com",
#     "ns-890.awsdns-56.co.uk",
#     "ns-123.awsdns-78.net"
# ]

# 3. Update nameservers at your domain registrar:
#    - GoDaddy: My Products > DNS > Nameservers > Change > Enter my own nameservers
#    - Namecheap: Domain List > Manage > Nameservers > Custom DNS
#    - Cloudflare: DNS > Records > (remove from Cloudflare, use external nameservers)
#    - Google Domains: DNS > Custom name servers
#
#    Enter all 4 Route53 nameservers from step 2

# 4. Wait for DNS propagation (can take up to 48 hours, usually 15-30 minutes)
dig NS your.domain
```

When `use_regional_domains = true` (default), subdomains are automatically created based on region:
- Keycloak: `kc.{region}.{base_domain}` (e.g., `kc.us-east-1.your.domain`)
- Registry: `registry.{region}.{base_domain}` (e.g., `registry.us-east-1.your.domain`)

#### Step 1.2: Install Prerequisites

| Tool | Minimum Version | Installation |
|------|----------------|--------------|
| Terraform | >= 1.5.0 | [terraform.io/downloads](https://www.terraform.io/downloads) |
| AWS CLI | >= 2.0 | [docs.aws.amazon.com/cli](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html) |
| Docker | >= 20.10 | [docs.docker.com/engine/install](https://docs.docker.com/engine/install/) |
| Docker Buildx | Latest | See below |
| Session Manager Plugin | Latest | See below |
| uv | Latest | [astral.sh/uv](https://docs.astral.sh/uv/getting-started/installation/) |
| Python | >= 3.12 | Via uv or [python.org](https://www.python.org/downloads/) |

**Install Docker Buildx (Ubuntu/Debian):**

```bash
sudo apt-get update && sudo apt-get install -y docker-buildx-plugin
docker buildx version
```

**Install AWS Session Manager Plugin (Ubuntu/Debian):**

```bash
curl "https://s3.amazonaws.com/session-manager-downloads/plugin/latest/ubuntu_64bit/session-manager-plugin.deb" -o "/tmp/session-manager-plugin.deb"
sudo dpkg -i /tmp/session-manager-plugin.deb
session-manager-plugin --version
```

**Install uv (Python Package Manager):**

```bash
# Ubuntu/Debian (on macOS: brew install uv)
sudo apt-get install -y pipx
pipx install uv==0.13.5
pipx ensurepath
export PATH="$HOME/.local/bin:$PATH"
uv --version
```

**Install Terraform (Ubuntu/Debian):**

```bash
wget -O- https://apt.releases.hashicorp.com/gpg | sudo gpg --dearmor -o /usr/share/keyrings/hashicorp-archive-keyring.gpg
echo "deb [signed-by=/usr/share/keyrings/hashicorp-archive-keyring.gpg] https://apt.releases.hashicorp.com $(lsb_release -cs) main" | sudo tee /etc/apt/sources.list.d/hashicorp.list
sudo apt update && sudo apt install terraform
terraform version
```

**Setup Python environment:**

```bash
cd mcp-gateway-registry
uv sync
source .venv/bin/activate
aws --version
```

**Configure AWS CLI:**

```bash
aws configure
# AWS Access Key ID: YOUR_ACCESS_KEY
# AWS Secret Access Key: YOUR_SECRET_KEY
# Default region: us-east-1
# Default output format: json

# Verify credentials
aws sts get-caller-identity
```

### Step 2: Configure terraform.tfvars

```bash
cd terraform/aws-ecs
cp terraform.tfvars.example terraform.tfvars
```

**Edit the following parameters in `terraform.tfvars`:**

**Common Parameters (Required for ALL modes):**

| Parameter | Description |
|-----------|-------------|
| `aws_region` | AWS region for deployment. Must support Amazon DocumentDB when `storage_backend = "documentdb"` (the default) |
| `ingress_cidr_blocks` | IP addresses allowed to access the registry/ALB (your IP `/32`). Always include the machine you deploy from |
| `keycloak_admin_password` | Keycloak admin password (min 12 chars) |
| `keycloak_database_password` | Database password (min 12 chars) |
| `registry_name` | Human-readable registry name. **Required** — the registry rejects an empty value and crash-loops |
| `registry_organization_name` | Organization that operates this registry. **Required** — same as above |
| `documentdb_admin_username` / `documentdb_admin_password` | DocumentDB admin credentials. **Required when `storage_backend = "documentdb"` (the default).** Password min 8 chars |
| `session_cookie_secure` | Set to `true` for HTTPS (all modes except development) |
| `session_max_age_seconds` | Browser session lifetime in seconds (default `28800`, 8 hours). Sets the session store TTL, the cookie Max-Age and the registry's signature check; rendered into both the registry and auth-server task definitions so they always match. Must be a positive whole number |
| `cors_allowed_origins` | Comma-separated exact browser origins allowed to make credentialed cross-origin API requests. Registry's own origin is always trusted; empty means same-origin only (no wildcard fallback) |
| `grafana_admin_password` | Grafana admin password (required when `enable_observability = true`) |

**Mode-Specific Parameters:**

| Mode | Required Parameters |
|------|---------------------|
| **Mode 1: CloudFront Only** | `enable_cloudfront = true`<br>`enable_route53_dns = false`<br>`session_cookie_domain = ""` |
| **Mode 2: Custom Domain** | `enable_cloudfront = false`<br>`enable_route53_dns = true`<br>`base_domain = "your.domain"`<br>`session_cookie_domain = ".your.domain"` |
| **Mode 3: CloudFront + Custom Domain** | `enable_cloudfront = true`<br>`enable_route53_dns = true`<br>`base_domain = "your.domain"`<br>`session_cookie_domain = ".your.domain"` |

**Note:** For Mode 1 (CloudFront Only), `base_domain` is not required since URLs use `*.cloudfront.net`.

**Helper commands to get your configuration values:**

These commands have been tested on EC2 Ubuntu. If you are on a different development environment, you may need to edit the file manually if these commands don't work for you.

```bash
# Get your public IP address
curl -s ifconfig.me

# Get your AWS account ID
aws sts get-caller-identity --query Account --output text

# Get your AWS region
echo $AWS_REGION
```

**Configure ingress_cidr_blocks:**

```bash
# Get your IP address
MY_IP=$(curl -s ifconfig.me)
echo "Your IP: ${MY_IP}/32"
```

If you are running this from an EC2 instance, you may also want to run `curl -s ifconfig.me` on your laptop so you can access the registry from both the EC2 instance and your laptop.

**Warning:** Setting `ingress_cidr_blocks` to `["0.0.0.0/0"]` opens access to anyone on the internet. While authentication (username/password) is still required, this is not recommended for production environments.

#### Keycloak ALB path routing

Terraform uses the same provider precedence as `AUTH_PROVIDER`: PingFederate,
Auth0, Okta, Entra, Cognito, then Keycloak when a Keycloak domain is available.
CloudFront-only mode supplies that domain from its distribution.
When another provider wins, Terraform omits the Keycloak ALB, target group,
listeners, routing rules, public security groups, CloudFront distribution,
DNS records, certificates and WAF association. It also omits the Keycloak ECS
task, service and autoscaling resources. Keycloak URL outputs become `null`.
The gateway receives `KEYCLOAK_ENABLED=false` and empty Keycloak URLs.
Terraform ignores `keycloak_admin_cidr_blocks` when Keycloak is inactive.

`post-deployment-setup.sh` reads the `auth_provider` output. Other providers skip
Keycloak DNS, ECS and endpoint checks, initialization and credential loading.
Registry checks, scopes initialization and service restarts still run.
`--skip-keycloak` skips only initialization when Keycloak is selected.
Older output files require a Keycloak URL to identify a Keycloak deployment.

Provider changes retain the Aurora database, RDS proxy, KMS keys, ECR repository,
credential resources and internal security groups at their existing addresses.
The empty Keycloak ECS cluster, IAM roles and log groups also remain.
Keep supplying the existing database and admin passwords: Terraform still
manages those resources, and the retained database still incurs charges.
Delete retained resources only through a separate, reviewed data-retirement plan.

The configuration includes `moved` blocks for resources that now use `[0]`.
Active Keycloak deployments keep their resource identity on upgrade.
Switching providers removes the unused edge and running Keycloak service.

Run the mocked routing plans with Terraform 1.11 or newer:

```bash
terraform init -backend=false
terraform test -filter=tests/keycloak_provider_routing.tftest.hcl -filter=tests/gateway_provider_routing.tftest.hcl
```

The Keycloak ALB forwards `/realms/mcp-gateway`, `/realms/mcp-gateway/*`,
`/resources/*` and `/` for any source its security groups admit. Admin paths
(`/admin`, `/admin/*`, `/realms/master`, `/realms/master/*`) also require an
approved source IP in direct-ALB mode. All other paths return 404.

`keycloak_admin_cidr_blocks` defaults to `null`, which uses `ingress_cidr_blocks`.
Set it to your operator networks to restrict the admin console, Admin REST API
and master-realm token endpoint:

```hcl
keycloak_admin_cidr_blocks = ["203.0.113.10/32"]
```

The HTTPS security group admits the union of ordinary ingress and admin CIDRs.
Include the machine that runs the setup and user-management scripts. Terraform
adds NAT gateway egress IPs for the registry's own admin calls. With an existing
VPC, supply those addresses through `existing_nat_public_ips`.

CloudFront hides the client IP from the ALB. In CloudFront modes, admin paths have
no source-IP condition, and Terraform rejects an admin list that differs from
`ingress_cidr_blocks`. Each admin rule accepts up to three CIDRs. Terraform
rejects lists that would exceed the default 100-rule listener quota.

Use the dedicated Keycloak URL for administration. Do not expose admin or
master-realm routes through the registry gateway.

#### Optional: Use an Existing VPC

By default, this deployment creates a new VPC, public subnets, private subnets, NAT gateways, and VPC endpoints. To deploy into a VPC that is already managed by your organization, set `use_existing_vpc = true` and provide the VPC and subnet IDs.

```hcl
use_existing_vpc = true
existing_vpc_id  = "vpc-0123456789abcdef0"

existing_public_subnet_ids = [
  "subnet-0123456789abcdef0",
  "subnet-0123456789abcdef1",
]

existing_private_subnet_ids = [
  "subnet-0123456789abcdef2",
  "subnet-0123456789abcdef3",
]
```

When `create_vpc_endpoints = true`, also provide the private route table IDs so Terraform can attach the S3 gateway endpoint:

```hcl
existing_private_route_table_ids = [
  "rtb-0123456789abcdef0",
  "rtb-0123456789abcdef1",
]
```

Set `create_vpc_endpoints = false` when the existing VPC already provides the required AWS service access through centrally managed endpoints, NAT, firewall, or proxy routing.

`existing_nat_public_ips` is optional. Add the public egress IPs that private ECS tasks use when they call the Keycloak public ALB URL through a NAT gateway, firewall, or proxy. This is only needed when Keycloak ALB ingress is restricted and those egress IPs are not already included in `ingress_cidr_blocks` or managed elsewhere.

**Example terraform.tfvars for Mode 1 (CloudFront Only - Easiest):**

```hcl
# AWS Region (must support Amazon DocumentDB - the default storage backend)
aws_region = "us-east-1"

# Deployment Mode: CloudFront Only (no custom domain required)
enable_cloudfront  = true
enable_route53_dns = false

# IP addresses allowed to access the registry (include the machine you deploy from)
ingress_cidr_blocks = [
  "203.0.113.10/32",   # Your EC2 instance IP
  "198.51.100.25/32",  # Your laptop IP
]

# Keycloak credentials (CHANGE THESE, min 12 chars)
keycloak_admin_password    = "YourSecurePassword123!"
keycloak_database_password = "YourDBPassword456!"

# Registry identity (REQUIRED - the registry rejects empty values and crash-loops)
registry_name              = "MCP Gateway Registry"
registry_organization_name = "ACME Inc."

# Storage backend (default is "documentdb"). The DocumentDB admin credentials are
# REQUIRED when storage_backend = "documentdb". Password min 8 chars.
storage_backend           = "documentdb"
documentdb_admin_username = "docdbadmin"
documentdb_admin_password = "YourDocDBPassword789!"

# Session cookie configuration
session_cookie_secure = true   # Always true for HTTPS
session_cookie_domain = ""     # Empty for CloudFront mode

# CORS allowlist for credentialed cross-origin API requests.
# The registry's own origin is always trusted; set this only when a separate
# browser origin must call the API. Empty = same-origin only (no wildcard).
# cors_allowed_origins = "https://app.example.com,https://admin.example.com"

# WAFv2 Web ACLs on the ALBs (AWS managed rule sets + WAF-level rate rules) as
# optional defense-in-depth. OFF by default as a cost decision (WAFv2 carries a
# per-Web-ACL and per-request cost and needs wafv2:* IAM permissions). It is NOT
# required for per-client-IP rate limiting: the container nginx already rate-limits
# the auth-validation fan-out per real client IP out of the box — trusted_real_ip_cidrs
# defaults to this stack's VPC CIDR, so nginx's realip module rewrites the rate-limit
# key from the ALB's IP to the real client. Turn WAF on for an extra managed-rules
# layer on internet-facing deployments.
# enable_waf = true

# Container images: NOTHING to set here for a standard deployment. Core services
# default to pre-built PUBLIC ECR images (public.ecr.aws/p3v1o3c6/...), Keycloak to
# quay.io/keycloak/keycloak:26.8.2, and Grafana to the stock public image. Only set the
# *_image_uri variables if you built your own images (see "Using Custom Images").

# Observability (optional): Amazon Managed Prometheus + ADOT sidecars + Grafana.
# Uses the stock public Grafana image, provisioned at runtime - no build required.
# enable_observability   = true
# grafana_admin_password = "YOUR-STRONG-RANDOM-PASSWORD"  # required when observability is on
#   Generate with: python3 -c "import secrets; print(secrets.token_urlsafe(24))"
```

**Example terraform.tfvars for Mode 2 or 3 (Custom Domain):**

```hcl
# For Mode 2 (Custom Domain Only):
enable_cloudfront  = false
enable_route53_dns = true

# For Mode 3 (CloudFront + Custom Domain):
# enable_cloudfront  = true
# enable_route53_dns = true

# Required for custom domain modes
base_domain           = "your.domain"
session_cookie_domain = ".your.domain"

# ... plus all common parameters from Mode 1 example above
```

### Step 3: Deploy Infrastructure (~20 min)

**CloudFront Only mode (Mode 1) — a single apply is sufficient.** The ACM
certificate resources only exist when `enable_route53_dns = true`, so there is
nothing to pre-create:

```bash
terraform init -upgrade
terraform apply
```

**Custom Domain modes (Mode 2 / Mode 3) only:** first-time deploys are two-stage
because of ACM/DNS validation dependencies — create the certificates first, then
the rest:

```bash
terraform init -upgrade

# Stage 1: Create SSL certificates first (custom-domain modes only)
terraform apply \
  -target=aws_acm_certificate.keycloak \
  -target=aws_acm_certificate.registry \
  -target=aws_acm_certificate_validation.keycloak \
  -target=aws_acm_certificate_validation.registry

# Stage 2: Deploy all remaining infrastructure
terraform apply
```

### Step 4: Post-Deployment Setup

See [Post-Deployment](#post-deployment) section for:
- Initializing Keycloak
- Running scopes initialization
- Restarting ECS tasks
- Accessing the Web UI

---

## Using Custom Images

**You do not need to build anything to use the solution out of the box.** By default:
- registry, auth-server, mcpgw → pre-built images from `public.ecr.aws/p3v1o3c6/`
- Keycloak uses `quay.io/keycloak/keycloak:26.8.2` without an optimized custom build.
- Grafana (when `enable_observability = true`) → the stock public Grafana image, provisioned at runtime by a sidecar

Keycloak retains Aurora MySQL (`KC_DB=mysql`). The task sets `KC_HOSTNAME` to the
public HTTPS URL and `KC_HOSTNAME_BACKCHANNEL_DYNAMIC=false`, so discovery and
tokens use that canonical URL. Registry, auth-server and A2A agents receive it as
`KEYCLOAK_EXTERNAL_URL`. The task uses `KC_BOOTSTRAP_ADMIN_USERNAME` and
`KC_BOOTSTRAP_ADMIN_PASSWORD` for initial administrator creation, and `KC_LOG_LEVEL`
for logging.

The build path below is **only** for when you want to run your **own** modified images (e.g. local code changes). To deploy your own custom-built images instead:

1. Build and push images to your private ECR:
   ```bash
   export AWS_REGION=us-east-1
   make build-push
   ```

2. Point the stack at the images you just pushed:
   ```bash
   ./scripts/resolve-ecr-image-tags.sh
   ```
   The script finds the newest version tag that `make build-push` wrote in each of your ECR repositories and writes the image URIs to `terraform/aws-ecs/ecr-images.auto.tfvars`. Terraform loads that file after `terraform.tfvars`, so you do not edit any image URI by hand, and `.gitignore` already keeps it out of git. Add `--dry-run` to print the file without writing it. A repository that does not exist, or whose newest image has no version tag, is skipped, and that variable keeps its `terraform.tfvars` value.

3. Run `terraform apply`.

Each task definition names an exact version tag, so a new push changes the plan and `terraform apply` rolls it out to every service at once. Do not point the image variables at `:latest`: Terraform sees no change when `latest` moves, so nothing redeploys, and `openapi_mcp_image_uri` refuses `:latest` outright. After every later `make build-push`, run the script and `terraform apply` again.

### Deploying Demo Servers

The demo MCP servers (currenttime, realserverfaketools) and A2A agents (flight-booking, travel-assistant)
are disabled by default. To deploy them:

```hcl
enable_demo_servers              = true
currenttime_image_uri            = "YOUR_ACCOUNT_ID.dkr.ecr.us-east-1.amazonaws.com/mcp-gateway-currenttime:latest"
realserverfaketools_image_uri    = "YOUR_ACCOUNT_ID.dkr.ecr.us-east-1.amazonaws.com/mcp-gateway-realserverfaketools:latest"
flight_booking_agent_image_uri   = "YOUR_ACCOUNT_ID.dkr.ecr.us-east-1.amazonaws.com/mcp-gateway-flight-booking-agent:latest"
travel_assistant_agent_image_uri = "YOUR_ACCOUNT_ID.dkr.ecr.us-east-1.amazonaws.com/mcp-gateway-travel-assistant-agent:latest"
```

These images are not available on public ECR and must be built from source with `make build-push`.

---

## Important Notes

- **Cost Warning:** This infrastructure incurs AWS charges (~$110-250/month). See [Cost Optimization](#cost-optimization) for details.
- **Deployment Time:** First deployment takes 15-20 minutes (RDS provisioning is the slowest part).
- **Region Considerations:** All resources (ECR images, infrastructure) must be in the same AWS region.
- **State Management:** Terraform state is stored locally by default. For production, use S3 backend (see [Security](#security-considerations)).

## Post-Deployment

Critical steps to complete **after** `terraform apply` finishes successfully.

### Step 1: Automated Post-Deployment Setup (Recommended)

The automated setup script handles all post-deployment tasks in sequence:

```bash
cd terraform/aws-ecs

# Set required environment variables
export AWS_REGION=us-east-1
export INITIAL_ADMIN_PASSWORD="YourSecureRealmAdminPassword"  # Password for 'admin' user in mcp-gateway realm

# Run the automated post-deployment setup
./scripts/post-deployment-setup.sh
```

**What the script does:**
1. Saves terraform outputs to JSON file
2. Validates all required resources were created
3. Waits for DNS propagation (up to 10 minutes)
4. Verifies ECS services are running and healthy
5. Initializes Keycloak (realm, clients, users, groups, scopes)
6. Initializes DocumentDB collections, indexes, and MCP scopes
7. Restarts registry and auth services to pick up new configuration
8. Verifies all endpoints are responding

**Expected output:**
```
==========================================
MCP Gateway Post-Deployment Setup
==========================================

Step 1: Saving Terraform Outputs
[SUCCESS] Terraform outputs saved

Step 2: Validating Terraform Outputs
[SUCCESS] Found: vpc_id = vpc-xxx
[SUCCESS] Found: ecs_cluster_name = mcp-gateway-ecs-cluster
[SUCCESS] Found: keycloak_url = https://kc.us-east-1.YOUR.DOMAIN
...

Step 3: Waiting for DNS Propagation
[SUCCESS] DNS resolved: kc.us-east-1.YOUR.DOMAIN
[SUCCESS] DNS resolved: registry.us-east-1.YOUR.DOMAIN

Step 4: Verifying ECS Services
[SUCCESS] mcp-gateway-v2-registry: 2/2 running
[SUCCESS] mcp-gateway-v2-auth: 2/2 running
[SUCCESS] keycloak-service: 2/2 running

Step 5: Initializing Keycloak
[SUCCESS] Keycloak initialized successfully!

Step 6: Initializing DocumentDB
[SUCCESS] DocumentDB collections and scopes initialized!

Step 7: Restarting Registry and Auth Services
[SUCCESS] All services restarted successfully!

Step 8: Verifying Application Endpoints
[SUCCESS] Registry Health: HTTP 200
[SUCCESS] Keycloak Admin: HTTP 200

==========================================
Post-Deployment Setup Summary
==========================================
Total Steps: 8
Passed:      8
Failed:      0
Skipped:     0

Post-deployment setup completed successfully!
```

### Step 2: Access Web UI and Register Example Servers/Agents

First, extract URLs from your terraform outputs:

```bash
# Load URLs from terraform outputs
OUTPUTS_FILE="scripts/terraform-outputs.json"
if [[ ! -f "$OUTPUTS_FILE" ]]; then
    echo "Run ./scripts/save-terraform-outputs.sh first"
    exit 1
fi

# Extract URLs (registry_url is null in CloudFront Only mode - fall back to the CloudFront URL)
REGISTRY_URL=$(jq -r '.registry_url.value // .cloudfront_mcp_gateway_url.value // .mcp_gateway_url.value // empty' "$OUTPUTS_FILE")
KEYCLOAK_URL=$(jq -r '.keycloak_url.value' "$OUTPUTS_FILE")
KEYCLOAK_ADMIN_URL=$(jq -r '.keycloak_admin_console.value' "$OUTPUTS_FILE")

echo "Registry URL: $REGISTRY_URL"
echo "Keycloak URL: $KEYCLOAK_URL"
echo "Keycloak Admin Console: $KEYCLOAK_ADMIN_URL"
```

**Open the Registry UI in your browser:**

```bash
# Open using the extracted URL
open "$REGISTRY_URL"
```

You should see the login page. Login with the admin credentials for the **mcp-gateway** realm:
- **Username**: `admin`
- **Password**: The password you set via `INITIAL_ADMIN_PASSWORD` environment variable when running init-keycloak.sh

**Important Password Distinction**:
- **Realm Admin Password** (`INITIAL_ADMIN_PASSWORD`): Used to log into the MCP Gateway Registry
- **Keycloak Master Admin Password** (`keycloak_admin_password` from terraform.tfvars): Used to access the Keycloak admin console

![MCP Gateway Registry First Login](img/MCP-Gateway-Registry-first-login.png)

After successful login, you'll see the empty Registry dashboard showing 0 servers and 0 agents.

**Access Keycloak Admin Console:**

```bash
# Open Keycloak admin console
open "$KEYCLOAK_ADMIN_URL"
```

**Register Example MCP Servers:**

Now let's register some example MCP servers using the CLI tool:

```bash
cd ../../mcp-gateway-registry

# Load URLs from terraform outputs (both REGISTRY_URL and KEYCLOAK_URL are required).
# In CloudFront Only mode registry_url is null, so fall back to the CloudFront URL.
OUTPUTS_FILE="terraform/aws-ecs/scripts/terraform-outputs.json"
export REGISTRY_URL=$(jq -r '.registry_url.value // .cloudfront_mcp_gateway_url.value // .mcp_gateway_url.value // empty' "$OUTPUTS_FILE")
export KEYCLOAK_URL=$(jq -r '.keycloak_url.value // empty' "$OUTPUTS_FILE")

echo "Registry URL: $REGISTRY_URL"
echo "Keycloak URL: $KEYCLOAK_URL"

# NOTE: The "AI Registry tools" server (registry-management tools, served by mcpgw)
# is AUTO-REGISTERED at registry startup and appears automatically - no action
# needed. (Opt out with DISABLE_AI_REGISTRY_TOOLS_SERVER=true.)

# Register a simple example MCP server - Cloudflare Documentation:
uv run python api/registry_management.py register \
  --config cli/examples/cloudflare-docs-server-config.json

# ...or the AWS Knowledge Base example:
uv run python api/registry_management.py register \
  --config cli/examples/aws-kb-server.json

# More examples are available in cli/examples/ (e.g. context7-server-config.json,
# currenttime.json) - register any of them the same way.
```

**Register Example A2A Agents:**

```bash
# Register Flight Booking Agent
uv run python api/registry_management.py agent-register \
  --config cli/examples/flight_booking_agent_card.json

# Register Travel Assistant Agent
uv run python api/registry_management.py agent-register \
  --config cli/examples/travel_assistant_agent_card.json
```

**Verify Registration:**

Refresh the browser and you should now see:
- The auto-registered **AI Registry tools** server (always present), plus whichever example servers you registered above (e.g. Cloudflare Docs and/or AWS Knowledge Base)
- The 2 A2A agents if you registered them (Flight Booking Agent, Travel Assistant Agent)

You can also verify via CLI:

```bash
# List all registered servers
uv run python api/registry_management.py list

# List all registered agents
uv run python api/registry_management.py agent-list
```

### Step 3: Review Logs (Verify No Errors)

```bash
cd terraform/aws-ecs

# Check for errors across all services (last 10 minutes)
./scripts/view-cloudwatch-logs.sh --minutes 10 --filter "ERROR|FATAL|Exception"

# If errors found, view full context for specific service
./scripts/view-cloudwatch-logs.sh --component registry --minutes 30
./scripts/view-cloudwatch-logs.sh --component keycloak --minutes 30
./scripts/view-cloudwatch-logs.sh --component auth-server --minutes 30

# Common startup errors to ignore:
# - "Waiting for database..." (normal during RDS startup)
# - "Connection refused" in first 2-3 minutes (normal)
# - "Health check failed" during task startup (normal)

# Real errors to investigate:
# - "Authentication failed"
# - "Database connection pool exhausted"
# - "Out of memory"
# - "Permission denied"
```

### Step 4: Test Complete Workflow

**Deployment Complete!** Your MCP Gateway Registry is now fully operational with example servers and agents registered.

You can now:
- Browse servers and agents in the Web UI
- Use the "Get JWT Token" button in the UI to generate M2M tokens for API access
- Test MCP server connections through the gateway
- Explore semantic search for servers and agents
- Manage server/agent permissions and groups via Keycloak

For advanced usage, see the [Operations and Maintenance](#operations-and-maintenance) section below.

### DocumentDB Backend Setup

The MCP Gateway Registry uses **DocumentDB** (MongoDB-compatible) for production storage backend.

**DocumentDB provides:**
- Multi-instance deployments (horizontal scaling)
- High concurrent read/write operations
- Distributed storage with automatic replication
- ACID transactions and strong consistency

**Selecting the storage backend (`storage_backend`):**

The storage backend is controlled by the `storage_backend` variable in `terraform.tfvars` (default: `documentdb`). DocumentDB resources are only provisioned when this is set to `documentdb`:

| `storage_backend` | Behavior |
|-------------------|----------|
| `documentdb` (default) | Provisions an Amazon DocumentDB cluster in this Terraform state. **DocumentDB is not available in every region** — verify your `aws_region` supports it before deploying. |
| `file` | JSON files only. No DocumentDB provisioned. Single-task, not horizontally scalable; intended for local/dev use. |
| `mongodb-ce` / `mongodb` / `mongodb-atlas` | Connect to an externally-provisioned MongoDB you already own. No DocumentDB provisioned. Requires `mongodb_connection_string` or `mongodb_connection_string_secret_arn`. |

**DocumentDB Setup:**

When `storage_backend = "documentdb"` (the default), the DocumentDB cluster is automatically provisioned by Terraform. To initialize the database with indexes and scopes:

```bash
# 1. Run the DocumentDB initialization script
./terraform/aws-ecs/scripts/run-documentdb-init.sh

# This creates:
# - All required collections (servers, agents, scopes, embeddings, audit_events)
# - Database indexes for optimal query performance
# - TTL index on audit_events for automatic log expiration (default 7 days)
# - Initial scope configurations from auth_server/scopes.yml

# 2. Verify initialization completed successfully
aws logs tail /ecs/mcp-gateway-v2-registry --since 5m --region us-east-1 | grep "Loaded from repository"
```

**For Entra ID Deployments:**

When using Microsoft Entra ID as the authentication provider (`entra_enabled = true` in terraform.tfvars), you must specify the Entra ID Group Object ID for admin bootstrapping:

```bash
# Run with Entra ID Group Object ID for admin scopes
./terraform/aws-ecs/scripts/run-documentdb-init.sh --entra-group-id "your-entra-group-object-id"

# Example with actual Group Object ID:
./terraform/aws-ecs/scripts/run-documentdb-init.sh --entra-group-id "a1b2c3d4-e5f6-7890-abcd-ef1234567890"
```

To find your Entra ID Group Object ID:
1. Go to Azure Portal > Microsoft Entra ID > Groups
2. Select your admin group (e.g., "mcp-gateway-admins")
3. Copy the "Object ID" from the Overview page

**Loading Scopes into DocumentDB:**

```bash
# Load a scope configuration file
./terraform/aws-ecs/scripts/run-documentdb-cli.sh load-scopes cli/examples/currenttime-users.json

# Or use the Python script directly (if DocumentDB credentials are in env)
uv run python scripts/load-scopes.py --scopes-file cli/examples/currenttime-users.json
```

**Managing DocumentDB:**

```bash
# Interactive DocumentDB CLI
./terraform/aws-ecs/scripts/run-documentdb-cli.sh

# List all scopes
./terraform/aws-ecs/scripts/run-documentdb-cli.sh list-scopes

# View a specific scope
./terraform/aws-ecs/scripts/run-documentdb-cli.sh get-scope currenttime-users4
```

**Important Notes:**
- Auth-server queries DocumentDB directly on every request for real-time scope validation
- No cache refresh needed - scope changes are immediately effective
- DocumentDB credentials are managed via AWS Secrets Manager
- TLS is enabled by default with automatic CA bundle download
- Both auth-server and registry connect to the same DocumentDB cluster

See [terraform/aws-ecs/scripts/README-DOCUMENTDB-CLI.md](terraform/aws-ecs/scripts/README-DOCUMENTDB-CLI.md) for detailed DocumentDB CLI documentation.

## User and Group Management

After deployment, the system is bootstrapped with **minimal configuration**:
- **`registry-admins`** group - Administrative group with full registry access
- **Admin user** - Initial administrator account
- **Admin scopes** - `registry-admins` scope mapped to the admin group

**All additional groups, users, and M2M service accounts must be created manually.**

### Bootstrap Differences by Provider

| Provider | Bootstrap Process |
|----------|-------------------|
| **Keycloak** | Automatic - `init-keycloak.sh` creates realm, clients, admin user, and `registry-admins` group |
| **Entra ID** | Manual - `registry-admins` group must be created in Azure Portal, Group Object ID passed to `run-documentdb-init.sh --entra-group-id` |

### Creating Groups

Groups control access to MCP servers. Create a group definition JSON file:

```json
{
  "scope_name": "public-mcp-users",
  "description": "Users with access to public MCP servers",
  "servers": [
    {"server_name": "currenttime", "tools": ["*"], "access_level": "execute"}
  ],
  "create_in_idp": true
}
```

Import the group:

```bash
uv run python api/registry_management.py \
  --token-file api/.token \
  --registry-url https://registry.us-east-1.example.com \
  import-group --file my-group.json
```

### Creating Human Users

Human users can log in via the web UI:

```bash
uv run python api/registry_management.py \
  --token-file api/.token \
  --registry-url https://registry.us-east-1.example.com \
  user-create-human \
  --username jsmith \
  --email jsmith@example.com \
  --first-name John \
  --last-name Smith \
  --groups public-mcp-users \
  --password "SecurePassword123!"
```

### Creating M2M Service Accounts

M2M accounts are used for AI agents and automated systems:

```bash
uv run python api/registry_management.py \
  --token-file api/.token \
  --registry-url https://registry.us-east-1.example.com \
  user-create-m2m \
  --name my-ai-agent \
  --groups public-mcp-users \
  --description "AI coding assistant"
```

**Save the client secret immediately - it cannot be retrieved later.**

### Generating JWT Tokens

**For Human Users:**
1. Log in to the registry web UI
2. Click the **"Get JWT Token"** button in the top-left sidebar
3. Copy and use the generated token

**For M2M Accounts:**

Create an agent config file (`.oauth-tokens/agent-my-ai-agent.json`):

```json
{
  "client_id": "my-ai-agent",
  "client_secret": "your-client-secret",
  "keycloak_url": "https://kc.us-east-1.example.com",
  "keycloak_realm": "mcp-gateway",
  "auth_provider": "keycloak"
}
```

Generate the token:

```bash
# For Keycloak
./credentials-provider/generate_creds.sh -a keycloak -k https://kc.us-east-1.example.com

# For Entra ID
./credentials-provider/generate_creds.sh -a entra -i .oauth-tokens/entra-identities.json
```

Use the generated token:

```bash
uv run python api/registry_management.py \
  --token-file .oauth-tokens/agent-my-ai-agent-token.json \
  --registry-url https://registry.us-east-1.example.com \
  list
```

For detailed user management documentation, see [docs/auth-mgmt.md](../../docs/auth-mgmt.md).

## Operations and Maintenance

See [OPERATIONS.md](OPERATIONS.md) for detailed operations and maintenance documentation, including:
- Accessing ECS tasks via SSH
- Viewing CloudWatch logs
- Container build and deployment
- Updating running services
- Rolling back deployments

### Infrastructure upgrades and repeat plans

The `CreatedAt` tag uses one timestamp stored in Terraform state for this deployment.
Existing deployments set it when they first apply `time_static.created`.
This value records when Terraform initialized the shared tag, not when each AWS resource was created.

The first upgrade creates `time_static.created`, updates the affected tags, and replaces `time_sleep.wait_for_bucket_policy` to add its bucket trigger.
If `null_resource.dual_ingress_warning` already exists, its trigger change also causes a one-time replacement.
After the upgrade, `null_resource.dual_ingress_warning` prints the Mode 3 access notice only when Terraform creates it or the domain changes.

Before applying, confirm that the plan contains no service security group or task definition replacements and no changes that would redeploy ECS services.
In-place updates that change only `tags` and `tags_all` are expected, including on `aws_ecs_service.keycloak[0]` and `aws_ecs_task_definition.keycloak[0]` when Keycloak is active.

After applying the upgrade, run `terraform plan -detailed-exitcode` with the same inputs and provider and module versions.
Exit code `0` means no changes, `2` means changes remain, and `1` means an error occurred.

The existing 30-second delay runs when Terraform creates or recreates the wait resource.
Updating only the bucket policy while keeping the same bucket ID does not rerun the delay.

For a fresh deployment, verify access logging for the Gateway ALB and, when Keycloak is active, its ALB.
Check for `ELBAccessLogTestFile` and actual request logs.
The Gateway ALB uses no extra prefix; the Keycloak ALB uses `keycloak-alb`.
ALBs [publish access logs for each node every 5 minutes](https://docs.aws.amazon.com/elasticloadbalancing/latest/application/load-balancer-access-logs.html).
Wait at least 5 minutes after sending requests and allow extra time for delivery.
See the [AWS access logging guide](https://docs.aws.amazon.com/elasticloadbalancing/latest/application/enable-access-logging.html) for the permission test and log paths.

### Upgrading Keycloak (25.0 to 26.8.2)

ECS deployments keep the existing Aurora MySQL cluster (`KC_DB=mysql`) and Terraform `moved` blocks preserve resource identity for `aws_ecs_service.keycloak[0]` and `aws_ecs_task_definition.keycloak[0]`. Because Keycloak 26 applies one-way Liquibase schema migrations to Aurora on startup, take a manual snapshot before rolling out the new task definition:

1. **Create a manual Aurora DB cluster snapshot** before applying:

   ```bash
   aws rds create-db-cluster-snapshot \
     --db-cluster-identifier "$(terraform output -raw keycloak_db_cluster_id 2>/dev/null || echo YOUR_KEYCLOAK_DB_CLUSTER_ID)" \
     --db-cluster-snapshot-identifier "keycloak-pre-26-8-2-$(date -u +%Y%m%d%H%M%S)"
   ```

   Wait until the snapshot status is `available` (`aws rds wait db-cluster-snapshot-available`).

2. **Review the Terraform plan** and confirm `moved` blocks keep your Aurora cluster, KMS keys, and Secrets Manager resources in place while updating the Keycloak ECS task definition image to `quay.io/keycloak/keycloak:26.8.2` (and `KC_HOSTNAME` / `KC_BOOTSTRAP_ADMIN_*` env vars):

   ```bash
   terraform plan -out=keycloak-upgrade.tfplan
   ```

3. **Apply and monitor the ECS rollout**:

   ```bash
   terraform apply keycloak-upgrade.tfplan
   ```

   Watch the Keycloak ECS service events and CloudWatch logs until the new `26.8.2` task passes its health check and reports startup completion.

4. **Verify discovery metadata** uses your canonical public `KEYCLOAK_EXTERNAL_URL`:

   ```bash
   curl -sf "$(terraform output -raw keycloak_url)/realms/mcp-gateway/.well-known/openid-configuration" | jq '{issuer, token_endpoint}'
   ```

5. **Rollback (if needed):** Restore the Aurora cluster from the pre-upgrade snapshot taken in step 1 and pin `keycloak_image_uri` back to your previous `25.0` image URI before running `terraform apply`.

## Troubleshooting

### Common Issues

#### DNS Not Resolving
```bash
# Check Route53 hosted zone
aws route53 list-hosted-zones --query "HostedZones[?Name=='YOUR.DOMAIN.']"

# Check DNS records
aws route53 list-resource-record-sets \
  --hosted-zone-id ZONE_ID \
  --query "ResourceRecordSets[?Type=='CNAME']"

# Wait 5-10 minutes for propagation
# Test with different DNS servers
dig @8.8.8.8 kc.us-east-1.YOUR.DOMAIN
dig @1.1.1.1 registry.us-east-1.YOUR.DOMAIN
```

#### ECS Tasks Not Starting
```bash
# Check service events
aws ecs describe-services \
  --cluster mcp-gateway-ecs-cluster \
  --services mcp-gateway-v2-registry \
  --region $AWS_REGION \
  --query 'services[0].events[:10]' \
  --output table

# Check task stopped reason
aws ecs describe-tasks \
  --cluster mcp-gateway-ecs-cluster \
  --tasks TASK_ARN \
  --region $AWS_REGION \
  --query 'tasks[0].{StoppedReason:stoppedReason,Containers:containers[*].{Name:name,Reason:reason}}'

# Common causes:
# - ECR image pull failure (wrong region or permissions)
# - Resource limits (insufficient CPU/memory)
# - Invalid environment variables
# - Secrets Manager access denied
```

#### SSL Certificate Validation Pending
```bash
# Check certificate status
aws acm list-certificates --region $AWS_REGION

# Get certificate details
aws acm describe-certificate \
  --certificate-arn CERT_ARN \
  --region $AWS_REGION

# DNS validation may take 5-30 minutes
# Ensure Route53 hosted zone is correct
# Check CNAME validation records exist
```

#### Database Connection Failures
```bash
# Check RDS cluster status
aws rds describe-db-clusters \
  --db-cluster-identifier mcp-gateway-keycloak-cluster \
  --region $AWS_REGION \
  --query 'DBClusters[0].{Status:Status,Endpoint:Endpoint}'

# Check security group rules
aws ec2 describe-security-groups \
  --group-ids sg-xxx \
  --region $AWS_REGION

# Verify database credentials in Secrets Manager
aws secretsmanager get-secret-value \
  --secret-id /mcp-gateway/keycloak/db-password \
  --region $AWS_REGION
```

### Getting Help

Check logs first:
```bash
./scripts/view-cloudwatch-logs.sh --filter "ERROR|FATAL|Exception"
```

Review Terraform state:
```bash
terraform show
terraform state list
terraform state show aws_ecs_service.registry
```

## Cost Optimization

### Estimated Monthly Costs (us-east-1)

| Resource | Configuration | Estimated Cost |
|----------|--------------|----------------|
| RDS Aurora Serverless v2 | 0.5-2 ACU, PostgreSQL | $40-100/month |
| DocumentDB | 1 instance, db.t3.medium | $60-80/month |
| ECS Fargate Tasks | 3 services, 0.25 vCPU, 0.5GB each | $20-50/month |
| Application Load Balancers | 2 ALBs | $32-50/month |
| CloudWatch Logs | 10GB/month | $5/month |
| Data Transfer | 100GB/month | $9/month |
| **Total** | | **~$170-330/month** |

### Cost Reduction Strategies

**1. Use Aurora Serverless v2 auto-pause**
```hcl
keycloak_database_min_acu = 0.5  # Scale down to minimum
keycloak_database_max_acu = 1.0  # Lower max capacity
```

**2. Reduce ECS task count for non-prod**
```hcl
registry_replicas = 1    # Down from 2
auth_server_replicas = 1 # Down from 2
```

**3. Use internal ALB for Keycloak in production**
```hcl
keycloak_alb_scheme = "internal"
```

**4. Enable CloudWatch log retention**
```hcl
# Already configured - logs expire after 7 days
```

**5. Use Fargate Spot for non-critical workloads**
```hcl
capacity_provider_strategy = {
  base = 1  # Keep 1 on-demand
  weight = 1  # Use Spot for additional tasks
}
```

## Security Considerations

### Network Security
- All traffic encrypted with TLS (ACM certificates)
- Security groups restrict access to approved CIDR blocks only
- Keycloak ALB can be internal-only for production
- NAT Gateway for outbound internet access from private subnets

### Secrets Management
- All credentials stored in AWS Secrets Manager
- Automatic rotation supported (configure separately)
- ECS tasks retrieve secrets at runtime
- Never log or expose credentials

### IAM Permissions

For running Terraform and the deployment scripts, your IAM user or role needs the following permissions:

```json
{
    "Sid": "MCPGatewayDeployment",
    "Effect": "Allow",
    "Action": [
        "secretsmanager:*",
        "bedrock-agentcore:*",
        "iam:PassRole",
        "s3:*",
        "lambda:*",
        "elasticfilesystem:*",
        "ec2:*",
        "ecs:*",
        "rds:*",
        "docdb:*",
        "elasticloadbalancing:*",
        "route53:*",
        "acm:*",
        "iam:*",
        "logs:*",
        "ecr:*",
        "application-autoscaling:*",
        "cloudwatch:*",
        "cloudfront:*",
        "sns:*",
        "ssm:*",
        "kms:*",
        "servicediscovery:*",
        "aps:*"
    ],
    "Resource": "*"
}
```

**Note:** For production, consider restricting these permissions to specific resource ARNs.

**Note:** The `s3:*` permission is required — the stack creates S3 buckets for ALB access logs and CloudFront logs. Without it, `terraform apply` fails with `s3:CreateBucket ... AccessDenied`.

**Note:** This stack creates an RDS DB Proxy, which depends on the `AWSServiceRoleForRDS` service-linked role. On a brand-new account the first apply may fail with *"RDS is not authorized to assume service-linked role ... AWSServiceRoleForRDS"* before AWS finishes auto-creating it; simply re-run `terraform apply`. If it persists, create it explicitly with `aws iam create-service-linked-role --aws-service-name rds.amazonaws.com`.

**Note:** The `cloudfront:*` permission is required for CloudFront deployment modes (Mode 1: CloudFront Only, Mode 3: CloudFront + Custom Domain). If you are only using Mode 2 (Custom Domain Only), you can omit this permission.

**Note:** The `aps:*` permission is required when `enable_observability = true` (Amazon Managed Prometheus). If you are not using the observability pipeline, you can omit this permission.

**ECS Task Role Security:**
- ECS task roles follow principle of least privilege
- Separate execution role for pulling images and secrets
- Task role for application-specific AWS API access
- Regular audit of IAM policies recommended

### Database Security
- RDS in private subnets only
- Encryption at rest enabled
- Encryption in transit (SSL)
- Automated backups enabled
- Security group limits access to ECS tasks only

### Best Practices
```bash
# Rotate Keycloak admin password
./scripts/rotate-keycloak-web-client-secret.sh

# Enable MFA for AWS console access
aws iam enable-mfa-device --user-name admin

# Use IAM roles for ECS tasks (already configured)
# Avoid hardcoding credentials in environment variables

# Regularly update container images
make build-push
./scripts/resolve-ecr-image-tags.sh
cd terraform/aws-ecs && terraform apply

# Enable AWS CloudTrail for audit logs
# Enable AWS Config for compliance monitoring
# Use AWS Security Hub for security posture management
```

## Backup and Disaster Recovery

### RDS Automated Backups
```bash
# Backups enabled by default (7 day retention)
# Point-in-time recovery available

# Create manual snapshot
aws rds create-db-cluster-snapshot \
  --db-cluster-identifier mcp-gateway-keycloak-cluster \
  --db-cluster-snapshot-identifier manual-backup-$(date +%Y%m%d) \
  --region $AWS_REGION

# List snapshots
aws rds describe-db-cluster-snapshots \
  --db-cluster-identifier mcp-gateway-keycloak-cluster \
  --region $AWS_REGION

# Restore from snapshot (requires terraform changes)
```

### DocumentDB Backup
```bash
# DocumentDB automated backups are enabled by default (7 day retention)
# Create manual snapshot
aws docdb create-db-cluster-snapshot \
  --db-cluster-identifier mcp-gateway-documentdb-cluster \
  --db-cluster-snapshot-identifier manual-backup-$(date +%Y%m%d) \
  --region $AWS_REGION

# List snapshots
aws docdb describe-db-cluster-snapshots \
  --db-cluster-identifier mcp-gateway-documentdb-cluster \
  --region $AWS_REGION
```

### Terraform State Backup
```bash
# Local state - backup manually
cp terraform.tfstate terraform.tfstate.backup

# S3 backend (recommended for production)
terraform {
  backend "s3" {
    bucket         = "your-terraform-state-bucket"
    key            = "mcp-gateway/terraform.tfstate"
    region         = "us-east-1"
    encrypt        = true
    dynamodb_table = "terraform-lock-table"
  }
}
```

## Additional Resources

- [ECS Best Practices](https://docs.aws.amazon.com/AmazonECS/latest/bestpracticesguide/)
- [Aurora Serverless v2 Documentation](https://docs.aws.amazon.com/AmazonRDS/latest/AuroraUserGuide/aurora-serverless-v2.html)
- [Application Load Balancer Guide](https://docs.aws.amazon.com/elasticloadbalancing/latest/application/)
- [Keycloak Documentation](https://www.keycloak.org/documentation)
- [Session Manager Plugin Installation](https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager-working-with-install-plugin.html)

## Quick Reference

### Common Commands Cheat Sheet

```bash
# ============================================================================
# DEPLOYMENT
# ============================================================================
# Initial deployment
export AWS_REGION=us-east-1
make build-push                    # Build and push all images (~30 min)
terraform init && terraform apply  # Deploy infrastructure (~20 min)
./scripts/init-keycloak.sh         # Initialize Keycloak

# ============================================================================
# UPDATES
# ============================================================================
# Update specific service
# (from the repo root)
make build-push IMAGE=registry
./scripts/resolve-ecr-image-tags.sh          # newest version tag per ECR repository
cd terraform/aws-ecs && terraform apply      # new task definition, rolled out

# ============================================================================
# MONITORING
# ============================================================================
# View logs
./scripts/view-cloudwatch-logs.sh --component registry --follow
./scripts/view-cloudwatch-logs.sh --filter "ERROR"

# Check service status
aws ecs describe-services --cluster mcp-gateway-ecs-cluster --services mcp-gateway-v2-registry --region us-east-1 --query 'services[0].{Running:runningCount,Desired:desiredCount}' --output table

# ============================================================================
# DEBUGGING
# ============================================================================
# SSH into running task
./scripts/ecs-ssh.sh registry

# Check DNS
dig +short registry.us-east-1.YOUR.DOMAIN

# Test endpoints
curl https://registry.us-east-1.YOUR.DOMAIN/health
curl https://kc.us-east-1.YOUR.DOMAIN/health

# ============================================================================
# CLEANUP
# ============================================================================
# See "Destroying Resources" section below for detailed instructions
./scripts/pre-destroy-cleanup.sh  # Run first to clean up blocking resources
terraform destroy                  # Then destroy infrastructure
```

## Destroying Resources

Before running `terraform destroy`, you must run the pre-destroy cleanup script to remove resources that may block deletion:

```bash
cd terraform/aws-ecs

# Step 1: Run pre-destroy cleanup
./scripts/pre-destroy-cleanup.sh

# Step 2: Destroy infrastructure
terraform destroy
```

### Why Pre-Destroy Cleanup is Required

Terraform destroy may fail due to:
- **ECS Services**: Services must be scaled to 0 and deleted before clusters can be removed
- **Service Discovery Namespaces**: Must delete services within namespaces before deleting namespaces
- **ECS Cluster Capacity Providers**: Clusters with active capacity providers cannot be deleted
- **Secrets Manager Secrets**: Deleted secrets are scheduled for deletion (7-30 days) and block recreation with the same name

### DocumentDB final snapshot

Deleting the registry DocumentDB cluster keeps a final snapshot named `<name>-registry-final-snapshot-<suffix>`. `random_id.documentdb_final_snapshot` generates the 16-character hexadecimal suffix and stores it in Terraform state, so the name stays the same across plans. A full destroy removes the random resource, and the next deployment gets a new name, even though AWS keeps the earlier snapshot. The suffix also changes when `name`, `documentdb_admin_username` or the DocumentDB KMS key changes, because each of those replaces the cluster.

A deployment created before the suffix existed uses `<name>-registry-final-snapshot`. Its first `terraform apply` with this version adds the suffix in place, without replacing the cluster. Apply once before the next destroy, so Terraform stores the new name.

To replace the cluster for any other reason, rotate the suffix in the same apply:

```bash
terraform apply \
  -replace='aws_docdb_cluster.registry[0]' \
  -replace='random_id.documentdb_final_snapshot[0]'
```

Replacing only the cluster keeps the current suffix, so the new cluster's final snapshot would reuse the old snapshot's name, and that deletion fails with `DBClusterSnapshotAlreadyExistsFault`. If a retained snapshot already has the current name, rotate the suffix on its own before deleting or replacing the cluster:

```bash
terraform apply -replace='random_id.documentdb_final_snapshot[0]'
```

To see the name the next deletion will use:

```bash
terraform state show 'aws_docdb_cluster.registry[0]' | grep final_snapshot_identifier
```

**Note:** ECR repositories are intentionally NOT deleted by the pre-destroy cleanup script. Container images are preserved to avoid expensive rebuilds when redeploying. See the "ECR Repository Cleanup (Optional)" section below for manual deletion commands.

### Manual Cleanup Commands

If `terraform destroy` fails, you may need to run these commands manually:

```bash
export AWS_REGION=us-east-1

# ============================================================================
# ECS Services Cleanup
# ============================================================================
# Scale down and delete ECS services
aws ecs update-service --cluster mcp-gateway-ecs-cluster --service mcp-gateway-v2-registry --desired-count 0 --region $AWS_REGION
aws ecs delete-service --cluster mcp-gateway-ecs-cluster --service mcp-gateway-v2-registry --force --region $AWS_REGION

aws ecs update-service --cluster mcp-gateway-ecs-cluster --service mcp-gateway-v2-auth --desired-count 0 --region $AWS_REGION
aws ecs delete-service --cluster mcp-gateway-ecs-cluster --service mcp-gateway-v2-auth --force --region $AWS_REGION

aws ecs update-service --cluster keycloak --service keycloak --desired-count 0 --region $AWS_REGION
aws ecs delete-service --cluster keycloak --service keycloak --force --region $AWS_REGION

# Wait for tasks to stop (check with)
aws ecs list-tasks --cluster mcp-gateway-ecs-cluster --region $AWS_REGION
aws ecs list-tasks --cluster keycloak --region $AWS_REGION

# ============================================================================
# Service Discovery Cleanup
# ============================================================================
# List namespaces
aws servicediscovery list-namespaces --region $AWS_REGION

# Delete services in namespace first
aws servicediscovery list-services --filters Name=NAMESPACE_ID,Values=ns-xxxxx --region $AWS_REGION
aws servicediscovery delete-service --id srv-xxxxx --region $AWS_REGION

# Then delete namespace
aws servicediscovery delete-namespace --id ns-xxxxx --region $AWS_REGION

# ============================================================================
# Secrets Manager Cleanup
# ============================================================================
# Force delete secrets that are scheduled for deletion (required before recreating)
aws secretsmanager delete-secret --secret-id "keycloak/database" --force-delete-without-recovery --region $AWS_REGION
aws secretsmanager delete-secret --secret-id "mcp-gateway-keycloak-client-secret" --force-delete-without-recovery --region $AWS_REGION
aws secretsmanager delete-secret --secret-id "mcp-gateway-keycloak-m2m-client-secret" --force-delete-without-recovery --region $AWS_REGION

# ============================================================================
# Targeted Terraform Destroy
# ============================================================================
# If full destroy fails, try targeted destroy of remaining resources
terraform state list  # List remaining resources

terraform destroy \
  -target=module.mcp_gateway.aws_service_discovery_private_dns_namespace.mcp \
  -target=module.ecs_cluster.aws_ecs_cluster.this[0] \
  -target=module.vpc.aws_vpc.this[0]
```

### ECR Repository Cleanup (Optional)

ECR repositories are intentionally NOT deleted by the pre-destroy cleanup script to preserve container images and avoid expensive rebuilds when redeploying. If you want to completely remove all resources including ECR repositories, run these commands manually:

```bash
export AWS_REGION=us-east-1

# Delete all ECR repositories (WARNING: This deletes all container images!)
aws ecr delete-repository --repository-name keycloak --force --region $AWS_REGION
aws ecr delete-repository --repository-name mcp-gateway-registry --force --region $AWS_REGION
aws ecr delete-repository --repository-name mcp-gateway-auth-server --force --region $AWS_REGION
aws ecr delete-repository --repository-name mcp-gateway-currenttime --force --region $AWS_REGION
aws ecr delete-repository --repository-name mcp-gateway-mcpgw --force --region $AWS_REGION
aws ecr delete-repository --repository-name mcp-gateway-realserverfaketools --force --region $AWS_REGION
aws ecr delete-repository --repository-name mcp-gateway-flight-booking-agent --force --region $AWS_REGION
aws ecr delete-repository --repository-name mcp-gateway-travel-assistant-agent --force --region $AWS_REGION
```

### File Structure Reference

```
terraform/aws-ecs/
├── README.md                          # This file
├── main.tf                            # Main infrastructure definition
├── variables.tf                       # Variable definitions with defaults
├── locals.tf                          # Computed local values (domain logic)
├── terraform.tfvars                   # Your configuration (NOT in git)
├── terraform.tfvars.example           # Template for terraform.tfvars
├── outputs.tf                         # Terraform output definitions
├── keycloak-*.tf                      # Keycloak-specific resources
├── registry-*.tf                      # Registry-specific resources
├── auth-*.tf                          # Auth server resources
├── network.tf                         # VPC, subnets, security groups
├── database.tf                        # RDS Aurora configuration
├── documentdb.tf                      # DocumentDB cluster configuration
├── img/
│   └── architecture-ecs.png           # Architecture diagram
└── scripts/
    ├── init-keycloak.sh               # Initialize Keycloak (run after terraform apply)
    ├── ecs-ssh.sh                     # SSH into ECS tasks
    ├── view-cloudwatch-logs.sh        # View/follow CloudWatch logs
    ├── user_mgmt.sh                   # Keycloak user management
    ├── rotate-keycloak-web-client-secret.sh  # Rotate OAuth2 secrets
    ├── save-terraform-outputs.sh      # Export terraform outputs as JSON
    └── pre-destroy-cleanup.sh         # Run before terraform destroy
```

### Environment Variables Reference

| Variable | Purpose | Example |
|----------|---------|---------|
| `AWS_REGION` | Target AWS region | `us-east-1` |
| `AWS_PROFILE` | AWS CLI profile | `mcp-gateway` |
| `TF_VAR_aws_region` | Override terraform region | `us-west-2` |
| `KEYCLOAK_ADMIN_URL` | Keycloak URL for scripts | `https://kc.us-east-1.YOUR.DOMAIN` |
| `KEYCLOAK_ADMIN_PASSWORD` | Keycloak admin password | From terraform.tfvars |

### Service Port Mapping

| Service | Internal Port | ALB Port | Health Check |
|---------|--------------|----------|--------------|
| Registry | 7860 | 443 (HTTPS) | `/health` |
| Auth Server | 8888 | 443 (HTTPS) | `/auth/health` |
| Keycloak | 8080 | 443 (HTTPS) | `/health` |

### Resource Naming Conventions

| Resource Type | Naming Pattern | Example |
|--------------|----------------|---------|
| ECS Cluster | `mcp-gateway-ecs-cluster` | - |
| ECS Service | `mcp-gateway-v2-{service}` | `mcp-gateway-v2-registry` |
| ECR Repository | `mcp-gateway-{image}` | `mcp-gateway-registry` |
| RDS Cluster | `mcp-gateway-keycloak-cluster` | - |
| ALB | `mcp-gateway-{type}-alb` | `mcp-gateway-alb` |
| Log Group | `/aws/ecs/mcp-gateway-{service}` | `/aws/ecs/mcp-gateway-registry` |

## Support

For issues or questions:

1. **Check Logs First:**
   ```bash
   ./scripts/view-cloudwatch-logs.sh --filter "ERROR"
   ```

2. **Verify Service Status:**
   ```bash
   aws ecs describe-services --cluster mcp-gateway-ecs-cluster --services mcp-gateway-v2-registry --region us-east-1
   ```

3. **Test DNS Resolution:**
   ```bash
   dig kc.us-east-1.YOUR.DOMAIN
   dig registry.us-east-1.YOUR.DOMAIN
   ```

4. **Review Common Issues:**
   - See [Troubleshooting](#troubleshooting) section above
   - Check [AWS ECS Troubleshooting Guide](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/troubleshooting.html)

5. **Community Support:**
   - [GitHub Issues](https://github.com/agentic-community/mcp-gateway-registry/issues)
