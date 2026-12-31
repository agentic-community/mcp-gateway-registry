mock_provider "aws" {
  mock_data "aws_availability_zones" {
    defaults = { names = ["us-west-2a", "us-west-2b", "us-west-2c"] }
  }
}
mock_provider "aws" {
  alias = "us_east_1"
}
mock_provider "random" {
  mock_resource "random_id" {
    override_during = plan
    defaults        = { hex = "0123456789abcdef" }
  }
}

run "registry_retains_snapshot_with_state_backed_suffix" {
  command = plan
  plan_options {
    target = [aws_docdb_cluster.registry]
  }

  variables {
    name                        = "example"
    keycloak_admin_password     = "EXAMPLE-admin-password-12345"    # pragma: allowlist secret
    keycloak_database_password  = "EXAMPLE-database-password-12345" # pragma: allowlist secret
    use_existing_vpc            = true
    existing_vpc_id             = "vpc-0123456789abcdef0"
    existing_private_subnet_ids = ["subnet-0123456789abcdef0", "subnet-0123456789abcdef1"]
    documentdb_admin_password   = "EXAMPLE-documentdb-password-12345" # pragma: allowlist secret
  }

  assert {
    condition     = !aws_docdb_cluster.registry[0].skip_final_snapshot && aws_docdb_cluster.registry[0].final_snapshot_identifier == "example-registry-final-snapshot-0123456789abcdef"
    error_message = "Registry deletion must retain a snapshot named with the deployment's random suffix."
  }
}
