resource "aws_ecr_repository" "repositories" {
  for_each = toset(var.ecr_repositories)

  name                 = each.key
  image_tag_mutability = "MUTABLE"

  # Adding tags from variables
  tags = {
    Project     = var.project_name
    Environment = var.environment
  }

  lifecycle {
    prevent_destroy = false
  }
}