output "ecr_uris" {
  value = {
    for repo in aws_ecr_repository.repositories : repo.name => repo.repository_url
  }
  description = "Mapping of ECR repositories to their URIs"
}
