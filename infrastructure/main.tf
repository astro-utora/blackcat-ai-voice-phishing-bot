terraform {
  required_version = ">= 1.5.0"

  backend "s3" {
    bucket  = "blackcat-app-artifacts"
    key     = "terraform/ai/dev/terraform.tfstate"
    region  = "us-east-2"
    encrypt = true

  }
}

provider "aws" {
  region = var.region
}

module "ecr" {
  source = "./modules/ecr"
  project_name     = var.project_name
  environment      = var.environment
  ecs_services     = var.ecs_services
  region           = var.region
}

module "networking" {
  source = "./modules/networking"
  project_name = var.project_name
  environment = var.environment
  region = var.region
  vpc_flow_log_role_arn = module.iam.vpc_flow_log_role_arn
  availability_zones = var.availability_zones
  public_subnets_cidr_blocks = var.public_subnets_cidr_blocks
  private_subnets_cidr_blocks = var.private_subnets_cidr_blocks
  vpc_id = var.vpc_id
  internet_gateway_id = var.internet_gateway_id
  nat_gateway_ids = var.nat_gateway_ids
}

module "iam" {
  source = "./modules/iam"
  environment = var.environment
}

module "ecs" {
  depends_on = [module.ecr, module.networking]
  source = "./modules/ecs"
  region = var.region
  project_name = var.project_name
  environment = var.environment
  bucket_name = var.bucket_name
  instance_type = var.instance_type
  ecs_sg_id = module.networking.ecs_sg_id
  vpc_id = var.vpc_id
  private_subnet_ids = module.networking.private_subnet_ids
  public_subnet_ids = module.networking.public_subnet_ids
  ecr_uri = module.ecr.track_mode_ecs_uri
  ecs_task_role_arn = module.iam.ecs_task_role_arn
  ecs_instance_role_arn = module.iam.ecs_instance_role_arn
  aws_iam_instance_profile_name = module.iam.ecs_instance_profile_name
  min_tasks = var.min_tasks
}
