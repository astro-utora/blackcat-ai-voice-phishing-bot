terraform {
  required_version = ">= 1.5.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

provider "aws" {
  region  = var.aws_region
  profile = var.aws_profile
}

# Data source to get the default VPC
data "aws_vpc" "default" {
  default = true
}

# Data source to get a public subnet in the default VPC
data "aws_subnets" "default" {
  filter {
    name   = "vpc-id"
    values = [data.aws_vpc.default.id]
  }
}

# Get the latest Ubuntu 22.04 AMI
data "aws_ami" "ubuntu" {
  most_recent = true
  owners      = ["099720109477"] # Canonical

  filter {
    name   = "name"
    values = ["ubuntu/images/hvm-ssd/ubuntu-jammy-22.04-amd64-server-*"]
  }

  filter {
    name   = "virtualization-type"
    values = ["hvm"]
  }
}

# Use the EC2 dev module
module "ec2_dev" {
  source = "../modules/ec2-dev"

  project_name        = var.project_name
  environment         = var.environment
  ami_id              = data.aws_ami.ubuntu.id
  instance_type       = var.instance_type
  key_name            = var.key_name
  vpc_id              = data.aws_vpc.default.id
  subnet_id           = data.aws_subnets.default.ids[0]
  allowed_ssh_ips     = var.allowed_ssh_ips
  use_elastic_ip      = true
  additional_ssh_keys = var.additional_ssh_keys
}