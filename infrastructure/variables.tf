variable "project_name" {
  description = "Project name for tagging resources"
  type        = string
  default     = "blackcat"  # Default value (can be overridden)
}

variable "environment" {
  description = "Environment for tagging resources"
  type        = string
  default     = "test"  # Default value (can be overridden)
}

variable "region" {
  description = "AWS region to deploy resources"
  type        = string
  default     = "us-east-2"
}

variable "desired_capacity" {
  description = "Desired capacity of the autoscaling group"
  type        = number
  default     = 1
}

variable "desired_count" {
  description = "Desired count of the ECS service"
  type        = number
  default     = 1
}

variable "min_capacity" {
  description = "Minimum capacity for the autoscaling group"
  type        = number
  default     = 0
}

variable "max_capacity" {
  description = "Maximum capacity for the autoscaling group"
  type        = number
  default     = 5
}

variable "container_memory" {
  description = "Memory for the container"
  type        = number
  default     = 16384
}

variable "container_cpu" {
  description = "CPU for the container"
  type        = number
  default     = 4096
}

variable "bucket_name" {
  description = "S3 bucket name for output"
  type        = string
  default     = "blackcat-upload"
}

variable "ecs_services" {
  description = "List of ECS services"
  type        = list(string)
  default     = [
    "blackcat"
    ]
}

variable "instance_type" {
  description = "EC2 instance type for track mode"
  type        = string
  default     = "ml.g5.12xlarge"
}

variable "app_version" {
  description = "Application version"
  type        = string
  default     = "latest"
}

variable "availability_zones" {
  description = "The availability zones to create subnets in."
  type        = list(string)
  default     = ["us-east-1a", "us-east-1b"]
}

variable "public_subnets_cidr_blocks" {
  description = "The CIDR blocks for the public subnets."
  type        = list(string)
  default     = []
}

variable "private_subnets_cidr_blocks" {
  description = "The CIDR blocks for the private subnets."
  type        = list(string)
  default     = []
}

variable "vpc_id" {
  description = "The ID of the VPC."
  type        = string
  default     = ""
}

variable "internet_gateway_id" {
  description = "The ID of the internet gateway."
  type        = string
  default     = ""
}

variable "nat_gateway_ids" {
  description = "The ID of the NAT gateway."
  type        = list(string)
  default     = []
}

variable "min_tasks" {
  description = "The minimum number of tasks to run"
  type        = number
  default     = 0
}

variable "backend_url" {
  description = "The webhook URL"
  type        = string
}
