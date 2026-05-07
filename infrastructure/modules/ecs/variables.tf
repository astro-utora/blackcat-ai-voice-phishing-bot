variable "project_name" {
  description = "Project name for tagging resources"
  type        = string
}

variable "environment" {
  description = "Deployment environment"
  type        = string
}

variable "region" {
  description = "AWS region to deploy resources"
  type        = string
}

variable "bucket_name" {
  description = "S3 bucket name"
  type        = string
}

variable "instance_type" {
  description = "EC2 instance type for ECS"
  type        = string
}

variable "vpc_id" {
  description = "VPC ID"
  type        = string
}

variable "private_subnet_ids" {
  description = "Private subnet IDs"
  type        = list(string)
}

variable "public_subnet_ids" {
  description = "Public subnet IDs"
  type        = list(string)
}

variable "ecr_uri" {
  type        = string
  description = "ECR URI"
}

variable "ecs_sg_id" {
  description = "ID of the ECS security group"
  type        = string
}

variable "ecs_instance_role_arn" {
  description = "ARN of the ECS instance role"
  type        = string
}

variable "ecs_task_role_arn" {
  description = "ARN of the ECS task role"
  type        = string
}

variable "min_size" {
  description = "Minimum size of the autoscaling group"
  type        = number
  default     = 0
}

variable "max_size" {
  description = "Maximum size of the autoscaling group"
  type        = number
  default     = 3
}

variable "desired_capacity" {
  description = "Desired capacity of the autoscaling group"
  type        = number
  default     = 0
}

variable "desired_count" {
  description = "Desired count of the ECS service"
  type        = number
  default     = 0
}

variable "container_cpu" {
  description = "CPU for the container"
  type        = number
  default     = 2048
}

variable "container_memory" {
  description = "Memory for the container"
  type        = number
  default     = 7168
}

variable "key_name" {
  description = "Name of the key pair for the EC2 instances"
  type        = string
  default     = "couropt-saad"
}

variable "root_volume_size" {
  description = "Size of the root volume"
  type        = number
  default     = 100
}

variable "aws_iam_instance_profile_name" {
  description = "The name of the IAM instance profile."
  type        = string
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
