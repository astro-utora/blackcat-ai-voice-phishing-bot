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

variable "vpc_cidr" {
  description = "CIDR block for VPC"
  type        = string
  default     = "10.1.0.0/16"
}

variable "enable_monitoring" {
  description = "Enable detailed monitoring for EC2 instances"
  type        = bool
  default     = true
}

variable "allowed_cidr_blocks" {
  description = "List of CIDR blocks allowed to access the ALB"
  type        = list(string)
  default     = ["0.0.0.0/0"]  # Replace with your specific IPs
}

variable "vpc_flow_log_role_arn" {
  description = "The ARN of the VPC flow log role."
  type        = string
}

variable "vpc_id" {
  description = "The ID of the VPC."
  type        = string
}

variable "internet_gateway_id" {
  description = "The ID of the internet gateway."
  type        = string
}

variable "nat_gateway_ids" {
  description = "The ID of the NAT gateway."
  type        = list(string)
}

variable "availability_zones" {
  description = "The availability zones to create subnets in."
  type        = list(string)
}

variable "public_subnets_cidr_blocks" {
  description = "The CIDR blocks for the public subnets."
  type        = list(string)
}

variable "private_subnets_cidr_blocks" {
  description = "The CIDR blocks for the private subnets."
  type        = list(string)
}
