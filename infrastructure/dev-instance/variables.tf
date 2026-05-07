variable "aws_region" {
  description = "AWS region"
  type        = string
  default     = "us-east-2"
}

variable "aws_profile" {
  description = "AWS profile to use"
  type        = string
  default     = "blackcat"
}

variable "project_name" {
  description = "Name of the project"
  type        = string
  default     = "voice-bot"
}

variable "environment" {
  description = "Environment name"
  type        = string
  default     = "dev"
}

variable "instance_type" {
  description = "EC2 instance type"
  type        = string
  default     = "g5.2xlarge"
}

variable "key_name" {
  description = "Name of the SSH key pair to use for the instance"
  type        = string
}

variable "allowed_ssh_ips" {
  description = "List of IPs allowed to SSH into the instance"
  type        = list(string)
  default     = ["0.0.0.0/0"] # IMPORTANT: Change this to your IP for security
}

variable "additional_ssh_keys" {
  description = "Additional SSH public keys to add to the instance"
  type        = list(object({
    key  = string
    name = string
  }))
  default = []
}