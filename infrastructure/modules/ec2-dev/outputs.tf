output "instance_id" {
  description = "ID of the EC2 instance"
  value       = aws_instance.dev_instance.id
}

output "public_ip" {
  description = "Public IP address of the instance"
  value       = var.use_elastic_ip ? aws_eip.dev_eip[0].public_ip : aws_instance.dev_instance.public_ip
}

output "private_ip" {
  description = "Private IP address of the instance"
  value       = aws_instance.dev_instance.private_ip
}

output "ssh_connection_string" {
  description = "SSH connection string"
  value       = "ssh -i ~/.ssh/${var.key_name}.pem ubuntu@${var.use_elastic_ip ? aws_eip.dev_eip[0].public_ip : aws_instance.dev_instance.public_ip}"
}

output "security_group_id" {
  description = "ID of the security group"
  value       = aws_security_group.dev_sg.id
}