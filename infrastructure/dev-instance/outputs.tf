output "instance_id" {
  description = "ID of the EC2 instance"
  value       = module.ec2_dev.instance_id
}

output "public_ip" {
  description = "Public IP address of the instance"
  value       = module.ec2_dev.public_ip
}

output "private_ip" {
  description = "Private IP address of the instance"
  value       = module.ec2_dev.private_ip
}

output "ssh_connection" {
  description = "SSH connection command"
  value       = module.ec2_dev.ssh_connection_string
}

output "test_command" {
  description = "Command to run the test script"
  value       = "sudo -u ubuntu /opt/${var.project_name}/test_instance.sh"
}