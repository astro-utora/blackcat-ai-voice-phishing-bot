data "aws_ami" "amzn2_ami_ecs_gpu" {
  most_recent = true
  owners      = ["amazon"]

  filter {
    name   = "name"
    values = ["amzn2-ami-ecs-gpu-hvm-2.0.20250516-x86_64-ebs"]
  }
}

data "template_file" "user_data" {
  template = file("${path.module}/templates/user_data.sh.tpl")

  vars = {
    cluster_name = aws_ecs_cluster.ecs_cluster.name
    cloudwatch_config_parameter = aws_ssm_parameter.cloudwatch_agent_config.name
    region = var.region
  }
}

resource "aws_launch_template" "ecs_launch_template" {
  name = "blackcat-launch-template-${var.environment}"
  image_id      = data.aws_ami.amzn2_ami_ecs_gpu.id
  instance_type = var.instance_type
  key_name = var.key_name
  user_data = base64encode(data.template_file.user_data.rendered)

  network_interfaces {
    associate_public_ip_address = true
    security_groups = [var.ecs_sg_id]
  }

  iam_instance_profile {
    name = var.aws_iam_instance_profile_name
  }

  block_device_mappings {
    device_name = "/dev/xvda"
    ebs {
      volume_size = var.root_volume_size
      volume_type = "gp3"
      delete_on_termination = true
    }
  }

  monitoring {
    enabled = true
  }

  tag_specifications {
    resource_type = "instance"
    tags = {
      Name        = "blackcat-ecs-instance-${var.environment}"
      Environment = var.environment
      Terraform   = "true"
      Service     = "ECS"
    }
  }
}

resource "aws_cloudwatch_log_group" "ecs_track_mode" {
  name              = "/ecs/blackcat-ecs-${var.environment}"
  retention_in_days = 30

  tags = {
    Environment = var.environment
    Project     = var.project_name
  }
}
