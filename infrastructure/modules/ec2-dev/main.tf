resource "aws_instance" "dev_instance" {
  ami                    = var.ami_id
  instance_type          = var.instance_type
  key_name              = var.key_name
  vpc_security_group_ids = [aws_security_group.dev_sg.id]
  subnet_id             = var.subnet_id

  root_block_device {
    volume_size = var.root_volume_size
    volume_type = "gp3"
    encrypted   = true
  }

  user_data = templatefile("${path.module}/user_data.sh", {
    project_name        = var.project_name
    environment         = var.environment
    additional_ssh_keys = var.additional_ssh_keys
  })

  tags = {
    Name        = "${var.project_name}-${var.environment}-dev-instance"
    Environment = var.environment
    Project     = var.project_name
    Purpose     = "Development and Testing"
  }

  lifecycle {
    create_before_destroy = true
  }
}

resource "aws_security_group" "dev_sg" {
  name        = "${var.project_name}-${var.environment}-dev-sg"
  description = "Security group for development EC2 instance"
  vpc_id      = var.vpc_id

  ingress {
    description = "SSH from allowed IPs"
    from_port   = 22
    to_port     = 22
    protocol    = "tcp"
    cidr_blocks = var.allowed_ssh_ips
  }

  ingress {
    description = "SIP UDP traffic"
    from_port   = 5060
    to_port     = 5060
    protocol    = "udp"
    cidr_blocks = ["0.0.0.0/0"]
  }

  egress {
    description = "Allow all outbound traffic"
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }

  tags = {
    Name        = "${var.project_name}-${var.environment}-dev-sg"
    Environment = var.environment
    Project     = var.project_name
  }
}

resource "aws_eip" "dev_eip" {
  count    = var.use_elastic_ip ? 1 : 0
  instance = aws_instance.dev_instance.id
  domain   = "vpc"

  tags = {
    Name        = "${var.project_name}-${var.environment}-dev-eip"
    Environment = var.environment
    Project     = var.project_name
  }
}