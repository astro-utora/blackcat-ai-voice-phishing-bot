resource "aws_ecs_cluster" "main" {
  name = "blackcat-${var.environment}"

  setting {
    name  = "containerInsights"
    value = "enabled"
  }

  configuration {
    execute_command_configuration {
      logging = "OVERRIDE"
      log_configuration {
        cloud_watch_log_group_name = aws_cloudwatch_log_group.ecs_exec.name
      }
    }
  }

  tags = {
    Name        = "blackcat-${var.environment}"
    Environment = var.environment
  }
}

resource "aws_cloudwatch_log_group" "ecs_exec" {
  name              = "/aws/ecs/blackcat-exec-logs-${var.environment}"
  retention_in_days = 30

  tags = {
    Name        = "blackcat-ecs-exec-logs"
    Environment = var.environment
  }
}

resource "aws_ecs_capacity_provider" "main" {
  name = "blackcat-ecs-capacity-provider-${var.environment}"

  auto_scaling_group_provider {
    auto_scaling_group_arn = aws_autoscaling_group.ecs_asg.arn
    managed_termination_protection = "DISABLED"
    managed_scaling {
      maximum_scaling_step_size = 1
      minimum_scaling_step_size = 1
      status                    = "ENABLED"
      target_capacity           = 100
    }
  }

  tags = {
    Name        = "blackcat-capacity-provider-${var.environment}"
    Environment = var.environment
  }
}
resource "aws_ecs_cluster_capacity_providers" "main" {
  cluster_name = aws_ecs_cluster.ecs_cluster.name
  capacity_providers = [aws_ecs_capacity_provider.main.name]
}

resource "aws_ecs_service" "ecs_service" {
  name            = "blackcat-ecs-service-${var.environment}"
  cluster         = aws_ecs_cluster.ecs_cluster.id
  task_definition = aws_ecs_task_definition.main.arn
  desired_count   = var.initial_instance_count
  enable_execute_command = true
  enable_ecs_managed_tags = true
  health_check_grace_period_seconds = 60
  deployment_minimum_healthy_percent = 50
  deployment_maximum_percent         = 200
  scheduling_strategy                = "REPLICA"

  ordered_placement_strategy {
    type  = "binpack"
    field = "memory"
  }

  lifecycle {
    ignore_changes = [desired_count, task_definition, load_balancer]
  }

  depends_on = [
    aws_ecs_task_definition.main,
    aws_ecs_cluster.ecs_cluster
  ]
}