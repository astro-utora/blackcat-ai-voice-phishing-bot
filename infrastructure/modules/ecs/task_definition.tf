resource "aws_ecs_task_definition" "main" {
  family                   = "blackcat-task-${var.environment}"
  cpu                      = var.container_cpu
  memory                   = var.container_memory
  execution_role_arn       = var.ecs_task_role_arn
  task_role_arn            = var.ecs_task_role_arn

  container_definitions = jsonencode([
    {
      name      = "blackcat-container"
      image     = "${var.ecr_uri}:latest"
      cpu       = var.container_cpu
      memory    = var.container_memory
      essential = true

      portMappings = [
        {
          containerPort = 80
          hostPort      = 0
          protocol      = "tcp"
        }
      ]

      logConfiguration = {
        logDriver = "awslogs"
        options = {
          awslogs-create-group = "true"
          awslogs-group         = "/ecs/blackcat-${var.environment}"
          awslogs-region        = var.region
          awslogs-stream-prefix = "ecs"
        }
      }

      environment = [
        {
          name  = "ENVIRONMENT"
          value = var.environment
        },
        {
          name  = "BACKEND_URL"
          value = var.backend_url
        },
        {
          name  = "NVIDIA_VISIBLE_DEVICES"
          value = "all"
        }
      ]
    }
  ])

  tags = {
    Name        = "blackcat-task-${var.environment}"
    Environment = var.environment
  }
}
