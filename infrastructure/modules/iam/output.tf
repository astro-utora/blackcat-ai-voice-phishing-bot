output "api_gateway_role_arn" {
  value = aws_iam_role.api_gateway_role.arn
}

output "api_gateway_role_name" {
  value = aws_iam_role.api_gateway_role.name
}

output "vpc_flow_log_role_arn" {
  value = aws_iam_role.vpc_flow_log_role.arn
}

output "vpc_flow_log_role_name" {
  value = aws_iam_role.vpc_flow_log_role.name
}

output "ecs_instance_role_arn" {
  value = aws_iam_role.ecs_instance_role.arn
}

output "ecs_task_role_arn" {
  value = aws_iam_role.ecs_task_role.arn
}

output "ecs_instance_role_name" {
  value = aws_iam_role.ecs_instance_role.name
}

output "ecs_task_role_name" {
  value = aws_iam_role.ecs_task_role.name
}

output "codedeploy_service_role_arn" {
  value = aws_iam_role.codedeploy_service_role.arn
}

output "codedeploy_service_role_name" {
  value = aws_iam_role.codedeploy_service_role.name
}

output "lambda_exec_role_arn" {
  value = aws_iam_role.lambda_exec_role.arn
}

output "lambda_exec_role_name" {
  value = aws_iam_role.lambda_exec_role.name
}

output "ecs_instance_profile_name" {
  value = aws_iam_instance_profile.ecs_instance_profile.name
}
