#!/bin/bash
# Request AWS Service Quota Increases for Voice Bot Project

PROFILE="blackcat"
REGION="us-east-2"

echo "=== Requesting AWS Service Quota Increases ==="
echo "Profile: $PROFILE"
echo "Region: $REGION"
echo ""

# Function to request quota increase
request_increase() {
    local service=$1
    local quota_code=$2
    local desired_value=$3
    local description=$4
    
    echo "Requesting: $description (Desired: $desired_value)"
    
    aws service-quotas request-service-quota-increase \
        --service-code "$service" \
        --quota-code "$quota_code" \
        --desired-value "$desired_value" \
        --profile "$PROFILE" \
        --region "$REGION" \
        --output json 2>/dev/null | jq -r '.RequestedQuota.Status // "Failed"'
}

echo "=== EC2 Quotas ==="
# GPU instances (G and VT)
request_increase "ec2" "L-DB2E81BA" "16" "GPU instances for ML workloads"

# Standard instances (A, C, D, H, I, M, R, T, Z)
request_increase "ec2" "L-1216C47A" "64" "Standard instances for general compute"

# Elastic IPs
request_increase "ec2" "L-0263D0A3" "10" "Elastic IPs for static addresses"

# EBS General Purpose SSD (gp3) volume storage (TB)
request_increase "ec2" "L-7A658B76" "10" "EBS gp3 storage in TB"

echo -e "\n=== VPC and Networking ==="
# VPCs per Region
request_increase "vpc" "L-F678F1CE" "10" "VPCs per region"

# Security groups per VPC
request_increase "vpc" "L-E79EC296" "500" "Security groups per VPC"

# Rules per security group
request_increase "vpc" "L-0EA8095F" "200" "Inbound rules per security group"

echo -e "\n=== Load Balancing ==="
# Application Load Balancers
request_increase "elasticloadbalancing" "L-53DA6B97" "20" "Application Load Balancers"

# Network Load Balancers  
request_increase "elasticloadbalancing" "L-23568085" "20" "Network Load Balancers"

# Target groups per region
request_increase "elasticloadbalancing" "L-B22855CB" "100" "Target groups"

echo -e "\n=== Container Services ==="
# ECS clusters per account
request_increase "ecs" "L-21C621EB" "50" "ECS clusters"

# Services per cluster
request_increase "ecs" "L-9EF96962" "100" "ECS services per cluster"

# ECR repositories
request_increase "ecr" "L-CFEB8E8D" "100" "ECR repositories"

echo -e "\n=== Lambda ==="
# Concurrent executions
request_increase "lambda" "L-B99A9384" "3000" "Lambda concurrent executions"

echo -e "\n=== S3 ==="
# Buckets per account
request_increase "s3" "L-DC2B2D3D" "200" "S3 buckets"

echo -e "\n=== IAM ==="
# Roles per account
request_increase "iam" "L-FE177D64" "500" "IAM roles"

# Managed policies per account
request_increase "iam" "L-E95E4862" "500" "IAM managed policies"

echo -e "\n=== CloudWatch Logs ==="
# Log groups
request_increase "logs" "L-0F345813" "1000" "CloudWatch Log groups"

echo -e "\n=== API Gateway ==="
# REST APIs per account
request_increase "apigateway" "L-A93447B8" "120" "API Gateway REST APIs"

echo -e "\n=== SageMaker (if using) ==="
# Processing job instances
request_increase "sagemaker" "L-7A3DF611" "20" "SageMaker processing instances"

# Endpoints
request_increase "sagemaker" "L-BBF1FB09" "20" "SageMaker endpoints"

echo -e "\n=== Checking Request Status ==="
echo "To check the status of your requests:"
echo "aws service-quotas list-requested-service-quota-change-history \\"
echo "  --service-code ec2 \\"
echo "  --profile $PROFILE \\"
echo "  --region $REGION \\"
echo "  --query 'RequestedQuotas[?Status==\`PENDING\`].[QuotaName,DesiredValue,Status]' \\"
echo "  --output table"

echo -e "\n=== Important Notes ==="
echo "1. Most quota increases are auto-approved within 10-30 minutes"
echo "2. Some quotas (like large GPU instances) may require manual review"
echo "3. Check your email for approval notifications"
echo "4. You can deploy with t3.xlarge while waiting for GPU quota approval"