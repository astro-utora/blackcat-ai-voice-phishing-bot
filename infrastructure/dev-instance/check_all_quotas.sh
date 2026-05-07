#!/bin/bash
# Comprehensive AWS Service Quota Check for Voice Bot Project

PROFILE="blackcat"
REGION="us-east-2"

echo "=== AWS Service Quota Check for Voice Bot Project ==="
echo "Profile: $PROFILE"
echo "Region: $REGION"
echo ""

# Function to check quota
check_quota() {
    local service=$1
    local quota_name=$2
    echo "Checking: $quota_name"
    aws service-quotas list-service-quotas \
        --service-code "$service" \
        --profile "$PROFILE" \
        --region "$REGION" \
        --query "Quotas[?contains(QuotaName, '$quota_name')].[QuotaName,Value]" \
        --output table 2>/dev/null || echo "  Error checking quota"
}

echo "=== EC2 Instance Quotas ==="
check_quota "ec2" "Running On-Demand"
check_quota "ec2" "Elastic IP"
check_quota "ec2" "EBS"

echo -e "\n=== VPC and Networking ==="
check_quota "vpc" "Security groups"
check_quota "vpc" "Rules per security group"
check_quota "elasticloadbalancing" "Application Load Balancers"
check_quota "elasticloadbalancing" "Target groups"

echo -e "\n=== Container Services ==="
check_quota "ecs" "Services per cluster"
check_quota "ecs" "Tasks per service"
check_quota "ecr" "Repositories"

echo -e "\n=== Storage ==="
check_quota "s3" "Buckets"

echo -e "\n=== Lambda ==="
check_quota "lambda" "Concurrent executions"

echo -e "\n=== IAM ==="
check_quota "iam" "Roles"

echo -e "\n=== API Gateway ==="
check_quota "apigateway" "requests"

echo -e "\n=== Recommended Increases for Voice Bot Project ==="
echo "1. EC2 GPU instances (G/P): 16+ vCPUs"
echo "2. EC2 Standard instances: 64+ vCPUs"
echo "3. EBS Storage: 10+ TB"
echo "4. S3 Buckets: 200+"
echo "5. Lambda Concurrent: 3000+"
echo "6. VPC Security Groups: 500+"
echo "7. ALB/NLB: 20+"
echo "8. IAM Roles: 500+"

echo -e "\nTo request increases, use:"
echo "aws service-quotas request-service-quota-increase \\"
echo "  --service-code <service> \\"
echo "  --quota-code <code> \\"
echo "  --desired-value <value> \\"
echo "  --profile $PROFILE \\"
echo "  --region $REGION"