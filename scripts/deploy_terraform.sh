#!/bin/bash

# Deploy Terraform Infrastructure Script
# This script loads environment variables and runs terraform init, plan, and apply

set -e  # Exit on error

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if we're in the right directory
if [ ! -f "infrastructure/dev-instance/main.tf" ]; then
    print_error "Please run this script from the project root directory"
    exit 1
fi

# Load environment variables
if [ -f ".env" ]; then
    print_status "Loading environment variables from .env file..."
    set -a  # Mark all new variables for export
    source .env
    set +a  # Turn off export marking
else
    print_error ".env file not found!"
    exit 1
fi

# Change to terraform directory
cd infrastructure/dev-instance

# Initialize Terraform
print_status "Initializing Terraform..."
terraform init

# Format Terraform files
print_status "Formatting Terraform files..."
terraform fmt

# Validate Terraform configuration
print_status "Validating Terraform configuration..."
terraform validate

# Create terraform plan
print_status "Creating Terraform plan..."
terraform plan -out=tfplan

# Ask for confirmation before applying
echo
print_warning "Please review the plan above."
read -p "Do you want to apply these changes? (yes/no): " -r
echo

if [[ $REPLY =~ ^[Yy][Ee][Ss]$ ]]; then
    print_status "Applying Terraform changes..."
    terraform apply tfplan
    
    # Clean up plan file
    rm -f tfplan
    
    print_status "Deployment complete!"
    
    # Show outputs
    echo
    print_status "Terraform outputs:"
    terraform output
    
    # Get the public IP
    PUBLIC_IP=$(terraform output -raw public_ip)
    
    # Additional deployment steps
    echo
    print_status "Starting post-deployment configuration..."
    
    # Ask if user wants to deploy the application
    echo
    read -p "Do you want to deploy the AI Voice Agent to the EC2 instance? (yes/no): " -r
    echo
    
    if [[ $REPLY =~ ^[Yy][Ee][Ss]$ ]]; then
        print_status "Deploying application to EC2..."
        
        # Get SSH key name from terraform
        KEY_NAME=$(terraform output -raw ssh_connection | grep -oP '(?<=-i ~/.ssh/)[^.]+' || echo "your-key-name")
        SSH_KEY="~/.ssh/${KEY_NAME}.pem"
        
        # Test SSH connection first
        print_status "Testing SSH connection..."
        if ssh -o ConnectTimeout=10 -o StrictHostKeyChecking=no -i $SSH_KEY ubuntu@$PUBLIC_IP "echo 'SSH connection successful'" 2>/dev/null; then
            print_status "SSH connection established"
        else
            print_error "Cannot establish SSH connection. Please check:"
            echo "  1. Your SSH key path: $SSH_KEY"
            echo "  2. EC2 instance is fully booted"
            echo "  3. Security group allows SSH from your IP"
            exit 1
        fi
        
        # Copy project files
        print_status "Copying project files to EC2..."
        ssh -i $SSH_KEY ubuntu@$PUBLIC_IP "mkdir -p /home/ubuntu/voice-phishing-bot-Defcon33"
        
        # Copy .env.production as .env on the server
        scp -i $SSH_KEY ../../.env ubuntu@$PUBLIC_IP:/home/ubuntu/voice-phishing-bot-Defcon33/.env
        
        rsync -avz --exclude='.git' \
            --exclude='pjsip-build' \
            --exclude='.venv' \
            --exclude='venv' \
            --exclude='__pycache__' \
            --exclude='*.pyc' \
            --exclude='terraform*' \
            --exclude='.terraform' \
            --exclude='infrastructure' \
            --exclude='.env*' \
            -e "ssh -i $SSH_KEY" \
            ../../ ubuntu@$PUBLIC_IP:/home/ubuntu/voice-phishing-bot-Defcon33/
        
        # Setup on EC2
        print_status "Setting up application on EC2..."
        ssh -i $SSH_KEY ubuntu@$PUBLIC_IP << 'SETUP_SCRIPT'
cd /home/ubuntu/voice-phishing-bot-Defcon33

# Install dependencies
echo "Installing system dependencies..."
sudo apt update
sudo apt install -y python3.11 python3.11-venv python3-pip asterisk

# Setup Asterisk
echo "Configuring Asterisk..."
sudo cp config/sip.conf /etc/asterisk/
sudo cp config/extensions.conf /etc/asterisk/
sudo chown asterisk:asterisk /etc/asterisk/*.conf
sudo systemctl restart asterisk

# Create virtual environment
echo "Creating Python virtual environment..."
python3.11 -m venv venv

# Make scripts executable
chmod +x run.sh
chmod +x scripts/setup/*.sh

echo "Basic setup complete!"
SETUP_SCRIPT
        
        # Create systemd service
        print_status "Creating systemd service..."
        ssh -i $SSH_KEY ubuntu@$PUBLIC_IP << 'SERVICE_SCRIPT'
sudo tee /etc/systemd/system/ai-voice-agent.service > /dev/null << 'SERVICE'
[Unit]
Description=AI Voice Agent
After=network.target asterisk.service

[Service]
Type=simple
User=ubuntu
WorkingDirectory=/home/ubuntu/voice-phishing-bot-Defcon33
Environment="PATH=/home/ubuntu/voice-phishing-bot-Defcon33/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
ExecStart=/home/ubuntu/voice-phishing-bot-Defcon33/run.sh
Restart=always

[Install]
WantedBy=multi-user.target
SERVICE

sudo systemctl daemon-reload
sudo systemctl enable ai-voice-agent
SERVICE_SCRIPT
        
        print_status "Application deployed successfully!"
        
        echo
        echo -e "${GREEN}=== Deployment Summary ===${NC}"
        echo -e "EC2 Instance IP: ${GREEN}$PUBLIC_IP${NC}"
        echo -e "SSH Command: ${GREEN}ssh -i $SSH_KEY ubuntu@$PUBLIC_IP${NC}"
        echo
        echo -e "${YELLOW}To start the AI Voice Agent:${NC}"
        echo -e "1. SSH into the instance: ssh -i $SSH_KEY ubuntu@$PUBLIC_IP"
        echo -e "2. Navigate to: cd /home/ubuntu/voice-phishing-bot-Defcon33"
        echo -e "3. Run: ./run.sh"
        echo
        echo -e "${YELLOW}Bria Phone Configuration:${NC}"
        echo -e "Server: ${GREEN}$PUBLIC_IP${NC}"
        echo -e "Check config/sip.conf for credentials"
        echo -e "Port: ${GREEN}5060 UDP${NC}"
    else
        print_warning "Skipping application deployment."
        echo
        echo -e "${YELLOW}To manually deploy later, use:${NC}"
        echo -e "cd scripts && ./deploy_to_ec2.sh"
    fi
else
    print_warning "Terraform apply cancelled."
    rm -f tfplan
fi

# Return to original directory
cd -