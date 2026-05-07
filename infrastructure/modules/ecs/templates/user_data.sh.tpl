#!/bin/bash
echo "[INFO] Starting user data script execution"

# Ensure cluster_name is set
if [ -z "${cluster_name}" ]; then
  echo "[ERROR] ECS cluster name not set"
  exit 1
fi

# Update system packages
echo "[INFO] Updating system packages..."
sudo yum update -y && echo "[SUCCESS] System packages updated"

# Install wget
echo "[INFO] Installing wget..."
sudo yum install wget unzip -y && echo "[SUCCESS] wget unzip installed"

# Configure ECS
echo "[INFO] Configuring ECS..."
echo ECS_CLUSTER="${cluster_name}" | sudo tee -a /etc/ecs/ecs.config
echo ECS_ENABLE_GPU_SUPPORT=true | sudo tee -a /etc/ecs/ecs.config && echo "[SUCCESS] ECS configured with GPU support"

# Display Docker info for debugging
echo "[INFO] Docker info:"
docker info

# Configure Docker to use NVIDIA runtime as default
echo "[INFO] Configuring Docker for NVIDIA runtime..."
if grep -q '^OPTIONS="--default-runtime' /etc/sysconfig/docker; then
    echo "[INFO] /etc/sysconfig/docker already configured for NVIDIA runtime"
else
    sudo sed -i 's/^OPTIONS="/OPTIONS="--default-runtime nvidia /' /etc/sysconfig/docker
    echo "[SUCCESS] /etc/sysconfig/docker updated for NVIDIA runtime"
    sudo systemctl restart docker && echo "[SUCCESS] Docker service restarted"
fi

sudo curl "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o "awscliv2.zip"
sudo unzip awscliv2.zip
sudo ./aws/install --update
sudo rm -rf awscliv2.zip aws