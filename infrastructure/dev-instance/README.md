# EC2 Development Instance for Voice Bot Testing

This Terraform configuration deploys a standalone EC2 instance configured with all necessary dependencies to run the voice bot testing pipeline.

## Prerequisites

1. AWS CLI configured with appropriate credentials
2. Terraform installed (version >= 1.5.0)
3. An existing AWS key pair for SSH access

## Quick Start

1. Copy the example variables file:
   ```bash
   cp terraform.tfvars.example terraform.tfvars
   ```

2. Edit `terraform.tfvars` and set:
   - `key_name`: Your AWS SSH key pair name
   - `allowed_ssh_ips`: Your IP address for SSH access (e.g., "YOUR.IP.ADDRESS/32")

3. Initialize Terraform:
   ```bash
   terraform init
   ```

4. Review the plan:
   ```bash
   terraform plan
   ```

5. Deploy the instance:
   ```bash
   terraform apply
   ```

6. After deployment, SSH into the instance:
   ```bash
   # The SSH command will be shown in the output
   ssh -i ~/.ssh/YOUR-KEY.pem ubuntu@INSTANCE-IP
   ```

7. Test the installation:
   ```bash
   sudo -u ubuntu /opt/voice-bot/test_instance.sh
   ```

## Instance Details

- **OS**: Ubuntu 22.04 LTS
- **Instance Type**: t3.large (configurable)
- **Storage**: 50GB encrypted EBS volume
- **Security**: SSH access restricted to specified IPs

## Installed Components

- Python 3.10+ with virtual environment
- Audio processing libraries (FFmpeg, PortAudio, etc.)
- ML/AI frameworks (PyTorch, Transformers, Whisper, etc.)
- PJSIP/PJSUA2 for VoIP functionality
- All Python dependencies from requirements.txt

## Testing

The instance comes with a test script that validates the installation:

```bash
python scripts/testing/test_pipeline_simple.py data/voices/harvard.wav
```

This script tests:
1. Speech-to-Text (STT) using Whisper
2. Language Model (LLM) processing
3. Text-to-Speech (TTS) generation

## Cleanup

To destroy the instance and avoid charges:

```bash
terraform destroy
```

## Notes

- The instance will have an Elastic IP for consistent access
- All software is installed via user data script on first boot
- Installation logs are available at `/var/log/user-data.log`
- The project code should be manually cloned or synced to `/opt/voice-bot/`