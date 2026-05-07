#!/bin/bash
set -e

# Log all output
exec > >(tee /var/log/user-data.log)
exec 2>&1

echo "=== Starting user data script at $(date) ==="

# Update system
echo "Updating system packages..."
apt-get update
apt-get upgrade -y

# Add additional SSH keys if provided
%{ if length(additional_ssh_keys) > 0 ~}
echo "Adding additional SSH keys..."
mkdir -p /home/ubuntu/.ssh
chmod 700 /home/ubuntu/.ssh

# Add each SSH key
%{ for ssh_key in additional_ssh_keys ~}
echo "${ssh_key.key} ${ssh_key.name}" >> /home/ubuntu/.ssh/authorized_keys
%{ endfor ~}

chmod 600 /home/ubuntu/.ssh/authorized_keys
chown -R ubuntu:ubuntu /home/ubuntu/.ssh
%{ endif ~}

# Install basic dependencies
echo "Installing basic dependencies..."
apt-get install -y \
    build-essential \
    python3-dev \
    python3-pip \
    python3-venv \
    git \
    wget \
    curl \
    htop \
    vim \
    tmux \
    unzip

# Install audio processing dependencies
echo "Installing audio processing dependencies..."
apt-get install -y \
    ffmpeg \
    libsndfile1 \
    portaudio19-dev \
    libportaudio2 \
    libportaudiocpp0 \
    libffi-dev

# Install PJSIP/PJSUA2 dependencies
echo "Installing PJSIP dependencies..."
apt-get install -y \
    libasound2-dev \
    libssl-dev \
    libsrtp2-dev \
    libopus-dev \
    libspeex-dev \
    libspeexdsp-dev \
    swig \
    cmake

# Install ML/AI dependencies
echo "Installing ML/AI system dependencies..."
apt-get install -y \
    libhdf5-dev \
    libopenblas-dev \
    liblapack-dev \
    gfortran

# Create project directory
echo "Creating project directory..."
mkdir -p /opt/${project_name}
cd /opt/${project_name}

# Clone the repository
echo "Cloning repository..."
git clone https://github.com/your-org/voice-phishing-bot-Defcon33.git . || echo "Repository clone failed - manual setup required"

# Create Python virtual environment
echo "Setting up Python virtual environment..."
python3 -m venv venv
source venv/bin/activate

# Upgrade pip
pip install --upgrade pip setuptools wheel

# Install Python requirements
echo "Installing Python requirements..."
if [ -f requirements.txt ]; then
    pip install -r requirements.txt
else
    # Install core packages if requirements.txt not found
    pip install \
        fastapi \
        uvicorn[standard] \
        pydantic \
        pydantic-settings \
        python-multipart \
        aiofiles \
        pyaudio \
        sounddevice \
        soundfile \
        scipy \
        numpy \
        librosa \
        webrtcvad \
        openai-whisper \
        transformers \
        huggingface_hub \
        accelerate \
        bitsandbytes \
        nltk \
        coqui-tts \
        prometheus-client \
        prometheus-fastapi-instrumentator \
        pandas \
        openpyxl \
        pyyaml \
        watchdog \
        pytest \
        pytest-asyncio \
        pytest-cov \
        python-dotenv \
        loguru \
        httpx \
        redis \
        psutil \
        peft \
        datasets \
        evaluate \
        trl
fi

# Install PJSUA2 from source
echo "Installing PJSUA2..."
cd /tmp
PJSIP_VERSION="2.14"
wget https://github.com/pjsip/pjproject/archive/refs/tags/$${PJSIP_VERSION}.tar.gz -O pjproject-$${PJSIP_VERSION}.tar.gz
tar -xzf pjproject-$${PJSIP_VERSION}.tar.gz
cd pjproject-$${PJSIP_VERSION}

./configure \
    --enable-shared \
    --disable-video \
    --disable-sound \
    --with-external-speex \
    --with-external-srtp \
    --enable-epoll \
    CFLAGS="-O3 -DNDEBUG -fPIC" \
    CXXFLAGS="-O3 -DNDEBUG -fPIC"

make dep
make -j$(nproc)
make install
ldconfig

# Build Python bindings
cd pjsip-apps/src/swig/python
make
make install

# Return to project directory
cd /opt/${project_name}
source venv/bin/activate

# Try to install pjsua2 via pip as well
pip install pjsua2 || echo "PJSUA2 pip install failed - using compiled version"

# Download NLTK data
echo "Downloading NLTK data..."
python3 -c "import nltk; nltk.download('punkt'); nltk.download('averaged_perceptron_tagger')"

# Create necessary directories
echo "Creating project directories..."
mkdir -p data/voices
mkdir -p data/callflows
mkdir -p data/noise
mkdir -p logs
mkdir -p assets

# Download test audio file if not exists
if [ ! -f data/voices/harvard.wav ]; then
    echo "Downloading test audio file..."
    # You can replace this with actual Harvard sentences audio file URL
    wget -O data/voices/harvard.wav https://www.voiptroubleshooter.com/open_speech/american/OSR_us_000_0010_8k.wav || echo "Test audio download failed"
fi

# Set environment variables
echo "Setting up environment..."
cat > /opt/${project_name}/.env << EOF
# Environment: ${environment}
PROJECT_NAME=${project_name}
ENVIRONMENT=${environment}
LOG_LEVEL=INFO
# Add other environment variables as needed
EOF

# Create systemd service (optional)
echo "Creating systemd service..."
cat > /etc/systemd/system/${project_name}.service << EOF
[Unit]
Description=${project_name} Voice Bot Service
After=network.target

[Service]
Type=simple
User=ubuntu
WorkingDirectory=/opt/${project_name}
Environment="PATH=/opt/${project_name}/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
ExecStart=/opt/${project_name}/venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF

# Set permissions
chown -R ubuntu:ubuntu /opt/${project_name}

# Enable service (but don't start it yet)
systemctl daemon-reload
systemctl enable ${project_name}.service

# Install AWS CLI
echo "Installing AWS CLI..."
curl "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o "awscliv2.zip"
unzip awscliv2.zip
./aws/install
rm -rf aws awscliv2.zip

# Create test script
echo "Creating test script..."
cat > /opt/${project_name}/test_instance.sh << 'EOF'
#!/bin/bash
cd /opt/${project_name}
source venv/bin/activate
echo "Testing Python installation..."
python --version
echo "Testing imports..."
python -c "import whisper; import transformers; import TTS; print('All imports successful')"
echo "Running test script..."
python scripts/testing/test_pipeline_simple.py data/voices/harvard.wav
EOF
chmod +x /opt/${project_name}/test_instance.sh

echo "=== User data script completed at $(date) ==="
echo "To test the installation, SSH into the instance and run:"
echo "  sudo -u ubuntu /opt/${project_name}/test_instance.sh"