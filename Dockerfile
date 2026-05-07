# AI Voice Agent Dockerfile
# Based on Ubuntu 22.04 with CUDA 12.1 support

FROM nvidia/cuda:12.1-devel-ubuntu22.04

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PIP_NO_CACHE_DIR=1
ENV PIP_DISABLE_PIP_VERSION_CHECK=1

# Set CUDA environment variables
ENV CUDA_HOME=/usr/local/cuda
ENV PATH=${CUDA_HOME}/bin:${PATH}
ENV LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}
ENV PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.11 \
    python3.11-venv \
    python3.11-dev \
    python3.11-distutils \
    python3-pip \
    portaudio19-dev \
    python3-pyaudio \
    libsndfile1 \
    ffmpeg \
    build-essential \
    cmake \
    git \
    wget \
    curl \
    espeak-ng \
    alsa-utils \
    pulseaudio \
    pkg-config \
    libffi-dev \
    libssl-dev \
    libasound2-dev \
    libportaudio2 \
    libportaudiocpp0 \
    && rm -rf /var/lib/apt/lists/*

# Create symlink for python3.11 to python3 and python
RUN ln -sf /usr/bin/python3.11 /usr/bin/python3 && \
    ln -sf /usr/bin/python3.11 /usr/bin/python

# Upgrade pip and install build tools
RUN python3.11 -m pip install --upgrade pip setuptools wheel

# Install PyTorch with CUDA support first (to avoid conflicts)
RUN pip install torch==2.1.2+cu121 torchaudio==2.1.2+cu121 torchvision==0.16.2+cu121 \
    --index-url https://download.pytorch.org/whl/cu121

# Copy requirements file
COPY requirements.txt .

# Install Python dependencies
RUN pip install -r requirements.txt

# Install additional performance packages (optional but recommended)
RUN pip install flash-attn --no-build-isolation || echo "Flash attention installation failed, continuing..."

# Create necessary directories
RUN mkdir -p data/voices data/personas logs scripts/testing

# Copy application code
COPY . .

# Create non-root user for security
RUN useradd --create-home --shell /bin/bash --groups audio,pulse-access appuser && \
    chown -R appuser:appuser /app

# Copy environment template if it exists
RUN if [ -f env.example ]; then cp env.example .env; fi

# Set default environment variables for the application
ENV STT_GPU_ID=0
ENV LLM_GPU_ID=1
ENV TTS_GPU_ID=0
ENV VLLM_GPU_MEMORY_UTILIZATION=0.9

# Expose the application port
EXPOSE 8000

# Switch to non-root user
USER appuser

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Default command to run the application
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]