# Installation Guide for AI Voice Agent

## System Requirements
- Ubuntu 22.04
- Python 3.11
- CUDA 12.8.1
- Dual RTX 5090 32GB GPUs

## Prerequisites

### 1. Verify CUDA Installation
```bash
nvidia-smi
nvcc --version
```

### 2. Install System Dependencies
```bash
sudo apt update
sudo apt install -y \
    python3.11 python3.11-venv python3.11-dev \
    portaudio19-dev python3-pyaudio \
    libsndfile1 ffmpeg \
    build-essential cmake \
    git wget curl
```

### 3. Install Phonemizer Dependencies (for TTS)
```bash
# Install espeak-ng for phonemizer
sudo apt install -y espeak-ng
```

## Environment Setup

### 1. Create Virtual Environment
```bash
python3.11 -m venv venv
source venv/bin/activate
```

### 2. Upgrade pip and Install Build Tools
```bash
pip install --upgrade pip setuptools wheel
```

### 3. Install PyTorch with CUDA Support
```bash
# Install PyTorch with CUDA 12.1 support (compatible with CUDA 12.8)
pip install torch==2.1.2+cu121 torchaudio==2.1.2+cu121 torchvision==0.16.2+cu121 --index-url https://download.pytorch.org/whl/cu121
```

### 4. Install Requirements
```bash
# Install all requirements
pip install -r requirements.txt
```

### 5. Verify GPU Access
```python
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU count: {torch.cuda.device_count()}')"
```

## Post-Installation Setup

### 1. Download Models
```bash
# OpenAI Whisper will download models on first use
# TTS models will be downloaded on first use
# LLM models can be pre-downloaded:
python -c "from transformers import AutoTokenizer, AutoModelForCausalLM; AutoTokenizer.from_pretrained('mistralai/Mistral-7B-Instruct-v0.2'); AutoModelForCausalLM.from_pretrained('mistralai/Mistral-7B-Instruct-v0.2')"
```

### 2. Configure Environment
```bash
# Copy environment template
cp env.example .env

# Edit .env file with your settings
nano .env
```

### 3. GPU Assignment
The application is configured to use:
- GPU 0: STT (OpenAI Whisper) and TTS
- GPU 1: LLM (Mistral-7B)

You can modify this in the .env file:
```
STT_GPU_ID=0
LLM_GPU_ID=1
TTS_GPU_ID=0
```

## Troubleshooting

### CUDA Version Mismatch
If you encounter CUDA version issues:
```bash
# Check PyTorch CUDA version
python -c "import torch; print(torch.version.cuda)"

# If needed, reinstall PyTorch for your specific CUDA version
pip uninstall torch torchaudio torchvision
pip install torch torchaudio torchvision --index-url https://download.pytorch.org/whl/cu118  # For CUDA 11.8
```

### Audio Issues
If you encounter audio-related errors:
```bash
# Test audio system
python -c "import pyaudio; p = pyaudio.PyAudio(); print(p.get_device_count())"

# Install additional audio libraries if needed
sudo apt install -y alsa-utils pulseaudio
```

### Memory Issues
For optimal performance with dual RTX 5090s:
```bash
# Set GPU memory growth
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512

# Or add to your .bashrc
echo 'export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512' >> ~/.bashrc
```

## Running the Application

### Development Mode
```bash
# Activate virtual environment
source venv/bin/activate

# Run the application
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Production Mode
```bash
# With multiple workers
python -m uvicorn app.main:app --workers 4 --host 0.0.0.0 --port 8000
```

## Testing the Installation

### 1. Check API Health
```bash
curl http://localhost:8000/health
```

### 2. Run Tests
```bash
pytest tests/
```

### 3. Test GPU Services
```python
# Test script to verify all services
python scripts/test_api.py
```

## Performance Optimization

### 1. Enable Flash Attention (Optional)
```bash
# For better transformer performance
pip install flash-attn --no-build-isolation
```

### 2. Configure vLLM for Maximum Performance
Add to your .env:
```
VLLM_TENSOR_PARALLEL_SIZE=2  # Use both GPUs for LLM if needed
VLLM_GPU_MEMORY_UTILIZATION=0.9
```

### 3. Monitor GPU Usage
```bash
# Real-time GPU monitoring
watch -n 1 nvidia-smi
```

## Common Issues and Solutions

1. **"CUDA out of memory"**: Reduce batch sizes or model sizes in config
2. **"No module named 'pyaudio'"**: Install system audio dependencies
3. **"OpenAI Whisper installation fails"**: Ensure pip is updated and internet connectivity is available
4. **"TTS model download fails"**: Check disk space and internet connection

## Support

For issues specific to:
- PyTorch/CUDA: Check PyTorch documentation
- OpenAI Whisper: See https://github.com/openai/whisper
- Coqui TTS: See https://github.com/coqui-ai/TTS
- vLLM: See https://github.com/vllm-project/vllm 