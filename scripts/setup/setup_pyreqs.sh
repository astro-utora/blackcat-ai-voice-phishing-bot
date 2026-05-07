#!/bin/bash

# Update system packages
sudo apt update
sudo apt install -y \
    build-essential \
    python3-dev \
    python3-pip \
    portaudio19-dev \
    libasound2-dev \
    libsndfile1-dev \
    ffmpeg \
    espeak \
    espeak-data \
    libespeak1 \
    libespeak-dev \
    pkg-config \
    libssl-dev \
    libffi-dev \
    swig

# Install additional Python development packages that might be needed
sudo apt install -y python3.11-dev python3.11-distutils
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements/requirements-latest-ubuntu.txt
