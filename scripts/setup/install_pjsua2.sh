#!/bin/bash

# PJSUA2 Installation Script for Ubuntu 22.04
# This script installs PJSIP/PJSUA2 from source for production use

set -e

echo "=== PJSUA2 Installation Script ==="
echo "This will install PJSIP/PJSUA2 and its Python bindings"
echo ""

# Check if running on Ubuntu
if [ ! -f /etc/lsb-release ]; then
    echo "Error: This script is designed for Ubuntu systems"
    exit 1
fi

# Install system dependencies
echo "Installing system dependencies..."
sudo apt-get update
sudo apt-get install -y \
    build-essential \
    python3-dev \
    python3-pip \
    libasound2-dev \
    libssl-dev \
    libsrtp2-dev \
    libopus-dev \
    libspeex-dev \
    libspeexdsp-dev \
    portaudio19-dev \
    libportaudio2 \
    swig \
    git \
    cmake

# Set PJSIP version
PJSIP_VERSION="2.14"
PJSIP_DIR="pjproject-${PJSIP_VERSION}"

# Download PJSIP
echo "Downloading PJSIP ${PJSIP_VERSION}..."
if [ ! -f "${PJSIP_DIR}.tar.gz" ]; then
    wget https://github.com/pjsip/pjproject/archive/refs/tags/${PJSIP_VERSION}.tar.gz -O ${PJSIP_DIR}.tar.gz
fi

# Extract
echo "Extracting PJSIP..."
tar -xzf ${PJSIP_DIR}.tar.gz
cd ${PJSIP_DIR}

# Configure with optimal settings for production
echo "Configuring PJSIP..."
./configure \
    --enable-shared \
    --disable-video \
    --disable-sound \
    --with-external-speex \
    --with-external-srtp \
    --enable-epoll \
    CFLAGS="-O3 -DNDEBUG -fPIC" \
    CXXFLAGS="-O3 -DNDEBUG -fPIC"

# Build PJSIP
echo "Building PJSIP (this may take a few minutes)..."
make dep
make -j$(nproc)

# Install PJSIP
echo "Installing PJSIP..."
sudo make install
sudo ldconfig

# Build Python bindings
echo "Building Python bindings..."
cd pjsip-apps/src/swig/python
make
make install

# Alternative: Install via pip (if the above doesn't work)
echo "Installing PJSUA2 Python package..."
pip3 install pjsua2

# Verify installation
echo "Verifying installation..."
python3 -c "import pjsua2; print('PJSUA2 version:', pjsua2.Endpoint().libVersion().full)"

echo ""
echo "=== Installation Complete ==="
echo "PJSUA2 has been successfully installed!"
echo ""
echo "Note: You may need to add the following to your environment:"
echo "export LD_LIBRARY_PATH=/usr/local/lib:\$LD_LIBRARY_PATH" 