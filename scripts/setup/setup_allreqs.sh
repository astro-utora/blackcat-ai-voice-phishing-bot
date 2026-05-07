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

# Set the working directory to the project root
cd "$(dirname "$0")/../.."

# Set environment variables correctly
export CFLAGS="$CFLAGS -fPIC"
export CXXFLAGS="$CXXFLAGS -fPIC"

# Clean any previous build attempts
if [ -d "pjsip-build/pjproject-2.14.1" ]; then
    echo "Cleaning previous pjproject build..."
    cd pjsip-build/pjproject-2.14.1
    make distclean 2>/dev/null || true
    cd ../..
fi

# Build pjproject first
echo "Configuring and building pjproject..."
cd pjsip-build/pjproject-2.14.1

# Configure pjproject
./configure --enable-shared

# Build pjproject
make dep
make

# Now build the Python bindings
echo "Building Python bindings..."
cd pjsip-apps/src/swig/python

# Fix the Makefile to use correct Python paths
if [ -f "Makefile" ]; then
    # Update Python include path for virtual environment
    if [ -n "$VIRTUAL_ENV" ]; then
        PYTHON_INCLUDE="$VIRTUAL_ENV/include/site/python$(python3 --version | cut -d' ' -f2 | cut -d'.' -f1,2)"
        if [ ! -d "$PYTHON_INCLUDE" ]; then
            PYTHON_INCLUDE="/usr/include/python$(python3 --version | cut -d' ' -f2 | cut -d'.' -f1,2)"
        fi
    else
        PYTHON_INCLUDE="/usr/include/python$(python3 --version | cut -d' ' -f2 | cut -d'.' -f1,2)"
    fi
    
    echo "Using Python include path: $PYTHON_INCLUDE"
    export CFLAGS="$CFLAGS -I$PYTHON_INCLUDE"
    export CXXFLAGS="$CXXFLAGS -I$PYTHON_INCLUDE"
fi

# Build and install the Python module
python3 setup.py build
python3 setup.py install --user

echo "Setup completed successfully!"