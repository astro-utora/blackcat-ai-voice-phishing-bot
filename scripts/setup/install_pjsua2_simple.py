"""Simple PJSUA2 installation script that works on multiple platforms."""

import subprocess
import sys
import platform
from loguru import logger


def run_command(cmd, check=True):
    """Run a command and return the result."""
    logger.info(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True, check=check)
    if result.returncode != 0 and check:
        logger.error(f"Command failed: {result.stderr}")
    return result


def install_pjsua2():
    """Install PJSUA2 with multiple fallback methods."""
    logger.info("PJSUA2 Installation Script")
    logger.info("=" * 50)
    
    system = platform.system()
    logger.info(f"Detected system: {system}")
    
    # Method 1: Try direct pip install
    logger.info("\nMethod 1: Trying direct pip install...")
    result = run_command([sys.executable, "-m", "pip", "install", "pjsua2"], check=False)
    
    if result.returncode == 0:
        logger.success("PJSUA2 installed successfully via pip!")
        return True
    
    # Method 2: Try installing from wheel
    logger.info("\nMethod 1 failed. Trying alternative methods...")
    
    if system == "Linux":
        logger.info("\nFor Linux, you need to install system dependencies first:")
        print("""
        sudo apt-get update
        sudo apt-get install -y python3-dev build-essential libasound2-dev
        
        Then run: ./scripts/install_pjsua2.sh
        """)
        
    elif system == "Windows":
        logger.info("\nFor Windows, try these options:")
        print("""
        Option 1: Install pre-built wheel
        - Download from: https://www.pjsip.org/download.htm
        - pip install <downloaded_wheel_file.whl>
        
        Option 2: Use conda
        - conda install -c conda-forge pjsua2
        
        Option 3: Use Windows Subsystem for Linux (WSL)
        - Install WSL2 and Ubuntu
        - Run the Linux installation script
        """)
        
    elif system == "Darwin":  # macOS
        logger.info("\nFor macOS, install using Homebrew:")
        print("""
        brew install pjsip
        pip install pjsua2
        """)
    
    # Method 3: Try installing pjsip-simple as alternative
    logger.info("\nAlternatively, you can try pjsip-simple (simpler but less features):")
    result = run_command([sys.executable, "-m", "pip", "install", "pjsip-simple"], check=False)
    
    if result.returncode == 0:
        logger.info("pjsip-simple installed as alternative")
        logger.warning("Note: You'll need to modify the code to use pjsip-simple API")
    
    return False


def test_import():
    """Test if PJSUA2 can be imported."""
    try:
        import pjsua2
        logger.success(f"PJSUA2 successfully imported! Version info available.")
        return True
    except ImportError as e:
        logger.error(f"Failed to import PJSUA2: {e}")
        return False


def main():
    """Main installation function."""
    # First check if already installed
    if test_import():
        logger.info("PJSUA2 is already installed!")
        return 0
    
    # Try to install
    success = install_pjsua2()
    
    # Test again
    if test_import():
        logger.success("Installation completed successfully!")
        return 0
    else:
        logger.error("Installation failed. Please follow manual instructions above.")
        return 1


if __name__ == "__main__":
    sys.exit(main()) 