#!/usr/bin/env python3
"""Verify installation and compatibility of all dependencies."""

import sys
import subprocess
from typing import Dict, Tuple, List


def check_python_version() -> Tuple[bool, str]:
    """Check Python version."""
    version = sys.version_info
    if version.major == 3 and version.minor == 10:
        return True, f"Python {version.major}.{version.minor}.{version.micro}"
    return False, f"Python {version.major}.{version.minor}.{version.micro} (Expected 3.10)"


def check_cuda() -> Tuple[bool, str]:
    """Check CUDA availability and version."""
    try:
        import torch
        if torch.cuda.is_available():
            cuda_version = torch.version.cuda
            device_count = torch.cuda.device_count()
            devices = []
            for i in range(device_count):
                props = torch.cuda.get_device_properties(i)
                devices.append(f"GPU {i}: {props.name} ({props.total_memory // 1024**3}GB)")
            return True, f"CUDA {cuda_version} with {device_count} GPUs: " + ", ".join(devices)
        return False, "CUDA not available"
    except ImportError:
        return False, "PyTorch not installed"


def check_package_import(package_name: str, import_name: str = None) -> Tuple[bool, str]:
    """Check if a package can be imported."""
    import_name = import_name or package_name
    try:
        __import__(import_name)
        # Get version if available
        try:
            module = sys.modules[import_name]
            version = getattr(module, '__version__', 'unknown')
            return True, f"{package_name} {version}"
        except:
            return True, f"{package_name} (version unknown)"
    except ImportError as e:
        return False, f"{package_name} import failed: {str(e)}"


def check_whisper() -> Tuple[bool, str]:
    """Check OpenAI Whisper installation."""
    try:
        import whisper
        return True, "OpenAI Whisper installed"
    except ImportError:
        return False, "OpenAI Whisper not installed"


def check_tts() -> Tuple[bool, str]:
    """Check coqui-tts installation and list available models."""
    try:
        from TTS.api import TTS
        # Try to list models
        try:
            tts = TTS()
            model_count = len(tts.list_models())
            return True, f"coqui-tts installed with {model_count} models available"
        except:
            return True, "coqui-tts installed (model listing unavailable)"
    except ImportError:
        return False, "coqui-tts not installed"


def check_system_dependencies() -> List[Tuple[str, bool, str]]:
    """Check system dependencies."""
    deps = []
    
    # Check for espeak-ng (required for phonemizer)
    try:
        result = subprocess.run(['espeak-ng', '--version'], 
                              capture_output=True, text=True)
        if result.returncode == 0:
            version = result.stdout.split('\n')[0]
            deps.append(("espeak-ng", True, version))
        else:
            deps.append(("espeak-ng", False, "Not found"))
    except FileNotFoundError:
        deps.append(("espeak-ng", False, "Not installed"))
    
    # Check for ffmpeg
    try:
        result = subprocess.run(['ffmpeg', '-version'], 
                              capture_output=True, text=True)
        if result.returncode == 0:
            version = result.stdout.split('\n')[0].split()[2]
            deps.append(("ffmpeg", True, f"version {version}"))
        else:
            deps.append(("ffmpeg", False, "Not found"))
    except FileNotFoundError:
        deps.append(("ffmpeg", False, "Not installed"))
    
    return deps


def main():
    """Run all checks."""
    print("=" * 60)
    print("AI Voice Agent Installation Verification")
    print("=" * 60)
    
    # Python version
    success, msg = check_python_version()
    print(f"{'✓' if success else '✗'} Python: {msg}")
    
    # CUDA
    success, msg = check_cuda()
    print(f"{'✓' if success else '✗'} CUDA: {msg}")
    
    print("\nCore Dependencies:")
    print("-" * 40)
    
    # Core packages
    packages = [
        ("fastapi", "fastapi"),
        ("uvicorn", "uvicorn"),
        ("pydantic", "pydantic"),
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("torch", "torch"),
        ("transformers", "transformers"),
        ("vllm", "vllm"),
        ("pjsua2", "pjsua2"),
        ("loguru", "loguru"),
        ("prometheus_client", "prometheus_client"),
        ("watchdog", "watchdog"),
    ]
    
    for package, import_name in packages:
        success, msg = check_package_import(package, import_name)
        print(f"{'✓' if success else '✗'} {msg}")
    
    print("\nSpecialized Components:")
    print("-" * 40)
    
    # OpenAI Whisper
    success, msg = check_whisper()
    print(f"{'✓' if success else '✗'} {msg}")
    
    # coqui-tts
    success, msg = check_tts()
    print(f"{'✓' if success else '✗'} {msg}")
    
    print("\nSystem Dependencies:")
    print("-" * 40)
    
    sys_deps = check_system_dependencies()
    for name, success, msg in sys_deps:
        print(f"{'✓' if success else '✗'} {name}: {msg}")
    
    # Test imports from the app
    print("\nApp Module Imports:")
    print("-" * 40)
    
    app_modules = [
        "app.core.config",
        "app.services.stt_service",
        "app.services.llm_service",
        "app.services.tts_service",
        "app.services.sip_connector",
    ]
    
    all_good = True
    for module in app_modules:
        try:
            __import__(module)
            print(f"✓ {module}")
        except ImportError as e:
            print(f"✗ {module}: {str(e)}")
            all_good = False
    
    print("\n" + "=" * 60)
    if all_good:
        print("✓ All checks passed! Your installation is ready.")
    else:
        print("✗ Some checks failed. Please review the errors above.")
    print("=" * 60)


if __name__ == "__main__":
    main() 