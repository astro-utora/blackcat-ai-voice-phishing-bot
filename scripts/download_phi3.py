#!/usr/bin/env python3
"""Download Phi-3 model to local models directory."""

import os
import sys
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from app.core.config import settings


def download_phi3_model():
    """Download Phi-3 model and save to models directory."""
    print("=" * 60)
    print("Phi-3 Model Downloader")
    print("=" * 60)
    print()
    
    # Ensure models directory exists
    models_dir = Path(settings.models_dir)
    models_dir.mkdir(exist_ok=True)
    
    # Model ID and local path
    model_id = "microsoft/Phi-3-mini-4k-instruct"
    local_path = models_dir / "phi-3-mini-4k-instruct"
    
    if local_path.exists():
        print(f"⚠️  Model already exists at {local_path}")
        response = input("Do you want to re-download? (y/N): ")
        if response.lower() != 'y':
            print("✅ Using existing model.")
            return
    
    print(f"📥 Downloading {model_id}")
    print(f"📦 Size: ~7.5GB")
    print(f"📂 Destination: {local_path}")
    print()
    print("This may take several minutes depending on your connection speed...")
    print()
    
    try:
        # Download tokenizer
        print("Downloading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            trust_remote_code=True,
            cache_dir=str(models_dir),
            revision="main"  # Pin to main revision for security
        )
        tokenizer.save_pretrained(str(local_path))
        print("✓ Tokenizer downloaded")
        
        # Download model
        print("Downloading model weights...")
        print("Note: Warnings about flash-attention can be safely ignored.")
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            trust_remote_code=True,
            cache_dir=str(models_dir),
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            low_cpu_mem_usage=True,
            attn_implementation="eager",  # Use eager attention to avoid flash-attention issues
            revision="main"  # Pin to main revision for security
        )
        model.save_pretrained(str(local_path))
        print("✓ Model downloaded")
        
        # Verify download by checking files exist
        print("\nVerifying download...")
        required_files = ["config.json", "tokenizer.json", "tokenizer_config.json"]
        model_files = list(local_path.glob("*.safetensors*"))
        
        missing_files = []
        for req_file in required_files:
            if not (local_path / req_file).exists():
                missing_files.append(req_file)
        
        if missing_files:
            print(f"❌ Missing files: {missing_files}")
            raise Exception("Download incomplete")
        
        if not model_files:
            print("❌ No model weight files found")
            raise Exception("Model weights not downloaded")
        
        print(f"✓ Found {len(model_files)} model weight files")
        print("✓ All required files present")
        
        print()
        print("=" * 60)
        print("✅ Phi-3 model successfully downloaded!")
        print("=" * 60)
        print()
        print(f"📂 Location: {local_path}")
        print(f"💾 Total size: {sum(f.stat().st_size for f in local_path.rglob('*') if f.is_file()) / (1024**3):.2f}GB")
        print()
        print("The model is now ready to use with LLM_PROVIDER=phi3")
        
    except Exception as e:
        print(f"\n❌ Error downloading model: {e}")
        print("Please check your internet connection and try again.")
        sys.exit(1)


if __name__ == "__main__":
    download_phi3_model()