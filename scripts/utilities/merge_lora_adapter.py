"""Script to merge LoRA adapters with base models for vLLM compatibility."""

import argparse
import os
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from loguru import logger


def merge_lora_adapter(
    base_model_name: str,
    adapter_path: str,
    output_path: str,
    push_to_hub: bool = False
):
    """Merge LoRA adapter with base model to create a full model."""
    logger.info(f"Loading base model: {base_model_name}")
    
    # Load base model
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    
    logger.info(f"Loading LoRA adapter from: {adapter_path}")
    
    # Load LoRA adapter
    model = PeftModel.from_pretrained(base_model, adapter_path)
    
    logger.info("Merging adapter with base model...")
    
    # Merge adapter weights with base model
    model = model.merge_and_unload()
    
    # Save merged model
    logger.info(f"Saving merged model to: {output_path}")
    model.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)
    
    # Copy any additional files from adapter directory
    for file in ["training_info.yaml", "README.md"]:
        src = os.path.join(adapter_path, file)
        dst = os.path.join(output_path, file)
        if os.path.exists(src):
            import shutil
            shutil.copy2(src, dst)
    
    logger.info("Merge completed successfully!")
    
    if push_to_hub:
        logger.info("Pushing to Hugging Face Hub...")
        model.push_to_hub(output_path.split("/")[-1])
        tokenizer.push_to_hub(output_path.split("/")[-1])
    
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Merge LoRA adapter with base model for vLLM"
    )
    parser.add_argument(
        "adapter_path",
        type=str,
        help="Path to LoRA adapter directory"
    )
    parser.add_argument(
        "--base-model",
        type=str,
        required=True,
        help="Base model name or path"
    )
    parser.add_argument(
        "--output-path",
        type=str,
        required=True,
        help="Output directory for merged model"
    )
    parser.add_argument(
        "--push-to-hub",
        action="store_true",
        help="Push merged model to Hugging Face Hub"
    )
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_path, exist_ok=True)
    
    # Merge adapter
    merge_lora_adapter(
        base_model_name=args.base_model,
        adapter_path=args.adapter_path,
        output_path=args.output_path,
        push_to_hub=args.push_to_hub
    )


if __name__ == "__main__":
    main() 