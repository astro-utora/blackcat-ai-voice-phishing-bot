"""Test script for fine-tuned models."""

import asyncio
import os
import sys
from pathlib import Path
import yaml
from loguru import logger

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from app.core.config import settings
from app.services.llm_service import LLMService
from app.services.core.data_loader import DataLoaderService


async def test_fine_tuned_model():
    """Test fine-tuned model integration."""
    logger.info("Testing fine-tuned model configuration...")
    
    # Check configuration
    if not settings.use_fine_tuned_llm:
        logger.warning("Fine-tuned model is not enabled. Set USE_FINE_TUNED_LLM=true in .env")
        return
    
    if not settings.fine_tuned_llm_path:
        logger.error("Fine-tuned model path not set. Set FINE_TUNED_LLM_PATH in .env")
        return
    
    # Check if model path exists
    model_path = Path(settings.fine_tuned_llm_path)
    if not model_path.exists():
        logger.error(f"Model path does not exist: {model_path}")
        return
    
    logger.info(f"Using fine-tuned model from: {model_path}")
    
    # Check for model files
    required_files = ["config.json", "pytorch_model.bin", "tokenizer_config.json"]
    missing_files = []
    
    for file in required_files:
        if not (model_path / file).exists():
            # Check for sharded models
            if file == "pytorch_model.bin":
                if not any(model_path.glob("pytorch_model-*.bin")):
                    missing_files.append(file)
            else:
                missing_files.append(file)
    
    if missing_files:
        logger.warning(f"Missing model files: {missing_files}")
    
    # Check for LoRA adapter
    if (model_path / "adapter_config.json").exists():
        logger.warning("LoRA adapter detected. Make sure to merge it first using:")
        logger.warning(f"python scripts/merge_lora_adapter.py {model_path} --base-model <base_model> --output-path <merged_path>")
        return
    
    # Initialize services
    logger.info("Initializing LLM service...")
    
    # Load data service for personas and pretexts
    data_loader = DataLoaderService(settings.data_dir)
    await data_loader.start()
    
    # Initialize LLM service
    llm_service = LLMService()
    
    try:
        await llm_service.initialize()
        logger.success("LLM service initialized successfully!")
        
        # Test generation
        logger.info("Testing model generation...")
        
        # Get a persona and pretext
        personas = data_loader.get_personas()
        pretexts = data_loader.get_pretexts()
        
        if personas and pretexts:
            persona = list(personas.values())[0]
            pretext = list(pretexts.values())[0]
            
            # Create context
            session_id = "test_session"
            llm_service.create_context(session_id, persona, pretext)
            
            # Test messages
            test_messages = [
                "Hello, how can I help you today?",
                "I'm having trouble with my computer",
                "Can you help me fix it?"
            ]
            
            for message in test_messages:
                logger.info(f"User: {message}")
                
                # Generate response
                response_collected = []
                
                async def collect_response(result):
                    if result['type'] == 'token':
                        response_collected.append(result['token'])
                    elif result['type'] == 'complete':
                        full_response = ''.join(response_collected)
                        logger.info(f"Assistant: {result['text']}")
                        logger.info(f"Latency: {result['latency_ms']:.2f}ms")
                
                llm_service.add_response_callback(collect_response)
                
                # Generate
                await llm_service.generate_response(message, session_id)
                
                # Wait for response
                await asyncio.sleep(2)
        
        # Show model info
        status = llm_service.get_status()
        logger.info(f"Model status: {status}")
        
    except Exception as e:
        logger.error(f"Error testing model: {e}")
        return
    
    finally:
        await llm_service.shutdown()
        await data_loader.stop()
    
    logger.success("Fine-tuned model test completed!")


async def check_training_info(model_path: Path):
    """Check training information if available."""
    training_info_path = model_path / "training_info.yaml"
    
    if training_info_path.exists():
        logger.info("Found training information:")
        with open(training_info_path) as f:
            info = yaml.safe_load(f)
        
        for key, value in info.items():
            logger.info(f"  {key}: {value}")


def main():
    """Main function."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Test fine-tuned model")
    parser.add_argument(
        "--model-path",
        type=str,
        help="Override model path from environment"
    )
    
    args = parser.parse_args()
    
    if args.model_path:
        settings.fine_tuned_llm_path = args.model_path
        settings.use_fine_tuned_llm = True
    
    # Run async test
    asyncio.run(test_fine_tuned_model())
    
    # Check training info
    if settings.fine_tuned_llm_path:
        asyncio.run(check_training_info(Path(settings.fine_tuned_llm_path)))


if __name__ == "__main__":
    main() 