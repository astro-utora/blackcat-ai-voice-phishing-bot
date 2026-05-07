#!/usr/bin/env python3
"""Simple test for TTS service."""

import asyncio
import sys
import os
from pathlib import Path
from loguru import logger
from dotenv import load_dotenv

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent.parent))

# Load environment variables
env_path = Path(__file__).parent.parent.parent / ".env"
load_dotenv(env_path)

from app.services.core.service_factory import ServiceFactory


async def test_tts():
    """Test TTS service directly."""
    logger.info("Testing TTS service...")
    
    # Create TTS service
    tts_service = ServiceFactory.create_tts_service(provider="elevenlabs")
    
    # Initialize
    await tts_service.initialize()
    
    # Check status
    status = tts_service.get_status()
    logger.info(f"TTS status: {status}")
    
    # Test synthesize
    session_id = "test_123"
    text = "To answer your question, the capital city of California is Sacramento"
    
    logger.info(f"Synthesizing text: {text}")
    
    # Set up future for result
    result_future = asyncio.Future()
    
    def callback(result):
        logger.info(f"Callback received: type={result.get('type')}")
        if result.get('type') == 'complete':
            result_future.set_result(result)
        elif result.get('type') == 'error':
            logger.error(f"TTS error: {result.get('error')}")
            result_future.set_exception(Exception(result.get('error')))
    
    tts_service.add_audio_callback(callback)
    
    # Synthesize
    result = await tts_service.synthesize_text(
        text=text,
        session_id=session_id,
        streaming=False,
        voice_id="21m00Tcm4TlvDq8ikWAM"
    )
    logger.info(f"Synthesize returned: {result}")
    
    # Wait for result
    try:
        result = await asyncio.wait_for(result_future, timeout=15.0)
        logger.info(f"TTS completed! Audio length: {len(result.get('audio', []))} samples")
        
        # Save audio
        if 'audio' in result:
            import soundfile as sf
            output_file = "test_tts_output.wav"
            sf.write(output_file, result['audio'], 22050)
            logger.info(f"Audio saved to {output_file}")
            
    except asyncio.TimeoutError:
        logger.error("TTS timeout!")
    except Exception as e:
        logger.error(f"TTS error: {e}")
        
    # Shutdown
    await tts_service.shutdown()


if __name__ == "__main__":
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    
    asyncio.run(test_tts())