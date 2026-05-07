"""Test script for voice cloning functionality."""

import asyncio
import sys
import os
from pathlib import Path
import soundfile as sf
import numpy as np
from loguru import logger

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from app.services.tts_service import TTSService
from app.services.core.data_loader import DataLoaderService
from app.core.config import settings


async def test_voice_loading():
    """Test loading voice files from data directory."""
    logger.info("Testing voice file loading...")
    
    data_loader = DataLoaderService(settings.data_dir)
    await data_loader.load_voice_files()
    
    logger.info(f"Loaded {len(data_loader.voice_files)} voice files:")
    for voice_id, path in data_loader.voice_files.items():
        logger.info(f"  - {voice_id}: {path}")
    
    return data_loader


async def test_voice_synthesis(voice_file: str = None, text: str = None):
    """Test voice synthesis with cloned voice."""
    logger.info("Testing voice synthesis...")
    
    # Initialize TTS service
    tts = TTSService()
    await tts.initialize()
    
    # Default test text
    if not text:
        text = (
            "Hello, this is a test of the voice cloning system. "
            "I'm speaking with a cloned voice that should sound natural and clear. "
            "How does my voice sound to you?"
        )
    
    # Test with specified voice file
    if voice_file and os.path.exists(voice_file):
        logger.info(f"Using voice file: {voice_file}")
        tts.set_speaker_voice(voice_file)
        
        # Synthesize
        audio = await tts.synthesize_text(text, "test_session")
        
        if audio is not None:
            # Save output
            output_file = "test_cloned_voice.wav"
            sf.write(output_file, audio, settings.sample_rate)
            logger.success(f"Saved cloned voice output to: {output_file}")
            return True
        else:
            logger.error("Failed to synthesize with cloned voice")
            return False
    
    # Test default voice
    logger.info("Testing with default voice...")
    audio = await tts.synthesize_text(text, "test_default")
    
    if audio is not None:
        output_file = "test_default_voice.wav"
        sf.write(output_file, audio, settings.sample_rate)
        logger.success(f"Saved default voice output to: {output_file}")
    
    await tts.shutdown()
    return True


async def test_persona_voice_integration():
    """Test persona with voice integration."""
    logger.info("Testing persona voice integration...")
    
    # Load data
    data_loader = DataLoaderService(settings.data_dir)
    await data_loader.load_all_data()
    
    # Check personas with voices
    personas_with_voices = []
    for persona_id, persona in data_loader.personas.items():
        voice_id = persona.get("voice_id")
        if voice_id:
            voice_file = data_loader.get_voice_file(voice_id)
            if voice_file:
                personas_with_voices.append({
                    "persona_id": persona_id,
                    "name": persona.get("name"),
                    "voice_id": voice_id,
                    "voice_file": voice_file
                })
    
    logger.info(f"Found {len(personas_with_voices)} personas with voice files:")
    for p in personas_with_voices:
        logger.info(f"  - {p['persona_id']} ({p['name']}): {p['voice_id']}")
    
    # Test synthesis for each persona
    if personas_with_voices:
        tts = TTSService()
        await tts.initialize()
        
        for p in personas_with_voices[:1]:  # Test first persona only
            logger.info(f"Testing voice for {p['name']}...")
            
            tts.set_voice_for_persona(p['persona_id'], p['voice_file'])
            
            text = f"Hi, this is {p['name']}. I'm testing my cloned voice."
            audio = await tts.synthesize_text(text, f"test_{p['persona_id']}")
            
            if audio is not None:
                output_file = f"test_persona_{p['persona_id']}.wav"
                sf.write(output_file, audio, settings.sample_rate)
                logger.success(f"Saved persona voice to: {output_file}")
        
        await tts.shutdown()
    
    return True


async def create_sample_voice_file():
    """Create a sample voice file for testing."""
    logger.info("Creating sample voice file...")
    
    # Create a simple sine wave as placeholder
    duration = 15  # seconds
    sample_rate = 22050
    frequency = 440  # A4 note
    
    t = np.linspace(0, duration, int(sample_rate * duration))
    # Create a more complex waveform
    signal = np.sin(2 * np.pi * frequency * t)
    signal += 0.3 * np.sin(2 * np.pi * frequency * 2 * t)
    signal += 0.2 * np.sin(2 * np.pi * frequency * 3 * t)
    
    # Apply envelope
    envelope = np.exp(-t / duration * 2)
    signal = signal * envelope * 0.5
    
    # Save to voices directory
    voices_dir = Path(settings.data_dir) / "voices"
    voices_dir.mkdir(exist_ok=True)
    
    sample_file = voices_dir / "sample_voice.wav"
    sf.write(sample_file, signal, sample_rate)
    
    logger.info(f"Created sample voice file: {sample_file}")
    logger.warning("Note: This is just a test tone. Use real voice recordings for actual voice cloning.")
    
    return str(sample_file)


async def main():
    """Run all voice cloning tests."""
    logger.info("Voice Cloning Test Suite")
    logger.info("=" * 50)
    
    # Parse command line arguments
    import argparse
    parser = argparse.ArgumentParser(description="Test voice cloning functionality")
    parser.add_argument("--voice", type=str, help="Path to voice file to test")
    parser.add_argument("--text", type=str, help="Custom text to synthesize")
    parser.add_argument("--create-sample", action="store_true", help="Create a sample voice file")
    args = parser.parse_args()
    
    try:
        # Create sample if requested
        if args.create_sample:
            sample_file = await create_sample_voice_file()
            if args.voice is None:
                args.voice = sample_file
        
        # Test 1: Load voice files
        logger.info("\n1. Testing voice file loading...")
        data_loader = await test_voice_loading()
        
        # Test 2: Voice synthesis
        logger.info("\n2. Testing voice synthesis...")
        voice_file = args.voice
        if not voice_file and data_loader.voice_files:
            # Use first available voice file
            voice_file = list(data_loader.voice_files.values())[0]
        
        await test_voice_synthesis(voice_file, args.text)
        
        # Test 3: Persona integration
        logger.info("\n3. Testing persona voice integration...")
        await test_persona_voice_integration()
        
        logger.success("\nAll tests completed!")
        logger.info("\nTo use voice cloning:")
        logger.info("1. Place WAV files in data/voices/")
        logger.info("2. Update personas.yaml with voice_id")
        logger.info("3. The system will automatically use cloned voices")
        
    except Exception as e:
        logger.error(f"Test failed: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main())) 