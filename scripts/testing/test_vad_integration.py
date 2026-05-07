#!/usr/bin/env python3
"""Test script for VAD integration with the voice processing pipeline."""

import asyncio
import sys
import time
import numpy as np
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.services.core.vad_service import VADService
from app.services.stt_service import STTService
from app.models.call_session import CallSession
from app.core.config import settings

# Set up logging
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


async def test_vad_service():
    """Test VAD service functionality."""
    logger.info("Testing VAD service...")
    
    # Initialize VAD service
    vad_service = VADService(aggressiveness=2)
    await vad_service.initialize()
    
    # Create test session
    session_id = "test_session"
    vad_service.create_session(session_id)
    
    # Create test audio data (16-bit PCM, 16kHz)
    # Generate 1 second of test audio with some noise
    sample_rate = 16000
    duration = 1.0
    samples = int(sample_rate * duration)
    
    # Generate speech-like signal (sine wave with noise)
    t = np.linspace(0, duration, samples)
    signal = np.sin(2 * np.pi * 440 * t) * 0.3  # 440Hz tone
    noise = np.random.normal(0, 0.05, samples)
    audio_signal = signal + noise
    
    # Convert to 16-bit PCM
    audio_int16 = (audio_signal * 32767).astype(np.int16)
    audio_bytes = audio_int16.tobytes()
    
    # Process audio chunks
    chunk_size = int(sample_rate * 0.03)  # 30ms chunks
    speech_events = []
    
    def collect_speech_events(event):
        speech_events.append(event)
    
    vad_service.add_speech_callback(collect_speech_events)
    
    logger.info(f"Processing {len(audio_bytes)} bytes of audio in chunks...")
    
    for i in range(0, len(audio_bytes), chunk_size * 2):  # *2 for 16-bit
        chunk = audio_bytes[i:i + chunk_size * 2]
        speech_event = await vad_service.process_audio_chunk(session_id, chunk)
        
        if speech_event:
            logger.info(f"Speech event detected: {speech_event['duration_seconds']:.2f}s")
    
    # Add silence to trigger end of speech
    silence = np.zeros(int(sample_rate * 0.6), dtype=np.int16)  # 600ms silence
    silence_bytes = silence.tobytes()
    
    for i in range(0, len(silence_bytes), chunk_size * 2):
        chunk = silence_bytes[i:i + chunk_size * 2]
        speech_event = await vad_service.process_audio_chunk(session_id, chunk)
        
        if speech_event:
            logger.info(f"Final speech event: {speech_event['duration_seconds']:.2f}s")
    
    # Get session stats
    stats = vad_service.get_session_stats(session_id)
    logger.info(f"VAD session stats: {stats}")
    
    # Cleanup
    vad_service.remove_session(session_id)
    
    logger.info(f"VAD test completed. Speech events detected: {len(speech_events)}")
    return len(speech_events) > 0


async def test_pipeline_integration():
    """Test the integrated VAD → STT pipeline."""
    logger.info("Testing VAD → STT pipeline integration...")
    
    try:
        # Initialize services
        vad_service = VADService(aggressiveness=2)
        await vad_service.initialize()
        
        stt_service = STTService()
        await stt_service.initialize()
        
        # Create test call session
        session = CallSession(
            call_id="test_call",
            phone_number="test",
            persona_id="test",
            pretext_id="test",
            stt_service=stt_service,
            vad_service=vad_service
        )
        
        # Track transcription results
        transcription_results = []
        
        async def collect_transcriptions(result):
            transcription_results.append(result)
        
        stt_service.add_transcript_callback(collect_transcriptions)
        
        # Start session
        await session.start()
        
        # Generate test speech audio
        sample_rate = 16000
        duration = 2.0  # 2 seconds
        samples = int(sample_rate * duration)
        
        # Generate more complex speech-like signal
        t = np.linspace(0, duration, samples)
        # Multiple frequency components to simulate speech
        signal = (np.sin(2 * np.pi * 300 * t) * 0.2 +
                 np.sin(2 * np.pi * 800 * t) * 0.15 +
                 np.sin(2 * np.pi * 1200 * t) * 0.1)
        
        # Add some noise
        noise = np.random.normal(0, 0.02, samples)
        audio_signal = signal + noise
        
        # Apply envelope to make it more speech-like
        envelope = np.exp(-((t - duration/2) / (duration/4))**2)
        audio_signal *= envelope
        
        # Convert to bytes
        audio_int16 = (audio_signal * 32767).astype(np.int16)
        audio_bytes = audio_int16.tobytes()
        
        # Feed audio to session in chunks
        chunk_size = int(sample_rate * 0.03) * 2  # 30ms chunks in bytes
        
        logger.info("Feeding audio to call session...")
        for i in range(0, len(audio_bytes), chunk_size):
            chunk = audio_bytes[i:i + chunk_size]
            await session.add_inbound_audio(chunk)
            await asyncio.sleep(0.01)  # Small delay to simulate real-time
        
        # Add silence to trigger speech end
        silence = np.zeros(int(sample_rate * 1.0), dtype=np.int16)
        silence_bytes = silence.tobytes()
        
        for i in range(0, len(silence_bytes), chunk_size):
            chunk = silence_bytes[i:i + chunk_size]
            await session.add_inbound_audio(chunk)
            await asyncio.sleep(0.01)
        
        # Wait for processing
        logger.info("Waiting for processing to complete...")
        await asyncio.sleep(3)
        
        # Check results
        logger.info(f"Transcription results received: {len(transcription_results)}")
        for i, result in enumerate(transcription_results):
            logger.info(f"Result {i+1}: {result}")
        
        # Stop session
        await session.stop()
        
        # Shutdown services
        await stt_service.shutdown()
        
        logger.info("Pipeline integration test completed")
        return len(transcription_results) > 0
        
    except Exception as e:
        logger.error(f"Pipeline integration test failed: {e}")
        return False


async def main():
    """Run all tests."""
    logger.info("Starting VAD integration tests...")
    
    # Test 1: VAD service functionality
    vad_success = await test_vad_service()
    logger.info(f"VAD service test: {'PASSED' if vad_success else 'FAILED'}")
    
    # Test 2: Pipeline integration (requires Whisper model)
    pipeline_success = await test_pipeline_integration()
    logger.info(f"Pipeline integration test: {'PASSED' if pipeline_success else 'FAILED'}")
    
    overall_success = vad_success and pipeline_success
    logger.info(f"Overall result: {'ALL TESTS PASSED' if overall_success else 'SOME TESTS FAILED'}")
    
    return 0 if overall_success else 1


if __name__ == "__main__":
    exit_code = asyncio.run(main())
    sys.exit(exit_code) 