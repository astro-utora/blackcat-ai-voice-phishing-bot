#!/usr/bin/env python3
"""
Fixed audio capture test that ensures microphone properly captures user responses.
"""

import asyncio
import sys
import os
import time
from pathlib import Path
import numpy as np
import sounddevice as sd
import threading
import queue
from loguru import logger

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from dotenv import load_dotenv
env_path = Path(__file__).parent.parent.parent / ".env"
load_dotenv(env_path)

from app.services.core.service_factory import ServiceFactory


class FixedAudioCapture:
    """Fixed audio capture that properly handles microphone input."""
    
    def __init__(self):
        self.audio_queue = queue.Queue()
        self.is_recording = False
        self.captured_audio = []
        
    def audio_callback(self, indata, frames, time_info, status):
        """Callback for real-time audio streaming."""
        if status:
            logger.warning(f"Audio callback status: {status}")
        
        if self.is_recording:
            # Store audio
            self.audio_queue.put(indata.copy())
            self.captured_audio.append(indata.copy())
            
            # Log audio levels periodically
            if len(self.captured_audio) % 20 == 1:  # Every second at 50ms chunks
                level = np.abs(indata).mean()
                if level > 0.001:
                    logger.info(f"🎤 Audio detected: level={level:.6f}")
    
    async def test_audio_capture_with_stt(self, duration: float = 5.0):
        """Test audio capture with STT service."""
        logger.info("=" * 60)
        logger.info("AUDIO CAPTURE TEST WITH STT")
        logger.info("=" * 60)
        
        # Initialize STT service
        logger.info("Initializing STT service...")
        stt_service = ServiceFactory.create_stt_service()
        await stt_service.initialize()
        
        session_id = f"test_{int(time.time()*1000)}"
        
        # Set up transcript callback
        transcript_received = asyncio.Event()
        final_transcript = {"text": ""}
        
        def transcript_callback(result):
            if result.get('type') == 'transcript':
                text = result.get('text', '')
                logger.info(f"Transcript update: '{text}'")
                final_transcript['text'] = text
                if result.get('status') == 'completed':
                    transcript_received.set()
        
        stt_service.add_transcript_callback(transcript_callback)
        
        # Start STT session
        await stt_service.add_audio({
            'type': 'session_start',
            'session_id': session_id,
            'timestamp': time.time()
        })
        
        # Clear audio queue
        while not self.audio_queue.empty():
            self.audio_queue.get()
        self.captured_audio = []
        
        # Start recording
        sample_rate = 16000
        blocksize = int(sample_rate * 0.05)  # 50ms blocks
        
        logger.info(f"\n🎤 RECORDING FOR {duration} SECONDS...")
        logger.info("Please speak now!")
        
        self.is_recording = True
        
        # Create audio stream
        stream = sd.InputStream(
            callback=self.audio_callback,
            channels=1,
            samplerate=sample_rate,
            dtype='float32',
            blocksize=blocksize
        )
        
        try:
            stream.start()
            
            # Process audio in real-time
            start_time = time.time()
            chunks_sent = 0
            
            while time.time() - start_time < duration:
                try:
                    # Get audio chunk with short timeout
                    audio_chunk = self.audio_queue.get(timeout=0.05)
                    
                    # Send to STT
                    await stt_service.add_audio({
                        'type': 'speech_frame',
                        'audio': audio_chunk.squeeze(),
                        'session_id': session_id,
                        'timestamp': time.time()
                    })
                    chunks_sent += 1
                    
                    # Log progress
                    if chunks_sent % 20 == 0:
                        logger.debug(f"Sent {chunks_sent} chunks to STT")
                        
                except queue.Empty:
                    continue
                except Exception as e:
                    logger.error(f"Error processing audio: {e}")
            
            logger.info(f"🔴 Recording stopped. Sent {chunks_sent} chunks to STT")
            
        finally:
            self.is_recording = False
            stream.stop()
            stream.close()
        
        # Send end-of-speech signal
        await stt_service.add_audio({
            'type': 'speech_segment',
            'session_id': session_id,
            'timestamp': time.time()
        })
        
        # Wait for transcript
        logger.info("⏳ Waiting for transcript...")
        try:
            await asyncio.wait_for(transcript_received.wait(), timeout=3.0)
            logger.success(f"✅ Transcript received: '{final_transcript['text']}'")
        except asyncio.TimeoutError:
            logger.warning(f"Transcript timeout. Best result: '{final_transcript['text']}'")
        
        # Analyze captured audio
        if self.captured_audio:
            all_audio = np.concatenate(self.captured_audio)
            avg_level = np.abs(all_audio).mean()
            max_level = np.abs(all_audio).max()
            
            logger.info(f"\nAudio Analysis:")
            logger.info(f"  Total samples: {len(all_audio)}")
            logger.info(f"  Duration: {len(all_audio)/sample_rate:.2f}s")
            logger.info(f"  Average level: {avg_level:.6f}")
            logger.info(f"  Maximum level: {max_level:.6f}")
            
            if avg_level > 0.0001:
                logger.success("✅ Audio captured successfully")
            else:
                logger.error("❌ No audio detected - check microphone")
        
        # Cleanup
        await stt_service.shutdown()
        
        return final_transcript['text']
    
    async def test_simple_recording(self, duration: float = 3.0):
        """Simple recording test without STT."""
        logger.info("\n" + "=" * 60)
        logger.info("SIMPLE RECORDING TEST")
        logger.info("=" * 60)
        
        sample_rate = 16000
        logger.info(f"Recording for {duration} seconds at {sample_rate}Hz...")
        logger.info("Please speak now!")
        
        # Record audio directly
        recording = sd.rec(int(duration * sample_rate), 
                          samplerate=sample_rate, 
                          channels=1, 
                          dtype='float32')
        sd.wait()  # Wait for recording to complete
        
        # Analyze recording
        avg_level = np.abs(recording).mean()
        max_level = np.abs(recording).max()
        
        logger.info(f"\nRecording Analysis:")
        logger.info(f"  Shape: {recording.shape}")
        logger.info(f"  Average level: {avg_level:.6f}")
        logger.info(f"  Maximum level: {max_level:.6f}")
        
        # Check if audio was captured
        if avg_level > 0.0001 and max_level > 0.001:
            logger.success("✅ Microphone is working!")
            
            # Find periods of speech
            threshold = 0.01
            speech_samples = np.where(np.abs(recording) > threshold)[0]
            if len(speech_samples) > 0:
                speech_start = speech_samples[0] / sample_rate
                speech_end = speech_samples[-1] / sample_rate
                logger.info(f"  Speech detected from {speech_start:.2f}s to {speech_end:.2f}s")
        else:
            logger.error("❌ No audio detected!")
            logger.info("Possible issues:")
            logger.info("  1. Microphone is muted")
            logger.info("  2. Wrong microphone selected") 
            logger.info("  3. Microphone permissions not granted")
        
        return recording


async def main():
    """Test audio capture."""
    test = FixedAudioCapture()
    
    # First do simple recording test
    logger.info("Starting simple recording test...")
    await test.test_simple_recording(duration=3.0)
    
    # Then test with STT
    logger.info("\nStarting STT test...")
    transcript = await test.test_audio_capture_with_stt(duration=5.0)
    
    if transcript:
        logger.success(f"\n🎉 SUCCESS! Captured and transcribed: '{transcript}'")
    else:
        logger.error("\n❌ Failed to capture/transcribe audio")
        logger.info("\nTroubleshooting:")
        logger.info("1. Check microphone permissions")
        logger.info("2. Ensure microphone is not muted")
        logger.info("3. Try speaking louder")
        logger.info("4. Check ASSEMBLY_API_KEY in .env file")


if __name__ == "__main__":
    asyncio.run(main())