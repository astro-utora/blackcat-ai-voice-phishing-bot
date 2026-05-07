#!/usr/bin/env python3
"""End-to-end test script for STT -> LLM -> TTS pipeline."""

import asyncio
import time
import sys
import os
import wave
import numpy as np
from pathlib import Path
from loguru import logger
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from app.services.core.service_factory import ServiceFactory
from app.services.core.vad_service import VADService
from app.core.config import settings

# Override providers for testing
settings.stt_provider = "assemblyai"
settings.llm_provider = "phi3"
settings.tts_provider = "elevenlabs"

# Disable GPU for testing on macOS
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

class PipelineTestRunner:
    """Test runner for end-to-end pipeline testing."""
    
    def __init__(self):
        """Initialize test runner."""
        self.stt_service = None
        self.llm_service = None
        self.tts_service = None
        self.vad_service = None
        
        # Test results
        self.results = {
            'stt_latency': [],
            'llm_latency': [],
            'tts_latency': [],
            'total_latency': [],
            'transcriptions': [],
            'responses': [],
            'audio_outputs': []
        }
        
        # Test audio file path
        self.test_audio_path = None
        
    async def setup(self):
        """Initialize all services."""
        logger.info("Setting up pipeline test services...")
        
        # Initialize services using ServiceFactory
        self.stt_service = ServiceFactory.create_stt_service()
        await self.stt_service.initialize()
        logger.info(f"STT service initialized with provider: {settings.stt_provider}")
        
        self.llm_service = ServiceFactory.create_llm_service()
        await self.llm_service.initialize()
        logger.info(f"LLM service initialized with provider: {settings.llm_provider}")
        
        self.tts_service = ServiceFactory.create_tts_service()
        await self.tts_service.initialize()
        logger.info(f"TTS service initialized with provider: {settings.tts_provider}")
        
        self.vad_service = VADService()
        await self.vad_service.initialize()
        logger.info("VAD service initialized")
        
        # Register callbacks
        self.stt_service.add_transcript_callback(self._on_stt_result)
        self.llm_service.add_response_callback(self._on_llm_result)
        self.tts_service.add_audio_callback(self._on_tts_result)
        
        logger.info("Pipeline setup complete")
        
    async def teardown(self):
        """Shutdown all services."""
        logger.info("Shutting down pipeline test services...")
        
        if self.stt_service:
            await self.stt_service.shutdown()
        if self.llm_service:
            await self.llm_service.shutdown()
        if self.tts_service:
            await self.tts_service.shutdown()
        if self.vad_service and hasattr(self.vad_service, 'shutdown'):
            await self.vad_service.shutdown()
            
        logger.info("Pipeline shutdown complete")
        
    def load_test_audio(self, audio_path: str = None):
        """Load test audio file."""
        if audio_path and os.path.exists(audio_path):
            self.test_audio_path = audio_path
        else:
            # Create synthetic test audio if no file provided
            logger.info("Creating synthetic test audio...")
            return self._create_synthetic_audio()
            
        # Load audio file
        with wave.open(self.test_audio_path, 'rb') as wav_file:
            sample_rate = wav_file.getframerate()
            n_channels = wav_file.getnchannels()
            n_frames = wav_file.getnframes()
            
            # Read audio data
            audio_data = wav_file.readframes(n_frames)
            
            # Convert to numpy array
            audio_np = np.frombuffer(audio_data, dtype=np.int16)
            
            # Convert to mono if stereo
            if n_channels == 2:
                audio_np = audio_np.reshape(-1, 2).mean(axis=1).astype(np.int16)
                
            # Convert to float32 normalized
            audio_float = audio_np.astype(np.float32) / 32768.0
            
            logger.info(f"Loaded audio: {n_frames} frames, {sample_rate}Hz, {n_channels} channels")
            
            return audio_float, sample_rate
            
    def _create_synthetic_audio(self):
        """Create synthetic audio for testing."""
        # For STT testing, we need speech-like audio, not just beeps
        # Create silence (since we're testing the pipeline, not actual STT accuracy)
        sample_rate = 16000
        duration = 2.0  # 2 seconds of silence
        
        # Create silence audio
        audio = np.zeros(int(sample_rate * duration))
        
        logger.info("Created synthetic silence audio for testing (STT will likely return empty)")
        
        return audio.astype(np.float32), sample_rate
        
    async def test_stt_component(self, audio_data: np.ndarray, sample_rate: int):
        """Test STT component independently."""
        logger.info("\n=== Testing STT Component ===")
        
        start_time = time.time()
        session_id = "test_stt_001"
        
        # Create a future to wait for result
        self.stt_result_future = asyncio.Future()
        
        # Send audio to STT
        await self.stt_service.add_audio({
            'audio': audio_data,
            'session_id': session_id,
            'timestamp': start_time
        })
        
        # Wait for result with timeout
        try:
            result = await asyncio.wait_for(self.stt_result_future, timeout=10.0)
            latency = (time.time() - start_time) * 1000
            
            logger.success(f"STT completed in {latency:.2f}ms")
            logger.info(f"Transcription: '{result.get('text', '')}'")
            
            self.results['stt_latency'].append(latency)
            self.results['transcriptions'].append(result.get('text', ''))
            
            return result.get('text', '')
            
        except asyncio.TimeoutError:
            logger.error("STT timeout after 10 seconds")
            return None
            
    async def test_llm_component(self, text: str):
        """Test LLM component independently."""
        logger.info("\n=== Testing LLM Component ===")
        
        if not text:
            text = "Hello, how can I help you today?"
            logger.info(f"Using default text: '{text}'")
            
        start_time = time.time()
        session_id = "test_llm_001"
        
        # Create persona and pretext context
        self.llm_service.create_context(
            session_id,
            {"name": "Test Assistant", "description": "A helpful AI assistant"},
            {"objective": "Test the pipeline", "approach": "Be helpful and concise"}
        )
        
        # Create a future to wait for result
        self.llm_result_future = asyncio.Future()
        
        # Send text to LLM
        await self.llm_service.generate_response(
            text=text,
            session_id=session_id,
            streaming=False
        )
        
        # Wait for result with timeout
        try:
            result = await asyncio.wait_for(self.llm_result_future, timeout=15.0)
            latency = (time.time() - start_time) * 1000
            
            logger.success(f"LLM completed in {latency:.2f}ms")
            logger.info(f"Response: '{result.get('text', '')}'")
            
            self.results['llm_latency'].append(latency)
            self.results['responses'].append(result.get('text', ''))
            
            return result.get('text', '')
            
        except asyncio.TimeoutError:
            logger.error("LLM timeout after 15 seconds")
            return None
            
    async def test_tts_component(self, text: str):
        """Test TTS component independently."""
        logger.info("\n=== Testing TTS Component ===")
        
        if not text:
            text = "This is a test of the text to speech system."
            logger.info(f"Using default text: '{text}'")
            
        start_time = time.time()
        session_id = "test_tts_001"
        
        # Create a future to wait for result
        self.tts_result_future = asyncio.Future()
        
        # Send text to TTS
        await self.tts_service.synthesize_text(
            text=text,
            session_id=session_id,
            streaming=False
        )
        
        # Wait for result with timeout
        try:
            result = await asyncio.wait_for(self.tts_result_future, timeout=10.0)
            latency = (time.time() - start_time) * 1000
            
            logger.success(f"TTS completed in {latency:.2f}ms")
            
            audio_data = result.get('audio')
            if audio_data is not None:
                logger.info(f"Generated audio: {len(audio_data)} samples")
                self.results['audio_outputs'].append(audio_data)
            
            self.results['tts_latency'].append(latency)
            
            return audio_data
            
        except asyncio.TimeoutError:
            logger.error("TTS timeout after 10 seconds")
            return None
            
    async def test_full_pipeline(self, audio_data: np.ndarray, sample_rate: int):
        """Test the full STT -> LLM -> TTS pipeline."""
        logger.info("\n=== Testing Full Pipeline ===")
        
        pipeline_start = time.time()
        
        # Step 1: STT
        transcription = await self.test_stt_component(audio_data, sample_rate)
        if not transcription:
            logger.warning("STT returned empty transcription - using default text")
            transcription = "Hello, I need help with my account"
            
        # Step 2: LLM
        response = await self.test_llm_component(transcription)
        if not response:
            logger.error("Pipeline failed at LLM stage")
            return
            
        # Step 3: TTS
        audio_output = await self.test_tts_component(response)
        if audio_output is None:
            logger.error("Pipeline failed at TTS stage")
            return
            
        total_latency = (time.time() - pipeline_start) * 1000
        self.results['total_latency'].append(total_latency)
        
        logger.success(f"\nPipeline completed successfully!")
        logger.info(f"Total latency: {total_latency:.2f}ms")
        logger.info(f"STT: '{transcription}' -> LLM: '{response}' -> TTS: {len(audio_output) if audio_output is not None else 0} samples")
        
    async def run_tests(self, audio_path: str = None):
        """Run all pipeline tests."""
        try:
            # Setup services
            await self.setup()
            
            # Load or create test audio
            audio_data, sample_rate = self.load_test_audio(audio_path)
            
            # Test individual components
            await self.test_stt_component(audio_data, sample_rate)
            await self.test_llm_component("Hello, I need help with my prescription.")
            await self.test_tts_component("I'd be happy to help you with your prescription.")
            
            # Test full pipeline
            await self.test_full_pipeline(audio_data, sample_rate)
            
            # Print summary
            self._print_summary()
            
        except Exception as e:
            logger.error(f"Test failed: {e}")
            raise
        finally:
            await self.teardown()
            
    def _print_summary(self):
        """Print test results summary."""
        logger.info("\n" + "="*50)
        logger.info("PIPELINE TEST SUMMARY")
        logger.info("="*50)
        
        if self.results['stt_latency']:
            avg_stt = np.mean(self.results['stt_latency'])
            logger.info(f"STT Average Latency: {avg_stt:.2f}ms")
            
        if self.results['llm_latency']:
            avg_llm = np.mean(self.results['llm_latency'])
            logger.info(f"LLM Average Latency: {avg_llm:.2f}ms")
            
        if self.results['tts_latency']:
            avg_tts = np.mean(self.results['tts_latency'])
            logger.info(f"TTS Average Latency: {avg_tts:.2f}ms")
            
        if self.results['total_latency']:
            avg_total = np.mean(self.results['total_latency'])
            logger.info(f"Total Pipeline Latency: {avg_total:.2f}ms")
            
        logger.info(f"\nTranscriptions: {len(self.results['transcriptions'])}")
        logger.info(f"LLM Responses: {len(self.results['responses'])}")
        logger.info(f"Audio Outputs: {len(self.results['audio_outputs'])}")
        
    # Callback handlers
    async def _on_stt_result(self, result: dict):
        """Handle STT result callback."""
        if hasattr(self, 'stt_result_future') and not self.stt_result_future.done():
            self.stt_result_future.set_result(result)
            
    async def _on_llm_result(self, result: dict):
        """Handle LLM result callback."""
        if result.get('type') == 'complete':
            if hasattr(self, 'llm_result_future') and not self.llm_result_future.done():
                self.llm_result_future.set_result(result)
                
    async def _on_tts_result(self, result: dict):
        """Handle TTS result callback."""
        if result.get('type') == 'complete':
            if hasattr(self, 'tts_result_future') and not self.tts_result_future.done():
                self.tts_result_future.set_result(result)


async def main():
    """Main test function."""
    # Check for test audio file argument
    audio_path = None
    if len(sys.argv) > 1:
        audio_path = sys.argv[1]
        logger.info(f"Using audio file: {audio_path}")
    else:
        logger.info("No audio file provided, will use synthetic audio")
        
    # Run tests
    runner = PipelineTestRunner()
    await runner.run_tests(audio_path)


if __name__ == "__main__":
    # Run the async main function
    asyncio.run(main())