"""OpenAI Whisper STT provider implementation."""

import asyncio
import time
from typing import Optional, Dict, Any, List, Callable
import numpy as np
import torch
import whisper
from loguru import logger

from app.core.config import settings
from app.services.core.interfaces import STTInterface


class WhisperSTTService(STTInterface):
    """OpenAI Whisper-based Speech-to-Text service."""
    
    def __init__(self):
        """Initialize STT service."""
        self.model = None
        self.device = None
        self._initialized = False
        
        # Processing queue
        self.audio_queue: asyncio.Queue = asyncio.Queue()
        self.processing_task: Optional[asyncio.Task] = None
        
        # Callbacks
        self.transcript_callbacks: List[Callable] = []
        
        logger.info("WhisperSTTService created")
    
    @property
    def is_initialized(self) -> bool:
        """Check if service is initialized."""
        return self._initialized
    
    async def initialize(self):
        """Initialize Whisper model."""
        if self._initialized:
            return
        
        logger.info("Initializing WhisperSTTService...")
        
        try:
            # Set device
            self.device = f"cuda:{settings.stt_gpu_id}" if torch.cuda.is_available() else "cpu"
            
            # Load Whisper model
            logger.info(f"Loading Whisper model '{settings.stt_model}' on {self.device}")
            
            # Run model loading in thread pool to avoid blocking
            loop = asyncio.get_event_loop()
            self.model = await loop.run_in_executor(
                None,
                self._load_model
            )
            
            # Start processing task
            self.processing_task = asyncio.create_task(self._process_audio_queue())
            
            self._initialized = True
            logger.info("WhisperSTTService initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize WhisperSTTService: {e}")
            raise
    
    def _load_model(self):
        """Load Whisper model (sync function for thread pool)."""
        # Load the model in float32 to avoid dtype mismatches
        model = whisper.load_model(
            settings.stt_model,
            device=self.device,
            download_root=None  # Use default cache directory
        )
        
        return model
    
    async def shutdown(self):
        """Shutdown STT service."""
        logger.info("Shutting down WhisperSTTService...")
        
        if self.processing_task:
            self.processing_task.cancel()
            try:
                await self.processing_task
            except asyncio.CancelledError:
                pass
        
        # Clear models from GPU memory
        if self.model:
            del self.model
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        self._initialized = False
        logger.info("WhisperSTTService shutdown complete")
    
    async def transcribe_audio(self, 
                             audio_data: np.ndarray,
                             session_id: str) -> Dict[str, Any]:
        """
        Transcribe audio data to text.
        
        Args:
            audio_data: Audio samples as numpy array
            session_id: Session ID for tracking
            
        Returns:
            Transcription result with text and metadata
        """
        if not self._initialized:
            raise RuntimeError("WhisperSTTService not initialized")
        
        start_time = time.time()
        
        try:
            # Add to processing queue
            await self.audio_queue.put({
                'audio': audio_data,
                'session_id': session_id,
                'timestamp': start_time
            })
            
            # Return immediately for low latency
            # Actual result will be delivered via callback
            return {
                'status': 'processing',
                'session_id': session_id
            }
            
        except Exception as e:
            logger.error(f"Error in transcribe_audio: {e}")
            raise
    
    async def add_audio(self, audio_data: Dict[str, Any]):
        """
        Add audio data to processing queue.
        
        Args:
            audio_data: Dict containing 'audio' (numpy array), 'session_id', 'timestamp'
        """
        if not self._initialized:
            raise RuntimeError("WhisperSTTService not initialized")
        
        try:
            await self.audio_queue.put(audio_data)
            logger.debug(f"Added audio to STT queue for session {audio_data['session_id']}")
        except Exception as e:
            logger.error(f"Error adding audio to STT queue: {e}")
            raise
    
    async def _process_audio_queue(self):
        """Process audio chunks from queue."""
        logger.info("Starting STT audio processing task")
        
        while self._initialized:
            try:
                # Get audio data from queue
                data = await self.audio_queue.get()
                
                # Process in thread pool to avoid blocking
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(
                    None,
                    self._transcribe_sync,
                    data['audio'],
                    data['session_id']
                )
                
                # Calculate latency
                latency = (time.time() - data['timestamp']) * 1000
                result['latency_ms'] = latency
                
                # Notify callbacks
                await self._notify_callbacks(result)
                
                logger.debug(f"STT processed audio for session {data['session_id']} "
                           f"in {latency:.2f}ms")
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in STT processing: {e}")
                await asyncio.sleep(0.1)
    
    def _transcribe_sync(self, audio_data: np.ndarray, session_id: str) -> Dict[str, Any]:
        """Synchronous transcription function."""
        try:
            # Ensure audio is float32 and properly normalized
            if audio_data.dtype != np.float32:
                if audio_data.dtype == np.int16:
                    # Proper int16 to float32 conversion
                    audio_data = audio_data.astype(np.float32) / 32768
                else:
                    audio_data = audio_data.astype(np.float32)

            # Ensure audio is in [-1, 1] range (in case it's already float32 but not normalized)
            if np.abs(audio_data).max() > 1.0:
                audio_data = audio_data / np.abs(audio_data).max()
            
            # Don't pad to 30 seconds - let Whisper handle variable length audio
            # Just ensure minimum length for stability
            min_length = settings.sample_rate * 0.1  # 100ms minimum
            if len(audio_data) < min_length:
                return {
                    'session_id': session_id,
                    'text': '',
                    'status': 'too_short'
                }

            # Optional: trim if extremely long (>30s) but don't pad short audio
            max_length = settings.sample_rate * 30
            if len(audio_data) > max_length:
                audio_data = audio_data[:max_length]
            
            # Transcribe with Whisper
            # Disable fp16 to avoid dtype conflicts
            fp16 = False  # Changed from: self.device.startswith("cuda")
            
            result = self.model.transcribe(
                audio_data,
                fp16=fp16,
                language="en",
                task="transcribe",
                temperature=0.0,  # Deterministic
                no_speech_threshold=0.3,  # Increase further from 0.7 to 0.8
                logprob_threshold=-1.5,   # More conservative (was -1.0)
                compression_ratio_threshold=3.0,  # More conservative (was 2.4)
                condition_on_previous_text=False,
                verbose=False,
                # ADD THESE:
                word_timestamps=True,  # Get word-level timestamps
                prepend_punctuations="\"'¿([{-",
                append_punctuations="\"'.。,，!！?？:：)]}、"
            )
            
            # Extract segments with timestamps
            segments = []
            if "segments" in result:
                for seg in result["segments"]:
                    segments.append({
                        "start": seg["start"],
                        "end": seg["end"],
                        "text": seg["text"].strip()
                    })
            
            return {
                'session_id': session_id,
                'text': result["text"].strip(),
                'segments': segments,
                'language': result.get("language", "en"),
                'status': 'completed'
            }
            
        except Exception as e:
            logger.error(f"Error in sync transcription: {e}")
            return {
                'session_id': session_id,
                'text': '',
                'error': str(e),
                'status': 'error'
            }
    
    def add_transcript_callback(self, callback: Callable):
        """Add callback for transcript results."""
        self.transcript_callbacks.append(callback)
    
    async def _notify_callbacks(self, result: Dict[str, Any]):
        """Notify all callbacks with transcript result."""
        for callback in self.transcript_callbacks:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(result)
                else:
                    callback(result)
            except Exception as e:
                logger.error(f"Error in transcript callback: {e}")
    
    def get_status(self) -> Dict[str, Any]:
        """Get STT service status."""
        return {
            'initialized': self._initialized,
            'device': self.device,
            'model': settings.stt_model,
            'queue_size': self.audio_queue.qsize() if self.audio_queue else 0,
            'provider': 'whisper'
        }