"""OpenAI API STT provider implementation (example)."""

import asyncio
import time
from typing import Optional, Dict, Any, List, Callable
import numpy as np
from loguru import logger
import aiohttp
import os

from app.core.config import settings
from app.services.core.interfaces import STTInterface


class OpenAISTTService(STTInterface):
    """OpenAI API-based Speech-to-Text service."""
    
    def __init__(self, api_key: Optional[str] = None):
        """Initialize STT service."""
        self.api_key = api_key or settings.openai_api_key
        self._initialized = False
        
        # Processing queue
        self.audio_queue: asyncio.Queue = asyncio.Queue()
        self.processing_task: Optional[asyncio.Task] = None
        
        # Callbacks
        self.transcript_callbacks: List[Callable] = []
        
        # HTTP session
        self.session: Optional[aiohttp.ClientSession] = None
        
        logger.info("OpenAISTTService created")
    
    @property
    def is_initialized(self) -> bool:
        """Check if service is initialized."""
        return self._initialized
    
    async def initialize(self):
        """Initialize OpenAI STT service."""
        if self._initialized:
            return
        
        logger.info("Initializing OpenAISTTService...")
        
        try:
            if not self.api_key:
                raise ValueError("OpenAI API key not provided")
            
            # Create HTTP session
            self.session = aiohttp.ClientSession(
                headers={"Authorization": f"Bearer {self.api_key}"}
            )
            
            # Start processing task
            self.processing_task = asyncio.create_task(self._process_audio_queue())
            
            self._initialized = True
            logger.info("OpenAISTTService initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize OpenAISTTService: {e}")
            raise
    
    async def shutdown(self):
        """Shutdown STT service."""
        logger.info("Shutting down OpenAISTTService...")
        
        if self.processing_task:
            self.processing_task.cancel()
            try:
                await self.processing_task
            except asyncio.CancelledError:
                pass
        
        if self.session:
            await self.session.close()
        
        self._initialized = False
        logger.info("OpenAISTTService shutdown complete")
    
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
            raise RuntimeError("OpenAISTTService not initialized")
        
        start_time = time.time()
        
        try:
            # Add to processing queue
            await self.audio_queue.put({
                'audio': audio_data,
                'session_id': session_id,
                'timestamp': start_time
            })
            
            return {
                'status': 'processing',
                'session_id': session_id
            }
            
        except Exception as e:
            logger.error(f"Error in transcribe_audio: {e}")
            raise
    
    async def add_audio(self, audio_data: Dict[str, Any]):
        """Add audio data to processing queue."""
        if not self._initialized:
            raise RuntimeError("OpenAISTTService not initialized")
        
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
                
                # Process via API
                result = await self._transcribe_via_api(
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
    
    async def _transcribe_via_api(self, audio_data: np.ndarray, session_id: str) -> Dict[str, Any]:
        """Transcribe using OpenAI API."""
        try:
            # Convert audio to proper format
            if audio_data.dtype != np.float32:
                if audio_data.dtype == np.int16:
                    audio_data = audio_data.astype(np.float32) / 32768
                else:
                    audio_data = audio_data.astype(np.float32)
            
            # Convert to bytes (simulate WAV format for example)
            # In production, properly encode to WAV/MP3
            import io
            import wave
            
            buffer = io.BytesIO()
            with wave.open(buffer, 'wb') as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)  # 16-bit
                wav.setframerate(settings.sample_rate)
                # Convert back to int16 for WAV
                audio_int16 = (audio_data * 32768).astype(np.int16)
                wav.writeframes(audio_int16.tobytes())
            
            buffer.seek(0)
            
            # Make API request
            form_data = aiohttp.FormData()
            form_data.add_field('file', buffer, 
                              filename='audio.wav',
                              content_type='audio/wav')
            form_data.add_field('model', 'whisper-1')
            form_data.add_field('language', 'en')
            
            async with self.session.post(
                "https://api.openai.com/v1/audio/transcriptions",
                data=form_data
            ) as response:
                if response.status == 200:
                    data = await response.json()
                    return {
                        'session_id': session_id,
                        'text': data.get('text', '').strip(),
                        'status': 'completed'
                    }
                else:
                    error_text = await response.text()
                    logger.error(f"OpenAI API error: {error_text}")
                    return {
                        'session_id': session_id,
                        'text': '',
                        'error': error_text,
                        'status': 'error'
                    }
                    
        except Exception as e:
            logger.error(f"Error in API transcription: {e}")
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
            'queue_size': self.audio_queue.qsize() if self.audio_queue else 0,
            'provider': 'openai'
        }