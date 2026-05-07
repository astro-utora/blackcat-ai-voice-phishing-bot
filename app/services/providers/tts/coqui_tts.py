"""Coqui TTS provider implementation."""

import asyncio
import time
from typing import Optional, Dict, Any, List, Callable
import numpy as np
import torch
from TTS.api import TTS
from loguru import logger
import os

from app.core.config import settings
from app.services.core.interfaces import TTSInterface


class CoquiTTSService(TTSInterface):
    """Coqui XTTS v2 based Text-to-Speech service."""
    
    def __init__(self):
        """Initialize TTS service."""
        self.tts = None
        self.device = None
        self._initialized = False
        
        # Voice settings
        self.speaker_wav = None
        self.language = "en"
        
        # Processing queue
        self.text_queue: asyncio.Queue = asyncio.Queue()
        self.processing_task: Optional[asyncio.Task] = None
        
        # Callbacks
        self.audio_callbacks: List[Callable] = []
        
        # Persona service (will be injected)
        self.persona_service = None
        self.audio_mixing_service = None
        
        logger.info("CoquiTTSService created")
    
    @property
    def is_initialized(self) -> bool:
        """Check if service is initialized."""
        return self._initialized
    
    async def initialize(self):
        """Initialize Coqui TTS model."""
        if self._initialized:
            return
        
        logger.info("Initializing CoquiTTSService...")
        
        try:
            # Set device
            self.device = f"cuda:{settings.tts_gpu_id}" if torch.cuda.is_available() else "cpu"
            
            # Load model in thread pool
            loop = asyncio.get_event_loop()
            self.tts = await loop.run_in_executor(
                None,
                self._load_model
            )
            
            # Initialize persona and audio mixing services if available
            await self._initialize_support_services()
            
            # Start processing task
            self.processing_task = asyncio.create_task(self._process_text_queue())
            
            self._initialized = True
            logger.info("CoquiTTSService initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize CoquiTTSService: {e}")
            raise
    
    def _load_model(self):
        """Load TTS model (sync function for thread pool)."""
        # Initialize TTS with XTTS v2
        tts = TTS(settings.tts_model, progress_bar=False).to(self.device)
        
        # Load speaker reference if available
        # In production, you'd load a reference voice file here
        # self.speaker_wav = "path/to/speaker/reference.wav"
        
        return tts
    
    async def _initialize_support_services(self):
        """Initialize persona and audio mixing services if available."""
        try:
            # Try to get services from state
            from app.core import state as app_state
            data_loader = app_state.get_data_loader()
            
            if data_loader:
                # Import and initialize persona service
                from app.services.support import PersonaService
                personas = data_loader.personas or {}
                pretexts = data_loader.pretexts or {}
                voice_mappings = data_loader.voice_mappings or {}
                acronyms = data_loader.acronyms or {}
                
                self.persona_service = PersonaService(
                    personas, pretexts, voice_mappings, acronyms
                )
                logger.info("PersonaService initialized for Coqui TTS")
                
                # Initialize audio mixing service
                from app.services.support import AudioMixingService
                noise_dir = os.path.join(settings.data_dir, "noise")
                if os.path.exists(noise_dir):
                    self.audio_mixing_service = AudioMixingService(noise_dir)
                    logger.info("AudioMixingService initialized for Coqui TTS")
                    
        except Exception as e:
            logger.warning(f"Could not initialize support services: {e}")
    
    async def shutdown(self):
        """Shutdown TTS service."""
        logger.info("Shutting down CoquiTTSService...")
        
        if self.processing_task:
            self.processing_task.cancel()
            try:
                await self.processing_task
            except asyncio.CancelledError:
                pass
        
        # Clear model from memory
        if self.tts:
            del self.tts
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        self._initialized = False
        logger.info("CoquiTTSService shutdown complete")
    
    async def synthesize_text(self,
                            text: str,
                            session_id: str,
                            streaming: bool = True,
                            persona_id: Optional[str] = None,
                            voice_id: Optional[str] = None,
                            voice_settings: Optional[Dict[str, Any]] = None,
                            audio_mixing: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Synthesize text to speech with persona and mixing support.
        
        Args:
            text: Text to synthesize
            session_id: Session ID for tracking
            streaming: Whether to stream audio chunks
            persona_id: Optional persona ID for voice characteristics
            voice_id: Optional specific voice ID (overrides persona)
            voice_settings: Optional voice settings (overrides defaults)
            audio_mixing: Optional audio mixing configuration
            
        Returns:
            Synthesis result
        """
        if not self._initialized:
            raise RuntimeError("CoquiTTSService not initialized")
        
        start_time = time.time()
        
        try:
            # Add to processing queue
            request_id = f"{session_id}_{int(time.time() * 1000)}"
            
            await self.text_queue.put({
                'request_id': request_id,
                'text': text,
                'session_id': session_id,
                'timestamp': start_time,
                'streaming': streaming,
                'persona_id': persona_id,
                'voice_id': voice_id,
                'voice_settings': voice_settings,
                'audio_mixing': audio_mixing
            })
            
            return {
                'status': 'processing',
                'request_id': request_id,
                'session_id': session_id
            }
            
        except Exception as e:
            logger.error(f"Error in synthesize_text: {e}")
            raise
    
    async def _process_text_queue(self):
        """Process text synthesis requests from queue."""
        logger.info("Starting TTS text processing task")
        
        while self._initialized:
            try:
                # Get request from queue
                request = await self.text_queue.get()
                
                if request['streaming']:
                    await self._synthesize_streaming(request)
                else:
                    await self._synthesize_complete(request)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in TTS processing: {e}")
                await asyncio.sleep(0.1)
    
    async def _synthesize_streaming(self, request: Dict):
        """Synthesize with streaming audio chunks."""
        try:
            # Run synthesis in thread pool
            loop = asyncio.get_event_loop()
            
            # For XTTS v2, we need to synthesize in chunks
            # Split text into sentences for better streaming
            sentences = self._split_into_sentences(request['text'])
            
            first_chunk_time = None
            all_audio_chunks = []
            
            for i, sentence in enumerate(sentences):
                if not sentence.strip():
                    continue
                
                # Synthesize sentence
                audio_chunk = await loop.run_in_executor(
                    None,
                    self._synthesize_sync,
                    sentence,
                    request
                )
                
                if audio_chunk is not None:
                    if first_chunk_time is None:
                        first_chunk_time = time.time()
                        first_chunk_latency = (first_chunk_time - request['timestamp']) * 1000
                        logger.debug(f"TTS first chunk latency: {first_chunk_latency:.2f}ms")
                    
                    all_audio_chunks.append(audio_chunk)
                    
                    # Stream audio chunk
                    await self._notify_callbacks({
                        'type': 'audio_chunk',
                        'session_id': request['session_id'],
                        'request_id': request['request_id'],
                        'audio': audio_chunk,
                        'chunk_index': i,
                        'is_final': i == len(sentences) - 1
                    })
            
            # Calculate total latency
            total_latency = (time.time() - request['timestamp']) * 1000
            
            # Concatenate all audio
            if all_audio_chunks:
                full_audio = np.concatenate(all_audio_chunks)
            else:
                full_audio = np.array([])
            
            # Send completion
            await self._notify_callbacks({
                'type': 'complete',
                'session_id': request['session_id'],
                'request_id': request['request_id'],
                'audio': full_audio,
                'latency_ms': total_latency,
                'first_chunk_latency_ms': first_chunk_latency if first_chunk_time else 0
            })
            
        except Exception as e:
            logger.error(f"Error in streaming synthesis: {e}")
            await self._notify_callbacks({
                'type': 'error',
                'session_id': request['session_id'],
                'request_id': request['request_id'],
                'error': str(e)
            })
    
    async def _synthesize_complete(self, request: Dict):
        """Synthesize complete audio without streaming."""
        try:
            # Run synthesis in thread pool
            loop = asyncio.get_event_loop()
            audio = await loop.run_in_executor(
                None,
                self._synthesize_sync,
                request['text'],
                request
            )
            
            # Calculate latency
            latency = (time.time() - request['timestamp']) * 1000
            
            # Send result
            await self._notify_callbacks({
                'type': 'complete',
                'session_id': request['session_id'],
                'request_id': request['request_id'],
                'audio': audio,
                'latency_ms': latency
            })
            
        except Exception as e:
            logger.error(f"Error in complete synthesis: {e}")
            await self._notify_callbacks({
                'type': 'error',
                'session_id': request['session_id'],
                'request_id': request['request_id'],
                'error': str(e)
            })
    
    def _synthesize_sync(self, text: str, request: Dict) -> Optional[np.ndarray]:
        """Synchronous synthesis function with persona support."""
        try:
            # Extract request data
            if isinstance(request, dict):
                persona_id = request.get('persona_id')
                voice_id = request.get('voice_id')
                session_id = request.get('session_id', '')
            else:
                # Legacy support - request is session_id
                persona_id = None
                voice_id = None
                session_id = request
            
            # Apply persona preprocessing if available
            if persona_id and self.persona_service:
                # Preprocess text for persona
                text = self.persona_service.preprocess_text_for_persona(text, persona_id)
                
                # Get persona voice file if available
                from app.core import state as app_state
                data_loader = app_state.get_data_loader()
                if data_loader:
                    persona_voice_file = data_loader.get_persona_voice(persona_id)
                    if persona_voice_file:
                        self.speaker_wav = persona_voice_file
            
            # Synthesize with XTTS v2
            if self.speaker_wav and os.path.exists(self.speaker_wav):
                # Use voice cloning with reference audio
                audio = self.tts.tts(
                    text=text,
                    speaker_wav=self.speaker_wav,
                    language=self.language,
                    split_sentences=False,
                    speed=1.2
                )
            else:
                # Use default voice
                audio = self.tts.tts(
                    text=text,
                    language=self.language,
                    split_sentences=False,
                    speed=1.2
                )
            
            # Convert to numpy array
            if isinstance(audio, list):
                audio = np.array(audio, dtype=np.float32)
            
            # Ensure proper format
            if audio.dtype != np.float32:
                audio = audio.astype(np.float32)
            
            # Normalize audio
            if np.abs(audio).max() > 1.0:
                audio = audio / np.abs(audio).max()
            
            return audio
            
        except Exception as e:
            logger.error(f"Error in synthesis: {e}")
            return None
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences for streaming."""
        # Simple sentence splitting
        # In production, use a more sophisticated approach
        import re
        
        # Split on sentence endings
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        # Further split long sentences
        result = []
        for sentence in sentences:
            if len(sentence) > 100:
                # Split on commas for long sentences
                parts = sentence.split(', ')
                current = ""
                for part in parts:
                    if len(current) + len(part) < 100:
                        current += part + ", "
                    else:
                        if current:
                            result.append(current.rstrip(", "))
                        current = part + ", "
                if current:
                    result.append(current.rstrip(", "))
            else:
                result.append(sentence)
        
        return result
    
    def set_speaker_voice(self, speaker_wav_path: str):
        """Set speaker voice for cloning."""
        if os.path.exists(speaker_wav_path):
            self.speaker_wav = speaker_wav_path
            logger.info(f"Speaker voice set to: {speaker_wav_path}")
        else:
            logger.error(f"Speaker voice file not found: {speaker_wav_path}")
    
    def set_voice_for_persona(self, persona_id: str, voice_file: Optional[str] = None):
        """Set voice based on persona configuration."""
        if voice_file and os.path.exists(voice_file):
            self.set_speaker_voice(voice_file)
        else:
            # Reset to default voice
            self.speaker_wav = None
            logger.info(f"Using default voice for persona: {persona_id}")
    
    def add_audio_callback(self, callback: Callable):
        """Add callback for audio results."""
        self.audio_callbacks.append(callback)
    
    async def _notify_callbacks(self, result: Dict[str, Any]):
        """Notify all callbacks with audio result."""
        for callback in self.audio_callbacks:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(result)
                else:
                    callback(result)
            except Exception as e:
                logger.error(f"Error in audio callback: {e}")
    
    def get_status(self) -> Dict[str, Any]:
        """Get TTS service status."""
        return {
            'initialized': self._initialized,
            'model_loaded': self.tts is not None,
            'device': self.device if self.device else 'not set',
            'persona_support': self.persona_service is not None,
            'audio_mixing_support': self.audio_mixing_service is not None,
            'queue_size': self.text_queue.qsize() if self.text_queue else 0,
            'provider': 'coqui'
        }