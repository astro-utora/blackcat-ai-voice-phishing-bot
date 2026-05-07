"""ElevenLabs TTS provider implementation with streaming, caching, and persona support."""

import asyncio
import time
import os
import base64
import tempfile
import hashlib
import re
from typing import Optional, Dict, Any, List, Callable
from collections import OrderedDict
import numpy as np
from loguru import logger
from elevenlabs import ElevenLabs, Voice, VoiceSettings, save
import io
from pydub import AudioSegment
from concurrent.futures import ThreadPoolExecutor
import aiohttp

from app.core.config import settings
from app.services.core.interfaces import TTSInterface
from app.services.audio.stream_manager import AudioStreamManager, TTSCache, AudioBuffer


class ElevenLabsTTSService(TTSInterface):
    """
    ElevenLabs-based Text-to-Speech service with streaming, caching, and persona support.
    Features:
    - Parallel synthesis of text chunks
    - Audio caching for common phrases
    - Crossfading between chunks
    - Reduced latency through predictive synthesis
    - Support for both streaming and non-streaming modes
    """
    
    def __init__(self, api_key: Optional[str] = None, enable_streaming: bool = True, enable_turbo: bool = True):
        """Initialize TTS service with optional Turbo mode."""
        self.api_key = api_key or settings.elevenlabs_api_key
        self.client = None
        self._initialized = False
        self.enable_streaming = enable_streaming
        self.enable_turbo = enable_turbo
        
        # Voice settings - use turbo model for better streaming performance
        self.default_model = "eleven_turbo_v2_5" if enable_turbo else ("eleven_turbo_v2" if enable_streaming else "eleven_monolingual_v1")
        self.streaming_model = "eleven_turbo_v2_5" if enable_turbo else "eleven_turbo_v2"
        self.default_voice_id = "21m00Tcm4TlvDq8ikWAM"  # Default voice
        
        # Processing queues
        self.text_queue: asyncio.Queue = asyncio.Queue()
        self.priority_queue: asyncio.Queue = asyncio.Queue()  # High priority chunks
        self.processing_task: Optional[asyncio.Task] = None
        self.priority_task: Optional[asyncio.Task] = None
        
        # Turbo mode optimizations
        if enable_turbo:
            # Multi-level cache with normalized keys
            self.turbo_cache = OrderedDict()
            self.turbo_cache_max_size = 1000
            
            # Connection pool for ultra-low latency
            self.session: Optional[aiohttp.ClientSession] = None
            self.connector = None
            
            # Pre-compiled patterns for text normalization
            self.normalization_patterns = [
                (re.compile(r'[.,!?;:\'"]+'), ''),  # Remove punctuation
                (re.compile(r'\s+'), ' '),  # Normalize whitespace
                (re.compile(r'^(oh |um |uh |well )+', re.I), ''),  # Remove fillers
            ]
            
            # Common variations to pre-cache
            self.variations = {
                'yes': ['yes', 'yeah', 'yep', 'yup', 'sure', 'okay', 'ok', 'alright'],
                'no': ['no', 'nope', 'nah', 'not really', 'negative'],
                'hello': ['hello', 'hi', 'hey', 'hi there', 'hello there', 'greetings'],
                'thanks': ['thanks', 'thank you', 'thanks so much', 'thank you very much'],
                'understand': ['i understand', 'i see', 'got it', 'understood', 'makes sense'],
                'repeat': ['could you repeat that', 'say that again', 'pardon', 'what'],
                'goodbye': ['goodbye', 'bye', 'see you', 'talk to you later', 'farewell']
            }
        
        # Streaming components (only if streaming enabled)
        if enable_streaming:
            self.audio_stream_manager = AudioStreamManager(
                sample_rate=24000,
                chunk_duration_ms=100 if not enable_turbo else 20,  # Smaller chunks in turbo mode
                overlap_ms=20 if not enable_turbo else 10,
                max_concurrent=3
            )
            # Cache for common phrases
            self.tts_cache = TTSCache(max_size=200)
        else:
            self.audio_stream_manager = None
            self.tts_cache = None
        
        # Thread pool for parallel synthesis
        self.executor = ThreadPoolExecutor(max_workers=3)
        
        # Callbacks
        self.audio_callbacks: List[Callable] = []
        
        # Persona service (will be injected)
        self.persona_service = None
        self.audio_mixing_service = None
        
        # Voice cache
        self.voice_cache = {}
        
        # Metrics
        self.synthesis_times = []
        self.cache_hits = 0
        self.cache_misses = 0
        self.turbo_metrics = {
            'requests': 0,
            'turbo_cache_hits': 0,
            'latencies': [],
            'fuzzy_matches': 0
        }
        
        mode = 'turbo' if enable_turbo else ('streaming' if enable_streaming else 'standard')
        logger.info(f"ElevenLabsTTSService created (mode={mode})")
    
    @property
    def is_initialized(self) -> bool:
        """Check if service is initialized."""
        return self._initialized
    
    async def initialize(self):
        """Initialize ElevenLabs TTS service."""
        if self._initialized:
            return
        
        logger.info("Initializing ElevenLabsTTSService...")
        
        try:
            if not self.api_key:
                raise ValueError("ElevenLabs API key not provided")
            
            # Initialize client
            self.client = ElevenLabs(api_key=self.api_key)
            
            # Initialize Turbo mode if enabled
            if self.enable_turbo:
                await self._initialize_turbo_mode()
            
            # Initialize audio stream manager if streaming enabled
            if self.enable_streaming and self.audio_stream_manager:
                await self.audio_stream_manager.start()
            
            # Initialize persona and audio mixing services if available
            await self._initialize_support_services()
            
            # Cache available voices
            await self._cache_voices()
            
            # Preload common phrases (skip if env var set)
            skip_precache = os.environ.get('ELEVENLABS_SKIP_PRECACHE', '').lower() in ('true', '1', 'yes')
            if not skip_precache:
                if self.enable_turbo:
                    await self._precache_turbo_responses()
                elif self.enable_streaming:
                    self._preload_common_phrases()
            else:
                logger.info("Skipping TTS precaching (ELEVENLABS_SKIP_PRECACHE=true)")
            
            # Set initialized before starting processing task
            self._initialized = True
            
            # Start processing tasks
            self.processing_task = asyncio.create_task(self._process_text_queue())
            
            if self.enable_streaming:
                self.priority_task = asyncio.create_task(self._process_priority_queue())
                asyncio.create_task(self._monitor_performance())
            
            logger.info("ElevenLabsTTSService initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize ElevenLabsTTSService: {e}")
            raise
    
    async def _initialize_support_services(self):
        """Initialize persona and audio mixing services if available."""
        try:
            # Try to get services from state
            logger.debug("Importing app.core.state...")
            from app.core import state as app_state
            logger.debug("Getting data_loader from state...")
            data_loader = app_state.get_data_loader()
            
            if data_loader:
                # Load persona configuration
                config_path = os.path.join(settings.data_dir, "config")
                # Import and initialize persona service
                logger.debug("Importing PersonaService...")
                from app.services.personas.persona_service import PersonaService
                logger.debug("PersonaService imported successfully")
                personas = data_loader.personas or {}
                pretexts = data_loader.pretexts or {}
                voice_mappings = data_loader.voice_mappings or {}
                acronyms = data_loader.acronyms or {}
                
                self.persona_service = PersonaService(
                    personas, pretexts, voice_mappings, acronyms
                )
                logger.info("PersonaService initialized for ElevenLabs TTS")
                logger.info(f"Loaded personas: {list(personas.keys()) if personas else 'None'}")
                # Log voice_id for each persona
                for persona_id, persona_data in personas.items():
                    voice_id = persona_data.get('voice_id', 'NOT SET')
                    logger.info(f"  - {persona_id}: voice_id={voice_id}")
                
                # Initialize audio mixing service
                from app.services.audio.mixing import AudioMixingService
                noise_dir = os.path.join(settings.data_dir, "noise")
                if os.path.exists(noise_dir):
                    self.audio_mixing_service = AudioMixingService(noise_dir)
                    logger.info("AudioMixingService initialized for ElevenLabs TTS")
                    
        except ImportError as e:
            logger.warning(f"Could not initialize support services (ImportError): {e}")
            import traceback
            logger.debug(f"Full traceback:\n{traceback.format_exc()}")
        except Exception as e:
            logger.warning(f"Could not initialize support services (Other): {e}")
            import traceback
            logger.debug(f"Full traceback:\n{traceback.format_exc()}")
    
    async def _cache_voices(self):
        """Cache available voices from ElevenLabs."""
        try:
            loop = asyncio.get_event_loop()
            voices = await loop.run_in_executor(None, self.client.voices.get_all)
            
            for voice in voices.voices:
                self.voice_cache[voice.voice_id] = {
                    'name': voice.name,
                    'category': voice.category,
                    'description': voice.description
                }
            
            logger.info(f"Cached {len(self.voice_cache)} ElevenLabs voices")
            
        except Exception as e:
            logger.error(f"Failed to cache voices: {e}")
    
    async def _initialize_turbo_mode(self):
        """Initialize Turbo mode optimizations for <50ms latency."""
        # Create optimized connector
        self.connector = aiohttp.TCPConnector(
            limit=100,
            limit_per_host=50,
            ttl_dns_cache=3600,
            enable_cleanup_closed=True,
            force_close=False,
            keepalive_timeout=60,
            use_dns_cache=True
        )
        
        # Create session with optimized settings
        timeout = aiohttp.ClientTimeout(
            total=30,
            connect=2,
            sock_connect=1,
            sock_read=10
        )
        
        self.session = aiohttp.ClientSession(
            connector=self.connector,
            timeout=timeout,
            headers={
                "xi-api-key": self.api_key,
                "Accept": "audio/mpeg",
                "Accept-Encoding": "gzip, deflate, br",
                "Connection": "keep-alive",
                "Keep-Alive": "timeout=60, max=1000"
            },
            connector_owner=True,
            trust_env=True
        )
        
        # Warm up connections
        await self._warm_turbo_connections()
        
        logger.info("Turbo mode initialized - connections warmed")
    
    async def _warm_turbo_connections(self):
        """Pre-establish connections to reduce first-request latency."""
        endpoints = ["https://api.elevenlabs.io"]
        
        warm_tasks = []
        for endpoint in endpoints:
            for _ in range(3):
                task = self._ping_endpoint(endpoint)
                warm_tasks.append(task)
        
        results = await asyncio.gather(*warm_tasks, return_exceptions=True)
        successful = sum(1 for r in results if not isinstance(r, Exception))
        logger.info(f"Warmed {successful} connections")
    
    async def _ping_endpoint(self, endpoint: str):
        """Ping endpoint to establish connection."""
        try:
            async with self.session.head(
                f"{endpoint}/v1/voices",
                timeout=aiohttp.ClientTimeout(total=2)
            ) as response:
                return response.status
        except:
            return None
    
    async def _precache_turbo_responses(self):
        """Pre-cache common responses for Turbo mode."""
        logger.info("Pre-caching Turbo responses...")
        
        # Flatten all variations
        all_phrases = []
        for base_phrases in self.variations.values():
            all_phrases.extend(base_phrases)
        
        # Add more common phrases
        all_phrases.extend([
            "one moment",
            "let me check",
            "let me see",
            "hold on",
            "just a second",
            "i'm not sure",
            "can you help me",
            "what do you mean"
        ])
        
        # Synthesize in parallel batches
        batch_size = 5
        for i in range(0, len(all_phrases), batch_size):
            batch = all_phrases[i:i+batch_size]
            tasks = [self._turbo_synthesize_and_cache(phrase) for phrase in batch]
            await asyncio.gather(*tasks, return_exceptions=True)
            await asyncio.sleep(0.1)
        
        logger.info(f"Pre-cached {len(self.turbo_cache)} Turbo responses")
    
    async def _turbo_synthesize_and_cache(self, text: str):
        """Synthesize and cache a single phrase for Turbo mode."""
        try:
            normalized = self._normalize_text(text)
            cache_key = self._get_turbo_cache_key(normalized)
            
            if cache_key in self.turbo_cache:
                return
            
            # Synthesize using optimized settings
            audio = await self._turbo_synthesize_internal(text)
            
            # Cache with normalized key
            self.turbo_cache[cache_key] = audio
            if len(self.turbo_cache) > self.turbo_cache_max_size:
                self.turbo_cache.popitem(last=False)
                
        except Exception as e:
            logger.debug(f"Failed to pre-cache '{text}': {e}")
    
    def _normalize_text(self, text: str) -> str:
        """Aggressively normalize text for better cache hits."""
        if not self.enable_turbo:
            return text
            
        text = text.lower().strip()
        
        # Apply normalization patterns
        for pattern, replacement in self.normalization_patterns:
            text = pattern.sub(replacement, text)
        
        # Remove extra spaces
        text = ' '.join(text.split())
        
        return text
    
    def _get_turbo_cache_key(self, normalized_text: str) -> str:
        """Get cache key for normalized text."""
        return hashlib.md5(normalized_text.encode()).hexdigest()
    
    async def _turbo_synthesize_internal(self, text: str, voice_id: str = None) -> bytes:
        """Internal synthesis with Turbo optimizations."""
        if not voice_id:
            voice_id = self.default_voice_id
            
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
        
        data = {
            "text": text,
            "model_id": "eleven_turbo_v2_5",
            "voice_settings": {
                "stability": 0.3,
                "similarity_boost": 0.3,
                "style": 0,
                "use_speaker_boost": False
            },
            "optimize_streaming_latency": 4,
            "output_format": "mp3_22050_32"
        }
        
        async with self.session.post(url, json=data) as response:
            response.raise_for_status()
            return await response.read()
    
    def _preload_common_phrases(self):
        """Preload common conversational phrases into cache."""
        common_phrases = [
            "Hello, how can I help you today?",
            "Thank you for your patience.",
            "One moment please.",
            "Let me check that for you.",
            "Is there anything else I can help you with?",
            "I understand your concern.",
            "Could you please repeat that?",
            "I apologize for the inconvenience.",
            "Have a great day!",
            "Goodbye."
        ]
        
        # Queue phrases for background synthesis
        for phrase in common_phrases:
            asyncio.create_task(self._cache_phrase(phrase))
        
        logger.info(f"Queued {len(common_phrases)} common phrases for caching")
    
    async def _cache_phrase(self, text: str):
        """Cache a single phrase."""
        try:
            # Check if already cached
            if self.tts_cache.get(text):
                return
            
            # Synthesize phrase
            audio_data = await self._synthesize_with_cache(text, use_cache=False)
            
            if audio_data:
                # Create audio buffer
                audio_segment = AudioSegment.from_mp3(io.BytesIO(audio_data))
                samples = np.array(audio_segment.get_array_of_samples(), dtype=np.float32) / 32768.0
                
                buffer = AudioBuffer(
                    audio_data=samples,
                    sample_rate=audio_segment.frame_rate,
                    chunk_id=f"cache_{hash(text)}",
                    timestamp=time.time(),
                    duration=len(samples) / audio_segment.frame_rate,
                    is_complete=True
                )
                
                # Add to cache
                self.tts_cache.put(text, buffer)
                logger.debug(f"Cached phrase: '{text[:30]}...'")
                
        except Exception as e:
            logger.error(f"Error caching phrase: {e}")
    
    async def shutdown(self):
        """Shutdown TTS service."""
        logger.info("Shutting down ElevenLabsTTSService...")
        
        # Cancel processing tasks
        tasks_to_cancel = [self.processing_task, self.priority_task]
        for task in tasks_to_cancel:
            if task:
                task.cancel()
        
        # Wait for tasks to complete
        for task in tasks_to_cancel:
            if task:
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        
        # Stop audio stream manager if streaming
        if self.enable_streaming and self.audio_stream_manager:
            await self.audio_stream_manager.stop()
        
        # Close Turbo session if enabled
        if self.enable_turbo:
            if self.session:
                await self.session.close()
            if self.connector:
                await self.connector.close()
        
        # Shutdown executor
        self.executor.shutdown(wait=True)
        
        self._initialized = False
        logger.info("ElevenLabsTTSService shutdown complete")
    
    async def synthesize_text(self,
                            text: str,
                            session_id: str,
                            streaming: bool = True,
                            persona_id: Optional[str] = None,
                            voice_id: Optional[str] = None,
                            voice_settings: Optional[Dict[str, Any]] = None,
                            audio_mixing: Optional[Dict[str, Any]] = None,
                            chunk_priority: int = 0) -> Dict[str, Any]:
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
            chunk_priority: Priority level for synthesis (0=normal, 1=high, 2=urgent)
            
        Returns:
            Synthesis result
        """
        if not self._initialized:
            raise RuntimeError("ElevenLabsTTSService not initialized")
        
        start_time = time.time()
        
        try:
            # Check Turbo cache first if enabled
            if self.enable_turbo:
                self.turbo_metrics['requests'] += 1
                normalized = self._normalize_text(text)
                cache_key = self._get_turbo_cache_key(normalized)
                
                if cache_key in self.turbo_cache:
                    # Move to end (LRU)
                    self.turbo_cache.move_to_end(cache_key)
                    
                    latency = (time.time() - start_time) * 1000
                    self.turbo_metrics['turbo_cache_hits'] += 1
                    self.turbo_metrics['latencies'].append(latency)
                    
                    logger.debug(f"Turbo cache hit: '{text[:30]}...' = {latency:.1f}ms")
                    
                    # Send cached audio
                    audio_bytes = self.turbo_cache[cache_key]
                    await self._send_turbo_cached_audio(audio_bytes, session_id)
                    
                    return {
                        'status': 'complete',
                        'session_id': session_id,
                        'from_cache': True,
                        'cache_type': 'turbo',
                        'latency_ms': latency
                    }
            
            # Check regular cache if streaming enabled
            elif self.enable_streaming and self.tts_cache:
                cached_buffer = self.tts_cache.get(text)
                if cached_buffer:
                    self.cache_hits += 1
                    logger.debug(f"Cache hit for text: '{text[:30]}...'")
                    
                    # Send cached audio immediately
                    await self._send_cached_audio(cached_buffer, session_id)
                    
                    return {
                        'status': 'complete',
                        'session_id': session_id,
                        'from_cache': True,
                        'latency_ms': (time.time() - start_time) * 1000
                    }
                self.cache_misses += 1
            
            # Add to processing queue
            request_id = f"{session_id}_{int(time.time() * 1000)}"
            
            logger.debug(f"Adding TTS request to queue: {request_id}")
            
            request = {
                'request_id': request_id,
                'text': text,
                'session_id': session_id,
                'timestamp': start_time,
                'streaming': streaming and self.enable_streaming,
                'persona_id': persona_id,
                'voice_id': voice_id,
                'voice_settings': voice_settings,
                'audio_mixing': audio_mixing,
                'priority': chunk_priority
            }
            
            # Queue based on priority if streaming enabled
            if self.enable_streaming and chunk_priority >= 2:
                # Urgent - use priority queue
                await self.priority_queue.put(request)
            else:
                # Normal - use regular queue
                await self.text_queue.put(request)
            
            logger.debug(f"TTS request queued successfully: {request_id}, queue size: {self.text_queue.qsize()}")
            
            return {
                'status': 'processing',
                'request_id': request_id,
                'session_id': session_id
            }
            
        except Exception as e:
            logger.error(f"Error in synthesize_text: {e}")
            raise
    
    async def _process_priority_queue(self):
        """Process high-priority synthesis requests."""
        while self._initialized:
            try:
                request = await self.priority_queue.get()
                await self._process_request(request, is_priority=True)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in priority queue: {e}")
                await asyncio.sleep(0.05)
    
    async def _process_text_queue(self):
        """Process text synthesis requests from queue."""
        logger.info("Starting TTS text processing task")
        
        while self._initialized:
            try:
                # Get request from queue
                logger.debug(f"Waiting for TTS request, queue size: {self.text_queue.qsize()}")
                request = await self.text_queue.get()
                logger.info(f"Processing TTS request: {request.get('request_id')}")
                
                await self._process_request(request)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in TTS processing: {e}")
                await asyncio.sleep(0.1)
    
    async def _process_request(self, request: Dict[str, Any], is_priority: bool = False):
        """Process a single synthesis request."""
        if request['streaming']:
            await self._synthesize_streaming(request, is_priority)
        else:
            await self._synthesize_complete(request)
    
    async def _synthesize_streaming(self, request: Dict, is_priority: bool = False):
        """Synthesize with streaming audio chunks."""
        try:
            # For ElevenLabs, we'll synthesize complete then simulate streaming
            # as the API doesn't support true streaming for all models
            
            # Synthesize complete audio
            audio_data = await self._synthesize_audio(request)
            
            if audio_data is None:
                raise Exception("Failed to synthesize audio")
            
            # Convert to AudioSegment for chunking
            audio = AudioSegment.from_mp3(io.BytesIO(audio_data))
            sample_rate = audio.frame_rate
            logger.debug(f"Streaming audio sample rate: {sample_rate} Hz")
            
            # Split into chunks (250ms each)
            chunk_length = 250
            chunks = []
            
            for i in range(0, len(audio), chunk_length):
                chunk = audio[i:i+chunk_length]
                
                # Export chunk to bytes
                chunk_buffer = io.BytesIO()
                chunk.export(chunk_buffer, format='mp3')
                chunk_buffer.seek(0)
                
                chunks.append(chunk_buffer.read())
            
            # Stream chunks
            first_chunk_time = time.time()
            first_chunk_latency = (first_chunk_time - request['timestamp']) * 1000
            
            for i, chunk in enumerate(chunks):
                # Convert MP3 to raw audio samples
                chunk_audio = AudioSegment.from_mp3(io.BytesIO(chunk))
                samples = np.array(chunk_audio.get_array_of_samples(), dtype=np.float32) / 32768.0
                
                await self._notify_callbacks({
                    'type': 'audio_chunk',
                    'session_id': request['session_id'],
                    'request_id': request['request_id'],
                    'audio': samples,
                    'chunk_index': i,
                    'is_final': i == len(chunks) - 1
                })
                
                # Small delay to simulate streaming
                await asyncio.sleep(0.05)
            
            # Calculate total latency
            total_latency = (time.time() - request['timestamp']) * 1000
            
            # Track synthesis time for monitoring
            if self.enable_streaming:
                synthesis_time = time.time() - request['timestamp']
                self.synthesis_times.append(synthesis_time)
            
            # Send completion
            await self._notify_callbacks({
                'type': 'complete',
                'session_id': request['session_id'],
                'request_id': request['request_id'],
                'audio': audio_data,  # Full audio as bytes
                'sample_rate': sample_rate,  # Include sample rate
                'latency_ms': total_latency,
                'first_chunk_latency_ms': first_chunk_latency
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
            logger.info(f"Starting complete synthesis for request {request.get('request_id')}")
            # Synthesize audio
            audio_data = await self._synthesize_audio(request)
            
            if audio_data is None:
                raise Exception("Failed to synthesize audio")
            
            # Calculate latency
            latency = (time.time() - request['timestamp']) * 1000
            
            # Track synthesis time for monitoring
            if self.enable_streaming:
                synthesis_time = time.time() - request['timestamp']
                self.synthesis_times.append(synthesis_time)
            
            # Convert to numpy array for compatibility
            audio_segment = AudioSegment.from_mp3(io.BytesIO(audio_data))
            
            # Get the actual sample rate from the audio segment
            sample_rate = audio_segment.frame_rate
            channels = audio_segment.channels
            logger.debug(f"Audio sample rate: {sample_rate} Hz, channels: {channels}")
            
            # Convert to mono if stereo
            if channels > 1:
                audio_segment = audio_segment.set_channels(1)
                logger.debug("Converted stereo to mono")
            
            # Convert to numpy array
            samples = np.array(audio_segment.get_array_of_samples(), dtype=np.float32) / 32768.0
            
            # Send result
            await self._notify_callbacks({
                'type': 'complete',
                'session_id': request['session_id'],
                'request_id': request['request_id'],
                'audio': samples,
                'audio_bytes': audio_data,  # Also include raw bytes
                'sample_rate': sample_rate,  # Include actual sample rate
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
    
    async def _synthesize_audio(self, request: Dict) -> Optional[bytes]:
        """Synthesize audio using ElevenLabs API."""
        try:
            text = request['text']
            
            # Check Turbo cache first and synthesize if needed
            if self.enable_turbo:
                normalized = self._normalize_text(text)
                cache_key = self._get_turbo_cache_key(normalized)
                
                # Check if already in cache
                if cache_key in self.turbo_cache:
                    self.turbo_cache.move_to_end(cache_key)
                    return self.turbo_cache[cache_key]
                
                # Not cached - synthesize with Turbo
                audio_bytes = await self._turbo_synthesize_internal(text, request.get('voice_id'))
                
                # Cache the result
                self.turbo_cache[cache_key] = audio_bytes
                if len(self.turbo_cache) > self.turbo_cache_max_size:
                    self.turbo_cache.popitem(last=False)
                
                return audio_bytes
            
            # Regular synthesis path
            persona_id = request.get('persona_id')
            # Don't use default if voice_id is explicitly None (let persona decide)
            voice_id = request.get('voice_id')
            if voice_id is None and 'voice_id' not in request:
                voice_id = self.default_voice_id
            voice_settings = request.get('voice_settings', {})
            audio_mixing = request.get('audio_mixing', {})
            
            # Apply persona preprocessing if available
            if persona_id and self.persona_service:
                logger.info(f"Processing persona {persona_id} for TTS")
                # Preprocess text for persona
                text = self.persona_service.preprocess_text_for_persona(text, persona_id)
                
                # Get persona voice settings
                persona_settings, persona_voice_id = self.persona_service.apply_persona_voice_settings(
                    persona_id, 
                    voice_settings or self._get_default_voice_settings()
                )
                logger.info(f"Persona service returned voice_id: {persona_voice_id}")
                
                # Use persona voice if no specific voice provided or voice_id is None
                request_voice_id = request.get('voice_id')
                logger.info(f"Request voice_id: {request_voice_id}")
                if (not request_voice_id or request_voice_id is None) and persona_voice_id:
                    voice_id = persona_voice_id
                    logger.info(f"Using persona voice {voice_id} for {persona_id}")
                else:
                    logger.info(f"Not using persona voice: request_voice_id={request_voice_id}, persona_voice_id={persona_voice_id}")
                
                voice_settings = persona_settings
            
            # Use default settings if none provided
            if not voice_settings:
                voice_settings = self._get_default_voice_settings()
            
            # Ensure we always have a voice_id
            if not voice_id:
                voice_id = self.default_voice_id
                logger.info(f"No voice_id specified, using default: {voice_id}")
            
            # Generate audio
            logger.info(f"Generating speech with ElevenLabs: voice={voice_id}, persona={persona_id}")
            
            # Run in thread pool
            loop = asyncio.get_event_loop()
            audio_generator = await loop.run_in_executor(
                self.executor if self.enable_streaming else None,
                self._generate_audio_sync,
                text,
                voice_id,
                voice_settings,
                request.get('streaming', False)
            )
            
            # Convert generator to bytes
            # The ElevenLabs API returns an iterator of chunks
            if hasattr(audio_generator, '__iter__'):
                audio_bytes = b''.join(audio_generator)
            else:
                # If it's already bytes, use it directly
                audio_bytes = audio_generator
            
            # Apply audio mixing if requested
            if audio_mixing and self.audio_mixing_service:
                # Convert to base64 for mixing service
                audio_base64 = base64.b64encode(audio_bytes).decode('utf-8')
                
                # Apply mixing
                mixed_base64 = await loop.run_in_executor(
                    None,
                    self.audio_mixing_service.add_background_noise,
                    audio_base64,
                    audio_mixing
                )
                
                # Convert back to bytes
                audio_bytes = base64.b64decode(mixed_base64)
            
            return audio_bytes
            
        except Exception as e:
            logger.error(f"Error synthesizing audio: {e}")
            return None
    
    async def _synthesize_with_cache(self, text: str, use_cache: bool = True) -> Optional[bytes]:
        """Synthesize text with caching support."""
        try:
            # Check cache if enabled
            if use_cache and self.tts_cache:
                cached = self.tts_cache.get(text)
                if cached:
                    self.cache_hits += 1
                    # Convert back to bytes for compatibility
                    audio_segment = AudioSegment(
                        cached.audio_data.tobytes(),
                        frame_rate=cached.sample_rate,
                        sample_width=2,
                        channels=1
                    )
                    buffer = io.BytesIO()
                    audio_segment.export(buffer, format='mp3')
                    return buffer.getvalue()
            
            # Synthesize new audio using default settings
            loop = asyncio.get_event_loop()
            audio_generator = await loop.run_in_executor(
                self.executor if self.enable_streaming else None,
                self._generate_audio_sync,
                text,
                self.default_voice_id,
                self._get_default_voice_settings(),
                self.enable_streaming
            )
            
            # Convert generator to bytes
            if hasattr(audio_generator, '__iter__'):
                audio_bytes = b''.join(audio_generator)
            else:
                audio_bytes = audio_generator
            
            # Cache the result if streaming enabled
            if self.enable_streaming and self.tts_cache and len(text) < 100:
                # Convert to audio buffer for caching
                audio_segment = AudioSegment.from_mp3(io.BytesIO(audio_bytes))
                samples = np.array(audio_segment.get_array_of_samples(), dtype=np.float32) / 32768.0
                
                buffer = AudioBuffer(
                    audio_data=samples,
                    sample_rate=audio_segment.frame_rate,
                    chunk_id=f"cache_{hash(text)}",
                    timestamp=time.time(),
                    duration=len(samples) / audio_segment.frame_rate,
                    is_complete=True
                )
                self.tts_cache.put(text, buffer)
            
            return audio_bytes
            
        except Exception as e:
            logger.error(f"Error in synthesis with cache: {e}")
            return None
    
    async def _send_cached_audio(self, buffer: AudioBuffer, session_id: str):
        """Send cached audio buffer to callbacks."""
        # Notify callbacks
        for callback in self.audio_callbacks:
            try:
                result = {
                    'type': 'complete',
                    'session_id': session_id,
                    'audio': buffer.audio_data,
                    'sample_rate': buffer.sample_rate,
                    'duration': buffer.duration,
                    'from_cache': True,
                    'latency_ms': 0  # Cached, so virtually no latency
                }
                
                if asyncio.iscoroutinefunction(callback):
                    await callback(result)
                else:
                    callback(result)
                    
            except Exception as e:
                logger.error(f"Error in audio callback: {e}")
    
    async def _send_turbo_cached_audio(self, audio_bytes: bytes, session_id: str):
        """Send Turbo cached audio to callbacks."""
        # Convert to numpy array for compatibility
        audio_segment = AudioSegment.from_mp3(io.BytesIO(audio_bytes))
        samples = np.array(audio_segment.get_array_of_samples(), dtype=np.float32) / 32768.0
        
        # Notify callbacks
        for callback in self.audio_callbacks:
            try:
                result = {
                    'type': 'complete',
                    'session_id': session_id,
                    'audio': samples,
                    'audio_bytes': audio_bytes,
                    'sample_rate': audio_segment.frame_rate,
                    'from_cache': True,
                    'cache_type': 'turbo',
                    'latency_ms': 0
                }
                
                if asyncio.iscoroutinefunction(callback):
                    await callback(result)
                else:
                    callback(result)
                    
            except Exception as e:
                logger.error(f"Error in audio callback: {e}")
    
    async def _monitor_performance(self):
        """Monitor and log performance metrics."""
        while self._initialized:
            try:
                await asyncio.sleep(30)  # Log every 30 seconds
                
                if self.synthesis_times:
                    avg_time = np.mean(self.synthesis_times[-100:])
                    p95_time = np.percentile(self.synthesis_times[-100:], 95)
                    
                    cache_hit_rate = self.cache_hits / max(1, self.cache_hits + self.cache_misses)
                    
                    logger.info(f"TTS Performance - Avg: {avg_time:.3f}s, P95: {p95_time:.3f}s, "
                              f"Cache hit rate: {cache_hit_rate:.2%}")
                
                # Get audio stream manager status
                if self.audio_stream_manager:
                    stream_status = self.audio_stream_manager.get_status()
                    if stream_status['synthesis_queue_size'] > 5:
                        logger.warning(f"High synthesis queue: {stream_status['synthesis_queue_size']}")
                
            except Exception as e:
                logger.error(f"Error in performance monitor: {e}")
    
    def _generate_audio_sync(self, text: str, voice_id: str, voice_settings: Dict, streaming: bool = False) -> Any:
        """Synchronous audio generation for thread pool execution."""
        model_id = self.streaming_model if (streaming and self.enable_streaming) else self.default_model
        
        # Check if the client supports the stream parameter
        try:
            if streaming and self.enable_streaming:
                return self.client.text_to_speech.convert(
                    text=text,
                    voice_id=voice_id,
                    model_id=model_id,
                    voice_settings=VoiceSettings(**voice_settings),
                    stream=True
                )
            else:
                return self.client.text_to_speech.convert(
                    text=text,
                    voice_id=voice_id,
                    model_id=model_id,
                    voice_settings=VoiceSettings(**voice_settings)
                )
        except TypeError as e:
            # Fallback if stream parameter is not supported
            logger.debug(f"Stream parameter not supported, falling back to non-streaming: {e}")
            return self.client.text_to_speech.convert(
                text=text,
                voice_id=voice_id,
                model_id=model_id,
                voice_settings=VoiceSettings(**voice_settings)
            )
    
    def _get_default_voice_settings(self) -> Dict[str, Any]:
        """Get default voice settings."""
        if self.enable_streaming:
            # Optimized settings for streaming
            return {
                'stability': 0.4,  # Lower for faster response
                'similarity_boost': 0.7,
                'style': 0.0,
                'use_speaker_boost': False  # Disable for speed
            }
        else:
            # Standard settings for quality
            return {
                'stability': 0.5,
                'similarity_boost': 0.75,
                'style': 0.0,
                'use_speaker_boost': True
            }
    
    def set_speaker_voice(self, speaker_wav_path: str):
        """Set speaker voice for cloning (not supported by ElevenLabs in this implementation)."""
        logger.warning("Voice cloning from file not implemented for ElevenLabs provider. Use voice_id instead.")
    
    def set_voice_for_persona(self, persona_id: str, voice_file: Optional[str] = None):
        """Set voice based on persona configuration."""
        if self.persona_service:
            # Get voice ID for persona
            voices = self.persona_service.get_voices_for_persona(persona_id)
            if voices:
                logger.info(f"Found {len(voices)} voices for persona {persona_id}")
        else:
            logger.warning("PersonaService not available")
    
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
        status = {
            'initialized': self._initialized,
            'api_configured': self.client is not None,
            'voices_cached': len(self.voice_cache),
            'persona_support': self.persona_service is not None,
            'audio_mixing_support': self.audio_mixing_service is not None,
            'queue_size': self.text_queue.qsize() if self.text_queue else 0,
            'provider': 'elevenlabs',
            'streaming_enabled': self.enable_streaming,
            'turbo_enabled': self.enable_turbo
        }
        
        # Add Turbo-specific status if enabled
        if self.enable_turbo:
            total_requests = self.turbo_metrics['requests']
            turbo_hits = self.turbo_metrics['turbo_cache_hits']
            
            status['turbo'] = {
                'cache_size': len(self.turbo_cache),
                'max_cache_size': self.turbo_cache_max_size,
                'total_requests': total_requests,
                'cache_hits': turbo_hits,
                'cache_hit_rate': turbo_hits / max(1, total_requests) if total_requests > 0 else 0,
                'fuzzy_matches': self.turbo_metrics['fuzzy_matches']
            }
            
            if self.turbo_metrics['latencies']:
                status['turbo']['avg_latency_ms'] = np.mean(self.turbo_metrics['latencies'])
                status['turbo']['p95_latency_ms'] = np.percentile(self.turbo_metrics['latencies'], 95)
        
        # Add streaming-specific status if enabled
        if self.enable_streaming:
            if self.tts_cache:
                cache_stats = self.tts_cache.get_stats()
                status['cache_stats'] = cache_stats
            
            if self.audio_stream_manager:
                stream_status = self.audio_stream_manager.get_status()
                status['stream_status'] = stream_status
            
            status['priority_queue_size'] = self.priority_queue.qsize() if self.priority_queue else 0
            status['cache_hit_rate'] = self.cache_hits / max(1, self.cache_hits + self.cache_misses)
            
            if self.synthesis_times:
                status['avg_synthesis_time'] = np.mean(self.synthesis_times[-100:])
                status['p95_synthesis_time'] = np.percentile(self.synthesis_times[-100:], 95)
        
        return status
    
    async def get_available_voices(self) -> List[Dict[str, Any]]:
        """Get list of available voices from ElevenLabs."""
        if not self._initialized:
            raise RuntimeError("ElevenLabsTTSService not initialized")
        
        try:
            # Refresh cache
            await self._cache_voices()
            
            voices = []
            for voice_id, voice_info in self.voice_cache.items():
                voices.append({
                    'voice_id': voice_id,
                    'name': voice_info['name'],
                    'category': voice_info['category'],
                    'description': voice_info['description']
                })
            
            return voices
            
        except Exception as e:
            logger.error(f"Error getting voices: {e}")
            return []