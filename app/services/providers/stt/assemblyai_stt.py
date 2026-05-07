"""AssemblyAI STT provider implementation with real-time streaming."""

import asyncio
import time
from typing import Optional, Dict, Any, List, Callable, Type
import numpy as np
from loguru import logger
import assemblyai as aai
from assemblyai.streaming.v3 import (
    BeginEvent,
    StreamingClient,
    StreamingClientOptions,
    StreamingError,
    StreamingEvents,
    StreamingParameters,
    StreamingSessionParameters,
    TerminationEvent,
    TurnEvent,
)

try:
    from .audio_buffer_optimizer import AudioBufferOptimizer
    BUFFER_OPTIMIZER_AVAILABLE = True
except ImportError:
    BUFFER_OPTIMIZER_AVAILABLE = False
    logger.warning("AudioBufferOptimizer not available, using standard streaming")

from app.core.config import settings
from app.services.core.interfaces import STTInterface
from app.services.text_processing.incremental_stt import (
    IncrementalSTTProcessor,
    ConfidenceLevel,
    TranscriptType
)
from app.services.text_processing.sentence_detection import SentenceBoundaryDetector


class AssemblyAISTTService(STTInterface):
    """AssemblyAI-based Speech-to-Text service with real-time streaming."""
    
    def __init__(self, 
                 api_key: Optional[str] = None,
                 enable_incremental: bool = False,
                 enable_boundary_detection: bool = False,
                 use_buffer_optimizer: bool = True):
        """Initialize STT service with optional enhanced features.
        
        Args:
            api_key: AssemblyAI API key
            enable_incremental: Enable incremental processing
            enable_boundary_detection: Enable sentence boundary detection
        """
        self.api_key = api_key or settings.assembly_api_key
        self._initialized = False
        
        # Feature flags
        self.enable_incremental = enable_incremental
        self.enable_boundary_detection = enable_boundary_detection
        
        # Streaming clients per session
        self.streaming_clients: Dict[str, StreamingClient] = {}
        self.session_states: Dict[str, Dict] = {}
        self.transcripts: Dict[str, str] = {}
        
        # Audio buffer optimizer
        self.use_buffer_optimizer = use_buffer_optimizer and BUFFER_OPTIMIZER_AVAILABLE
        self.buffer_optimizer: Optional[AudioBufferOptimizer] = None
        if self.use_buffer_optimizer:
            self.buffer_optimizer = AudioBufferOptimizer(
                min_chunk_ms=50,  # AssemblyAI minimum
                max_chunk_ms=200,  # Reasonable maximum
                target_chunk_ms=100,  # Optimal for latency/efficiency balance
                enable_metrics=True
            )
            logger.info("Audio buffer optimizer enabled for reduced network overhead")
        
        # Enhanced processors (optional)
        self.incremental_processor = IncrementalSTTProcessor() if enable_incremental else None
        self.boundary_detector = SentenceBoundaryDetector() if enable_boundary_detection else None
        
        # Audio buffers for prosodic analysis (if boundary detection enabled)
        self.audio_buffers: Dict[str, List[np.ndarray]] = {} if enable_boundary_detection else {}
        
        # Callbacks
        self.transcript_callbacks: List[Callable] = []
        self.early_response_callbacks: List[Callable] = []
        self.boundary_callbacks: List[Callable] = []
        
        # Session management
        self.active_sessions: set = set()
        
        # Store main event loop reference
        self.main_loop = None
        
        # Performance metrics
        self.metrics = {
            'total_transcripts': 0,
            'early_responses': 0,
            'boundaries_detected': 0,
            'corrections_applied': 0,
            'avg_response_time': 0
        }
        
        logger.info(f"AssemblyAISTTService created with streaming API (incremental={enable_incremental}, boundaries={enable_boundary_detection})")
    
    @property
    def is_initialized(self) -> bool:
        """Check if service is initialized."""
        return self._initialized
    
    async def initialize(self):
        """Initialize AssemblyAI STT service."""
        if self._initialized:
            return
        
        if not self.api_key:
            raise ValueError("AssemblyAI API key is required")
        
        try:
            # Store reference to main event loop
            self.main_loop = asyncio.get_running_loop()

            test_client = StreamingClient(
                StreamingClientOptions(
                    api_key=self.api_key,
                    api_host="streaming.assemblyai.com",
                )
            )
            
            self._initialized = True
            logger.info("AssemblyAISTTService initialized successfully with streaming API")
            
        except Exception as e:
            logger.error(f"Failed to initialize AssemblyAI STT service: {e}")
            raise
    
    async def shutdown(self):
        """Shutdown STT service and cleanup resources."""
        if not self._initialized:
            return
        
        logger.info("Shutting down AssemblyAI STT service")
        
        # Report buffer optimizer metrics if used
        if self.use_buffer_optimizer and self.buffer_optimizer:
            metrics = self.buffer_optimizer.get_metrics()
            logger.info(f"Audio buffer optimizer final metrics: {metrics}")
        
        # Disconnect all streaming clients
        for session_id, client in list(self.streaming_clients.items()):
            try:
                await self._disconnect_session(session_id)
            except Exception as e:
                logger.error(f"Error disconnecting session {session_id}: {e}")
        
        self.streaming_clients.clear()
        self.session_states.clear()
        if self.enable_boundary_detection:
            self.audio_buffers.clear()
        self.active_sessions.clear()
        self._initialized = False
        
        logger.info("AssemblyAI STT service shutdown complete")
    
    async def transcribe_audio(self, audio_data: np.ndarray, session_id: str) -> Dict[str, Any]:
        """
        Transcribe audio data (legacy method - redirects to add_audio for streaming).
        
        Args:
            audio_data: Audio samples as numpy array
            session_id: Session ID for tracking
            
        Returns:
            Transcription result with text and metadata
        """
        if not self._initialized:
            raise RuntimeError("AssemblyAISTTService not initialized")
        
        # For streaming, we redirect to add_audio
        await self.add_audio({
            'type': 'speech_frame',
            'audio': audio_data,
            'session_id': session_id,
            'timestamp': time.time()
        })
        
        return {
            'status': 'streaming',
            'session_id': session_id
        }
    
    async def add_audio(self, audio_data: Dict[str, Any]):
        """Add audio data to streaming client."""
        if not self._initialized:
            raise RuntimeError("AssemblyAISTTService not initialized")
        
        try:
            session_id = audio_data['session_id']
            
            # Initialize session state if needed (for enhanced features)
            if session_id not in self.session_states:
                self.session_states[session_id] = {
                    'start_time': time.time(),
                    'transcripts': [],
                    'current_text': '',
                    'confidence_history': [],
                    'response_triggered': False
                }

            if audio_data['type'] == 'session_start':
                # Pre-create the streaming session when session starts
                if session_id not in self.streaming_clients:
                    await self._create_streaming_session(session_id)
                    logger.info(f"Pre-created streaming session for {session_id}")
                return
                
            elif audio_data['type'] == 'speech_frame':
                audio = audio_data['audio']
                
                # Ensure we have a streaming client for this session
                if session_id not in self.streaming_clients:
                    await self._create_streaming_session(session_id)
                
                # Use buffer optimizer if available
                if self.use_buffer_optimizer and self.buffer_optimizer:
                    # Check if we should send or buffer
                    should_send, combined_audio = self.buffer_optimizer.should_send(
                        session_id=session_id,
                        audio_chunk=audio,
                        force=False
                    )
                    
                    if not should_send:
                        # Audio is buffered, don't send yet
                        return
                    
                    # Use the combined audio
                    audio = combined_audio
                
                client = self.streaming_clients[session_id]
                
                # Convert numpy array to bytes if needed
                if isinstance(audio, np.ndarray):
                    # Ensure audio is in the right format (int16)
                    if audio.dtype != np.int16:
                        if audio.dtype == np.float32 or audio.dtype == np.float64:
                            # Convert float to int16 (AssemblyAI requires PCM16)
                            audio = np.clip(audio * 32767, -32768, 32767).astype(np.int16)
                        else:
                            audio = audio.astype(np.int16)
                    
                    # Check chunk duration (AssemblyAI requires 50-1000ms at 16kHz)
                    # At 16kHz: 50ms = 800 samples, 1000ms = 16000 samples
                    min_samples = 800  # 50ms at 16kHz
                    max_samples = 16000  # 1000ms at 16kHz
                    
                    if len(audio) < min_samples:
                        logger.warning(f"Audio chunk too small: {len(audio)} samples ({len(audio)/16000*1000:.1f}ms), skipping")
                        return
                    elif len(audio) > max_samples:
                        logger.warning(f"Audio chunk too large: {len(audio)} samples ({len(audio)/16000*1000:.1f}ms), will be split")
                        # Split into valid chunks
                        for i in range(0, len(audio), max_samples):
                            chunk = audio[i:i+max_samples]
                            if len(chunk) >= min_samples:
                                client.stream(chunk.tobytes())
                        return
                    
                    audio_bytes = audio.tobytes()
                else:
                    audio_bytes = audio
                
                # Stream the audio
                client.stream(audio_bytes)
                logger.debug(f"Sent {len(audio_bytes)} bytes ({len(audio_bytes)/2/16000*1000:.1f}ms) to AssemblyAI for session {session_id}")
            elif audio_data['type'] == 'speech_segment':
                # Flush any buffered audio if using optimizer
                if self.use_buffer_optimizer and self.buffer_optimizer:
                    flushed_audio = self.buffer_optimizer.flush(session_id)
                    if flushed_audio is not None and len(flushed_audio) > 0:
                        # Send the flushed audio
                        if session_id in self.streaming_clients:
                            client = self.streaming_clients[session_id]
                            if flushed_audio.dtype != np.int16:
                                flushed_audio = (flushed_audio * 32767).astype(np.int16)
                            client.stream(flushed_audio.tobytes())
                            logger.info(f"Flushed {len(flushed_audio)} samples ({len(flushed_audio)/16000:.2f}s) to AssemblyAI")
                
                logger.info(f"End-of-speech signal received for {session_id}")
                
                # Wait longer for final transcripts when buffer optimizer is used
                wait_time = 1.5 if self.use_buffer_optimizer else 0.5
                logger.info(f"Waiting {wait_time}s for final transcripts...")
                await asyncio.sleep(wait_time)
                
                # Get the accumulated transcript for this session
                transcript = self.transcripts.get(session_id, "").strip()
                
                if transcript:
                    logger.info(f"Final transcript for {session_id}: '{transcript}'")
                    
                    result = {
                        'type': 'transcript',  # Add type field for callback
                        'session_id': session_id,
                        'text': transcript,
                        'status': 'completed',
                        'end_of_turn': True,
                        'timestamp': time.time()
                    }
                    
                    # Clear the transcript for next turn AFTER we've used it
                    # (moved after callback notification)
                
                    # Schedule callback on main event loop
                    if self.main_loop and not self.main_loop.is_closed():
                        asyncio.run_coroutine_threadsafe(
                            self._notify_callbacks(result), 
                            self.main_loop
                        )
                    else:
                        logger.error("Main event loop not available for callback")
                    
                    # Clear the transcript for next turn (after callback)
                    self.transcripts[session_id] = ""
                else:
                    logger.warning(f"No transcript accumulated for {session_id} at end of speech")
                    # Still send an empty completed transcript to unblock waiting code
                    result = {
                        'type': 'transcript',
                        'session_id': session_id,
                        'text': '',
                        'status': 'completed',
                        'end_of_turn': True,
                        'timestamp': time.time()
                    }
                    if self.main_loop and not self.main_loop.is_closed():
                        asyncio.run_coroutine_threadsafe(
                            self._notify_callbacks(result), 
                            self.main_loop
                        )
                
                # Don't disconnect immediately - let the client handle that
                logger.debug(f"Keeping session {session_id} active for potential follow-up")
            
        except Exception as e:
            logger.error(f"Error adding audio to STT: {e}")
            raise
    
    async def _create_streaming_session(self, session_id: str):
        """Create a new streaming session for the given session ID."""
        try:
            logger.info(f"Creating AssemblyAI streaming session: {session_id}")
            
            client = StreamingClient(
                StreamingClientOptions(
                    api_key=self.api_key,
                    api_host="streaming.assemblyai.com",
                )
            )
            
            # Set up event handlers BEFORE connecting
            def on_begin(client, event):
                self._on_begin(session_id, event)
            
            def on_turn(client, event):
                self._on_turn(session_id, event)
            
            def on_termination(client, event):
                self._on_terminated(session_id, event)
            
            def on_error(client, event):
                self._on_error(session_id, event)
            
            client.on(StreamingEvents.Begin, on_begin)
            client.on(StreamingEvents.Turn, on_turn)
            client.on(StreamingEvents.Termination, on_termination)
            client.on(StreamingEvents.Error, on_error)
            
            # Connect to streaming service with proper parameters
            # Optimize for incremental processing if enabled
            silence_threshold = 500 if self.enable_incremental else 1000
            
            await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: client.connect(
                    StreamingParameters(
                        sample_rate=16000,  # Match our audio sample rate
                        encoding="pcm_s16le",   # Specify PCM 16-bit little-endian encoding
                        punctuation=True,   # Enable punctuation
                        end_of_turn_silence_threshold=silence_threshold,
                    )
                )
            )
            
            self.streaming_clients[session_id] = client
            self.active_sessions.add(session_id)
            
            logger.info(f"AssemblyAI streaming session created: {session_id}")
            
        except Exception as e:
            logger.error(f"Error creating streaming session {session_id}: {e}")
            raise
    
    async def _disconnect_session(self, session_id: str):
        """Disconnect and cleanup a streaming session."""
        try:
            if session_id in self.streaming_clients:
                client = self.streaming_clients[session_id]
                
                # Disconnect the client
                await asyncio.get_event_loop().run_in_executor(
                    None,
                    lambda: client.disconnect(terminate=True)
                )
                
                del self.streaming_clients[session_id]
                
            if session_id in self.active_sessions:
                self.active_sessions.remove(session_id)
                
            logger.info(f"Disconnected AssemblyAI streaming session: {session_id}")
            
        except Exception as e:
            logger.error(f"Error disconnecting session {session_id}: {e}")
    
    def _on_begin(self, session_id: str, event: BeginEvent):
        """Handle session begin event."""
        logger.info(f"AssemblyAI streaming session {session_id} started: {event.id}")
        logger.info(f"Session details: {vars(event) if hasattr(event, '__dict__') else event}")
    
    def _on_turn(self, session_id: str, event: TurnEvent):
        """Handle turn event (transcript received) with optional enhanced processing."""
        logger.info(f"Turn event triggered for {session_id}")
        try:
            # Debug: log the event details
            logger.debug(f"TurnEvent data: {event.model_dump() if hasattr(event, 'model_dump') else event}")
            
            # Get transcript from event - TurnEvent has 'transcript' field
            transcript_text = getattr(event, 'transcript', '')
            end_of_turn = getattr(event, 'end_of_turn', False)
            turn_order = getattr(event, 'turn_order', 0)
            confidence = getattr(event, 'confidence', 0.8)
            word_timings = getattr(event, 'words', [])
            
            logger.info(f"Turn event received for {session_id}: transcript='{transcript_text}', end_of_turn={end_of_turn}, turn_order={turn_order}")
            
            # Process any non-empty transcript
            if transcript_text:
                # For streaming, each update contains the full transcript so far
                # No need to accumulate - just replace
                self.transcripts[session_id] = transcript_text.strip()

                logger.info(f"AssemblyAI transcript for {session_id}: '{transcript_text.strip()}'")

                result = {
                    'type': 'transcript',  # Add type field for callback
                    'session_id': session_id,
                    'text': self.transcripts[session_id],  # Send accumulated transcript
                    'status': 'completed' if end_of_turn else 'partial',
                    'end_of_turn': end_of_turn,
                    'timestamp': time.time(),
                    'confidence': confidence,
                    'word_timings': word_timings
                }
                
                # Apply enhanced processing if enabled
                if self.enable_incremental or self.enable_boundary_detection:
                    # Schedule on main loop if available
                    if self.main_loop and not self.main_loop.is_closed():
                        asyncio.run_coroutine_threadsafe(
                            self._process_enhanced_transcript(session_id, result),
                            self.main_loop
                        )
                    else:
                        logger.debug("No event loop for enhanced processing")
                
                # Notify callbacks - use the async helper to ensure proper execution
                if self.main_loop and not self.main_loop.is_closed():
                    asyncio.run_coroutine_threadsafe(
                        self._notify_callbacks(result), 
                        self.main_loop
                    )
                else:
                    # Fallback to direct notification if no event loop
                    logger.debug("Using direct callback notification (no event loop)")
                    for callback in self.transcript_callbacks:
                        try:
                            callback(result)
                        except Exception as e:
                            logger.error(f"Error in transcript callback: {e}")
            else:
                logger.debug(f"Empty transcript received for {session_id}")
                    
        except Exception as e:
            logger.error(f"Error handling turn event for session {session_id}: {e}", exc_info=True)
    
    def _on_terminated(self, session_id: str, event: TerminationEvent):
        """Handle session termination event."""
        logger.info(f"AssemblyAI streaming session {session_id} terminated: "
                   f"{event.audio_duration_seconds} seconds of audio processed")
        
        # Cleanup session - handle both sync and async contexts
        try:
            loop = asyncio.get_running_loop()
            asyncio.create_task(self._disconnect_session(session_id))
        except RuntimeError:
            # No running loop, we're in a thread - just mark for cleanup
            if session_id in self.streaming_clients:
                # Will be cleaned up on next session or shutdown
                pass
    
    def _on_error(self, session_id: str, error: StreamingError):
        """Handle streaming error."""
        logger.error(f"AssemblyAI streaming error for session {session_id}: {error}")
        
        # Notify callbacks about the error
        result = {
            'session_id': session_id,
            'text': '',
            'status': 'error',
            'error': str(error),
            'timestamp': time.time()
        }
        
        # Schedule callback on main event loop
        if self.main_loop and not self.main_loop.is_closed():
            asyncio.run_coroutine_threadsafe(
                self._notify_callbacks(result), 
                self.main_loop
            )
        else:
            logger.error("Main event loop not available for callback")
    
    def _on_transcript(self, session_id: str, event):
        """Handle raw transcript event."""
        try:
            logger.info(f"Raw transcript event for {session_id}: {event}")
            if hasattr(event, 'text') and event.text:
                self.transcripts[session_id] = event.text.strip()
                result = {
                    'session_id': session_id,
                    'text': event.text.strip(),
                    'status': 'completed',
                    'timestamp': time.time()
                }
                if self.main_loop and not self.main_loop.is_closed():
                    asyncio.run_coroutine_threadsafe(
                        self._notify_callbacks(result), 
                        self.main_loop
                    )
        except Exception as e:
            logger.error(f"Error handling transcript event: {e}")
    
    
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
    
    async def _process_enhanced_transcript(self, session_id: str, transcript_data: Dict[str, Any]):
        """Process transcript with enhanced features if enabled."""
        try:
            # Process incrementally if enabled
            if self.enable_incremental and self.incremental_processor:
                processing_result = await self.incremental_processor.process_transcript(transcript_data)
                
                # Check for early response trigger
                if processing_result.get('action') == 'early_response':
                    await self._trigger_early_response(session_id, processing_result)
                
                # Track corrections
                if 'correction' in processing_result:
                    self.metrics['corrections_applied'] += 1
                
                # Add processing metadata to transcript
                transcript_data['processing'] = processing_result
            
            # Detect boundaries if enabled
            if self.enable_boundary_detection and self.boundary_detector:
                # Get audio buffer for this session
                audio = None
                if session_id in self.audio_buffers and self.audio_buffers[session_id]:
                    # Concatenate recent audio
                    audio = np.concatenate(self.audio_buffers[session_id][-10:])
                
                boundaries = self.boundary_detector.detect_boundaries(
                    transcript_data['text'],
                    audio,
                    transcript_data.get('word_timings', [])
                )
                
                if boundaries:
                    transcript_data['boundaries'] = boundaries
                    self.metrics['boundaries_detected'] += len(boundaries)
                    
                    # Notify boundary callbacks
                    for callback in self.boundary_callbacks:
                        await self._safe_callback(callback, session_id, boundaries)
            
            # Update session state
            if session_id in self.session_states:
                state = self.session_states[session_id]
                state['current_text'] = transcript_data['text']
                state['transcripts'].append(transcript_data)
                state['confidence_history'].append(transcript_data.get('confidence', 0.8))
            
            # Update metrics
            self.metrics['total_transcripts'] += 1
            
        except Exception as e:
            logger.error(f"Error in enhanced transcript processing: {e}")
    
    async def _trigger_early_response(self, session_id: str, processing_result: Dict):
        """Trigger early response based on high confidence."""
        if session_id not in self.session_states:
            return
        
        state = self.session_states[session_id]
        
        # Avoid multiple triggers
        if state.get('response_triggered'):
            return
        
        state['response_triggered'] = True
        self.metrics['early_responses'] += 1
        
        # Calculate response time
        response_time = time.time() - state['start_time']
        self._update_avg_response_time(response_time)
        
        logger.info(f"Early response triggered for {session_id} after {response_time:.2f}s")
        
        # Prepare early response data
        early_response = {
            'session_id': session_id,
            'trigger_type': 'high_confidence',
            'confidence': processing_result.get('confidence_level'),
            'hypotheses': processing_result.get('hypotheses', []),
            'response_time': response_time,
            'text': state.get('current_text', '')
        }
        
        # Notify early response callbacks
        for callback in self.early_response_callbacks:
            await self._safe_callback(callback, early_response)
    
    async def _safe_callback(self, callback: Callable, *args):
        """Safely execute callback."""
        try:
            if asyncio.iscoroutinefunction(callback):
                await callback(*args)
            else:
                callback(*args)
        except Exception as e:
            logger.error(f"Error in callback: {e}")
    
    def _update_avg_response_time(self, response_time: float):
        """Update average response time metric."""
        current_avg = self.metrics['avg_response_time']
        count = self.metrics['early_responses']
        
        if count == 1:
            self.metrics['avg_response_time'] = response_time
        else:
            # Running average
            self.metrics['avg_response_time'] = (current_avg * (count - 1) + response_time) / count
    
    def add_early_response_callback(self, callback: Callable):
        """Add callback for early response triggers."""
        self.early_response_callbacks.append(callback)
    
    def add_boundary_callback(self, callback: Callable):
        """Add callback for sentence boundary detection."""
        self.boundary_callbacks.append(callback)
    
    def get_session_processing_state(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Get current processing state for a session."""
        if self.incremental_processor:
            return self.incremental_processor.get_session_state(session_id)
        return None
    
    def get_status(self) -> Dict[str, Any]:
        """Get STT service status."""
        status = {
            'initialized': self._initialized,
            'active_sessions': len(self.active_sessions),
            'streaming_clients': len(self.streaming_clients),
            'provider': 'assemblyai_streaming',
            'incremental_enabled': self.enable_incremental,
            'boundary_detection_enabled': self.enable_boundary_detection
        }
        
        # Add metrics if enhanced features enabled
        if self.enable_incremental or self.enable_boundary_detection:
            status['metrics'] = self.metrics
        
        return status
    
    async def clear_session(self, session_id: str):
        """Clear/disconnect a specific session."""
        # Clear incremental processor state if enabled
        if self.incremental_processor:
            self.incremental_processor.clear_session(session_id)
        
        # Clear audio buffer if boundary detection enabled
        if self.enable_boundary_detection and session_id in self.audio_buffers:
            del self.audio_buffers[session_id]
        
        # Clear session state
        if session_id in self.session_states:
            del self.session_states[session_id]
        
        await self._disconnect_session(session_id)

