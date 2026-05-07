"""Conversation pipeline integrating speculative synthesis with real-time processing."""

import asyncio
import time
from typing import Dict, Any, Optional, List, Callable
from dataclasses import dataclass, field
from enum import Enum
import numpy as np
from loguru import logger
from collections import deque


class ConversationState(Enum):
    """States of the conversation pipeline."""
    IDLE = "idle"
    LISTENING = "listening"
    PROCESSING = "processing"
    SPEAKING = "speaking"
    INTERRUPTED = "interrupted"


@dataclass
class ConversationTurn:
    """Represents a single conversation turn."""
    user_input: Optional[str] = None
    bot_response: Optional[str] = None
    user_audio: Optional[np.ndarray] = None
    bot_audio: Optional[np.ndarray] = None
    timestamp: float = 0.0
    latency: float = 0.0
    was_cached: bool = False
    was_interrupted: bool = False


class ConversationPipeline:
    """
    Manages the complete conversation pipeline with speculative synthesis.
    Coordinates STT, NLP, and TTS with minimal latency.
    """
    
    def __init__(self,
                 stt_service,
                 tts_service,
                 nlp_service=None,
                 enable_speculative: bool = True):
        """
        Initialize conversation pipeline.
        
        Args:
            stt_service: Speech-to-Text service
            tts_service: Text-to-Speech service (enhanced with speculative)
            nlp_service: Natural Language Processing service
            enable_speculative: Enable speculative synthesis
        """
        self.stt_service = stt_service
        self.tts_service = tts_service
        self.nlp_service = nlp_service
        self.enable_speculative = enable_speculative
        
        # State management
        self.state = ConversationState.IDLE
        self.current_session_id = None
        
        # Conversation history
        self.conversation_history: deque = deque(maxlen=20)
        self.current_turn: Optional[ConversationTurn] = None
        
        # Audio buffers
        self.input_buffer = deque(maxlen=100)  # STT input buffer
        self.output_buffer = deque(maxlen=100)  # TTS output buffer
        
        # Timing and metrics
        self.metrics = {
            'total_turns': 0,
            'average_latency': 0.0,
            'cache_hit_rate': 0.0,
            'interruption_rate': 0.0,
            'speculative_accuracy': 0.0
        }
        
        # Processing flags
        self.is_running = False
        self.is_interrupted = False
        
        # Tasks
        self.processing_tasks: List[asyncio.Task] = []
        
        # Callbacks
        self.state_callbacks: List[Callable] = []
        self.audio_callbacks: List[Callable] = []
        
        logger.info(f"ConversationPipeline initialized (speculative={enable_speculative})")
    
    async def start(self, session_id: str):
        """Start the conversation pipeline."""
        if self.is_running:
            logger.warning("Pipeline already running")
            return
        
        logger.info(f"Starting conversation pipeline for session {session_id}")
        
        self.current_session_id = session_id
        self.is_running = True
        
        # Initialize services
        await self._initialize_services()
        
        # Start processing loops
        self.processing_tasks = [
            asyncio.create_task(self._stt_processing_loop()),
            asyncio.create_task(self._tts_processing_loop()),
            asyncio.create_task(self._state_management_loop()),
            asyncio.create_task(self._metrics_loop())
        ]
        
        # Set initial state
        await self._set_state(ConversationState.LISTENING)
        
        logger.info("Conversation pipeline started")
    
    async def stop(self):
        """Stop the conversation pipeline."""
        if not self.is_running:
            return
        
        logger.info("Stopping conversation pipeline")
        
        self.is_running = False
        
        # Cancel all tasks
        for task in self.processing_tasks:
            task.cancel()
        
        await asyncio.gather(*self.processing_tasks, return_exceptions=True)
        
        # Set idle state
        await self._set_state(ConversationState.IDLE)
        
        logger.info("Conversation pipeline stopped")
    
    async def _initialize_services(self):
        """Initialize all services."""
        # Initialize STT
        if not self.stt_service.is_initialized:
            await self.stt_service.initialize()
        
        # Initialize TTS (with speculative if enabled)
        if not self.tts_service.is_initialized:
            await self.tts_service.initialize()
        
        # Set up callbacks
        self.stt_service.add_transcript_callback(self._handle_transcript)
        self.tts_service.add_audio_callback(self._handle_tts_audio)
    
    async def _stt_processing_loop(self):
        """Process incoming audio for STT."""
        while self.is_running:
            try:
                # Check if we're in listening state
                if self.state != ConversationState.LISTENING:
                    await asyncio.sleep(0.01)
                    continue
                
                # Process input buffer
                if self.input_buffer:
                    audio_chunk = self.input_buffer.popleft()
                    
                    # Send to STT service
                    await self.stt_service.add_audio({
                        'audio': audio_chunk,
                        'session_id': self.current_session_id,
                        'timestamp': time.time()
                    })
                
                await asyncio.sleep(0.01)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"STT processing error: {e}")
                await asyncio.sleep(0.1)
    
    async def _tts_processing_loop(self):
        """Process TTS synthesis and output."""
        while self.is_running:
            try:
                # Check if we're in speaking state
                if self.state != ConversationState.SPEAKING:
                    await asyncio.sleep(0.01)
                    continue
                
                # Process output buffer
                if self.output_buffer:
                    audio_chunk = self.output_buffer.popleft()
                    
                    # Send to audio output
                    await self._output_audio(audio_chunk)
                
                await asyncio.sleep(0.01)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"TTS processing error: {e}")
                await asyncio.sleep(0.1)
    
    async def _state_management_loop(self):
        """Manage conversation state transitions."""
        while self.is_running:
            try:
                # Handle state-specific logic
                if self.state == ConversationState.LISTENING:
                    # Check for silence timeout
                    pass
                
                elif self.state == ConversationState.PROCESSING:
                    # Monitor processing timeout
                    pass
                
                elif self.state == ConversationState.SPEAKING:
                    # Check for interruption
                    if self.is_interrupted:
                        await self._handle_interruption()
                
                await asyncio.sleep(0.1)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"State management error: {e}")
                await asyncio.sleep(0.1)
    
    async def _metrics_loop(self):
        """Update and log metrics."""
        while self.is_running:
            try:
                # Calculate metrics
                if self.conversation_history:
                    # Average latency
                    latencies = [turn.latency for turn in self.conversation_history if turn.latency > 0]
                    if latencies:
                        self.metrics['average_latency'] = np.mean(latencies)
                    
                    # Cache hit rate
                    cached = sum(1 for turn in self.conversation_history if turn.was_cached)
                    self.metrics['cache_hit_rate'] = cached / len(self.conversation_history)
                    
                    # Interruption rate
                    interrupted = sum(1 for turn in self.conversation_history if turn.was_interrupted)
                    self.metrics['interruption_rate'] = interrupted / len(self.conversation_history)
                
                # Get TTS metrics
                if hasattr(self.tts_service, 'get_status'):
                    tts_status = self.tts_service.get_status()
                    if 'speculative' in tts_status:
                        self.metrics['speculative_accuracy'] = tts_status['speculative'].get('hit_rate', 0)
                
                # Log metrics periodically
                logger.debug(f"Pipeline metrics: avg_latency={self.metrics['average_latency']*1000:.1f}ms, "
                          f"cache_hit={self.metrics['cache_hit_rate']:.1%}, "
                          f"speculative={self.metrics['speculative_accuracy']:.1%}")
                
                await asyncio.sleep(5)  # Update every 5 seconds
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Metrics error: {e}")
                await asyncio.sleep(5)
    
    async def _handle_transcript(self, transcript_data: Dict[str, Any]):
        """Handle transcript from STT."""
        text = transcript_data.get('text', '')
        is_final = transcript_data.get('is_final', True)
        confidence = transcript_data.get('confidence', 1.0)
        
        if not text:
            return
        
        # Handle partial transcripts for speculative synthesis
        if not is_final and self.enable_speculative:
            await self._handle_partial_transcript(text, confidence)
            return
        
        logger.info(f"User: {text}")
        
        # Start new turn
        self.current_turn = ConversationTurn(
            user_input=text,
            timestamp=time.time()
        )
        
        # Change state to processing
        await self._set_state(ConversationState.PROCESSING)
        
        # Update speculative engine context (if available)
        if self.enable_speculative and hasattr(self.tts_service, 'speculative_engine'):
            if self.tts_service.speculative_engine:
                await self.tts_service.speculative_engine.update_context(text)
        
        # Process with NLP (or direct response)
        response = await self._generate_response(text)
        
        # Synthesize response
        await self._synthesize_response(response)
    
    async def _handle_partial_transcript(self, partial_text: str, confidence: float):
        """Handle partial transcript for speculative synthesis."""
        if not hasattr(self.tts_service, 'speculative_engine'):
            return
        
        speculative_engine = self.tts_service.speculative_engine
        if not speculative_engine:
            return
        
        # Handle partial transcript for prediction
        await speculative_engine.handle_partial_transcript(
            partial_text=partial_text,
            session_id=self.current_session_id,
            confidence=confidence
        )
        
        logger.debug(f"Processed partial transcript: '{partial_text[:50]}...' with confidence {confidence:.2f}")
    
    async def _generate_response(self, user_input: str) -> str:
        """Generate response using NLP or fallback logic."""
        if self.nlp_service:
            # Use NLP service
            try:
                response = await self.nlp_service.generate_response(
                    user_input,
                    session_id=self.current_session_id
                )
                return response
            except Exception as e:
                logger.error(f"NLP error: {e}")
        
        # Fallback responses
        fallback_responses = {
            "hello": "Hi there! How can I help you today?",
            "how are you": "I'm doing well, thank you for asking!",
            "bye": "Goodbye! Have a great day!",
            "thank you": "You're welcome!",
            "help": "I'm here to assist you. What do you need help with?"
        }
        
        # Simple pattern matching
        user_lower = user_input.lower()
        for pattern, response in fallback_responses.items():
            if pattern in user_lower:
                return response
        
        # Default response
        return "I understand. Could you tell me more about that?"
    
    async def _synthesize_response(self, response_text: str):
        """Synthesize response with TTS."""
        if not response_text:
            return
        
        logger.info(f"Bot: {response_text}")
        
        # Record synthesis start time
        synthesis_start = time.time()
        
        # Synthesize with TTS service
        result = await self.tts_service.synthesize_text(
            text=response_text,
            session_id=self.current_session_id,
            streaming=True,
            context={
                'conversation_history': list(self.conversation_history)[-3:],
                'urgent': len(response_text.split()) <= 5  # Short responses are urgent
            }
        )
        
        # Update turn information
        if self.current_turn:
            self.current_turn.bot_response = response_text
            self.current_turn.latency = time.time() - synthesis_start
            self.current_turn.was_cached = result.get('cached', False)
            
            if result.get('audio'):
                self.current_turn.bot_audio = result['audio']
            
            # Add to history
            self.conversation_history.append(self.current_turn)
            self.metrics['total_turns'] += 1
        
        # Change state to speaking
        await self._set_state(ConversationState.SPEAKING)
        
        # Queue audio for output
        if result.get('audio') is not None:
            self.output_buffer.append(result['audio'])
    
    async def _handle_tts_audio(self, audio_data: Dict[str, Any]):
        """Handle audio from TTS service."""
        if audio_data.get('audio') is not None:
            # Queue for output
            self.output_buffer.append(audio_data['audio'])
            
            # Notify callbacks
            for callback in self.audio_callbacks:
                try:
                    if asyncio.iscoroutinefunction(callback):
                        await callback(audio_data)
                    else:
                        callback(audio_data)
                except Exception as e:
                    logger.error(f"Audio callback error: {e}")
    
    async def _output_audio(self, audio: np.ndarray):
        """Output audio (placeholder for actual audio output)."""
        # This would connect to actual audio output system
        # For now, just log
        duration = len(audio) / 24000  # Assuming 24kHz
        logger.debug(f"Playing audio: {duration:.2f}s")
        
        # Simulate playback time
        await asyncio.sleep(duration)
        
        # Return to listening state when done
        if not self.output_buffer and self.state == ConversationState.SPEAKING:
            await self._set_state(ConversationState.LISTENING)
    
    async def _handle_interruption(self):
        """Handle user interruption during bot speech."""
        logger.info("Handling interruption")
        
        # Clear output buffer
        self.output_buffer.clear()
        
        # Mark current turn as interrupted
        if self.current_turn:
            self.current_turn.was_interrupted = True
        
        # Notify TTS service
        if hasattr(self.tts_service, 'handle_interruption'):
            await self.tts_service.handle_interruption(self.current_session_id)
        
        # Change state
        await self._set_state(ConversationState.INTERRUPTED)
        
        # Quick recovery
        await asyncio.sleep(0.1)
        await self._set_state(ConversationState.LISTENING)
        
        self.is_interrupted = False
    
    async def _set_state(self, new_state: ConversationState):
        """Set conversation state and notify callbacks."""
        old_state = self.state
        self.state = new_state
        
        logger.debug(f"State transition: {old_state.value} -> {new_state.value}")
        
        # Notify state callbacks
        for callback in self.state_callbacks:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(old_state, new_state)
                else:
                    callback(old_state, new_state)
            except Exception as e:
                logger.error(f"State callback error: {e}")
    
    def add_audio_input(self, audio: np.ndarray):
        """Add audio input to STT buffer."""
        self.input_buffer.append(audio)
    
    def signal_interruption(self):
        """Signal that user has interrupted."""
        self.is_interrupted = True
    
    def add_state_callback(self, callback: Callable):
        """Add state change callback."""
        self.state_callbacks.append(callback)
    
    def add_audio_callback(self, callback: Callable):
        """Add audio output callback."""
        self.audio_callbacks.append(callback)
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get pipeline metrics."""
        return self.metrics.copy()
    
    def get_conversation_history(self) -> List[ConversationTurn]:
        """Get conversation history."""
        return list(self.conversation_history)