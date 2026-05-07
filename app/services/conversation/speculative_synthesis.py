"""Speculative synthesis engine for reducing TTS latency through predictive response generation."""

import asyncio
import time
import hashlib
from typing import Dict, Any, List, Optional, Tuple, Set
from dataclasses import dataclass, field
from enum import Enum
from collections import deque, defaultdict
import numpy as np
from loguru import logger
from threading import Lock


class ResponseCategory(Enum):
    """Categories of common responses for speculative synthesis."""
    ACKNOWLEDGMENT = "acknowledgment"
    THINKING_FILLER = "thinking_filler"
    CLARIFICATION = "clarification"
    TRANSITION = "transition"
    CONFIRMATION = "confirmation"
    GREETING = "greeting"
    CLOSING = "closing"
    ERROR_RECOVERY = "error_recovery"


@dataclass
class PredictedResponse:
    """Represents a predicted response for speculative synthesis."""
    text: str
    category: ResponseCategory
    probability: float
    context_match: float
    audio_buffer: Optional[Any] = None
    synthesis_time: float = 0.0
    last_used: float = 0.0
    usage_count: int = 0


@dataclass
class ConversationContext:
    """Tracks conversation context for prediction."""
    recent_turns: deque = field(default_factory=lambda: deque(maxlen=5))
    current_intent: Optional[str] = None
    sentiment: float = 0.0  # -1.0 to 1.0
    conversation_phase: str = "active"  # greeting, active, closing
    user_patterns: Dict[str, int] = field(default_factory=dict)
    domain: Optional[str] = None  # technical, casual, business, etc.
    interruption_count: int = 0
    response_latencies: deque = field(default_factory=lambda: deque(maxlen=10))


class SpeculativeSynthesisEngine:
    """
    Engine for speculative TTS synthesis to reduce response latency.
    Pre-generates common responses and conversational fillers based on context.
    """
    
    # Common response templates by category
    RESPONSE_TEMPLATES = {
        ResponseCategory.ACKNOWLEDGMENT: [
            "I understand",
            "Got it",
            "Right",
            "I see",
            "Okay",
            "Sure",
            "Absolutely",
            "Of course",
            "Makes sense",
            "Understood"
        ],
        ResponseCategory.THINKING_FILLER: [
            "Let me see",
            "One moment",
            "That's interesting",
            "Let me think about that",
            "Hmm",
            "Well",
            "Actually",
            "You know",
            "So",
            "I mean"
        ],
        ResponseCategory.CLARIFICATION: [
            "Could you repeat that?",
            "I'm not sure I follow",
            "What do you mean by that?",
            "Can you clarify?",
            "Sorry, I didn't catch that",
            "Could you elaborate?",
            "I'm not quite sure",
            "Pardon?",
            "Come again?",
            "Could you say that again?"
        ],
        ResponseCategory.TRANSITION: [
            "Speaking of that",
            "Another thing",
            "By the way",
            "Also",
            "Additionally",
            "Furthermore",
            "Moreover",
            "On a related note",
            "That reminds me",
            "Incidentally"
        ],
        ResponseCategory.CONFIRMATION: [
            "Yes",
            "No",
            "Exactly",
            "Absolutely",
            "Definitely",
            "Certainly",
            "Indeed",
            "That's correct",
            "That's right",
            "Precisely"
        ],
        ResponseCategory.GREETING: [
            "Hello",
            "Hi there",
            "Good morning",
            "Good afternoon",
            "Good evening",
            "Hey",
            "Welcome",
            "How can I help you?",
            "What can I do for you?",
            "How are you?"
        ],
        ResponseCategory.CLOSING: [
            "Goodbye",
            "Take care",
            "Have a great day",
            "See you later",
            "Thank you",
            "Thanks for calling",
            "Is there anything else?",
            "Have a good one",
            "Bye",
            "Talk to you soon"
        ],
        ResponseCategory.ERROR_RECOVERY: [
            "I apologize for the confusion",
            "Let me try again",
            "Sorry about that",
            "My mistake",
            "Let me correct that",
            "I misspoke",
            "Actually, let me rephrase",
            "What I meant to say was",
            "To clarify",
            "Let me start over"
        ]
    }
    
    # Intent patterns for context-aware prediction
    INTENT_PATTERNS = {
        "question": ["what", "where", "when", "why", "how", "who", "which", "?"],
        "confirmation": ["yes", "no", "yeah", "nope", "correct", "right", "wrong"],
        "greeting": ["hello", "hi", "hey", "morning", "afternoon", "evening"],
        "closing": ["bye", "goodbye", "later", "thanks", "thank you", "done"],
        "clarification": ["huh", "what", "sorry", "pardon", "repeat"],
        "agreement": ["agree", "yes", "right", "exactly", "absolutely"],
        "disagreement": ["disagree", "no", "wrong", "actually", "but"]
    }
    
    def __init__(self,
                 cache_size: int = 500,
                 confidence_threshold: float = 0.7,
                 max_predictions: int = 10,
                 context_window: int = 5):
        """
        Initialize speculative synthesis engine.
        
        Args:
            cache_size: Maximum number of pre-synthesized responses to cache
            confidence_threshold: Minimum confidence for triggering synthesis
            max_predictions: Maximum concurrent predictions
            context_window: Number of conversation turns to consider
        """
        self.cache_size = cache_size
        self.confidence_threshold = confidence_threshold
        self.max_predictions = max_predictions
        self.context_window = context_window
        
        # Response cache with audio buffers
        self.response_cache: Dict[str, PredictedResponse] = {}
        self.cache_lock = Lock()
        
        # Context tracking
        self.conversation_context = ConversationContext()
        
        # Pattern matching cache
        self.pattern_cache: Dict[str, List[str]] = defaultdict(list)
        
        # Prediction statistics
        self.prediction_hits = 0
        self.prediction_misses = 0
        self.total_predictions = 0
        self.synthesis_queue: asyncio.Queue = asyncio.Queue()
        
        # TTS service reference (injected)
        self.tts_service = None
        
        # LLM service reference (injected)
        self.llm_service = None
        
        # Active predictions
        self.active_predictions: Set[str] = set()
        
        logger.info(f"SpeculativeSynthesisEngine initialized with cache_size={cache_size}")
    
    def set_tts_service(self, tts_service):
        """Set reference to TTS service for synthesis."""
        self.tts_service = tts_service
        logger.info("TTS service linked to speculative synthesis engine")
    
    def set_llm_service(self, llm_service):
        """Set reference to LLM service for prediction."""
        self.llm_service = llm_service
        logger.info("LLM service linked to speculative synthesis engine")
    
    async def update_context(self, user_input: str, bot_response: Optional[str] = None):
        """
        Update conversation context with new turn.
        
        Args:
            user_input: User's input text
            bot_response: Bot's response text (if available)
        """
        # Add to conversation history
        turn = {
            'user': user_input,
            'bot': bot_response,
            'timestamp': time.time()
        }
        self.conversation_context.recent_turns.append(turn)
        
        # Detect intent
        intent = self._detect_intent(user_input)
        self.conversation_context.current_intent = intent
        
        # Update conversation phase
        if intent == "greeting":
            self.conversation_context.conversation_phase = "greeting"
        elif intent == "closing":
            self.conversation_context.conversation_phase = "closing"
        else:
            self.conversation_context.conversation_phase = "active"
        
        # Track user patterns
        for word in user_input.lower().split():
            if len(word) > 3:  # Only track meaningful words
                self.conversation_context.user_patterns[word] = \
                    self.conversation_context.user_patterns.get(word, 0) + 1
        
        # Trigger prediction
        await self._predict_responses()
    
    def _detect_intent(self, text: str) -> Optional[str]:
        """Detect intent from user input."""
        text_lower = text.lower()
        
        for intent, patterns in self.INTENT_PATTERNS.items():
            for pattern in patterns:
                if pattern in text_lower:
                    return intent
        
        return None
    
    async def _predict_responses(self):
        """Predict likely responses based on context."""
        predictions = []
        
        # Get context-based predictions
        context_predictions = self._get_context_predictions()
        predictions.extend(context_predictions)
        
        # Get pattern-based predictions
        pattern_predictions = self._get_pattern_predictions()
        predictions.extend(pattern_predictions)
        
        # Get phase-based predictions
        phase_predictions = self._get_phase_predictions()
        predictions.extend(phase_predictions)
        
        # Sort by probability and limit
        predictions.sort(key=lambda x: x.probability, reverse=True)
        predictions = predictions[:self.max_predictions]
        
        # Queue high-confidence predictions for synthesis
        for prediction in predictions:
            if prediction.probability >= self.confidence_threshold:
                await self._queue_for_synthesis(prediction)
    
    def _get_context_predictions(self) -> List[PredictedResponse]:
        """Generate predictions based on conversation context."""
        predictions = []
        
        intent = self.conversation_context.current_intent
        if not intent:
            return predictions
        
        # Map intents to response categories
        intent_category_map = {
            "question": [ResponseCategory.THINKING_FILLER, ResponseCategory.ACKNOWLEDGMENT],
            "confirmation": [ResponseCategory.CONFIRMATION, ResponseCategory.ACKNOWLEDGMENT],
            "greeting": [ResponseCategory.GREETING],
            "closing": [ResponseCategory.CLOSING],
            "clarification": [ResponseCategory.CLARIFICATION, ResponseCategory.THINKING_FILLER],
            "agreement": [ResponseCategory.CONFIRMATION],
            "disagreement": [ResponseCategory.THINKING_FILLER, ResponseCategory.CLARIFICATION]
        }
        
        categories = intent_category_map.get(intent, [])
        
        for category in categories:
            responses = self.RESPONSE_TEMPLATES.get(category, [])
            for response_text in responses[:3]:  # Top 3 per category
                prediction = PredictedResponse(
                    text=response_text,
                    category=category,
                    probability=self._calculate_probability(response_text, category),
                    context_match=self._calculate_context_match(response_text)
                )
                predictions.append(prediction)
        
        return predictions
    
    def _get_pattern_predictions(self) -> List[PredictedResponse]:
        """Generate predictions based on conversation patterns."""
        predictions = []
        
        # Analyze recent turns for patterns
        if len(self.conversation_context.recent_turns) < 2:
            return predictions
        
        # Check for repetitive patterns
        recent_words = []
        for turn in self.conversation_context.recent_turns:
            if turn['user']:
                recent_words.extend(turn['user'].lower().split())
        
        # Find frequently used words
        word_freq = defaultdict(int)
        for word in recent_words:
            if len(word) > 3:
                word_freq[word] += 1
        
        # If certain words appear frequently, predict related responses
        for word, freq in word_freq.items():
            if freq >= 2:
                # Predict acknowledgments for repeated topics
                prediction = PredictedResponse(
                    text="I understand",
                    category=ResponseCategory.ACKNOWLEDGMENT,
                    probability=0.6 + (freq * 0.1),
                    context_match=0.7
                )
                predictions.append(prediction)
                break
        
        return predictions
    
    def _get_phase_predictions(self) -> List[PredictedResponse]:
        """Generate predictions based on conversation phase."""
        predictions = []
        phase = self.conversation_context.conversation_phase
        
        if phase == "greeting":
            # Predict greeting responses
            for response in self.RESPONSE_TEMPLATES[ResponseCategory.GREETING][:2]:
                prediction = PredictedResponse(
                    text=response,
                    category=ResponseCategory.GREETING,
                    probability=0.9,
                    context_match=0.9
                )
                predictions.append(prediction)
        
        elif phase == "closing":
            # Predict closing responses
            for response in self.RESPONSE_TEMPLATES[ResponseCategory.CLOSING][:2]:
                prediction = PredictedResponse(
                    text=response,
                    category=ResponseCategory.CLOSING,
                    probability=0.9,
                    context_match=0.9
                )
                predictions.append(prediction)
        
        elif phase == "active":
            # Predict common active conversation responses
            categories = [
                ResponseCategory.ACKNOWLEDGMENT,
                ResponseCategory.THINKING_FILLER
            ]
            for category in categories:
                response = self.RESPONSE_TEMPLATES[category][0]
                prediction = PredictedResponse(
                    text=response,
                    category=category,
                    probability=0.7,
                    context_match=0.6
                )
                predictions.append(prediction)
        
        return predictions
    
    def _calculate_probability(self, text: str, category: ResponseCategory) -> float:
        """Calculate probability of response being used."""
        base_probability = 0.5
        
        # Adjust based on category and context
        if category in [ResponseCategory.ACKNOWLEDGMENT, ResponseCategory.THINKING_FILLER]:
            base_probability += 0.2
        
        # Check if recently used (lower probability if used recently)
        cache_key = self._get_cache_key(text)
        if cache_key in self.response_cache:
            response = self.response_cache[cache_key]
            time_since_use = time.time() - response.last_used
            if time_since_use < 30:  # Used in last 30 seconds
                base_probability -= 0.3
        
        # Adjust based on conversation phase
        phase = self.conversation_context.conversation_phase
        if phase == "greeting" and category == ResponseCategory.GREETING:
            base_probability += 0.3
        elif phase == "closing" and category == ResponseCategory.CLOSING:
            base_probability += 0.3
        
        return min(max(base_probability, 0.0), 1.0)
    
    def _calculate_context_match(self, text: str) -> float:
        """Calculate how well response matches current context."""
        match_score = 0.5
        
        # Check against user patterns
        text_words = set(text.lower().split())
        pattern_words = set(self.conversation_context.user_patterns.keys())
        
        overlap = len(text_words & pattern_words)
        if overlap > 0:
            match_score += overlap * 0.1
        
        # Check against recent conversation
        recent_text = " ".join([
            turn['user'] for turn in self.conversation_context.recent_turns
            if turn['user']
        ])
        
        if recent_text:
            # Simple similarity check
            recent_words = set(recent_text.lower().split())
            similarity = len(text_words & recent_words) / max(len(text_words), 1)
            match_score += similarity * 0.2
        
        return min(match_score, 1.0)
    
    async def _queue_for_synthesis(self, prediction: PredictedResponse):
        """Queue prediction for synthesis if not already cached."""
        cache_key = self._get_cache_key(prediction.text)
        
        # Check if already cached or being synthesized
        if cache_key in self.response_cache or cache_key in self.active_predictions:
            return
        
        # Only queue if TTS service is available
        if not self.tts_service or not hasattr(self.tts_service, 'is_initialized'):
            return
            
        if not self.tts_service.is_initialized:
            return
        
        # Mark as active
        self.active_predictions.add(cache_key)
        
        # Add to synthesis queue
        await self.synthesis_queue.put(prediction)
        
        # Start synthesis task
        asyncio.create_task(self._synthesize_prediction(prediction))
    
    async def _synthesize_prediction(self, prediction: PredictedResponse):
        """Synthesize predicted response."""
        cache_key = self._get_cache_key(prediction.text)
        
        try:
            if self.tts_service and self.tts_service.is_initialized:
                start_time = time.time()
                
                # Synthesize with TTS service
                result = await self.tts_service.synthesize_text(
                    text=prediction.text,
                    session_id=f"speculative_{cache_key}",
                    streaming=False  # Non-streaming for caching
                )
                
                if result is not None and 'audio' in result:
                    audio_data = result['audio']
                    # Check if audio data exists (handle numpy arrays properly)
                    if audio_data is not None and (
                        (isinstance(audio_data, np.ndarray) and audio_data.size > 0) or
                        (isinstance(audio_data, bytes) and len(audio_data) > 0) or
                        (not isinstance(audio_data, (np.ndarray, bytes)) and audio_data)
                    ):
                        prediction.audio_buffer = audio_data
                        prediction.synthesis_time = time.time() - start_time
                        
                        # Add to cache
                        self._add_to_cache(cache_key, prediction)
                        
                        logger.debug(f"Pre-synthesized: '{prediction.text}' in {prediction.synthesis_time:.2f}s")
        
        except Exception as e:
            logger.error(f"Error synthesizing prediction: {e}")
        
        finally:
            # Remove from active set
            self.active_predictions.discard(cache_key)
    
    def _add_to_cache(self, key: str, response: PredictedResponse):
        """Add response to cache with LRU eviction."""
        with self.cache_lock:
            # Check cache size
            if len(self.response_cache) >= self.cache_size:
                # Find and remove least recently used
                lru_key = min(
                    self.response_cache.keys(),
                    key=lambda k: self.response_cache[k].last_used
                )
                del self.response_cache[lru_key]
            
            # Add to cache
            self.response_cache[key] = response
            self.total_predictions += 1
    
    def get_cached_response(self, text: str) -> Optional[PredictedResponse]:
        """
        Get cached response if available.
        
        Args:
            text: Response text to retrieve
            
        Returns:
            Cached response with audio buffer or None
        """
        cache_key = self._get_cache_key(text)
        
        with self.cache_lock:
            if cache_key in self.response_cache:
                response = self.response_cache[cache_key]
                response.last_used = time.time()
                response.usage_count += 1
                self.prediction_hits += 1
                logger.debug(f"Cache hit for: '{text}'")
                return response
        
        self.prediction_misses += 1
        return None
    
    def _get_cache_key(self, text: str) -> str:
        """Generate cache key for text."""
        return hashlib.md5(text.lower().encode()).hexdigest()
    
    async def warm_cache(self):
        """Pre-warm cache with common responses."""
        logger.info("Warming speculative synthesis cache...")
        
        # Check if TTS service is available
        if not self.tts_service or not hasattr(self.tts_service, 'is_initialized'):
            logger.warning("TTS service not available for cache warming")
            return
            
        if not self.tts_service.is_initialized:
            logger.warning("TTS service not initialized for cache warming")
            return
        
        warm_up_responses = []
        
        # Add high-priority responses
        priority_categories = [
            ResponseCategory.ACKNOWLEDGMENT,
            ResponseCategory.THINKING_FILLER,
            ResponseCategory.GREETING,
            ResponseCategory.CONFIRMATION
        ]
        
        for category in priority_categories:
            responses = self.RESPONSE_TEMPLATES[category][:3]  # Top 3 from each
            for text in responses:
                prediction = PredictedResponse(
                    text=text,
                    category=category,
                    probability=1.0,
                    context_match=1.0
                )
                warm_up_responses.append(prediction)
        
        # Synthesize in parallel
        tasks = []
        for prediction in warm_up_responses:
            tasks.append(self._synthesize_prediction(prediction))
        
        await asyncio.gather(*tasks, return_exceptions=True)
        
        # Clean up active predictions that weren't processed
        self.active_predictions.clear()
        
        logger.info(f"Cache warmed with {len(warm_up_responses)} responses")
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get engine statistics."""
        hit_rate = 0.0
        if self.prediction_hits + self.prediction_misses > 0:
            hit_rate = self.prediction_hits / (self.prediction_hits + self.prediction_misses)
        
        return {
            'cache_size': len(self.response_cache),
            'active_predictions': len(self.active_predictions),
            'total_predictions': self.total_predictions,
            'prediction_hits': self.prediction_hits,
            'prediction_misses': self.prediction_misses,
            'hit_rate': hit_rate,
            'conversation_phase': self.conversation_context.conversation_phase,
            'current_intent': self.conversation_context.current_intent
        }
    
    async def handle_partial_transcript(
        self,
        partial_text: str,
        session_id: str,
        confidence: float = 0.5
    ):
        """
        Handle partial transcript from STT for speculative synthesis.
        
        Args:
            partial_text: Partial transcript from STT
            session_id: Session ID for context
            confidence: STT confidence level
        """
        try:
            if not partial_text or len(partial_text.strip()) < 3:
                return
            
            # Use LLM service to predict response if available
            if self.llm_service and hasattr(self.llm_service, 'predict_response'):
                llm_prediction = await self.llm_service.predict_response(
                    partial_text=partial_text,
                    session_id=session_id,
                    confidence_threshold=self.confidence_threshold
                )
                
                if llm_prediction and llm_prediction.get('confidence', 0) >= self.confidence_threshold:
                    # Create predicted response
                    prediction = PredictedResponse(
                        text=llm_prediction['text'],
                        category=ResponseCategory.ACKNOWLEDGMENT,  # Default category
                        probability=llm_prediction['confidence'],
                        context_match=0.8
                    )
                    
                    # Queue for synthesis
                    await self._queue_for_synthesis(prediction)
                    logger.debug(f"Queued LLM-predicted response: '{prediction.text[:50]}...' with confidence {prediction.probability}")
            
            # Also try pattern-based predictions
            intent = self._detect_intent(partial_text)
            if intent and confidence >= self.confidence_threshold:
                # Get quick responses based on detected intent
                predictions = self._get_context_predictions()
                for pred in predictions[:2]:  # Top 2 predictions
                    if pred.probability >= self.confidence_threshold:
                        await self._queue_for_synthesis(pred)
                        
        except Exception as e:
            logger.error(f"Error handling partial transcript: {e}")
    
    async def handle_interruption(self):
        """Handle user interruption by preparing recovery responses."""
        self.conversation_context.interruption_count += 1
        
        # Queue error recovery responses
        for response_text in self.RESPONSE_TEMPLATES[ResponseCategory.ERROR_RECOVERY][:2]:
            prediction = PredictedResponse(
                text=response_text,
                category=ResponseCategory.ERROR_RECOVERY,
                probability=0.9,
                context_match=0.8
            )
            await self._queue_for_synthesis(prediction)
    
    def clear_cache(self):
        """Clear the response cache."""
        with self.cache_lock:
            self.response_cache.clear()
            self.active_predictions.clear()
        logger.info("Speculative synthesis cache cleared")