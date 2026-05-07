"""Incremental STT Processor for real-time conversational AI."""

import asyncio
import time
import re
from typing import Dict, Any, List, Optional, Callable, Tuple
from dataclasses import dataclass, field
from enum import Enum
from collections import deque
import numpy as np
from loguru import logger


class TranscriptType(Enum):
    """Types of transcript results."""
    PARTIAL = "partial"           # Initial incomplete results
    INTERMEDIATE = "intermediate" # Mid-confidence results
    FINAL = "final"               # High-confidence final results
    CORRECTED = "corrected"       # Corrected after misinterpretation


class ConfidenceLevel(Enum):
    """Confidence levels for processing decisions."""
    LOW = 0.6          # Partial results threshold
    MEDIUM = 0.7       # Intermediate processing threshold (adjusted)
    HIGH = 0.85        # Final action threshold (adjusted)
    VERY_HIGH = 0.95   # Early termination threshold


@dataclass
class TranscriptSegment:
    """Represents a segment of transcript with metadata."""
    text: str
    transcript_type: TranscriptType
    confidence: float
    timestamp: float
    word_timings: List[Dict] = field(default_factory=list)
    is_final: bool = False
    requires_correction: bool = False
    hypothesis_id: int = 0


@dataclass
class SentenceBoundary:
    """Represents a detected sentence boundary."""
    position: int
    confidence: float
    boundary_type: str  # 'prosodic', 'linguistic', 'pause', 'intonation'
    pause_duration_ms: float = 0.0


@dataclass
class ProcessingHypothesis:
    """Represents one interpretation hypothesis."""
    id: int
    segments: List[TranscriptSegment]
    overall_confidence: float
    intent: Optional[str] = None
    entities: Dict[str, Any] = field(default_factory=dict)
    is_active: bool = True
    created_at: float = field(default_factory=time.time)


class IncrementalSTTProcessor:
    """
    Advanced incremental STT processor with confidence-based processing,
    sentence boundary detection, and correction mechanisms.
    """
    
    # Sentence ending patterns
    SENTENCE_ENDINGS = re.compile(r'[.!?]+[\s"]?$')
    QUESTION_PATTERNS = re.compile(r'^(what|where|when|why|how|who|which|can|could|would|should|is|are|do|does|did)\s', re.IGNORECASE)
    
    # Pause thresholds (in milliseconds)
    SENTENCE_END_PAUSE_MS = 300
    CLAUSE_PAUSE_MS = 150
    
    def __init__(self,
                 max_hypotheses: int = 3,
                 correction_window_ms: int = 2000,
                 early_response_threshold: float = 0.85):
        """
        Initialize incremental STT processor.
        
        Args:
            max_hypotheses: Maximum parallel hypotheses to maintain
            correction_window_ms: Time window for corrections
            early_response_threshold: Confidence for early response
        """
        self.max_hypotheses = max_hypotheses
        self.correction_window_ms = correction_window_ms
        self.early_response_threshold = early_response_threshold
        
        # Session management
        self.sessions: Dict[str, Dict] = {}
        
        # Callbacks
        self.segment_callbacks: List[Callable] = []
        self.boundary_callbacks: List[Callable] = []
        self.intent_callbacks: List[Callable] = []
        
        # Metrics
        self.metrics = {
            'total_segments': 0,
            'corrections_made': 0,
            'early_responses': 0,
            'hypotheses_created': 0
        }
        
        logger.info(f"IncrementalSTTProcessor initialized with max_hypotheses={max_hypotheses}")
    
    async def process_transcript(self, 
                                transcript_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process incoming transcript data with incremental analysis.
        
        Args:
            transcript_data: Dict containing transcript info from STT service
            
        Returns:
            Processing result with actions to take
        """
        session_id = transcript_data.get('session_id')
        text = transcript_data.get('text', '')
        status = transcript_data.get('status', 'partial')
        confidence = transcript_data.get('confidence', 0.7)
        timestamp = transcript_data.get('timestamp', time.time())
        
        # Initialize session if needed
        if session_id not in self.sessions:
            self.sessions[session_id] = self._create_session()
        
        session = self.sessions[session_id]
        
        # Create transcript segment
        segment = TranscriptSegment(
            text=text,
            transcript_type=self._determine_transcript_type(status, confidence),
            confidence=confidence,
            timestamp=timestamp,
            is_final=(status == 'completed')
        )
        
        # Process based on confidence level
        result = await self._process_by_confidence(session, segment)
        
        # Check for sentence boundaries
        boundaries = self._detect_sentence_boundaries(session, segment)
        if boundaries:
            result['boundaries'] = boundaries
            await self._notify_boundaries(session_id, boundaries)
        
        # Update metrics
        self.metrics['total_segments'] += 1
        
        return result
    
    def _create_session(self) -> Dict:
        """Create a new processing session."""
        return {
            'hypotheses': [],
            'segments': deque(maxlen=100),
            'current_text': '',
            'last_final_text': '',
            'last_boundary_time': time.time(),
            'correction_buffer': deque(maxlen=10),
            'intent_history': [],
            'created_at': time.time()
        }
    
    def _determine_transcript_type(self, status: str, confidence: float) -> TranscriptType:
        """Determine transcript type based on status and confidence."""
        if status == 'completed' or confidence >= ConfidenceLevel.HIGH.value:
            return TranscriptType.FINAL
        elif confidence >= ConfidenceLevel.MEDIUM.value:
            return TranscriptType.INTERMEDIATE
        else:
            return TranscriptType.PARTIAL
    
    async def _process_by_confidence(self, 
                                    session: Dict, 
                                    segment: TranscriptSegment) -> Dict[str, Any]:
        """Process segment based on confidence level."""
        result = {
            'action': 'continue',
            'confidence_level': None,
            'hypotheses': []
        }
        
        # Add to session segments
        session['segments'].append(segment)
        
        # Determine confidence level
        if segment.confidence >= ConfidenceLevel.VERY_HIGH.value:
            # Very high confidence - can trigger early response
            result['confidence_level'] = 'very_high'
            result['action'] = 'early_response'
            self.metrics['early_responses'] += 1
            
            # Process for immediate action
            hypothesis = await self._create_hypothesis(session, segment, priority=True)
            result['hypotheses'] = [hypothesis]
            
        elif segment.confidence >= ConfidenceLevel.HIGH.value:
            # High confidence - prepare definitive action
            result['confidence_level'] = 'high'
            result['action'] = 'prepare_response'
            
            # Update main hypothesis
            hypothesis = await self._update_main_hypothesis(session, segment)
            result['hypotheses'] = [hypothesis]
            
        elif segment.confidence >= ConfidenceLevel.MEDIUM.value:
            # Medium confidence - prepare response
            result['confidence_level'] = 'medium'
            result['action'] = 'analyze'
            
            # Create or update hypotheses
            hypotheses = await self._manage_hypotheses(session, segment)
            result['hypotheses'] = hypotheses
            
        else:
            # Low confidence - just collect data
            result['confidence_level'] = 'low'
            result['action'] = 'collect'
            
            # Store for potential correction
            session['correction_buffer'].append(segment)
        
        # Check for corrections needed
        if self._needs_correction(session, segment):
            corrected = await self._apply_correction(session, segment)
            if corrected:
                result['correction'] = corrected
                self.metrics['corrections_made'] += 1
        
        return result
    
    async def _create_hypothesis(self, 
                                session: Dict, 
                                segment: TranscriptSegment,
                                priority: bool = False) -> ProcessingHypothesis:
        """Create a new processing hypothesis."""
        hypothesis_id = len(session['hypotheses'])
        
        hypothesis = ProcessingHypothesis(
            id=hypothesis_id,
            segments=[segment],
            overall_confidence=segment.confidence
        )
        
        # Perform intent classification if priority
        if priority:
            hypothesis.intent = await self._classify_intent(segment.text)
            hypothesis.entities = await self._extract_entities(segment.text)
        
        # Add to session
        if len(session['hypotheses']) >= self.max_hypotheses:
            # Remove least confident hypothesis
            session['hypotheses'].sort(key=lambda h: h.overall_confidence)
            session['hypotheses'].pop(0)
        
        session['hypotheses'].append(hypothesis)
        self.metrics['hypotheses_created'] += 1
        
        return hypothesis
    
    async def _update_main_hypothesis(self, 
                                     session: Dict, 
                                     segment: TranscriptSegment) -> ProcessingHypothesis:
        """Update the main (most confident) hypothesis."""
        if not session['hypotheses']:
            return await self._create_hypothesis(session, segment)
        
        # Find most confident hypothesis
        main_hypothesis = max(session['hypotheses'], key=lambda h: h.overall_confidence)
        
        # Update with new segment
        main_hypothesis.segments.append(segment)
        
        # Recalculate confidence (weighted average)
        total_confidence = sum(s.confidence for s in main_hypothesis.segments)
        main_hypothesis.overall_confidence = total_confidence / len(main_hypothesis.segments)
        
        # Update intent if significantly changed
        full_text = ' '.join(s.text for s in main_hypothesis.segments)
        new_intent = await self._classify_intent(full_text)
        if new_intent != main_hypothesis.intent:
            main_hypothesis.intent = new_intent
            main_hypothesis.entities = await self._extract_entities(full_text)
        
        return main_hypothesis
    
    async def _manage_hypotheses(self, 
                                session: Dict, 
                                segment: TranscriptSegment) -> List[ProcessingHypothesis]:
        """Manage multiple parallel hypotheses."""
        active_hypotheses = [h for h in session['hypotheses'] if h.is_active]
        
        # If no active hypotheses, create one
        if not active_hypotheses:
            hypothesis = await self._create_hypothesis(session, segment)
            return [hypothesis]
        
        # Update existing hypotheses
        updated_hypotheses = []
        for hypothesis in active_hypotheses:
            # Check if segment fits this hypothesis
            if self._segment_fits_hypothesis(hypothesis, segment):
                hypothesis.segments.append(segment)
                hypothesis.overall_confidence = self._recalculate_confidence(hypothesis)
                updated_hypotheses.append(hypothesis)
            else:
                # Create alternative hypothesis if confidence is high enough
                if segment.confidence >= ConfidenceLevel.MEDIUM.value:
                    alt_hypothesis = await self._create_hypothesis(session, segment)
                    updated_hypotheses.append(alt_hypothesis)
        
        # Prune hypotheses if too many
        if len(updated_hypotheses) > self.max_hypotheses:
            updated_hypotheses.sort(key=lambda h: h.overall_confidence, reverse=True)
            updated_hypotheses = updated_hypotheses[:self.max_hypotheses]
        
        return updated_hypotheses
    
    def _segment_fits_hypothesis(self, 
                                hypothesis: ProcessingHypothesis, 
                                segment: TranscriptSegment) -> bool:
        """Check if a segment fits with a hypothesis."""
        if not hypothesis.segments:
            return True
        
        # Check temporal continuity
        last_segment = hypothesis.segments[-1]
        time_diff = segment.timestamp - last_segment.timestamp
        if time_diff > 2.0:  # More than 2 seconds gap
            return False
        
        # Check linguistic continuity
        combined_text = last_segment.text + ' ' + segment.text
        if self._is_linguistically_coherent(combined_text):
            return True
        
        return False
    
    def _is_linguistically_coherent(self, text: str) -> bool:
        """Check if text is linguistically coherent."""
        # Simple coherence check - can be enhanced
        words = text.split()
        if len(words) < 2:
            return True
        
        # Check for obvious breaks
        if any(text.count(char) > 3 for char in '.!?'):
            return False
        
        return True
    
    def _recalculate_confidence(self, hypothesis: ProcessingHypothesis) -> float:
        """Recalculate overall confidence for a hypothesis."""
        if not hypothesis.segments:
            return 0.0
        
        # Weighted average with recency bias
        total_weight = 0.0
        weighted_sum = 0.0
        
        for i, segment in enumerate(hypothesis.segments):
            # More recent segments have higher weight
            weight = 1.0 + (i / len(hypothesis.segments))
            weighted_sum += segment.confidence * weight
            total_weight += weight
        
        return weighted_sum / total_weight if total_weight > 0 else 0.0
    
    def _detect_sentence_boundaries(self, 
                                   session: Dict, 
                                   segment: TranscriptSegment) -> List[SentenceBoundary]:
        """Detect sentence boundaries in the segment."""
        boundaries = []
        
        # Check for explicit sentence endings
        if self.SENTENCE_ENDINGS.search(segment.text):
            boundary = SentenceBoundary(
                position=len(segment.text),
                confidence=0.95,
                boundary_type='linguistic'
            )
            boundaries.append(boundary)
        
        # Check pause duration since last segment
        current_time = segment.timestamp
        last_boundary_time = session.get('last_boundary_time', current_time)
        pause_duration = (current_time - last_boundary_time) * 1000  # Convert to ms
        
        if pause_duration >= self.SENTENCE_END_PAUSE_MS:
            boundary = SentenceBoundary(
                position=0,
                confidence=min(0.9, pause_duration / 1000),  # Higher confidence for longer pauses
                boundary_type='pause',
                pause_duration_ms=pause_duration
            )
            boundaries.append(boundary)
            session['last_boundary_time'] = current_time
        
        # Check for question patterns (often have rising intonation)
        if self.QUESTION_PATTERNS.match(segment.text):
            # Mark potential question boundary
            boundary = SentenceBoundary(
                position=len(segment.text),
                confidence=0.8,
                boundary_type='intonation'
            )
            boundaries.append(boundary)
        
        return boundaries
    
    def _needs_correction(self, session: Dict, segment: TranscriptSegment) -> bool:
        """Check if correction is needed based on recent segments."""
        if len(session['correction_buffer']) < 2:
            return False
        
        # Check for sudden confidence drop
        recent_segments = list(session['correction_buffer'])[-3:]
        if len(recent_segments) >= 2:
            confidence_drop = recent_segments[-2].confidence - segment.confidence
            if confidence_drop > 0.3:
                return True
        
        # Check for linguistic inconsistency
        recent_text = ' '.join(s.text for s in recent_segments)
        if not self._is_linguistically_coherent(recent_text):
            return True
        
        return False
    
    async def _apply_correction(self, 
                              session: Dict, 
                              segment: TranscriptSegment) -> Optional[TranscriptSegment]:
        """Apply correction to misinterpreted segment."""
        correction_buffer = list(session['correction_buffer'])
        
        if len(correction_buffer) < 2:
            return None
        
        # Find the likely error point
        error_segment = None
        for i in range(len(correction_buffer) - 1, 0, -1):
            if correction_buffer[i].confidence < ConfidenceLevel.MEDIUM.value:
                error_segment = correction_buffer[i]
                break
        
        if not error_segment:
            return None
        
        # Create corrected segment
        corrected_segment = TranscriptSegment(
            text=segment.text,
            transcript_type=TranscriptType.CORRECTED,
            confidence=segment.confidence,
            timestamp=segment.timestamp,
            is_final=False,
            requires_correction=False
        )
        
        # Update session with correction
        session['current_text'] = self._apply_text_correction(
            session.get('current_text', ''),
            error_segment.text,
            corrected_segment.text
        )
        
        return corrected_segment
    
    def _apply_text_correction(self, 
                              current_text: str, 
                              error_text: str, 
                              corrected_text: str) -> str:
        """Apply text correction to current accumulated text."""
        if error_text in current_text:
            return current_text.replace(error_text, corrected_text)
        
        # If exact match not found, try to find partial match
        words_current = current_text.split()
        words_error = error_text.split()
        
        if len(words_error) <= len(words_current):
            # Find and replace matching sequence
            for i in range(len(words_current) - len(words_error) + 1):
                if words_current[i:i+len(words_error)] == words_error:
                    words_current[i:i+len(words_error)] = corrected_text.split()
                    return ' '.join(words_current)
        
        # If no match found, append the corrected text
        return current_text + ' ' + corrected_text
    
    async def _classify_intent(self, text: str) -> Optional[str]:
        """Classify intent from text (placeholder for NLU integration)."""
        # This would integrate with your NLU service
        # For now, simple pattern matching
        
        text_lower = text.lower()
        
        if any(q in text_lower for q in ['what', 'where', 'when', 'who', 'how', 'why']):
            return 'question'
        elif any(c in text_lower for c in ['please', 'could you', 'can you', 'would you']):
            return 'request'
        elif any(g in text_lower for g in ['hello', 'hi', 'hey', 'good morning']):
            return 'greeting'
        elif any(f in text_lower for f in ['bye', 'goodbye', 'see you', 'talk later']):
            return 'farewell'
        else:
            return 'statement'
    
    async def _extract_entities(self, text: str) -> Dict[str, Any]:
        """Extract entities from text (placeholder for NER integration)."""
        # This would integrate with your NER service
        entities = {}
        
        # Simple pattern matching for demonstration
        # Extract numbers
        numbers = re.findall(r'\d+', text)
        if numbers:
            entities['numbers'] = numbers
        
        # Extract potential names (capitalized words not at sentence start)
        words = text.split()
        names = [w for w in words[1:] if w and w[0].isupper()]
        if names:
            entities['potential_names'] = names
        
        return entities
    
    async def _notify_boundaries(self, session_id: str, boundaries: List[SentenceBoundary]):
        """Notify callbacks about detected boundaries."""
        for callback in self.boundary_callbacks:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(session_id, boundaries)
                else:
                    callback(session_id, boundaries)
            except Exception as e:
                logger.error(f"Error in boundary callback: {e}")
    
    def add_segment_callback(self, callback: Callable):
        """Add callback for segment events."""
        self.segment_callbacks.append(callback)
    
    def add_boundary_callback(self, callback: Callable):
        """Add callback for boundary detection events."""
        self.boundary_callbacks.append(callback)
    
    def add_intent_callback(self, callback: Callable):
        """Add callback for intent classification events."""
        self.intent_callbacks.append(callback)
    
    def get_session_state(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Get current state of a session."""
        if session_id not in self.sessions:
            return None
        
        session = self.sessions[session_id]
        
        # Get active hypotheses
        active_hypotheses = [h for h in session['hypotheses'] if h.is_active]
        
        return {
            'session_id': session_id,
            'current_text': session.get('current_text', ''),
            'last_final_text': session.get('last_final_text', ''),
            'active_hypotheses': len(active_hypotheses),
            'best_hypothesis': max(active_hypotheses, key=lambda h: h.overall_confidence) if active_hypotheses else None,
            'segments_processed': len(session['segments']),
            'corrections_made': self.metrics['corrections_made']
        }
    
    def clear_session(self, session_id: str):
        """Clear a session's data."""
        if session_id in self.sessions:
            del self.sessions[session_id]
            logger.info(f"Cleared session {session_id}")
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get processing metrics."""
        return {
            **self.metrics,
            'active_sessions': len(self.sessions),
            'total_hypotheses': sum(len(s['hypotheses']) for s in self.sessions.values())
        }