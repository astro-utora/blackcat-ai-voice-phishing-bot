"""Streaming text processor for optimized TTS synthesis."""

import re
import asyncio
from typing import Optional, Tuple, List, Callable
from dataclasses import dataclass, field
from enum import Enum
from loguru import logger


class ChunkType(Enum):
    """Type of text chunk for synthesis."""
    PARTIAL = "partial"  # Incomplete phrase
    PHRASE = "phrase"    # Complete phrase or clause
    SENTENCE = "sentence"  # Complete sentence
    URGENT = "urgent"    # High-priority (e.g., interruption)


@dataclass
class TextChunk:
    """Represents a chunk of text ready for synthesis."""
    text: str
    chunk_type: ChunkType
    confidence: float = 1.0
    metadata: dict = field(default_factory=dict)


class StreamingTextProcessor:
    """
    Processes streaming text from LLM for optimal TTS synthesis.
    Intelligently chunks text based on linguistic boundaries.
    """
    
    # Linguistic boundaries for chunking
    SENTENCE_ENDINGS = re.compile(r'[.!?]+[\s"]?')
    PHRASE_BOUNDARIES = re.compile(r'[,;:\-—]|\s(?:and|or|but|because|since|while|although|if|when|as)\s')
    PARTIAL_THRESHOLD = 5  # Minimum words for partial chunk
    MAX_BUFFER_SIZE = 50  # Maximum words before forced flush
    
    def __init__(self, 
                 min_chunk_words: int = 3,
                 max_chunk_words: int = 25,
                 partial_delay_ms: int = 150):
        """
        Initialize streaming text processor.
        
        Args:
            min_chunk_words: Minimum words before creating chunk
            max_chunk_words: Maximum words in a single chunk
            partial_delay_ms: Delay before sending partial chunks
        """
        self.min_chunk_words = min_chunk_words
        self.max_chunk_words = max_chunk_words
        self.partial_delay_ms = partial_delay_ms
        
        # Buffers
        self.token_buffer = []
        self.word_buffer = []
        self.pending_chunk = ""
        
        # State tracking
        self.last_chunk_time = 0
        self.total_words_processed = 0
        
        # Callbacks
        self.chunk_callbacks: List[Callable] = []
        
        logger.info(f"StreamingTextProcessor initialized with min_words={min_chunk_words}, max_words={max_chunk_words}")
    
    async def process_token(self, token: str) -> Optional[TextChunk]:
        """
        Process a single token from LLM stream.
        
        Args:
            token: Single token from LLM
            
        Returns:
            TextChunk if ready for synthesis, None otherwise
        """
        self.token_buffer.append(token)
        
        # Check if token completes a word
        if ' ' in token or token in '.!?,;:':
            current_text = ''.join(self.token_buffer)
            
            # Check for sentence ending
            if self.SENTENCE_ENDINGS.search(token):
                chunk = self._create_chunk(current_text, ChunkType.SENTENCE)
                self._reset_buffers()
                return chunk
            
            # Check for phrase boundary
            if self.PHRASE_BOUNDARIES.search(current_text):
                words = current_text.split()
                if len(words) >= self.min_chunk_words:
                    chunk = self._create_chunk(current_text, ChunkType.PHRASE)
                    self._reset_buffers()
                    return chunk
            
            # Check for buffer overflow
            words = current_text.split()
            if len(words) >= self.max_chunk_words:
                # Find best split point
                split_text = self._find_best_split(current_text)
                chunk = self._create_chunk(split_text, ChunkType.PHRASE)
                
                # Keep remainder in buffer
                remainder = current_text[len(split_text):].strip()
                self.token_buffer = [remainder] if remainder else []
                
                return chunk
        
        return None
    
    async def process_text_stream(self, text: str) -> List[TextChunk]:
        """
        Process a stream of text and return optimal chunks.
        
        Args:
            text: Streaming text from LLM
            
        Returns:
            List of text chunks ready for synthesis
        """
        chunks = []
        
        # Handle sentence boundaries
        sentences = self.SENTENCE_ENDINGS.split(text)
        
        for i, sentence in enumerate(sentences):
            if not sentence.strip():
                continue
            
            # Check if this is a complete sentence
            is_complete = i < len(sentences) - 1 or self.SENTENCE_ENDINGS.search(text)
            
            if is_complete:
                # Process as complete sentence
                chunk = self._create_chunk(sentence, ChunkType.SENTENCE)
                chunks.append(chunk)
            else:
                # Process for phrase boundaries
                phrase_chunks = self._extract_phrases(sentence)
                chunks.extend(phrase_chunks)
        
        return chunks
    
    def _extract_phrases(self, text: str) -> List[TextChunk]:
        """Extract phrase-level chunks from text."""
        chunks = []
        
        # Split by phrase boundaries
        parts = self.PHRASE_BOUNDARIES.split(text)
        
        current_phrase = ""
        for part in parts:
            if not part.strip():
                continue
            
            current_phrase += part
            words = current_phrase.split()
            
            # Check if we have enough words for a chunk
            if len(words) >= self.min_chunk_words:
                chunk = self._create_chunk(current_phrase.strip(), ChunkType.PHRASE)
                chunks.append(chunk)
                current_phrase = ""
            elif len(words) >= self.max_chunk_words:
                # Force chunk at max size
                chunk = self._create_chunk(current_phrase.strip(), ChunkType.PARTIAL)
                chunks.append(chunk)
                current_phrase = ""
        
        # Handle remaining text
        if current_phrase.strip():
            words = current_phrase.split()
            if len(words) >= self.min_chunk_words:
                chunk = self._create_chunk(current_phrase.strip(), ChunkType.PARTIAL)
                chunks.append(chunk)
        
        return chunks
    
    def _find_best_split(self, text: str) -> str:
        """Find the best point to split text for chunking."""
        words = text.split()
        
        # Look for natural boundaries within max_chunk_words
        best_split = min(self.max_chunk_words, len(words))
        
        # Search backwards for phrase boundary
        search_text = ' '.join(words[:best_split])
        
        # Try to find a phrase boundary
        matches = list(self.PHRASE_BOUNDARIES.finditer(search_text))
        if matches:
            last_match = matches[-1]
            split_point = last_match.end()
            return search_text[:split_point].strip()
        
        # No boundary found, split at word limit
        return ' '.join(words[:best_split])
    
    def _create_chunk(self, text: str, chunk_type: ChunkType) -> TextChunk:
        """Create a text chunk with metadata."""
        self.total_words_processed += len(text.split())
        
        return TextChunk(
            text=text.strip(),
            chunk_type=chunk_type,
            confidence=self._calculate_confidence(text, chunk_type),
            metadata={
                'word_count': len(text.split()),
                'total_processed': self.total_words_processed
            }
        )
    
    def _calculate_confidence(self, text: str, chunk_type: ChunkType) -> float:
        """Calculate confidence score for chunk."""
        if chunk_type == ChunkType.SENTENCE:
            return 1.0
        elif chunk_type == ChunkType.PHRASE:
            return 0.9
        else:
            # Partial chunks have lower confidence
            words = len(text.split())
            return min(0.7 + (words / self.max_chunk_words) * 0.2, 0.9)
    
    def _reset_buffers(self):
        """Reset internal buffers."""
        self.token_buffer = []
        self.word_buffer = []
        self.pending_chunk = ""
    
    async def flush(self) -> Optional[TextChunk]:
        """Flush any remaining buffered text."""
        if self.token_buffer:
            text = ''.join(self.token_buffer).strip()
            if text:
                chunk = self._create_chunk(text, ChunkType.PARTIAL)
                self._reset_buffers()
                return chunk
        return None
    
    def add_chunk_callback(self, callback: Callable):
        """Add callback for chunk events."""
        self.chunk_callbacks.append(callback)
    
    async def notify_chunk(self, chunk: TextChunk):
        """Notify all callbacks about new chunk."""
        for callback in self.chunk_callbacks:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(chunk)
                else:
                    callback(chunk)
            except Exception as e:
                logger.error(f"Error in chunk callback: {e}")


class PhraseDetector:
    """
    Advanced phrase detection using linguistic patterns.
    Helps identify natural speech boundaries for optimal chunking.
    """
    
    # Common phrase patterns
    PHRASE_PATTERNS = [
        # Introductory phrases
        re.compile(r'^(Hello|Hi|Hey|Good morning|Good afternoon|Good evening),?\s'),
        re.compile(r'^(Thank you|Thanks|Please|Sorry|Excuse me),?\s'),
        
        # Transitional phrases
        re.compile(r'\s(however|therefore|furthermore|moreover|meanwhile),?\s', re.IGNORECASE),
        re.compile(r'\s(for example|for instance|in fact|actually),?\s', re.IGNORECASE),
        
        # Conditional phrases
        re.compile(r'^(If|When|While|Although|Unless|Since|Because)\s', re.IGNORECASE),
        
        # Question starters
        re.compile(r'^(What|Where|When|Why|How|Who|Which|Can|Could|Would|Should)\s', re.IGNORECASE),
    ]
    
    def __init__(self):
        """Initialize phrase detector."""
        self.pattern_cache = {}
        logger.info("PhraseDetector initialized")
    
    def detect_boundary(self, text: str, position: int) -> Tuple[bool, float]:
        """
        Detect if position is a good phrase boundary.
        
        Args:
            text: Full text
            position: Position to check
            
        Returns:
            Tuple of (is_boundary, confidence)
        """
        if position <= 0 or position >= len(text):
            return False, 0.0
        
        # Check character at position
        char = text[position]
        
        # Strong boundaries
        if char in '.!?':
            return True, 1.0
        
        # Medium boundaries
        if char in ',;:':
            return True, 0.8
        
        # Check for phrase patterns around position
        window_start = max(0, position - 20)
        window_end = min(len(text), position + 20)
        window = text[window_start:window_end]
        
        for pattern in self.PHRASE_PATTERNS:
            if pattern.search(window):
                return True, 0.7
        
        return False, 0.0
    
    def find_optimal_chunks(self, text: str, target_size: int = 15) -> List[int]:
        """
        Find optimal chunk boundaries in text.
        
        Args:
            text: Text to chunk
            target_size: Target words per chunk
            
        Returns:
            List of split positions
        """
        words = text.split()
        if len(words) <= target_size:
            return []
        
        boundaries = []
        current_pos = 0
        
        while current_pos < len(text):
            # Look for boundary near target position
            target_pos = current_pos + target_size * 5  # Rough estimate
            
            if target_pos >= len(text):
                break
            
            # Search for best boundary within window
            best_pos = target_pos
            best_confidence = 0.0
            
            search_start = max(current_pos, target_pos - 50)
            search_end = min(len(text), target_pos + 50)
            
            for pos in range(search_start, search_end):
                is_boundary, confidence = self.detect_boundary(text, pos)
                if is_boundary and confidence > best_confidence:
                    best_pos = pos
                    best_confidence = confidence
            
            boundaries.append(best_pos)
            current_pos = best_pos + 1
        
        return boundaries