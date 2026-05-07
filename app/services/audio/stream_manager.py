"""Audio stream manager for overlapping TTS synthesis and smooth playback."""

import asyncio
import time
from typing import Dict, Any, Optional, List, Callable
from dataclasses import dataclass, field
from collections import deque
import numpy as np
from loguru import logger
import threading
from concurrent.futures import ThreadPoolExecutor


@dataclass
class AudioBuffer:
    """Represents an audio buffer with metadata."""
    audio_data: np.ndarray
    sample_rate: int
    chunk_id: str
    timestamp: float
    duration: float
    is_complete: bool = False
    fade_in: bool = False
    fade_out: bool = False


class RingBuffer:
    """
    Ring buffer for continuous audio streaming.
    Allows smooth playback with minimal latency.
    """
    
    def __init__(self, size_seconds: float = 2.0, sample_rate: int = 24000):
        """
        Initialize ring buffer.
        
        Args:
            size_seconds: Buffer size in seconds
            sample_rate: Audio sample rate
        """
        self.sample_rate = sample_rate
        self.size = int(size_seconds * sample_rate)
        self.buffer = np.zeros(self.size, dtype=np.float32)
        self.write_pos = 0
        self.read_pos = 0
        self.available = 0
        self.lock = threading.Lock()
        
        logger.info(f"RingBuffer initialized: {size_seconds}s @ {sample_rate}Hz")
    
    def write(self, audio: np.ndarray) -> int:
        """Write audio to buffer."""
        with self.lock:
            samples_to_write = min(len(audio), self.size - self.available)
            if samples_to_write == 0:
                return 0
            
            # Write in chunks if wrapping needed
            remaining = samples_to_write
            src_offset = 0
            
            while remaining > 0:
                chunk_size = min(remaining, self.size - self.write_pos)
                self.buffer[self.write_pos:self.write_pos + chunk_size] = \
                    audio[src_offset:src_offset + chunk_size]
                
                self.write_pos = (self.write_pos + chunk_size) % self.size
                src_offset += chunk_size
                remaining -= chunk_size
            
            self.available += samples_to_write
            return samples_to_write
    
    def read(self, num_samples: int) -> Optional[np.ndarray]:
        """Read audio from buffer."""
        with self.lock:
            if self.available < num_samples:
                return None
            
            output = np.zeros(num_samples, dtype=np.float32)
            remaining = num_samples
            dst_offset = 0
            
            while remaining > 0:
                chunk_size = min(remaining, self.size - self.read_pos)
                output[dst_offset:dst_offset + chunk_size] = \
                    self.buffer[self.read_pos:self.read_pos + chunk_size]
                
                self.read_pos = (self.read_pos + chunk_size) % self.size
                dst_offset += chunk_size
                remaining -= chunk_size
            
            self.available -= num_samples
            return output
    
    def get_available(self) -> int:
        """Get number of available samples."""
        with self.lock:
            return self.available


class AudioStreamManager:
    """
    Manages overlapping audio synthesis and smooth streaming.
    Handles multiple concurrent TTS requests with crossfading.
    """
    
    def __init__(self,
                 sample_rate: int = 24000,
                 chunk_duration_ms: int = 100,
                 overlap_ms: int = 20,
                 max_concurrent: int = 3):
        """
        Initialize audio stream manager.
        
        Args:
            sample_rate: Audio sample rate
            chunk_duration_ms: Duration of each audio chunk
            overlap_ms: Overlap duration for crossfading
            max_concurrent: Maximum concurrent synthesis tasks
        """
        self.sample_rate = sample_rate
        self.chunk_duration_ms = chunk_duration_ms
        self.overlap_ms = overlap_ms
        self.max_concurrent = max_concurrent
        
        # Calculate sample counts
        self.chunk_samples = int(sample_rate * chunk_duration_ms / 1000)
        self.overlap_samples = int(sample_rate * overlap_ms / 1000)
        
        # Buffers and queues
        self.synthesis_queue: asyncio.Queue = asyncio.Queue()
        self.playback_queue: asyncio.Queue = asyncio.Queue(maxsize=10)
        self.pending_synthesis: Dict[str, AudioBuffer] = {}
        
        # Ring buffer for continuous playback
        self.ring_buffer = RingBuffer(size_seconds=2.0, sample_rate=sample_rate)
        
        # Thread pool for parallel synthesis
        self.executor = ThreadPoolExecutor(max_workers=max_concurrent)
        
        # State tracking
        self.current_chunk_id = 0
        self.last_audio_buffer: Optional[AudioBuffer] = None
        self.is_streaming = False
        
        # Callbacks
        self.audio_callbacks: List[Callable] = []
        
        # Tasks
        self.tasks: List[asyncio.Task] = []
        
        logger.info(f"AudioStreamManager initialized: {chunk_duration_ms}ms chunks, {overlap_ms}ms overlap")
    
    async def start(self):
        """Start audio stream processing."""
        if self.is_streaming:
            return
        
        self.is_streaming = True
        
        # Start processing tasks
        self.tasks = [
            asyncio.create_task(self._synthesis_worker()),
            asyncio.create_task(self._playback_worker()),
            asyncio.create_task(self._stream_monitor())
        ]
        
        logger.info("AudioStreamManager started")
    
    async def stop(self):
        """Stop audio stream processing."""
        self.is_streaming = False
        
        # Cancel tasks
        for task in self.tasks:
            task.cancel()
        
        await asyncio.gather(*self.tasks, return_exceptions=True)
        
        # Shutdown executor
        self.executor.shutdown(wait=True)
        
        logger.info("AudioStreamManager stopped")
    
    async def queue_synthesis(self, text: str, chunk_id: str, priority: int = 0) -> str:
        """
        Queue text for synthesis.
        
        Args:
            text: Text to synthesize
            chunk_id: Unique chunk identifier
            priority: Priority level (higher = more urgent)
            
        Returns:
            Synthesis request ID
        """
        request_id = f"{chunk_id}_{self.current_chunk_id}"
        self.current_chunk_id += 1
        
        await self.synthesis_queue.put({
            'request_id': request_id,
            'text': text,
            'chunk_id': chunk_id,
            'priority': priority,
            'timestamp': time.time()
        })
        
        return request_id
    
    async def _synthesis_worker(self):
        """Worker for processing synthesis requests."""
        while self.is_streaming:
            try:
                # Get synthesis request
                request = await self.synthesis_queue.get()
                
                # Synthesize in parallel (placeholder - integrate with TTS service)
                audio_buffer = await self._synthesize_chunk(request)
                
                if audio_buffer:
                    # Add to playback queue
                    await self.playback_queue.put(audio_buffer)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in synthesis worker: {e}")
                await asyncio.sleep(0.1)
    
    async def _playback_worker(self):
        """Worker for managing audio playback."""
        while self.is_streaming:
            try:
                # Get audio buffer
                buffer = await self.playback_queue.get()
                
                # Apply crossfade if needed
                if self.last_audio_buffer and self.overlap_samples > 0:
                    buffer = self._apply_crossfade(self.last_audio_buffer, buffer)
                
                # Write to ring buffer
                self.ring_buffer.write(buffer.audio_data)
                
                # Notify callbacks
                await self._notify_audio_ready(buffer)
                
                # Update last buffer
                self.last_audio_buffer = buffer
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in playback worker: {e}")
                await asyncio.sleep(0.01)
    
    async def _stream_monitor(self):
        """Monitor stream health and buffer levels."""
        while self.is_streaming:
            try:
                # Check buffer levels
                available = self.ring_buffer.get_available()
                buffer_percentage = (available / self.ring_buffer.size) * 100
                
                # Only warn about low buffer if we've actually started processing audio
                if buffer_percentage < 10 and self.current_chunk_id > 0:
                    logger.warning(f"Low audio buffer: {buffer_percentage:.1f}%")
                
                # Check synthesis queue
                queue_size = self.synthesis_queue.qsize()
                if queue_size > 5:
                    logger.warning(f"High synthesis queue: {queue_size} items")
                
                await asyncio.sleep(0.5)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in stream monitor: {e}")
                await asyncio.sleep(1.0)
    
    async def _synthesize_chunk(self, request: Dict[str, Any]) -> Optional[AudioBuffer]:
        """
        Synthesize audio chunk (placeholder for TTS integration).
        
        This will be integrated with the actual TTS service.
        """
        try:
            # Simulate synthesis delay
            await asyncio.sleep(0.05)
            
            # Generate placeholder audio
            duration = self.chunk_duration_ms / 1000.0
            num_samples = int(self.sample_rate * duration)
            
            # Create silent audio for now (will be replaced with actual TTS)
            audio_data = np.zeros(num_samples, dtype=np.float32)
            
            return AudioBuffer(
                audio_data=audio_data,
                sample_rate=self.sample_rate,
                chunk_id=request['chunk_id'],
                timestamp=request['timestamp'],
                duration=duration,
                is_complete=True
            )
            
        except Exception as e:
            logger.error(f"Error synthesizing chunk: {e}")
            return None
    
    def _apply_crossfade(self, prev_buffer: AudioBuffer, next_buffer: AudioBuffer) -> AudioBuffer:
        """Apply crossfade between audio buffers."""
        if self.overlap_samples <= 0:
            return next_buffer
        
        # Get overlap region from previous buffer
        prev_overlap = prev_buffer.audio_data[-self.overlap_samples:]
        
        # Get overlap region from next buffer
        next_overlap = next_buffer.audio_data[:self.overlap_samples]
        
        # Create fade curves
        fade_out = np.linspace(1.0, 0.0, self.overlap_samples)
        fade_in = np.linspace(0.0, 1.0, self.overlap_samples)
        
        # Apply crossfade
        crossfaded = prev_overlap * fade_out + next_overlap * fade_in
        
        # Replace overlap in next buffer
        next_buffer.audio_data[:self.overlap_samples] = crossfaded
        
        return next_buffer
    
    async def get_audio_stream(self, num_samples: int) -> Optional[np.ndarray]:
        """
        Get audio samples from stream.
        
        Args:
            num_samples: Number of samples to retrieve
            
        Returns:
            Audio samples or None if not enough available
        """
        return self.ring_buffer.read(num_samples)
    
    def add_audio_callback(self, callback: Callable):
        """Add callback for audio events."""
        self.audio_callbacks.append(callback)
    
    async def _notify_audio_ready(self, buffer: AudioBuffer):
        """Notify callbacks that audio is ready."""
        for callback in self.audio_callbacks:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback({
                        'type': 'audio_ready',
                        'buffer': buffer,
                        'available_samples': self.ring_buffer.get_available()
                    })
                else:
                    callback({
                        'type': 'audio_ready',
                        'buffer': buffer,
                        'available_samples': self.ring_buffer.get_available()
                    })
            except Exception as e:
                logger.error(f"Error in audio callback: {e}")
    
    def get_status(self) -> Dict[str, Any]:
        """Get stream manager status."""
        return {
            'is_streaming': self.is_streaming,
            'synthesis_queue_size': self.synthesis_queue.qsize(),
            'playback_queue_size': self.playback_queue.qsize(),
            'buffer_available': self.ring_buffer.get_available(),
            'buffer_percentage': (self.ring_buffer.get_available() / self.ring_buffer.size) * 100,
            'pending_synthesis': len(self.pending_synthesis)
        }


class TTSCache:
    """
    Cache for frequently used TTS phrases.
    Reduces synthesis latency for common responses.
    """
    
    def __init__(self, max_size: int = 100):
        """
        Initialize TTS cache.
        
        Args:
            max_size: Maximum number of cached items
        """
        self.max_size = max_size
        self.cache: Dict[str, AudioBuffer] = {}
        self.access_counts: Dict[str, int] = {}
        self.last_access: Dict[str, float] = {}
        
        logger.info(f"TTSCache initialized with max_size={max_size}")
    
    def get(self, text: str) -> Optional[AudioBuffer]:
        """Get cached audio for text."""
        if text in self.cache:
            self.access_counts[text] += 1
            self.last_access[text] = time.time()
            return self.cache[text]
        return None
    
    def put(self, text: str, audio: AudioBuffer):
        """Add audio to cache."""
        # Check if cache is full
        if len(self.cache) >= self.max_size:
            # Remove least recently used item
            lru_text = min(self.last_access, key=self.last_access.get)
            del self.cache[lru_text]
            del self.access_counts[lru_text]
            del self.last_access[lru_text]
        
        # Add to cache
        self.cache[text] = audio
        self.access_counts[text] = 1
        self.last_access[text] = time.time()
    
    def preload_common_phrases(self, phrases: List[str]):
        """Preload common phrases into cache."""
        # This would be integrated with TTS service to pre-synthesize
        logger.info(f"Preloading {len(phrases)} common phrases")
        # Implementation would synthesize and cache these phrases
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        total_hits = sum(self.access_counts.values())
        return {
            'size': len(self.cache),
            'total_hits': total_hits,
            'hit_rate': total_hits / max(1, total_hits + len(self.cache)),
            'most_accessed': max(self.access_counts, key=self.access_counts.get) if self.access_counts else None
        }