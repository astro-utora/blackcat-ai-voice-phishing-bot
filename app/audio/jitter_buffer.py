"""
Adaptive Jitter Buffer Implementation for SIP Audio Streaming.

This module provides a robust jitter buffer for managing audio packet timing
variations in VoIP calls, ensuring smooth audio playback despite network jitter.
"""

import asyncio
import time
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, Callable
import logging
import numpy as np
from queue import Queue, Empty

logger = logging.getLogger(__name__)


@dataclass
class AudioPacket:
    """Represents an audio packet with timing information."""
    data: bytes
    timestamp: float  # Time when packet was received/created
    sequence_number: int
    size: int = field(init=False)
    
    def __post_init__(self):
        self.size = len(self.data)


@dataclass 
class JitterBufferStats:
    """Statistics for jitter buffer performance monitoring."""
    packets_received: int = 0
    packets_played: int = 0
    packets_dropped: int = 0
    packets_duplicated: int = 0
    late_packets: int = 0
    buffer_underruns: int = 0
    buffer_overruns: int = 0
    average_jitter_ms: float = 0.0
    current_buffer_size: int = 0
    target_buffer_size: int = 0
    adaptation_count: int = 0
    
    def reset(self):
        """Reset all statistics."""
        self.__init__()


class JitterBuffer:
    """
    Adaptive jitter buffer for audio packets in VoIP applications.
    
    Features:
    - Adaptive buffering based on network conditions
    - Packet reordering and duplicate detection
    - Late packet handling
    - Buffer underrun/overrun protection
    - Configurable audio frame timing
    """
    
    def __init__(
        self,
        sample_rate: int = 16000,
        frame_duration_ms: int = 20,
        min_buffer_ms: int = 60,
        max_buffer_ms: int = 200,
        target_buffer_ms: int = 100,
        adaptation_threshold: float = 0.1,
        max_late_packets: int = 3
    ):
        """
        Initialize jitter buffer.
        
        Args:
            sample_rate: Audio sample rate in Hz
            frame_duration_ms: Duration of each audio frame in milliseconds
            min_buffer_ms: Minimum buffer size in milliseconds
            max_buffer_ms: Maximum buffer size in milliseconds  
            target_buffer_ms: Target buffer size in milliseconds
            adaptation_threshold: Threshold for buffer adaptation (0.0-1.0)
            max_late_packets: Maximum consecutive late packets before adaptation
        """
        self.sample_rate = sample_rate
        self.frame_duration_ms = frame_duration_ms
        self.frame_size = int(sample_rate * frame_duration_ms / 1000) * 2  # 16-bit samples
        
        # Buffer configuration
        self.min_buffer_frames = max(1, min_buffer_ms // frame_duration_ms)
        self.max_buffer_frames = max_buffer_ms // frame_duration_ms
        self.target_buffer_frames = target_buffer_ms // frame_duration_ms
        self.adaptation_threshold = adaptation_threshold
        self.max_late_packets = max_late_packets
        
        # Buffer state
        self.buffer: deque[AudioPacket] = deque()
        self.next_sequence_number = 0
        self.last_play_time = 0.0
        self.late_packet_count = 0
        
        # Statistics
        self.stats = JitterBufferStats()
        self.stats.target_buffer_size = self.target_buffer_frames
        
        # Jitter calculation
        self.jitter_samples = deque(maxlen=100)  # Last 100 jitter measurements
        
        # Thread safety
        self.lock = threading.RLock()
        
        # Control flags
        self.is_playing = False
        self.is_stopped = False
        
        logger.info(f"JitterBuffer initialized: frame_size={self.frame_size}, "
                   f"target_buffer={self.target_buffer_frames} frames "
                   f"({target_buffer_ms}ms)")
    
    def put_packet(self, audio_data: bytes, timestamp: Optional[float] = None) -> bool:
        """
        Add an audio packet to the jitter buffer.
        
        Args:
            audio_data: Raw audio data bytes
            timestamp: Packet timestamp (current time if None)
            
        Returns:
            True if packet was accepted, False if dropped
        """
        if self.is_stopped:
            return False
            
        timestamp = timestamp or time.time()
        
        with self.lock:
            packet = AudioPacket(
                data=audio_data,
                timestamp=timestamp,
                sequence_number=self.stats.packets_received
            )
            
            self.stats.packets_received += 1
            
            # Check for buffer overflow
            if len(self.buffer) >= self.max_buffer_frames:
                # Drop oldest packet to make room
                dropped = self.buffer.popleft()
                self.stats.packets_dropped += 1
                self.stats.buffer_overruns += 1
                logger.debug(f"Buffer overflow: dropped packet {dropped.sequence_number}")
            
            # Add packet to buffer (sorted by timestamp for reordering)
            self._insert_packet_sorted(packet)
            self.stats.current_buffer_size = len(self.buffer)
            
            # Calculate jitter
            if len(self.buffer) >= 2:
                self._update_jitter_stats()
            
            # Check if we should start playing
            if not self.is_playing and len(self.buffer) >= self.target_buffer_frames:
                self.is_playing = True
                logger.info(f"Started playback with {len(self.buffer)} packets buffered")
            
            return True
    
    def get_packet(self, timeout: float = 0.0) -> Optional[bytes]:
        """
        Get the next audio packet for playback.
        
        Args:
            timeout: Maximum time to wait for packet (seconds)
            
        Returns:
            Audio data bytes or None if no packet available
        """
        if self.is_stopped:
            return None
            
        start_time = time.time()
        
        while True:
            with self.lock:
                # Check if we have enough buffer to start/continue playing
                if not self.is_playing:
                    if len(self.buffer) >= self.target_buffer_frames:
                        self.is_playing = True
                        logger.debug("Starting playback")
                    else:
                        return None  # Not ready to play yet
                
                # Get next packet
                if self.buffer:
                    packet = self.buffer.popleft()
                    self.stats.packets_played += 1
                    self.stats.current_buffer_size = len(self.buffer)
                    self.last_play_time = time.time()
                    
                    # Check for buffer underrun
                    if len(self.buffer) < self.min_buffer_frames:
                        self.stats.buffer_underruns += 1
                        if len(self.buffer) == 0:
                            self.is_playing = False
                            logger.warning("Buffer underrun: stopping playback")
                    
                    # Adaptive buffer management
                    self._adapt_buffer_size()
                    
                    return self._ensure_frame_size(packet.data)
                else:
                    # Buffer underrun
                    self.stats.buffer_underruns += 1
                    self.is_playing = False
                    logger.warning("Buffer empty during playback")
                    return None
            
            # Check timeout
            if timeout > 0 and (time.time() - start_time) >= timeout:
                break
                
            # Brief sleep to avoid busy waiting
            time.sleep(0.001)
        
        return None
    
    def _insert_packet_sorted(self, packet: AudioPacket):
        """Insert packet in buffer maintaining timestamp order."""
        if not self.buffer:
            self.buffer.append(packet)
            return
        
        # Check for duplicate (simple duplicate detection)
        if any(abs(p.timestamp - packet.timestamp) < 0.001 for p in self.buffer):
            self.stats.packets_duplicated += 1
            logger.debug(f"Duplicate packet detected: {packet.sequence_number}")
            return
        
        # Insert in timestamp order
        inserted = False
        for i, existing_packet in enumerate(self.buffer):
            if packet.timestamp < existing_packet.timestamp:
                self.buffer.insert(i, packet)
                inserted = True
                break
        
        if not inserted:
            self.buffer.append(packet)
    
    def _update_jitter_stats(self):
        """Update jitter statistics based on packet arrival times."""
        if len(self.buffer) < 2:
            return
            
        # Calculate inter-arrival jitter
        packets = list(self.buffer)[-2:]  # Last two packets
        expected_interval = self.frame_duration_ms / 1000.0  # Expected time between packets
        actual_interval = abs(packets[1].timestamp - packets[0].timestamp)
        jitter = abs(actual_interval - expected_interval)
        
        self.jitter_samples.append(jitter)
        
        # Update average jitter
        if self.jitter_samples:
            self.stats.average_jitter_ms = (sum(self.jitter_samples) / len(self.jitter_samples)) * 1000
    
    def _adapt_buffer_size(self):
        """Adapt buffer size based on network conditions."""
        if len(self.jitter_samples) < 10:  # Need enough samples
            return
            
        current_jitter_ms = self.stats.average_jitter_ms
        buffer_utilization = len(self.buffer) / self.target_buffer_frames
        
        # Adaptation conditions
        high_jitter = current_jitter_ms > (self.frame_duration_ms * 0.5)
        low_buffer = buffer_utilization < self.adaptation_threshold
        high_buffer = buffer_utilization > (1.0 - self.adaptation_threshold)
        
        if high_jitter or (self.stats.buffer_underruns > 0 and low_buffer):
            # Increase buffer size
            new_target = min(self.target_buffer_frames + 1, self.max_buffer_frames)
            if new_target != self.target_buffer_frames:
                self.target_buffer_frames = new_target
                self.stats.adaptation_count += 1
                self.stats.target_buffer_size = new_target
                logger.info(f"Adapted buffer size up to {new_target} frames "
                           f"({new_target * self.frame_duration_ms}ms)")
        
        elif not high_jitter and high_buffer and self.stats.buffer_underruns == 0:
            # Decrease buffer size
            new_target = max(self.target_buffer_frames - 1, self.min_buffer_frames)
            if new_target != self.target_buffer_frames:
                self.target_buffer_frames = new_target
                self.stats.adaptation_count += 1
                self.stats.target_buffer_size = new_target
                logger.info(f"Adapted buffer size down to {new_target} frames "
                           f"({new_target * self.frame_duration_ms}ms)")
    
    def _ensure_frame_size(self, audio_data: bytes) -> bytes:
        """Ensure audio data matches expected frame size."""
        if len(audio_data) == self.frame_size:
            return audio_data
        elif len(audio_data) < self.frame_size:
            # Pad with silence
            padding = b'\x00' * (self.frame_size - len(audio_data))
            return audio_data + padding
        else:
            # Trim to frame size
            return audio_data[:self.frame_size]
    
    def flush(self):
        """Flush all packets from the buffer."""
        with self.lock:
            self.buffer.clear()
            self.is_playing = False
            self.stats.current_buffer_size = 0
            logger.info("Jitter buffer flushed")
    
    def stop(self):
        """Stop the jitter buffer."""
        with self.lock:
            self.is_stopped = True
            self.is_playing = False
            self.buffer.clear()
            logger.info("Jitter buffer stopped")
    
    def reset(self):
        """Reset the jitter buffer to initial state."""
        with self.lock:
            self.buffer.clear()
            self.next_sequence_number = 0
            self.last_play_time = 0.0
            self.late_packet_count = 0
            self.is_playing = False
            self.is_stopped = False
            self.jitter_samples.clear()
            self.stats.reset()
            self.stats.target_buffer_size = self.target_buffer_frames
            logger.info("Jitter buffer reset")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get current jitter buffer statistics."""
        with self.lock:
            return {
                'packets_received': self.stats.packets_received,
                'packets_played': self.stats.packets_played,
                'packets_dropped': self.stats.packets_dropped,
                'packets_duplicated': self.stats.packets_duplicated,
                'late_packets': self.stats.late_packets,
                'buffer_underruns': self.stats.buffer_underruns,
                'buffer_overruns': self.stats.buffer_overruns,
                'average_jitter_ms': round(self.stats.average_jitter_ms, 2),
                'current_buffer_size': self.stats.current_buffer_size,
                'target_buffer_size': self.stats.target_buffer_size,
                'adaptation_count': self.stats.adaptation_count,
                'is_playing': self.is_playing,
                'buffer_utilization': round(self.stats.current_buffer_size / max(1, self.target_buffer_frames), 2)
            }
    
    def set_stats_callback(self, callback: Callable[[Dict[str, Any]], None]):
        """Set callback for periodic statistics reporting."""
        self.stats_callback = callback


class AsyncJitterBuffer:
    """
    Async wrapper for JitterBuffer to integrate with asyncio event loops.
    """
    
    def __init__(self, *args, **kwargs):
        self.jitter_buffer = JitterBuffer(*args, **kwargs)
        self._audio_queue = asyncio.Queue(maxsize=1000)
        self._stats_callback = None
        
    async def put_packet_async(self, audio_data: bytes, timestamp: Optional[float] = None) -> bool:
        """Async version of put_packet."""
        return await asyncio.get_event_loop().run_in_executor(
            None, self.jitter_buffer.put_packet, audio_data, timestamp
        )
    
    async def get_packet_async(self, timeout: float = 0.1) -> Optional[bytes]:
        """Async version of get_packet."""
        return await asyncio.get_event_loop().run_in_executor(
            None, self.jitter_buffer.get_packet, timeout
        )
    
    async def start_continuous_playback(self, audio_callback: Callable[[bytes], None]):
        """Start continuous audio playback with callback."""
        try:
            while not self.jitter_buffer.is_stopped:
                audio_data = await self.get_packet_async(timeout=0.1)
                if audio_data:
                    audio_callback(audio_data)
                else:
                    # No audio available, brief pause
                    await asyncio.sleep(0.01)
        except asyncio.CancelledError:
            logger.info("Continuous playback cancelled")
        except Exception as e:
            logger.error(f"Error in continuous playback: {e}")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get current statistics."""
        return self.jitter_buffer.get_stats()
    
    def flush(self):
        """Flush the buffer."""
        self.jitter_buffer.flush()
    
    def stop(self):
        """Stop the buffer."""
        self.jitter_buffer.stop()
    
    def reset(self):
        """Reset the buffer."""
        self.jitter_buffer.reset()