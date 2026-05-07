"""Telephony-optimized audio stream manager with reduced latency for phone networks."""

import asyncio
import time
import threading
from typing import Dict, Any, Optional, List, Callable, Tuple
from dataclasses import dataclass, field
from collections import deque
from enum import Enum
import numpy as np
from loguru import logger
from concurrent.futures import ThreadPoolExecutor
try:
    import psutil
except ImportError:
    psutil = None
    logger.warning("psutil not installed - CPU monitoring disabled")

from .echo_cancellation import (
    TelephonyEchoCanceller,
    EchoType,
    EchoCancellationMetrics
)
from ...audio.packet_loss_concealment import (
    PacketLossConcealer,
    PacketInfo,
    PLCMetrics,
    PLCQualityEstimator
)


class ChunkSizeMode(Enum):
    """Dynamic chunk size modes based on network conditions."""
    ULTRA_LOW_LATENCY = 20  # 20ms for optimal telephony
    LOW_LATENCY = 30        # 30ms balanced mode
    STANDARD = 40           # 40ms for stable networks
    ADAPTIVE = 0            # Dynamic adjustment


@dataclass(eq=False)  # Disable auto-generated equality to avoid numpy array issues
class TelephonyAudioBuffer:
    """Audio buffer optimized for telephony with metadata."""
    audio_data: np.ndarray
    sample_rate: int
    chunk_id: str
    timestamp: float
    duration_ms: float
    sequence_number: int
    is_complete: bool = False
    has_overlap: bool = False
    overlap_samples: int = 0
    cpu_load: float = 0.0
    network_jitter_ms: float = 0.0
    is_concealed: bool = False  # Track if this buffer was concealed
    
    def __lt__(self, other):
        """Compare buffers by sequence number for priority queue."""
        if not isinstance(other, TelephonyAudioBuffer):
            return NotImplemented
        return self.sequence_number < other.sequence_number
    
    def __eq__(self, other):
        """Equality comparison based on sequence number."""
        if not isinstance(other, TelephonyAudioBuffer):
            return NotImplemented
        return self.sequence_number == other.sequence_number
    
    def __hash__(self):
        """Hash based on sequence number."""
        return hash(self.sequence_number)


@dataclass
class PerformanceMetrics:
    """Real-time performance tracking for telephony optimization."""
    processing_latency_ms: float = 0.0
    buffer_underrun_rate: float = 0.0
    cpu_overhead_percent: float = 0.0
    memory_usage_mb: float = 0.0
    chunk_processing_time_ms: float = 0.0
    network_jitter_ms: float = 0.0
    packet_loss_rate: float = 0.0
    last_update: float = field(default_factory=time.time)


class OptimizedRingBuffer:
    """
    High-performance circular buffer for telephony audio streaming.
    Optimized for low-latency small chunks with minimal overhead.
    """
    
    def __init__(self, size_seconds: float = 1.0, sample_rate: int = 16000):
        """
        Initialize optimized ring buffer for telephony.
        
        Args:
            size_seconds: Buffer size in seconds (reduced for telephony)
            sample_rate: Audio sample rate (8kHz, 16kHz, or 48kHz for telephony)
        """
        self.sample_rate = sample_rate
        self.size = int(size_seconds * sample_rate)
        
        # Pre-allocate contiguous memory for better cache performance
        self.buffer = np.zeros(self.size, dtype=np.float32)
        self.write_pos = 0
        self.read_pos = 0
        self.available = 0
        
        # Use faster lock for high-frequency operations
        self.lock = threading.RLock()
        
        # Performance tracking
        self.underrun_count = 0
        self.overrun_count = 0
        
        logger.info(f"OptimizedRingBuffer initialized: {size_seconds}s @ {sample_rate}Hz")
    
    def write_vectorized(self, audio: np.ndarray) -> Tuple[int, bool]:
        """
        Vectorized write operation for better performance.
        
        Returns:
            Tuple of (samples_written, had_overrun)
        """
        with self.lock:
            samples_to_write = len(audio)
            had_overrun = False
            
            if samples_to_write > self.size - self.available:
                had_overrun = True
                self.overrun_count += 1
                samples_to_write = self.size - self.available
                
            if samples_to_write <= 0:
                return 0, had_overrun
            
            # Vectorized write using numpy operations
            if self.write_pos + samples_to_write <= self.size:
                # Single contiguous write
                self.buffer[self.write_pos:self.write_pos + samples_to_write] = audio[:samples_to_write]
                self.write_pos = (self.write_pos + samples_to_write) % self.size
            else:
                # Wrap-around write
                first_chunk = self.size - self.write_pos
                self.buffer[self.write_pos:] = audio[:first_chunk]
                self.buffer[:samples_to_write - first_chunk] = audio[first_chunk:samples_to_write]
                self.write_pos = samples_to_write - first_chunk
            
            self.available += samples_to_write
            return samples_to_write, had_overrun
    
    def read_vectorized(self, num_samples: int) -> Tuple[Optional[np.ndarray], bool]:
        """
        Vectorized read operation for better performance.
        
        Returns:
            Tuple of (audio_data, had_underrun)
        """
        with self.lock:
            had_underrun = False
            
            if self.available < num_samples:
                had_underrun = True
                self.underrun_count += 1
                
                # Return silence for underrun with zero-padding
                if self.available > 0:
                    # Partial read with zero-padding
                    partial = np.zeros(num_samples, dtype=np.float32)
                    available_samples = self.available
                    
                    if self.read_pos + available_samples <= self.size:
                        partial[:available_samples] = self.buffer[self.read_pos:self.read_pos + available_samples]
                    else:
                        first_chunk = self.size - self.read_pos
                        partial[:first_chunk] = self.buffer[self.read_pos:]
                        partial[first_chunk:available_samples] = self.buffer[:available_samples - first_chunk]
                    
                    self.read_pos = (self.read_pos + available_samples) % self.size
                    self.available = 0
                    return partial, had_underrun
                else:
                    return np.zeros(num_samples, dtype=np.float32), had_underrun
            
            # Vectorized read
            output = np.zeros(num_samples, dtype=np.float32)
            
            if self.read_pos + num_samples <= self.size:
                # Single contiguous read
                output[:] = self.buffer[self.read_pos:self.read_pos + num_samples]
                self.read_pos = (self.read_pos + num_samples) % self.size
            else:
                # Wrap-around read
                first_chunk = self.size - self.read_pos
                output[:first_chunk] = self.buffer[self.read_pos:]
                output[first_chunk:] = self.buffer[:num_samples - first_chunk]
                self.read_pos = num_samples - first_chunk
            
            self.available -= num_samples
            return output, had_underrun
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get buffer performance metrics."""
        with self.lock:
            return {
                'available_samples': self.available,
                'buffer_fill_percent': (self.available / self.size) * 100,
                'underrun_count': self.underrun_count,
                'overrun_count': self.overrun_count,
                'underrun_rate': self.underrun_count / max(1, self.underrun_count + self.overrun_count)
            }


class TelephonyAudioStreamManager:
    """
    Telephony-optimized audio stream manager with reduced latency.
    Implements dynamic chunk sizing, overlapping windows, and efficient buffering.
    """
    
    def __init__(self,
                 sample_rate: int = 16000,
                 initial_chunk_ms: int = 30,
                 overlap_percent: float = 0.1,
                 max_concurrent: int = 2,
                 enable_jitter_buffer: bool = True,
                 enable_echo_cancellation: bool = True,
                 echo_type: EchoType = EchoType.HYBRID,
                 enable_packet_loss_concealment: bool = True):
        """
        Initialize telephony-optimized audio stream manager.
        
        Args:
            sample_rate: Audio sample rate (8000, 16000, or 48000 Hz for telephony)
            initial_chunk_ms: Initial chunk duration (20-40ms for telephony)
            overlap_percent: Overlap percentage for windowing (0.1 = 10%)
            max_concurrent: Maximum concurrent synthesis tasks
            enable_jitter_buffer: Enable adaptive jitter buffer for telephony
            enable_echo_cancellation: Enable echo cancellation for telephony
            echo_type: Type of echo to cancel (acoustic, network, or hybrid)
            enable_packet_loss_concealment: Enable packet loss concealment
        """
        # Validate telephony-compatible sample rates
        if sample_rate not in [8000, 16000, 48000]:
            logger.warning(f"Non-standard telephony sample rate: {sample_rate}Hz")
        
        self.sample_rate = sample_rate
        self.current_chunk_ms = initial_chunk_ms
        self.overlap_percent = overlap_percent
        self.max_concurrent = max_concurrent
        self.enable_jitter_buffer = enable_jitter_buffer
        
        # Dynamic chunk sizing
        self.chunk_size_mode = ChunkSizeMode.ADAPTIVE
        self.min_chunk_ms = 20
        self.max_chunk_ms = 40
        
        # Calculate sample counts for different chunk sizes
        self.chunk_sizes = {
            20: int(sample_rate * 20 / 1000),   # 320 samples @ 16kHz
            30: int(sample_rate * 30 / 1000),   # 480 samples @ 16kHz
            40: int(sample_rate * 40 / 1000),   # 640 samples @ 16kHz
        }
        
        # Overlap windows for continuity
        self.overlap_windows = {}
        self._precompute_overlap_windows()
        
        # Adaptive jitter buffer for telephony
        if enable_jitter_buffer:
            self.jitter_buffer = AdaptiveJitterBuffer(
                sample_rate=sample_rate,
                min_buffer_ms=40,  # 2x minimum chunk size
                max_buffer_ms=200,  # Emergency tolerance
                target_buffer_ms=60,  # Optimal balance
                adaptation_rate=0.1
            )
        else:
            self.jitter_buffer = None
        
        # Echo cancellation for telephony
        self.enable_echo_cancellation = enable_echo_cancellation
        if enable_echo_cancellation:
            self.echo_canceller = TelephonyEchoCanceller(
                sample_rate=sample_rate,
                echo_type=echo_type,
                filter_length_ms=32,  # 32ms filter for telephony
                enable_nlp=True,  # Non-linear processing
                enable_comfort_noise=True  # Comfort noise generation
            )
            self.echo_metrics = EchoCancellationMetrics()
        else:
            self.echo_canceller = None
            self.echo_metrics = None
        
        # Packet loss concealment
        self.enable_plc = enable_packet_loss_concealment
        if enable_packet_loss_concealment:
            self.plc = PacketLossConcealer(
                sample_rate=sample_rate,
                packet_duration_ms=initial_chunk_ms,
                max_concealment_ms=80  # Up to 80ms concealment
            )
            self.plc_quality_estimator = PLCQualityEstimator()
        else:
            self.plc = None
            self.plc_quality_estimator = None
        
        # Optimized ring buffer for telephony
        self.ring_buffer = OptimizedRingBuffer(size_seconds=0.5, sample_rate=sample_rate)
        
        # Queues with priority for urgent packets
        self.synthesis_queue: asyncio.PriorityQueue = asyncio.PriorityQueue()
        self.playback_queue: asyncio.PriorityQueue = asyncio.PriorityQueue(maxsize=20)
        
        # Thread pool with CPU affinity for better performance
        self.executor = ThreadPoolExecutor(max_workers=max_concurrent)
        
        # State tracking
        self.sequence_number = 0
        self.last_buffer: Optional[TelephonyAudioBuffer] = None
        self.is_streaming = False
        
        # Performance monitoring
        self.metrics = PerformanceMetrics()
        self.cpu_monitor = CPUMonitor()
        self.network_monitor = NetworkJitterMonitor()
        
        # Callbacks
        self.audio_callbacks: List[Callable] = []
        
        # Tasks
        self.tasks: List[asyncio.Task] = []
        
        logger.info(f"TelephonyAudioStreamManager initialized: {initial_chunk_ms}ms chunks, "
                   f"{overlap_percent*100}% overlap, sample_rate={sample_rate}Hz, "
                   f"jitter_buffer={'enabled' if enable_jitter_buffer else 'disabled'}")
    
    def _precompute_overlap_windows(self):
        """Precompute overlap windows for different chunk sizes."""
        for chunk_ms, chunk_samples in self.chunk_sizes.items():
            overlap_samples = int(chunk_samples * self.overlap_percent)
            
            # Hann window for smooth transitions
            self.overlap_windows[chunk_ms] = {
                'fade_in': np.hanning(overlap_samples * 2)[:overlap_samples],
                'fade_out': np.hanning(overlap_samples * 2)[overlap_samples:],
                'overlap_samples': overlap_samples
            }
    
    async def start(self):
        """Start telephony-optimized audio streaming."""
        if self.is_streaming:
            return
        
        self.is_streaming = True
        
        # Start processing tasks with high priority
        self.tasks = [
            asyncio.create_task(self._adaptive_synthesis_worker()),
            asyncio.create_task(self._optimized_playback_worker()),
            asyncio.create_task(self._performance_monitor()),
            asyncio.create_task(self._dynamic_chunk_adjuster())
        ]
        
        logger.info("TelephonyAudioStreamManager started with telephony optimizations")
    
    async def stop(self):
        """Stop audio streaming."""
        self.is_streaming = False
        
        for task in self.tasks:
            task.cancel()
        
        await asyncio.gather(*self.tasks, return_exceptions=True)
        self.executor.shutdown(wait=True)
        
        logger.info("TelephonyAudioStreamManager stopped")
    
    async def queue_audio_chunk(self, audio_data: np.ndarray, priority: int = 5) -> str:
        """
        Queue audio chunk for telephony streaming.
        
        Args:
            audio_data: Audio samples
            priority: Priority (1=highest, 10=lowest)
            
        Returns:
            Chunk ID
        """
        chunk_id = f"chunk_{self.sequence_number}"
        self.sequence_number += 1
        
        # Prepare buffer with telephony optimizations
        buffer = TelephonyAudioBuffer(
            audio_data=audio_data,
            sample_rate=self.sample_rate,
            chunk_id=chunk_id,
            timestamp=time.time(),
            duration_ms=len(audio_data) / self.sample_rate * 1000,
            sequence_number=self.sequence_number,
            cpu_load=self.cpu_monitor.get_current_load(),
            network_jitter_ms=self.network_monitor.get_jitter_ms()
        )
        
        await self.playback_queue.put((priority, buffer))
        return chunk_id
    
    async def _adaptive_synthesis_worker(self):
        """Worker with adaptive processing for telephony."""
        while self.is_streaming:
            try:
                # Get highest priority item
                priority, request = await self.synthesis_queue.get()
                
                start_time = time.time()
                
                # Process with current chunk size
                audio_buffer = await self._process_telephony_chunk(request)
                
                if audio_buffer:
                    # Add to playback with priority
                    await self.playback_queue.put((priority, audio_buffer))
                    
                    # Update metrics
                    processing_time = (time.time() - start_time) * 1000
                    self.metrics.chunk_processing_time_ms = processing_time
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in synthesis worker: {e}")
                await asyncio.sleep(0.001)  # Minimal sleep for telephony
    
    async def _optimized_playback_worker(self):
        """Optimized playback worker for telephony latency."""
        while self.is_streaming:
            try:
                buffer = None
                
                # Try to get from jitter buffer first if enabled
                if self.jitter_buffer:
                    # Check for packets from network queue
                    try:
                        priority, network_buffer = await asyncio.wait_for(
                            self.playback_queue.get(),
                            timeout=0.005  # 5ms timeout for jitter buffer
                        )
                        # Add to jitter buffer
                        self.jitter_buffer.add_packet(network_buffer)
                    except asyncio.TimeoutError:
                        pass
                    
                    # Get packet from jitter buffer for playout
                    buffer = self.jitter_buffer.get_packet()
                    
                    # Adapt buffer size periodically
                    self.jitter_buffer.adapt_buffer_size()
                else:
                    # Direct playback without jitter buffer
                    priority, buffer = await asyncio.wait_for(
                        self.playback_queue.get(),
                        timeout=0.01  # 10ms timeout for telephony
                    )
                
                if buffer:
                    start_time = time.time()
                    
                    # Apply packet loss concealment if enabled
                    if self.plc:
                        packet_info = PacketInfo(
                            sequence_number=buffer.sequence_number,
                            timestamp=buffer.timestamp,
                            audio_data=buffer.audio_data,
                            duration_ms=buffer.duration_ms,
                            received_time=time.time()
                        )
                        processed_audio, was_concealed = self.plc.process_packet(packet_info)
                        
                        if was_concealed:
                            logger.debug(f"Packet {buffer.sequence_number} concealed")
                            buffer.audio_data = processed_audio
                            buffer.is_concealed = True
                    
                    # Apply overlap windowing if previous buffer exists
                    if self.last_buffer and buffer.has_overlap:
                        buffer = self._apply_overlap_window(self.last_buffer, buffer)
                    
                    # Write to optimized ring buffer
                    samples_written, had_overrun = self.ring_buffer.write_vectorized(buffer.audio_data)
                    
                    if had_overrun:
                        logger.warning(f"Buffer overrun detected at chunk {buffer.chunk_id}")
                    
                    # Calculate processing latency
                    latency = (time.time() - start_time) * 1000
                    self.metrics.processing_latency_ms = latency
                    
                    # Notify callbacks asynchronously
                    asyncio.create_task(self._notify_audio_ready(buffer))
                    
                    self.last_buffer = buffer
                else:
                    # No buffer available, check for underrun
                    metrics = self.ring_buffer.get_metrics()
                    if metrics['buffer_fill_percent'] < 10:
                        logger.debug(f"Low buffer: {metrics['buffer_fill_percent']:.1f}%")
                
            except asyncio.TimeoutError:
                # Check for underrun
                metrics = self.ring_buffer.get_metrics()
                if metrics['buffer_fill_percent'] < 10:
                    logger.debug(f"Low buffer: {metrics['buffer_fill_percent']:.1f}%")
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in playback worker: {e}")
    
    async def _performance_monitor(self):
        """Monitor performance metrics for telephony optimization."""
        sample_interval = 0.1  # 100ms sampling
        
        while self.is_streaming:
            try:
                # Collect metrics
                buffer_metrics = self.ring_buffer.get_metrics()
                cpu_load = self.cpu_monitor.get_current_load()
                network_jitter = self.network_monitor.get_jitter_ms()
                
                # Update performance metrics
                self.metrics.buffer_underrun_rate = buffer_metrics.get('underrun_rate', 0)
                self.metrics.cpu_overhead_percent = cpu_load
                self.metrics.network_jitter_ms = network_jitter
                if psutil:
                    self.metrics.memory_usage_mb = psutil.Process().memory_info().rss / 1024 / 1024
                else:
                    self.metrics.memory_usage_mb = 0  # No memory monitoring without psutil
                self.metrics.last_update = time.time()
                
                # Log warnings for telephony thresholds
                if self.metrics.processing_latency_ms > 10:
                    logger.warning(f"High processing latency: {self.metrics.processing_latency_ms:.2f}ms")
                
                if self.metrics.buffer_underrun_rate > 0.001:  # 0.1% threshold
                    logger.warning(f"Buffer underrun rate: {self.metrics.buffer_underrun_rate:.4f}")
                
                await asyncio.sleep(sample_interval)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in performance monitor: {e}")
                await asyncio.sleep(sample_interval)
    
    async def _dynamic_chunk_adjuster(self):
        """Dynamically adjust chunk size based on network and CPU conditions."""
        adjustment_interval = 0.5  # Adjust every 500ms
        
        while self.is_streaming:
            try:
                if self.chunk_size_mode != ChunkSizeMode.ADAPTIVE:
                    await asyncio.sleep(adjustment_interval)
                    continue
                
                # Get current conditions
                cpu_load = self.cpu_monitor.get_current_load()
                network_jitter = self.network_monitor.get_jitter_ms()
                buffer_metrics = self.ring_buffer.get_metrics()
                
                # Determine optimal chunk size
                new_chunk_ms = self._calculate_optimal_chunk_size(
                    cpu_load, network_jitter, buffer_metrics
                )
                
                if new_chunk_ms != self.current_chunk_ms:
                    logger.info(f"Adjusting chunk size: {self.current_chunk_ms}ms -> {new_chunk_ms}ms "
                              f"(CPU: {cpu_load:.1f}%, Jitter: {network_jitter:.1f}ms)")
                    self.current_chunk_ms = new_chunk_ms
                
                await asyncio.sleep(adjustment_interval)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in chunk adjuster: {e}")
                await asyncio.sleep(adjustment_interval)
    
    def _calculate_optimal_chunk_size(self, cpu_load: float, network_jitter: float,
                                     buffer_metrics: Dict) -> int:
        """
        Calculate optimal chunk size based on system conditions.
        
        Returns:
            Optimal chunk size in milliseconds
        """
        # High CPU load -> larger chunks to reduce overhead
        if cpu_load > 70:
            return 40
        
        # High network jitter -> larger chunks for stability
        if network_jitter > 50:
            return 40
        
        # Buffer underruns -> larger chunks
        if buffer_metrics.get('underrun_rate', 0) > 0.01:
            return min(self.current_chunk_ms + 10, 40)
        
        # Good conditions -> smaller chunks for lower latency
        if cpu_load < 30 and network_jitter < 20:
            return 20
        
        # Default balanced mode
        return 30
    
    def _apply_overlap_window(self, prev_buffer: TelephonyAudioBuffer,
                             next_buffer: TelephonyAudioBuffer) -> TelephonyAudioBuffer:
        """Apply overlap windowing for smooth transitions."""
        window = self.overlap_windows.get(self.current_chunk_ms)
        if not window:
            return next_buffer
        
        overlap_samples = window['overlap_samples']
        if overlap_samples <= 0:
            return next_buffer
        
        # Get overlap regions
        prev_tail = prev_buffer.audio_data[-overlap_samples:]
        next_head = next_buffer.audio_data[:overlap_samples]
        
        # Apply windows
        prev_windowed = prev_tail * window['fade_out']
        next_windowed = next_head * window['fade_in']
        
        # Combine with overlap-add
        combined = prev_windowed + next_windowed
        
        # Replace overlap region in next buffer
        next_buffer.audio_data[:overlap_samples] = combined
        next_buffer.has_overlap = True
        next_buffer.overlap_samples = overlap_samples
        
        return next_buffer
    
    async def _process_telephony_chunk(self, request: Dict) -> Optional[TelephonyAudioBuffer]:
        """Process audio chunk with telephony optimizations."""
        try:
            audio_data = request.get('audio_data')
            if audio_data is None:
                return None
            
            # Ensure correct chunk size with zero-padding if needed
            target_samples = self.chunk_sizes[self.current_chunk_ms]
            
            if len(audio_data) < target_samples:
                # Zero-pad incomplete chunks
                padded = np.zeros(target_samples, dtype=np.float32)
                padded[:len(audio_data)] = audio_data
                audio_data = padded
            elif len(audio_data) > target_samples:
                # Truncate oversized chunks
                audio_data = audio_data[:target_samples]
            
            return TelephonyAudioBuffer(
                audio_data=audio_data,
                sample_rate=self.sample_rate,
                chunk_id=request.get('chunk_id', f"chunk_{self.sequence_number}"),
                timestamp=time.time(),
                duration_ms=self.current_chunk_ms,
                sequence_number=self.sequence_number,
                is_complete=True,
                cpu_load=self.cpu_monitor.get_current_load(),
                network_jitter_ms=self.network_monitor.get_jitter_ms()
            )
            
        except Exception as e:
            logger.error(f"Error processing telephony chunk: {e}")
            return None
    
    async def get_audio_stream(self, num_samples: int) -> Tuple[Optional[np.ndarray], Dict]:
        """
        Get audio samples from telephony stream with metrics.
        
        Returns:
            Tuple of (audio_samples, performance_metrics)
        """
        audio, had_underrun = self.ring_buffer.read_vectorized(num_samples)
        
        metrics = {
            'had_underrun': had_underrun,
            'latency_ms': self.metrics.processing_latency_ms,
            'buffer_health': self.ring_buffer.get_metrics()
        }
        
        return audio, metrics
    
    async def process_audio_with_echo_cancellation(self,
                                                   near_end: np.ndarray,
                                                   far_end: np.ndarray) -> np.ndarray:
        """
        Process audio with echo cancellation for telephony.
        
        Args:
            near_end: Microphone input with potential echo
            far_end: Speaker output (reference signal)
            
        Returns:
            Processed audio with echo removed
        """
        if not self.echo_canceller:
            return near_end
        
        # Process in frames for optimal performance
        frame_size = int(self.sample_rate * 10 / 1000)  # 10ms frames
        num_frames = len(near_end) // frame_size
        processed = np.zeros_like(near_end)
        
        for i in range(num_frames):
            start_idx = i * frame_size
            end_idx = start_idx + frame_size
            
            near_frame = near_end[start_idx:end_idx]
            far_frame = far_end[start_idx:end_idx]
            
            # Apply echo cancellation
            processed_frame = self.echo_canceller.process_frame(near_frame, far_frame)
            processed[start_idx:end_idx] = processed_frame
        
        # Handle remaining samples
        if len(near_end) % frame_size > 0:
            remaining_start = num_frames * frame_size
            remaining_near = near_end[remaining_start:]
            remaining_far = far_end[remaining_start:]
            
            # Pad to frame size
            padded_near = np.zeros(frame_size, dtype=np.float32)
            padded_far = np.zeros(frame_size, dtype=np.float32)
            padded_near[:len(remaining_near)] = remaining_near
            padded_far[:len(remaining_far)] = remaining_far
            
            processed_frame = self.echo_canceller.process_frame(padded_near, padded_far)
            processed[remaining_start:] = processed_frame[:len(remaining_near)]
        
        # Update echo metrics
        if self.echo_metrics:
            echo_metrics = self.echo_canceller.get_metrics()
            self.echo_metrics.echo_return_loss_enhancement_db = echo_metrics['erle_db']
            self.echo_metrics.echo_return_loss_db = echo_metrics['erl_db']
            self.echo_metrics.residual_echo_level_db = echo_metrics['residual_echo_db']
            self.echo_metrics.convergence_time_ms = echo_metrics['convergence_time_ms']
            self.echo_metrics.processing_latency_ms = echo_metrics['processing_latency_ms']
        
        return processed
    
    async def _notify_audio_ready(self, buffer: TelephonyAudioBuffer):
        """Notify callbacks with telephony metrics."""
        event_data = {
            'type': 'audio_ready',
            'buffer': buffer,
            'metrics': {
                'chunk_size_ms': self.current_chunk_ms,
                'processing_latency_ms': self.metrics.processing_latency_ms,
                'buffer_underrun_rate': self.metrics.buffer_underrun_rate,
                'cpu_load': buffer.cpu_load,
                'network_jitter': buffer.network_jitter_ms
            }
        }
        
        for callback in self.audio_callbacks:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(event_data)
                else:
                    callback(event_data)
            except Exception as e:
                logger.error(f"Error in audio callback: {e}")
    
    def set_chunk_size_mode(self, mode: ChunkSizeMode):
        """Set chunk size mode for manual control."""
        self.chunk_size_mode = mode
        if mode != ChunkSizeMode.ADAPTIVE:
            self.current_chunk_ms = mode.value
            logger.info(f"Chunk size mode set to {mode.name}: {self.current_chunk_ms}ms")
    
    def get_performance_metrics(self) -> Dict[str, Any]:
        """Get comprehensive performance metrics."""
        metrics = {
            'current_chunk_ms': self.current_chunk_ms,
            'processing_latency_ms': self.metrics.processing_latency_ms,
            'buffer_underrun_rate': self.metrics.buffer_underrun_rate,
            'cpu_overhead_percent': self.metrics.cpu_overhead_percent,
            'memory_usage_mb': self.metrics.memory_usage_mb,
            'network_jitter_ms': self.metrics.network_jitter_ms,
            'buffer_metrics': self.ring_buffer.get_metrics(),
            'mode': self.chunk_size_mode.name
        }
        
        # Add jitter buffer metrics if enabled
        if self.jitter_buffer:
            metrics['jitter_buffer'] = self.jitter_buffer.get_metrics()
        
        # Add echo cancellation metrics if enabled
        if self.echo_canceller:
            metrics['echo_cancellation'] = self.echo_canceller.get_metrics()
        
        # Add packet loss concealment metrics if enabled
        if self.plc:
            plc_metrics = self.plc.get_metrics()
            metrics['packet_loss_concealment'] = plc_metrics
            
            # Add quality estimation
            if self.plc_quality_estimator and plc_metrics['packet_loss_rate'] > 0:
                pesq_degradation = self.plc_quality_estimator.estimate_pesq_degradation(
                    plc_metrics['packet_loss_rate'] / 100,
                    plc_metrics['avg_burst_length']
                )
                estimated_pesq = 4.5 - pesq_degradation
                estimated_mos = self.plc_quality_estimator.estimate_mos(estimated_pesq)
                
                metrics['quality_estimation'] = {
                    'estimated_pesq': estimated_pesq,
                    'estimated_mos': estimated_mos,
                    'pesq_degradation': pesq_degradation
                }
        
        return metrics


class CPUMonitor:
    """Monitor CPU usage for dynamic adaptation."""
    
    def __init__(self, window_size: int = 10):
        self.window_size = window_size
        self.samples = deque(maxlen=window_size)
        self.last_sample_time = 0
        self.sample_interval = 0.1  # 100ms
    
    def get_current_load(self) -> float:
        """Get current CPU load percentage."""
        if psutil is None:
            return 30.0  # Return moderate load if psutil not available
            
        current_time = time.time()
        
        if current_time - self.last_sample_time >= self.sample_interval:
            cpu_percent = psutil.cpu_percent(interval=0)
            self.samples.append(cpu_percent)
            self.last_sample_time = current_time
        
        if self.samples:
            return sum(self.samples) / len(self.samples)
        return 0.0


class NetworkJitterMonitor:
    """Monitor network jitter for telephony optimization."""
    
    def __init__(self, window_size: int = 50):
        self.window_size = window_size
        self.packet_times = deque(maxlen=window_size)
        self.jitter_samples = deque(maxlen=window_size)
        self.last_packet_time = None
    
    def add_packet_timestamp(self, timestamp: float):
        """Add packet timestamp for jitter calculation."""
        if self.last_packet_time is not None:
            inter_arrival = (timestamp - self.last_packet_time) * 1000  # ms
            
            if len(self.packet_times) > 0:
                expected_interval = 20  # Expected 20ms for telephony
                jitter = abs(inter_arrival - expected_interval)
                self.jitter_samples.append(jitter)
        
        self.packet_times.append(timestamp)
        self.last_packet_time = timestamp
    
    def get_jitter_ms(self) -> float:
        """Get average network jitter in milliseconds."""
        if self.jitter_samples:
            return sum(self.jitter_samples) / len(self.jitter_samples)
        return 0.0
    
    def get_jitter_variance(self) -> float:
        """Get jitter variance for stability assessment."""
        if len(self.jitter_samples) < 2:
            return 0.0
        
        mean = self.get_jitter_ms()
        variance = sum((x - mean) ** 2 for x in self.jitter_samples) / len(self.jitter_samples)
        return variance ** 0.5  # Standard deviation


class AdaptiveJitterBuffer:
    """
    Adaptive jitter buffer for telephony networks.
    Handles packet reordering, dynamic buffer sizing, and playout optimization.
    """
    
    def __init__(self, 
                 sample_rate: int = 16000,
                 min_buffer_ms: int = 40,
                 max_buffer_ms: int = 200,
                 target_buffer_ms: int = 60,
                 adaptation_rate: float = 0.1):
        """
        Initialize adaptive jitter buffer.
        
        Args:
            sample_rate: Audio sample rate
            min_buffer_ms: Minimum buffer size (2x chunk size)
            max_buffer_ms: Maximum buffer size for emergency tolerance
            target_buffer_ms: Target buffer depth for optimal balance
            adaptation_rate: Rate of buffer size adjustment (0-1)
        """
        self.sample_rate = sample_rate
        self.min_buffer_ms = min_buffer_ms
        self.max_buffer_ms = max_buffer_ms
        self.target_buffer_ms = target_buffer_ms
        self.adaptation_rate = adaptation_rate
        
        # Convert to samples
        self.min_buffer_samples = int(sample_rate * min_buffer_ms / 1000)
        self.max_buffer_samples = int(sample_rate * max_buffer_ms / 1000)
        self.current_buffer_samples = int(sample_rate * target_buffer_ms / 1000)
        
        # Packet buffer with timestamp ordering
        self.packet_buffer: Dict[int, TelephonyAudioBuffer] = {}
        self.next_playout_seq = 0
        self.max_seq_seen = -1
        
        # Jitter statistics
        self.jitter_estimator = NetworkJitterMonitor()
        self.packet_loss_count = 0
        self.out_of_order_count = 0
        self.late_packet_count = 0
        
        # Adaptation parameters
        self.last_adaptation_time = time.time()
        self.adaptation_interval = 0.5  # 500ms
        self.safety_factor = 1.5
        
        # Performance metrics
        self.buffer_depth_history = deque(maxlen=100)
        self.playout_delay_ms = target_buffer_ms
        
        # Lock for thread safety
        self.lock = threading.RLock()
        
        logger.info(f"AdaptiveJitterBuffer initialized: {min_buffer_ms}-{max_buffer_ms}ms range, "
                   f"target={target_buffer_ms}ms")
    
    def add_packet(self, buffer: TelephonyAudioBuffer) -> bool:
        """
        Add packet to jitter buffer with reordering support.
        
        Returns:
            True if packet was accepted, False if too late
        """
        with self.lock:
            seq_num = buffer.sequence_number
            
            # Update jitter statistics
            self.jitter_estimator.add_packet_timestamp(buffer.timestamp)
            
            # Check if packet is too late
            if seq_num < self.next_playout_seq:
                self.late_packet_count += 1
                logger.debug(f"Late packet {seq_num}, expected >= {self.next_playout_seq}")
                return False
            
            # Check for out-of-order delivery
            if seq_num < self.max_seq_seen:
                self.out_of_order_count += 1
                logger.debug(f"Out-of-order packet {seq_num}, max seen {self.max_seq_seen}")
            
            # Update max sequence number
            self.max_seq_seen = max(self.max_seq_seen, seq_num)
            
            # Add to buffer
            self.packet_buffer[seq_num] = buffer
            
            # Limit buffer size to prevent memory issues
            if len(self.packet_buffer) > 100:
                # Remove oldest packets
                min_seq = min(self.packet_buffer.keys())
                del self.packet_buffer[min_seq]
                logger.warning("Jitter buffer overflow, dropping oldest packet")
            
            # Update buffer depth
            current_depth = len(self.packet_buffer)
            self.buffer_depth_history.append(current_depth)
            
            return True
    
    def get_packet(self) -> Optional[TelephonyAudioBuffer]:
        """
        Get next packet for playout with adaptive delay.
        
        Returns:
            Next packet or None if buffer empty/waiting
        """
        with self.lock:
            # Check if we have the next expected packet
            if self.next_playout_seq in self.packet_buffer:
                packet = self.packet_buffer.pop(self.next_playout_seq)
                self.next_playout_seq += 1
                return packet
            
            # Check if we should wait or skip
            current_time = time.time()
            buffer_depth = len(self.packet_buffer)
            
            # If buffer is empty and we've waited enough, generate comfort noise
            if buffer_depth == 0:
                if self.should_generate_comfort_noise():
                    return self._generate_comfort_noise()
                return None
            
            # Check for missing packets (packet loss)
            if buffer_depth > 0:
                min_available_seq = min(self.packet_buffer.keys())
                
                # If we're missing packets but have future ones
                if min_available_seq > self.next_playout_seq:
                    gap = min_available_seq - self.next_playout_seq
                    
                    # Small gap: wait a bit more
                    if gap <= 2 and self.should_wait_for_packet():
                        return None
                    
                    # Large gap or waited too long: skip missing packets
                    self.packet_loss_count += gap
                    logger.debug(f"Skipping {gap} missing packets")
                    self.next_playout_seq = min_available_seq
                    
                    # Return the available packet
                    packet = self.packet_buffer.pop(self.next_playout_seq)
                    self.next_playout_seq += 1
                    return packet
            
            return None
    
    def should_wait_for_packet(self) -> bool:
        """Determine if we should wait for missing packet."""
        current_buffer_ms = len(self.packet_buffer) * 20  # Assuming 20ms chunks
        return current_buffer_ms > self.min_buffer_ms
    
    def should_generate_comfort_noise(self) -> bool:
        """Determine if we should generate comfort noise."""
        # Generate comfort noise if buffer has been empty for too long
        return len(self.packet_buffer) == 0 and self.late_packet_count > 5
    
    def _generate_comfort_noise(self) -> TelephonyAudioBuffer:
        """Generate comfort noise for missing packets."""
        samples = self.min_buffer_samples
        noise = np.random.normal(0, 0.001, samples).astype(np.float32)
        
        return TelephonyAudioBuffer(
            audio_data=noise,
            sample_rate=self.sample_rate,
            chunk_id=f"comfort_{self.next_playout_seq}",
            timestamp=time.time(),
            duration_ms=samples / self.sample_rate * 1000,
            sequence_number=self.next_playout_seq,
            is_complete=True
        )
    
    def adapt_buffer_size(self):
        """Adapt buffer size based on network conditions."""
        with self.lock:
            current_time = time.time()
            
            if current_time - self.last_adaptation_time < self.adaptation_interval:
                return
            
            # Calculate network metrics
            jitter_ms = self.jitter_estimator.get_jitter_ms()
            jitter_variance = self.jitter_estimator.get_jitter_variance()
            
            # Calculate target buffer depth
            base_depth_ms = self.target_buffer_ms
            jitter_compensation = jitter_ms * self.safety_factor
            
            # Adaptive formula with exponential smoothing
            target_depth_ms = base_depth_ms + jitter_compensation
            
            # Apply network stability factor
            if jitter_variance > 10:  # High variance = unstable network
                stability_factor = min(2.0, 1.0 + jitter_variance / 20)
                target_depth_ms *= stability_factor
            
            # Clamp to valid range
            target_depth_ms = max(self.min_buffer_ms, min(self.max_buffer_ms, target_depth_ms))
            
            # Apply adaptation rate for smooth transitions
            current_depth_ms = self.current_buffer_samples / self.sample_rate * 1000
            new_depth_ms = current_depth_ms + (target_depth_ms - current_depth_ms) * self.adaptation_rate
            
            # Update buffer size
            self.current_buffer_samples = int(new_depth_ms * self.sample_rate / 1000)
            self.playout_delay_ms = new_depth_ms
            
            self.last_adaptation_time = current_time
            
            logger.debug(f"Buffer adapted: {current_depth_ms:.1f}ms -> {new_depth_ms:.1f}ms "
                        f"(jitter={jitter_ms:.1f}ms, variance={jitter_variance:.1f})")
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get jitter buffer metrics."""
        with self.lock:
            return {
                'buffer_depth': len(self.packet_buffer),
                'playout_delay_ms': self.playout_delay_ms,
                'packet_loss_count': self.packet_loss_count,
                'out_of_order_count': self.out_of_order_count,
                'late_packet_count': self.late_packet_count,
                'jitter_ms': self.jitter_estimator.get_jitter_ms(),
                'jitter_variance': self.jitter_estimator.get_jitter_variance(),
                'next_seq': self.next_playout_seq,
                'max_seq_seen': self.max_seq_seen
            }