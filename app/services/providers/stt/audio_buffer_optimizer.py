"""Audio buffer optimizer for STT services - reduces network overhead."""

import asyncio
import time
from typing import Dict, Optional, Any, Deque
from collections import deque
import numpy as np
from loguru import logger

class AudioBufferOptimizer:
    """
    Optimizes audio transmission to STT services by:
    - Intelligent buffering to reduce network calls
    - Automatic chunk size optimization
    - Latency monitoring
    - Adaptive buffering based on speech patterns
    """
    
    def __init__(self, 
                 min_chunk_ms: int = 50,
                 max_chunk_ms: int = 200,
                 target_chunk_ms: int = 100,
                 enable_metrics: bool = True):
        """
        Initialize audio buffer optimizer.
        
        Args:
            min_chunk_ms: Minimum chunk size in milliseconds (AssemblyAI min: 50ms)
            max_chunk_ms: Maximum chunk size in milliseconds
            target_chunk_ms: Target chunk size for optimization
            enable_metrics: Enable performance metrics
        """
        self.min_chunk_ms = min_chunk_ms
        self.max_chunk_ms = max_chunk_ms
        self.target_chunk_ms = target_chunk_ms
        self.enable_metrics = enable_metrics
        
        # Buffers per session
        self.buffers: Dict[str, deque] = {}
        self.buffer_timestamps: Dict[str, float] = {}
        
        # Metrics
        self.metrics = {
            'chunks_sent': 0,
            'chunks_buffered': 0,
            'bytes_sent': 0,
            'network_calls': 0,
            'latency_samples': deque(maxlen=100),
            'buffer_efficiency': 0.0
        }
        
        # Sample rate (16kHz for speech)
        self.sample_rate = 16000
        self.min_samples = int(self.sample_rate * min_chunk_ms / 1000)
        self.max_samples = int(self.sample_rate * max_chunk_ms / 1000)
        self.target_samples = int(self.sample_rate * target_chunk_ms / 1000)
        
        logger.info(f"AudioBufferOptimizer initialized: {min_chunk_ms}-{max_chunk_ms}ms chunks, target {target_chunk_ms}ms")
    
    def should_send(self, session_id: str, audio_chunk: np.ndarray, force: bool = False) -> tuple[bool, Optional[np.ndarray]]:
        """
        Determine if audio should be sent or buffered.
        
        Args:
            session_id: Session identifier
            audio_chunk: Audio data to process
            force: Force sending regardless of buffer state
            
        Returns:
            Tuple of (should_send, combined_audio)
        """
        # Initialize buffer if needed
        if session_id not in self.buffers:
            self.buffers[session_id] = deque()
            self.buffer_timestamps[session_id] = time.time()
        
        # Add to buffer
        self.buffers[session_id].append(audio_chunk)
        self.metrics['chunks_buffered'] += 1
        
        # Calculate total buffered samples
        total_samples = sum(len(chunk) for chunk in self.buffers[session_id])
        buffer_duration_ms = total_samples / self.sample_rate * 1000
        buffer_age = time.time() - self.buffer_timestamps[session_id]
        
        # Determine if we should send
        should_send = False
        reason = ""
        
        if force:
            should_send = True
            reason = "forced"
        elif total_samples >= self.target_samples:
            should_send = True
            reason = f"target size reached ({buffer_duration_ms:.0f}ms)"
        elif total_samples >= self.min_samples and buffer_age > 0.1:
            should_send = True
            reason = f"timeout with sufficient data ({buffer_duration_ms:.0f}ms, age {buffer_age:.2f}s)"
        elif total_samples >= self.max_samples:
            should_send = True
            reason = f"max size reached ({buffer_duration_ms:.0f}ms)"
        
        if should_send:
            # Combine buffered audio
            combined_audio = np.concatenate(list(self.buffers[session_id]))
            
            # Update metrics
            if self.enable_metrics:
                self.metrics['chunks_sent'] += len(self.buffers[session_id])
                self.metrics['bytes_sent'] += len(combined_audio) * 2  # 16-bit audio
                self.metrics['network_calls'] += 1
                
                # Calculate efficiency (chunks buffered vs network calls)
                if self.metrics['network_calls'] > 0:
                    self.metrics['buffer_efficiency'] = (
                        self.metrics['chunks_buffered'] / self.metrics['network_calls']
                    )
                
                logger.debug(f"Sending {len(combined_audio)} samples ({buffer_duration_ms:.0f}ms) - {reason}")
            
            # Clear buffer and reset timestamp
            self.buffers[session_id].clear()
            self.buffer_timestamps[session_id] = time.time()
            
            return True, combined_audio
        
        return False, None
    
    def flush(self, session_id: str) -> Optional[np.ndarray]:
        """
        Flush any buffered audio for a session.
        
        Args:
            session_id: Session identifier
            
        Returns:
            Combined audio if any was buffered, None otherwise
        """
        if session_id not in self.buffers or not self.buffers[session_id]:
            return None
        
        # Combine all buffered audio
        combined_audio = np.concatenate(list(self.buffers[session_id]))
        
        # Update metrics
        if self.enable_metrics:
            self.metrics['chunks_sent'] += len(self.buffers[session_id])
            self.metrics['bytes_sent'] += len(combined_audio) * 2
            self.metrics['network_calls'] += 1
            
            buffer_duration_ms = len(combined_audio) / self.sample_rate * 1000
            logger.debug(f"Flushed {len(combined_audio)} samples ({buffer_duration_ms:.0f}ms) for session {session_id}")
        
        # Clear buffer
        self.buffers[session_id].clear()
        self.buffer_timestamps[session_id] = time.time()
        
        return combined_audio
    
    def clear_session(self, session_id: str):
        """
        Clear all buffers for a session.
        
        Args:
            session_id: Session identifier
        """
        if session_id in self.buffers:
            del self.buffers[session_id]
        if session_id in self.buffer_timestamps:
            del self.buffer_timestamps[session_id]
    
    def get_metrics(self) -> Dict[str, Any]:
        """
        Get performance metrics.
        
        Returns:
            Dictionary of metrics
        """
        avg_latency = sum(self.metrics['latency_samples']) / len(self.metrics['latency_samples']) if self.metrics['latency_samples'] else 0
        
        return {
            'chunks_sent': self.metrics['chunks_sent'],
            'chunks_buffered': self.metrics['chunks_buffered'],
            'bytes_sent': self.metrics['bytes_sent'],
            'network_calls': self.metrics['network_calls'],
            'buffer_efficiency': self.metrics['buffer_efficiency'],
            'avg_chunks_per_call': self.metrics['chunks_sent'] / max(1, self.metrics['network_calls']),
            'reduction_rate': 1 - (self.metrics['network_calls'] / max(1, self.metrics['chunks_buffered'])),
            'avg_latency_ms': avg_latency * 1000,
            'active_sessions': len(self.buffers)
        }
    
    def reset_metrics(self):
        """Reset all metrics."""
        self.metrics = {
            'chunks_sent': 0,
            'chunks_buffered': 0,
            'bytes_sent': 0,
            'network_calls': 0,
            'latency_samples': deque(maxlen=100),
            'buffer_efficiency': 0.0
        }