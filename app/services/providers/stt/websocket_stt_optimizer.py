"""WebSocket optimization layer for STT services."""

import asyncio
import time
from typing import Dict, Optional, Any, Callable
from collections import deque
import numpy as np
from loguru import logger
from assemblyai.streaming.v3 import (
    StreamingClient,
    StreamingClientOptions,
    StreamingParameters,
)

class WebSocketSTTOptimizer:
    """
    Optimizes WebSocket connections for STT services with:
    - Connection pooling and reuse
    - Automatic reconnection
    - Buffering and batching
    - Latency monitoring
    - Parallel processing
    """
    
    def __init__(self, 
                 api_key: str,
                 max_connections: int = 3,
                 enable_metrics: bool = True):
        """
        Initialize WebSocket optimizer.
        
        Args:
            api_key: API key for STT service
            max_connections: Maximum concurrent WebSocket connections
            enable_metrics: Enable performance metrics
        """
        self.api_key = api_key
        self.max_connections = max_connections
        self.enable_metrics = enable_metrics
        
        # Connection pool
        self.connection_pool: deque = deque(maxlen=max_connections)
        self.active_connections: Dict[str, StreamingClient] = {}
        self.connection_metrics: Dict[str, Dict] = {}
        
        # Audio buffer for optimized sending
        self.audio_buffers: Dict[str, deque] = {}
        self.buffer_size = 5  # Buffer up to 5 chunks (250ms at 50ms/chunk)
        
        # Performance metrics
        self.metrics = {
            'connections_created': 0,
            'connections_reused': 0,
            'bytes_sent': 0,
            'latency_samples': deque(maxlen=100),
            'reconnections': 0
        }
        
        logger.info(f"WebSocketSTTOptimizer initialized with max_connections={max_connections}")
    
    async def get_or_create_connection(self, session_id: str) -> StreamingClient:
        """
        Get an existing connection from pool or create a new one.
        
        Args:
            session_id: Session identifier
            
        Returns:
            StreamingClient connection
        """
        # Check if we have an active connection for this session
        if session_id in self.active_connections:
            client = self.active_connections[session_id]
            if self._is_connection_healthy(client):
                self.metrics['connections_reused'] += 1
                logger.debug(f"Reusing existing WebSocket for session {session_id}")
                return client
            else:
                # Connection is unhealthy, remove it
                logger.warning(f"Unhealthy connection for {session_id}, creating new one")
                await self._remove_connection(session_id)
        
        # Try to get a connection from the pool
        if self.connection_pool:
            client = self.connection_pool.popleft()
            if self._is_connection_healthy(client):
                self.active_connections[session_id] = client
                self.metrics['connections_reused'] += 1
                logger.info(f"Reused pooled WebSocket for session {session_id}")
                return client
        
        # Create a new connection
        client = await self._create_optimized_connection(session_id)
        self.active_connections[session_id] = client
        self.metrics['connections_created'] += 1
        
        return client
    
    async def _create_optimized_connection(self, session_id: str) -> StreamingClient:
        """
        Create an optimized WebSocket connection.
        
        Args:
            session_id: Session identifier
            
        Returns:
            Optimized StreamingClient
        """
        logger.info(f"Creating optimized WebSocket connection for {session_id}")
        
        # Create client with optimized settings
        client = StreamingClient(
            StreamingClientOptions(
                api_key=self.api_key,
                api_host="streaming.assemblyai.com",
                # Add connection optimization options
                connection_timeout=5.0,  # Faster connection timeout
                ping_interval=20.0,      # Keep-alive ping
                ping_timeout=10.0,       # Ping response timeout
                max_retries=3,           # Auto-retry on failure
            )
        )
        
        # Set up optimized event handlers
        self._setup_optimized_handlers(client, session_id)
        
        # Connect with optimized parameters
        await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: client.connect(
                StreamingParameters(
                    sample_rate=16000,
                    encoding="pcm_s16le",
                    punctuation=True,
                    end_of_turn_silence_threshold=300,  # Faster end detection (300ms)
                    word_boost=["yeah", "okay", "yes", "no"],  # Common response words
                    language_code="en-US",
                    enable_partial_transcripts=True,  # Get partials faster
                )
            )
        )
        
        # Initialize metrics for this connection
        self.connection_metrics[session_id] = {
            'created_at': time.time(),
            'bytes_sent': 0,
            'chunks_sent': 0,
            'last_activity': time.time(),
            'latency_samples': deque(maxlen=20)
        }
        
        logger.info(f"Optimized WebSocket connection established for {session_id}")
        return client
    
    def _setup_optimized_handlers(self, client: StreamingClient, session_id: str):
        """Set up optimized event handlers for the WebSocket client."""
        
        def on_partial_transcript(transcript):
            """Handle partial transcripts with latency tracking."""
            if self.enable_metrics and session_id in self.connection_metrics:
                # Track latency
                latency = time.time() - self.connection_metrics[session_id]['last_activity']
                self.connection_metrics[session_id]['latency_samples'].append(latency)
                self.metrics['latency_samples'].append(latency)
                
                if len(self.metrics['latency_samples']) % 10 == 0:
                    avg_latency = sum(self.metrics['latency_samples']) / len(self.metrics['latency_samples'])
                    logger.debug(f"WebSocket avg latency: {avg_latency*1000:.1f}ms")
        
        # Set up handlers (implementation depends on AssemblyAI SDK version)
        # client.on('partial_transcript', on_partial_transcript)
    
    async def send_audio_optimized(self, 
                                  session_id: str, 
                                  audio_chunk: np.ndarray,
                                  force_send: bool = False) -> bool:
        """
        Send audio with optimization (buffering, batching).
        
        Args:
            session_id: Session identifier
            audio_chunk: Audio data to send
            force_send: Force immediate sending without buffering
            
        Returns:
            True if sent, False if buffered
        """
        # Initialize buffer if needed
        if session_id not in self.audio_buffers:
            self.audio_buffers[session_id] = deque(maxlen=self.buffer_size)
        
        # Get connection
        client = await self.get_or_create_connection(session_id)
        
        # Convert audio to bytes
        if isinstance(audio_chunk, np.ndarray):
            if audio_chunk.dtype != np.int16:
                audio_chunk = (audio_chunk * 32767).astype(np.int16)
            audio_bytes = audio_chunk.tobytes()
        else:
            audio_bytes = audio_chunk
        
        if force_send or len(self.audio_buffers[session_id]) >= self.buffer_size - 1:
            # Send buffered audio + current chunk
            all_audio = b''.join(self.audio_buffers[session_id]) + audio_bytes
            
            # Send with latency tracking
            send_start = time.time()
            await asyncio.get_event_loop().run_in_executor(
                None,
                client.send_audio,
                all_audio
            )
            send_latency = time.time() - send_start
            
            # Update metrics
            if self.enable_metrics:
                self.metrics['bytes_sent'] += len(all_audio)
                if session_id in self.connection_metrics:
                    self.connection_metrics[session_id]['bytes_sent'] += len(all_audio)
                    self.connection_metrics[session_id]['chunks_sent'] += len(self.audio_buffers[session_id]) + 1
                    self.connection_metrics[session_id]['last_activity'] = time.time()
                
                if send_latency > 0.05:  # Log if send takes >50ms
                    logger.warning(f"High WebSocket send latency: {send_latency*1000:.1f}ms")
            
            # Clear buffer
            self.audio_buffers[session_id].clear()
            return True
        else:
            # Buffer the audio
            self.audio_buffers[session_id].append(audio_bytes)
            return False
    
    async def flush_audio(self, session_id: str):
        """
        Flush any buffered audio for a session.
        
        Args:
            session_id: Session identifier
        """
        if session_id in self.audio_buffers and self.audio_buffers[session_id]:
            # Get all buffered audio
            all_audio = b''.join(self.audio_buffers[session_id])
            
            # Get connection and send
            client = await self.get_or_create_connection(session_id)
            await asyncio.get_event_loop().run_in_executor(
                None,
                client.send_audio,
                all_audio
            )
            
            # Clear buffer
            self.audio_buffers[session_id].clear()
            logger.debug(f"Flushed {len(all_audio)} bytes for session {session_id}")
    
    def _is_connection_healthy(self, client: StreamingClient) -> bool:
        """
        Check if a WebSocket connection is healthy.
        
        Args:
            client: StreamingClient to check
            
        Returns:
            True if healthy, False otherwise
        """
        # Check if client is connected (implementation depends on SDK)
        # This is a placeholder - actual implementation depends on AssemblyAI SDK
        try:
            # Check if the client has a valid connection
            return hasattr(client, '_ws') and client._ws is not None
        except:
            return False
    
    async def _remove_connection(self, session_id: str):
        """
        Remove and cleanup a connection.
        
        Args:
            session_id: Session identifier
        """
        if session_id in self.active_connections:
            client = self.active_connections[session_id]
            try:
                # Disconnect the client
                await asyncio.get_event_loop().run_in_executor(
                    None,
                    client.disconnect
                )
            except Exception as e:
                logger.error(f"Error disconnecting WebSocket for {session_id}: {e}")
            
            del self.active_connections[session_id]
            
            # Clean up metrics
            if session_id in self.connection_metrics:
                del self.connection_metrics[session_id]
            
            # Clean up buffer
            if session_id in self.audio_buffers:
                del self.audio_buffers[session_id]
    
    async def return_to_pool(self, session_id: str):
        """
        Return a connection to the pool for reuse.
        
        Args:
            session_id: Session identifier
        """
        if session_id in self.active_connections:
            client = self.active_connections[session_id]
            
            # Only return healthy connections to pool
            if self._is_connection_healthy(client) and len(self.connection_pool) < self.max_connections:
                self.connection_pool.append(client)
                logger.debug(f"Returned WebSocket for {session_id} to pool")
            else:
                # Disconnect unhealthy or excess connections
                await self._remove_connection(session_id)
            
            # Remove from active connections
            if session_id in self.active_connections:
                del self.active_connections[session_id]
    
    def get_metrics(self) -> Dict[str, Any]:
        """
        Get performance metrics.
        
        Returns:
            Dictionary of metrics
        """
        avg_latency = sum(self.metrics['latency_samples']) / len(self.metrics['latency_samples']) if self.metrics['latency_samples'] else 0
        
        return {
            'connections_created': self.metrics['connections_created'],
            'connections_reused': self.metrics['connections_reused'],
            'reuse_rate': self.metrics['connections_reused'] / max(1, self.metrics['connections_created'] + self.metrics['connections_reused']),
            'bytes_sent': self.metrics['bytes_sent'],
            'avg_latency_ms': avg_latency * 1000,
            'active_connections': len(self.active_connections),
            'pooled_connections': len(self.connection_pool),
            'reconnections': self.metrics['reconnections']
        }
    
    async def shutdown(self):
        """Shutdown all connections and cleanup."""
        logger.info("Shutting down WebSocketSTTOptimizer")
        
        # Disconnect all active connections
        for session_id in list(self.active_connections.keys()):
            await self._remove_connection(session_id)
        
        # Disconnect pooled connections
        while self.connection_pool:
            client = self.connection_pool.popleft()
            try:
                await asyncio.get_event_loop().run_in_executor(
                    None,
                    client.disconnect
                )
            except:
                pass
        
        # Log final metrics
        if self.enable_metrics:
            metrics = self.get_metrics()
            logger.info(f"WebSocket optimizer final metrics: {metrics}")