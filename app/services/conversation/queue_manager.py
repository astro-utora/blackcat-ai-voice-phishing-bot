"""
Enhanced Queue Manager for Conversation Pipeline
Handles request ordering, cancellation, and prevents stale responses
"""

import asyncio
import time
from typing import Dict, Any, Optional, Set
from dataclasses import dataclass, field
from loguru import logger
import uuid


@dataclass
class ConversationRequest:
    """Represents a request in the conversation pipeline."""
    request_id: str
    sequence_num: int
    session_id: str
    timestamp: float
    data: Any
    cancelled: bool = False
    priority: int = 0  # Higher priority = processed first
    
    def __lt__(self, other):
        """For priority queue comparison."""
        # Higher priority first, then older sequence numbers
        if self.priority != other.priority:
            return self.priority > other.priority
        return self.sequence_num < other.sequence_num


class ConversationQueueManager:
    """
    Manages conversation request queues with proper ordering and cancellation.
    Ensures responses are delivered in the correct order and stale requests are cancelled.
    """
    
    def __init__(self, max_queue_size: int = 100, stale_timeout: float = 5.0):
        """
        Initialize the queue manager.
        
        Args:
            max_queue_size: Maximum number of items in queue
            stale_timeout: Time in seconds before a request is considered stale
        """
        self.max_queue_size = max_queue_size
        self.stale_timeout = stale_timeout
        
        # Session-specific data
        self.session_sequences: Dict[str, int] = {}  # Track sequence numbers per session
        self.active_requests: Dict[str, ConversationRequest] = {}  # Active requests by ID
        self.session_latest: Dict[str, int] = {}  # Latest sequence number per session
        self.cancelled_requests: Set[str] = set()  # Track cancelled request IDs
        
        # Locks for thread safety
        self.sequence_lock = asyncio.Lock()
        self.request_lock = asyncio.Lock()
        
        # Queue for processing
        self.request_queue: asyncio.Queue = asyncio.Queue(maxsize=max_queue_size)
        
        # Monitor task
        self.monitor_task: Optional[asyncio.Task] = None
        self.running = False
        
    async def start(self):
        """Start the queue manager."""
        self.running = True
        self.monitor_task = asyncio.create_task(self._monitor_stale_requests())
        logger.info("ConversationQueueManager started")
        
    async def stop(self):
        """Stop the queue manager."""
        self.running = False
        if self.monitor_task:
            self.monitor_task.cancel()
            try:
                await self.monitor_task
            except asyncio.CancelledError:
                pass
        
        # Clear all queues
        while not self.request_queue.empty():
            try:
                self.request_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
                
        logger.info("ConversationQueueManager stopped")
        
    async def create_request(
        self,
        session_id: str,
        data: Any,
        priority: int = 0
    ) -> ConversationRequest:
        """
        Create a new conversation request with proper sequencing.
        
        Args:
            session_id: Session identifier
            data: Request data
            priority: Request priority (higher = more urgent)
            
        Returns:
            ConversationRequest object
        """
        async with self.sequence_lock:
            # Get next sequence number for session
            if session_id not in self.session_sequences:
                self.session_sequences[session_id] = 0
            
            sequence_num = self.session_sequences[session_id]
            self.session_sequences[session_id] += 1
            
            # Update latest sequence for session
            self.session_latest[session_id] = sequence_num
            
        request = ConversationRequest(
            request_id=str(uuid.uuid4()),
            sequence_num=sequence_num,
            session_id=session_id,
            timestamp=time.time(),
            data=data,
            priority=priority
        )
        
        async with self.request_lock:
            self.active_requests[request.request_id] = request
            
        logger.debug(f"Created request {request.request_id} for session {session_id} with seq {sequence_num}")
        return request
        
    async def queue_request(self, request: ConversationRequest) -> bool:
        """
        Queue a request for processing.
        
        Args:
            request: Request to queue
            
        Returns:
            True if queued successfully, False if queue is full or request is stale
        """
        # Check if request is already cancelled or stale
        if request.cancelled or request.request_id in self.cancelled_requests:
            logger.debug(f"Skipping cancelled request {request.request_id}")
            return False
            
        # Check if request is stale (newer request exists for session)
        if request.sequence_num < self.session_latest.get(request.session_id, 0):
            logger.debug(f"Skipping stale request {request.request_id} (seq {request.sequence_num})")
            await self.cancel_request(request.request_id)
            return False
            
        try:
            # Add to queue with timeout
            await asyncio.wait_for(
                self.request_queue.put(request),
                timeout=1.0
            )
            logger.debug(f"Queued request {request.request_id}, queue size: {self.request_queue.qsize()}")
            return True
        except asyncio.TimeoutError:
            logger.warning(f"Queue full, dropping request {request.request_id}")
            return False
        except Exception as e:
            logger.error(f"Error queuing request: {e}")
            return False
            
    async def get_next_request(self, timeout: Optional[float] = None) -> Optional[ConversationRequest]:
        """
        Get the next request to process.
        
        Args:
            timeout: Maximum time to wait for a request
            
        Returns:
            Next request to process, or None if timeout or no valid requests
        """
        try:
            if timeout:
                request = await asyncio.wait_for(
                    self.request_queue.get(),
                    timeout=timeout
                )
            else:
                request = await self.request_queue.get()
                
            # Check if request is still valid
            if request.cancelled or request.request_id in self.cancelled_requests:
                logger.debug(f"Skipping cancelled request {request.request_id}")
                return await self.get_next_request(timeout=0.01)  # Try next immediately
                
            # Check if request is stale
            if request.sequence_num < self.session_latest.get(request.session_id, 0):
                logger.debug(f"Skipping stale request {request.request_id}")
                await self.cancel_request(request.request_id)
                return await self.get_next_request(timeout=0.01)  # Try next immediately
                
            return request
            
        except asyncio.TimeoutError:
            return None
        except Exception as e:
            logger.error(f"Error getting next request: {e}")
            return None
            
    async def cancel_request(self, request_id: str):
        """
        Cancel a specific request.
        
        Args:
            request_id: ID of request to cancel
        """
        async with self.request_lock:
            if request_id in self.active_requests:
                self.active_requests[request_id].cancelled = True
                self.cancelled_requests.add(request_id)
                logger.debug(f"Cancelled request {request_id}")
                
    async def cancel_session_requests(self, session_id: str, keep_latest: bool = True):
        """
        Cancel all requests for a session.
        
        Args:
            session_id: Session to cancel requests for
            keep_latest: If True, keep the most recent request
        """
        async with self.request_lock:
            latest_seq = -1
            latest_request_id = None
            
            # Find all requests for session
            for request_id, request in self.active_requests.items():
                if request.session_id == session_id:
                    if keep_latest and request.sequence_num > latest_seq:
                        latest_seq = request.sequence_num
                        latest_request_id = request_id
                    else:
                        request.cancelled = True
                        self.cancelled_requests.add(request_id)
                        
            # Don't cancel the latest request if keep_latest is True
            if keep_latest and latest_request_id and latest_request_id in self.cancelled_requests:
                self.cancelled_requests.remove(latest_request_id)
                self.active_requests[latest_request_id].cancelled = False
                
        logger.info(f"Cancelled requests for session {session_id} (keep_latest={keep_latest})")
        
    async def clear_session_queue(self, session_id: str):
        """
        Clear all queued requests for a session (for new user input).
        
        Args:
            session_id: Session to clear queue for
        """
        # Cancel existing requests
        await self.cancel_session_requests(session_id, keep_latest=False)
        
        # Reset sequence counter for fresh start
        async with self.sequence_lock:
            if session_id in self.session_sequences:
                # Keep sequence number but mark old ones as invalid
                self.session_latest[session_id] = self.session_sequences[session_id]
                
        logger.info(f"Cleared queue for session {session_id}")
        
    async def _monitor_stale_requests(self):
        """Monitor and clean up stale requests."""
        while self.running:
            try:
                await asyncio.sleep(1.0)  # Check every second
                
                current_time = time.time()
                stale_requests = []
                
                async with self.request_lock:
                    for request_id, request in self.active_requests.items():
                        # Check if request is stale
                        if current_time - request.timestamp > self.stale_timeout:
                            stale_requests.append(request_id)
                            
                # Cancel stale requests
                for request_id in stale_requests:
                    await self.cancel_request(request_id)
                    logger.debug(f"Cancelled stale request {request_id}")
                    
                # Clean up completed/cancelled requests
                async with self.request_lock:
                    completed = [
                        rid for rid, req in self.active_requests.items()
                        if req.cancelled or current_time - req.timestamp > self.stale_timeout * 2
                    ]
                    for rid in completed:
                        del self.active_requests[rid]
                        
                # Clean up old cancelled request IDs
                if len(self.cancelled_requests) > 1000:
                    # Keep only recent 500 cancelled IDs
                    self.cancelled_requests = set(list(self.cancelled_requests)[-500:])
                    
            except Exception as e:
                logger.error(f"Error in stale request monitor: {e}")
                await asyncio.sleep(1.0)
                
    def get_status(self) -> Dict[str, Any]:
        """Get queue manager status."""
        return {
            'running': self.running,
            'queue_size': self.request_queue.qsize(),
            'active_requests': len(self.active_requests),
            'cancelled_requests': len(self.cancelled_requests),
            'active_sessions': len(self.session_sequences),
            'max_queue_size': self.max_queue_size,
            'stale_timeout': self.stale_timeout
        }


# Global instance for easy access
conversation_queue_manager = ConversationQueueManager()