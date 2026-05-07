"""WebSocket manager for conversation history broadcasting."""

import asyncio
import json
import time
from typing import Dict, List, Set, Any, Optional
from fastapi import WebSocket, WebSocketDisconnect
from loguru import logger


class ConversationWebSocketManager:
    """Manages WebSocket connections for conversation history broadcasting."""
    
    def __init__(self):
        """Initialize WebSocket manager."""
        # Active connections by call_id
        self.connections: Dict[str, Set[WebSocket]] = {}
        # Connection metadata
        self.connection_metadata: Dict[WebSocket, Dict[str, Any]] = {}
        # Global connections (listening to all calls)
        self.global_connections: Set[WebSocket] = set()
        
        logger.info("ConversationWebSocketManager initialized")
    
    async def connect(self, websocket: WebSocket, call_id: Optional[str] = None):
        """Connect a WebSocket client."""
        await websocket.accept()
        
        # Store connection metadata
        self.connection_metadata[websocket] = {
            'call_id': call_id,
            'connected_at': time.time(),
            'last_ping': time.time()
        }
        
        if call_id:
            # Subscribe to specific call
            if call_id not in self.connections:
                self.connections[call_id] = set()
            self.connections[call_id].add(websocket)
            logger.info(f"WebSocket connected for call {call_id} (total connections: {len(self.connections[call_id])})")
        else:
            # Subscribe to all calls
            self.global_connections.add(websocket)
            logger.info(f"WebSocket connected globally (total global connections: {len(self.global_connections)})")
        
        # Send connection confirmation
        await self._send_to_websocket(websocket, {
            'type': 'connection_established',
            'call_id': call_id,
            'timestamp': time.time()
        })
    
    async def disconnect(self, websocket: WebSocket):
        """Disconnect a WebSocket client."""
        try:
            # Get connection metadata
            metadata = self.connection_metadata.get(websocket, {})
            call_id = metadata.get('call_id')
            
            # Remove from appropriate connection set
            if call_id and call_id in self.connections:
                self.connections[call_id].discard(websocket)
                if not self.connections[call_id]:
                    # Remove empty call_id entry
                    del self.connections[call_id]
                logger.info(f"WebSocket disconnected from call {call_id}")
            else:
                self.global_connections.discard(websocket)
                logger.info("Global WebSocket disconnected")
            
            # Clean up metadata
            self.connection_metadata.pop(websocket, None)
            
        except Exception as e:
            logger.error(f"Error during WebSocket disconnect: {e}")
    
    async def broadcast_conversation_update(self, call_id: str, message: Dict[str, Any]):
        """Broadcast conversation update to connected clients."""
        if not call_id:
            return
        
        # Prepare message
        update_message = {
            'type': 'conversation_update',
            'call_id': call_id,
            'data': message,
            'timestamp': time.time()
        }
        
        # Send to call-specific connections
        call_connections = self.connections.get(call_id, set())
        if call_connections:
            await self._broadcast_to_connections(call_connections, update_message)
            logger.debug(f"Broadcasted conversation update to {len(call_connections)} call-specific connections")
        
        # Send to global connections
        if self.global_connections:
            await self._broadcast_to_connections(self.global_connections, update_message)
            logger.debug(f"Broadcasted conversation update to {len(self.global_connections)} global connections")
    
    async def broadcast_conversation_history(self, call_id: str, history: List[Dict[str, Any]]):
        """Broadcast full conversation history to connected clients."""
        if not call_id:
            return
        
        # Prepare message
        history_message = {
            'type': 'conversation_history',
            'call_id': call_id,
            'data': {
                'history': history,
                'total_messages': len(history)
            },
            'timestamp': time.time()
        }
        
        # Send to call-specific connections
        call_connections = self.connections.get(call_id, set())
        if call_connections:
            await self._broadcast_to_connections(call_connections, history_message)
            logger.info(f"Broadcasted conversation history ({len(history)} messages) to {len(call_connections)} call-specific connections")
        
        # Send to global connections
        if self.global_connections:
            await self._broadcast_to_connections(self.global_connections, history_message)
            logger.info(f"Broadcasted conversation history ({len(history)} messages) to {len(self.global_connections)} global connections")
    
    async def broadcast_call_event(self, call_id: str, event: Dict[str, Any]):
        """Broadcast call-related events (call started, ended, etc.)."""
        # Prepare message
        event_message = {
            'type': 'call_event',
            'call_id': call_id,
            'data': event,
            'timestamp': time.time()
        }
        
        # Send to call-specific connections
        call_connections = self.connections.get(call_id, set())
        if call_connections:
            await self._broadcast_to_connections(call_connections, event_message)
        
        # Send to global connections
        if self.global_connections:
            await self._broadcast_to_connections(self.global_connections, event_message)
        
        logger.info(f"Broadcasted call event '{event.get('type')}' for call {call_id}")
    
    async def broadcast_audio_chunk(self, call_id: str, audio_data: bytes, direction: str = "inbound"):
        """Broadcast audio chunk to connected clients."""
        import base64
        
        # Prepare audio message
        audio_message = {
            'type': 'audio_chunk',
            'call_id': call_id,
            'data': {
                'audio': base64.b64encode(audio_data).decode('utf-8'),
                'direction': direction,  # 'inbound' or 'outbound'
                'timestamp': time.time()
            }
        }
        
        # Send to call-specific connections
        call_connections = self.connections.get(call_id, set())
        if call_connections:
            await self._broadcast_to_connections(call_connections, audio_message)
        
        # Send to global connections
        if self.global_connections:
            await self._broadcast_to_connections(self.global_connections, audio_message)

    async def handle_client_message(self, websocket: WebSocket, message: str):
        """Handle incoming messages from WebSocket clients."""
        try:
            data = json.loads(message)
            message_type = data.get('type')
            
            if message_type == 'ping':
                # Handle ping/pong
                metadata = self.connection_metadata.get(websocket, {})
                metadata['last_ping'] = time.time()
                await self._send_to_websocket(websocket, {
                    'type': 'pong',
                    'timestamp': time.time()
                })
            
            elif message_type == 'get_history':
                # Request conversation history for a specific call
                call_id = data.get('call_id')
                if call_id:
                    await self._send_history_if_available(websocket, call_id)
            
            elif message_type == 'get_status':
                # Send connection status
                metadata = self.connection_metadata.get(websocket, {})
                await self._send_to_websocket(websocket, {
                    'type': 'status',
                    'data': {
                        'call_id': metadata.get('call_id'),
                        'connected_at': metadata.get('connected_at'),
                        'last_ping': metadata.get('last_ping')
                    },
                    'timestamp': time.time()
                })
            
            else:
                logger.warning(f"Unknown WebSocket message type: {message_type}")
        
        except json.JSONDecodeError:
            logger.warning(f"Invalid JSON received from WebSocket: {message}")
        except Exception as e:
            logger.error(f"Error handling WebSocket message: {e}")
    
    async def _broadcast_to_connections(self, connections: Set[WebSocket], message: Dict[str, Any]):
        """Broadcast message to a set of WebSocket connections."""
        if not connections:
            return
        
        # Create tasks for concurrent sending
        tasks = []
        for websocket in connections.copy():  # Use copy to avoid modification during iteration
            tasks.append(self._send_to_websocket(websocket, message))
        
        # Send concurrently and handle any failures
        if tasks:
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            # Handle any connection failures
            failed_connections = []
            for i, result in enumerate(results):
                if isinstance(result, Exception):
                    websocket = list(connections)[i]
                    failed_connections.append(websocket)
                    logger.warning(f"Failed to send to WebSocket: {result}")
            
            # Clean up failed connections
            for websocket in failed_connections:
                await self.disconnect(websocket)
    
    async def _send_to_websocket(self, websocket: WebSocket, message: Dict[str, Any]):
        """Send message to a single WebSocket connection."""
        try:
            await websocket.send_json(message)
        except WebSocketDisconnect:
            # Connection closed by client
            await self.disconnect(websocket)
        except Exception as e:
            # Other connection errors
            logger.warning(f"WebSocket send error: {e}")
            await self.disconnect(websocket)
            raise
    
    async def _send_history_if_available(self, websocket: WebSocket, call_id: str):
        """Send conversation history if available from current call session."""
        try:
            # Try to get history from current call session
            from app.core import state
            
            call_manager = state.get_call_manager()
            if call_manager and call_manager.has_active_call():
                current_session = call_manager.current_session
                if current_session.call_id == call_id:
                    # Send current conversation history
                    await self._send_to_websocket(websocket, {
                        'type': 'conversation_history',
                        'call_id': call_id,
                        'data': {
                            'history': current_session.conversation_history,
                            'total_messages': len(current_session.conversation_history)
                        },
                        'timestamp': time.time()
                    })
                    return
            
            # No active call or different call_id
            await self._send_to_websocket(websocket, {
                'type': 'conversation_history',
                'call_id': call_id,
                'data': {
                    'history': [],
                    'total_messages': 0,
                    'error': 'No active call or call not found'
                },
                'timestamp': time.time()
            })
            
        except Exception as e:
            logger.error(f"Error sending conversation history: {e}")
            await self._send_to_websocket(websocket, {
                'type': 'error',
                'data': {
                    'message': 'Failed to retrieve conversation history',
                    'error': str(e)
                },
                'timestamp': time.time()
            })
    
    def get_connection_stats(self) -> Dict[str, Any]:
        """Get statistics about current connections."""
        total_call_connections = sum(len(connections) for connections in self.connections.values())
        
        return {
            'total_connections': total_call_connections + len(self.global_connections),
            'call_specific_connections': total_call_connections,
            'global_connections': len(self.global_connections),
            'active_calls': list(self.connections.keys()),
            'connections_by_call': {
                call_id: len(connections) 
                for call_id, connections in self.connections.items()
            }
        }


# Global instance
conversation_websocket_manager = ConversationWebSocketManager()