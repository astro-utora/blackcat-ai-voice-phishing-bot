# WebSocket API Documentation for Conversation History

This document describes the WebSocket API for real-time conversation history updates in the AI Voice Agent system.

## Overview

The system provides WebSocket endpoints that allow JavaScript/TypeScript frontends to receive real-time updates about conversation history, including both user messages (from speech-to-text) and bot responses (from AI assistant).

## WebSocket Endpoints

### 1. Global Conversation Updates
```
ws://localhost:8000/ws/conversation
```
- Receives conversation updates from **all active calls**
- Best for admin dashboards or monitoring interfaces

### 2. Call-Specific Conversation Updates  
```
ws://localhost:8000/ws/conversation/{call_id}
```
- Receives conversation updates only for the specified `call_id`
- Best for call-specific interfaces or customer dashboards

## Message Types

### Connection Established
Sent immediately after WebSocket connection is established.

```json
{
  "type": "connection_established",
  "call_id": "optional_call_id_or_null",
  "timestamp": 1642547890.123
}
```

### Conversation Update
Sent whenever a new message (user or assistant) is added to the conversation history.

```json
{
  "type": "conversation_update",
  "call_id": "call_12345",
  "data": {
    "role": "user", // or "assistant"
    "content": "Hello, how are you today?",
    "timestamp": 1642547890.123
  },
  "timestamp": 1642547890.125
}
```

### Conversation History
Sent when full conversation history is requested or when a call starts.

```json
{
  "type": "conversation_history", 
  "call_id": "call_12345",
  "data": {
    "history": [
      {
        "role": "user",
        "content": "Hello, how are you today?", 
        "timestamp": 1642547890.123
      },
      {
        "role": "assistant",
        "content": "I'm doing well, thank you for asking!",
        "timestamp": 1642547892.456
      }
    ],
    "total_messages": 2
  },
  "timestamp": 1642547895.789
}
```

### Call Events
Sent when call-related events occur (call started, ended, etc.).

```json
{
  "type": "call_event",
  "call_id": "call_12345", 
  "data": {
    "type": "call_started", // or "call_ended"
    "phone_number": "+1234567890",
    "persona_id": "friendly_assistant",
    "pretext_id": "customer_support",
    "timestamp": 1642547890.123
  },
  "timestamp": 1642547890.125
}
```

For `call_ended` events:
```json
{
  "type": "call_event",
  "call_id": "call_12345",
  "data": {
    "type": "call_ended",
    "duration": 245.67, // seconds
    "total_messages": 12,
    "timestamp": 1642548135.789
  },
  "timestamp": 1642548135.791
}
```

### Error Messages
Sent when errors occur during processing.

```json
{
  "type": "error",
  "data": {
    "message": "Failed to retrieve conversation history",
    "error": "No active call found"
  },
  "timestamp": 1642547890.123
}
```

## Client Messages

### Ping/Pong
Keep the connection alive and check latency.

**Send:**
```json
{
  "type": "ping"
}
```

**Receive:**
```json
{
  "type": "pong",
  "timestamp": 1642547890.123
}
```

### Request Conversation History
Request the full conversation history for a specific call.

**Send:**
```json
{
  "type": "get_history",
  "call_id": "call_12345"
}
```

**Receive:** `conversation_history` message (see above)

### Request Connection Status
Get information about the current WebSocket connection.

**Send:**
```json
{
  "type": "get_status"
}
```

**Receive:**
```json
{
  "type": "status",
  "data": {
    "call_id": "call_12345_or_null",
    "connected_at": 1642547890.123,
    "last_ping": 1642547950.456
  },
  "timestamp": 1642547955.789
}
```

## JavaScript/TypeScript Example

### Basic Connection and Message Handling

```typescript
interface ConversationMessage {
  role: 'user' | 'assistant';
  content: string;
  timestamp: number;
}

interface WebSocketMessage {
  type: string;
  call_id?: string;
  data?: any;
  timestamp: number;
}

class ConversationWebSocket {
  private ws: WebSocket;
  private callId?: string;
  
  constructor(callId?: string) {
    this.callId = callId;
    const endpoint = callId 
      ? `ws://localhost:8000/ws/conversation/${callId}`
      : 'ws://localhost:8000/ws/conversation';
    
    this.ws = new WebSocket(endpoint);
    this.setupEventHandlers();
  }
  
  private setupEventHandlers() {
    this.ws.onopen = () => {
      console.log('WebSocket connected');
      this.startPingInterval();
    };
    
    this.ws.onmessage = (event) => {
      const message: WebSocketMessage = JSON.parse(event.data);
      this.handleMessage(message);
    };
    
    this.ws.onclose = () => {
      console.log('WebSocket disconnected');
    };
    
    this.ws.onerror = (error) => {
      console.error('WebSocket error:', error);
    };
  }
  
  private handleMessage(message: WebSocketMessage) {
    switch (message.type) {
      case 'connection_established':
        console.log('Connection established for call:', message.call_id);
        break;
        
      case 'conversation_update':
        console.log('New message:', message.data);
        this.onConversationUpdate(message.data);
        break;
        
      case 'conversation_history':
        console.log('Conversation history:', message.data);
        this.onConversationHistory(message.data.history);
        break;
        
      case 'call_event':
        console.log('Call event:', message.data);
        this.onCallEvent(message.data);
        break;
        
      case 'pong':
        console.log('Received pong');
        break;
        
      case 'error':
        console.error('WebSocket error:', message.data);
        break;
    }
  }
  
  // Override these methods in your implementation
  protected onConversationUpdate(message: ConversationMessage) {
    // Handle new conversation message
  }
  
  protected onConversationHistory(history: ConversationMessage[]) {
    // Handle full conversation history
  }
  
  protected onCallEvent(event: any) {
    // Handle call events (started, ended, etc.)
  }
  
  // Send a ping message
  ping() {
    this.send({ type: 'ping' });
  }
  
  // Request conversation history
  requestHistory(callId: string) {
    this.send({ type: 'get_history', call_id: callId });
  }
  
  // Request connection status
  requestStatus() {
    this.send({ type: 'get_status' });
  }
  
  private send(message: any) {
    if (this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(message));
    }
  }
  
  private startPingInterval() {
    setInterval(() => {
      this.ping();
    }, 30000); // Ping every 30 seconds
  }
  
  close() {
    this.ws.close();
  }
}

// Usage Examples:

// Connect to all calls (global monitoring)
const globalWS = new ConversationWebSocket();

// Connect to specific call
const callWS = new ConversationWebSocket('call_12345');

// Custom implementation
class MyConversationHandler extends ConversationWebSocket {
  protected onConversationUpdate(message: ConversationMessage) {
    // Update your UI with the new message
    const messageElement = document.createElement('div');
    messageElement.className = `message ${message.role}`;
    messageElement.textContent = `${message.role}: ${message.content}`;
    document.getElementById('conversation')?.appendChild(messageElement);
  }
  
  protected onConversationHistory(history: ConversationMessage[]) {
    // Load conversation history into UI
    const conversationDiv = document.getElementById('conversation');
    if (conversationDiv) {
      conversationDiv.innerHTML = '';
      history.forEach(msg => this.onConversationUpdate(msg));
    }
  }
  
  protected onCallEvent(event: any) {
    if (event.type === 'call_started') {
      console.log(`Call started: ${event.phone_number}`);
    } else if (event.type === 'call_ended') {
      console.log(`Call ended after ${event.duration} seconds`);
    }
  }
}

const handler = new MyConversationHandler('call_12345');
```

### React Hook Example

```typescript
import { useState, useEffect, useCallback } from 'react';

interface UseConversationWebSocketProps {
  callId?: string;
  autoConnect?: boolean;
}

export function useConversationWebSocket({ 
  callId, 
  autoConnect = true 
}: UseConversationWebSocketProps) {
  const [ws, setWs] = useState<WebSocket | null>(null);
  const [isConnected, setIsConnected] = useState(false);
  const [messages, setMessages] = useState<ConversationMessage[]>([]);
  const [callEvents, setCallEvents] = useState<any[]>([]);
  
  const connect = useCallback(() => {
    const endpoint = callId 
      ? `ws://localhost:8000/ws/conversation/${callId}`
      : 'ws://localhost:8000/ws/conversation';
    
    const websocket = new WebSocket(endpoint);
    
    websocket.onopen = () => {
      setIsConnected(true);
      console.log('WebSocket connected');
    };
    
    websocket.onmessage = (event) => {
      const message = JSON.parse(event.data);
      
      switch (message.type) {
        case 'conversation_update':
          setMessages(prev => [...prev, message.data]);
          break;
          
        case 'conversation_history':
          setMessages(message.data.history);
          break;
          
        case 'call_event':
          setCallEvents(prev => [...prev, message.data]);
          break;
      }
    };
    
    websocket.onclose = () => {
      setIsConnected(false);
      console.log('WebSocket disconnected');
    };
    
    websocket.onerror = (error) => {
      console.error('WebSocket error:', error);
    };
    
    setWs(websocket);
  }, [callId]);
  
  const disconnect = useCallback(() => {
    if (ws) {
      ws.close();
      setWs(null);
      setIsConnected(false);
    }
  }, [ws]);
  
  const sendMessage = useCallback((message: any) => {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(message));
    }
  }, [ws]);
  
  useEffect(() => {
    if (autoConnect) {
      connect();
    }
    
    return () => {
      disconnect();
    };
  }, [connect, disconnect, autoConnect]);
  
  return {
    isConnected,
    messages,
    callEvents,
    connect,
    disconnect,
    sendMessage,
    requestHistory: (targetCallId: string) => 
      sendMessage({ type: 'get_history', call_id: targetCallId }),
    ping: () => sendMessage({ type: 'ping' })
  };
}

// Usage in React component:
function ConversationComponent({ callId }: { callId: string }) {
  const { isConnected, messages, requestHistory } = useConversationWebSocket({ 
    callId 
  });
  
  useEffect(() => {
    if (isConnected) {
      requestHistory(callId);
    }
  }, [isConnected, callId, requestHistory]);
  
  return (
    <div>
      <div>Status: {isConnected ? 'Connected' : 'Disconnected'}</div>
      <div>
        {messages.map((msg, index) => (
          <div key={index} className={`message ${msg.role}`}>
            <strong>{msg.role}:</strong> {msg.content}
          </div>
        ))}
      </div>
    </div>
  );
}
```

## Error Handling

Common error scenarios and how to handle them:

1. **Connection Failures**: Implement reconnection logic with exponential backoff
2. **Call Not Found**: Handle cases where requested call_id doesn't exist
3. **Network Issues**: Implement ping/pong to detect connection issues
4. **Large Message Volumes**: Consider implementing message pagination or filtering

## Security Considerations

- Implement authentication/authorization for WebSocket connections
- Validate call_id permissions (users should only access their own calls)
- Rate limiting for WebSocket connections
- Consider using WSS (WebSocket Secure) in production

## Performance Notes

- The system broadcasts to all connected clients simultaneously
- Consider implementing message filtering on the client side for large volumes
- WebSocket connections are lightweight but monitor total concurrent connections
- Messages are sent in real-time as they're generated during calls