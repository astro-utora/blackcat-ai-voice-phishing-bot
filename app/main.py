"""Main FastAPI application for AI Voice Agent."""

import asyncio
from contextlib import asynccontextmanager
from typing import Dict, Any
from datetime import datetime

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from prometheus_fastapi_instrumentator import Instrumentator
from loguru import logger

from app.core.config import settings
from app.core.logging import setup_logging
from app.core import state
from app.services.core.call_manager import CallManager
from app.services.core.data_loader import DataLoaderService
from app.services.core.websocket_manager import conversation_websocket_manager
from app.middleware.policy_guard import PolicyGuardMiddleware
from app.api.routes import health, calls, metrics, data


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    logger.info("Starting AI Voice Agent...")
    
    # Initialize services
    try:
        # Setup logging
        setup_logging(settings.log_level, settings.log_file)
        
        # Initialize data loader and start watching
        data_loader = DataLoaderService(settings.data_dir)
        await data_loader.start()
        state.set_data_loader(data_loader)
        
        # Initialize call manager
        call_manager = CallManager()
        await call_manager.initialize()
        state.set_call_manager(call_manager)
        
        logger.info("AI Voice Agent started successfully")
        
        yield
        
    finally:
        # Cleanup
        logger.info("Shutting down AI Voice Agent...")
        
        call_manager = state.get_call_manager()
        if call_manager:
            await call_manager.shutdown()
        
        data_loader = state.get_data_loader()
        if data_loader:
            await data_loader.stop()
        
        logger.info("AI Voice Agent shut down complete")


# Create FastAPI app
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    lifespan=lifespan,
    debug=settings.debug
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Add Policy Guard middleware
app.add_middleware(PolicyGuardMiddleware)

# Add Prometheus instrumentation
if settings.enable_metrics:
    instrumentator = Instrumentator()
    instrumentator.instrument(app).expose(app, endpoint="/metrics")

# Include routers
app.include_router(health.router, prefix="/api/v1", tags=["health"])
app.include_router(calls.router, prefix="/api/v1", tags=["calls"])
app.include_router(metrics.router, prefix="/api/v1", tags=["metrics"])
app.include_router(data.router, prefix="/api/v1", tags=["data"])

@app.websocket("/ws/call/current")
async def websocket_current_call_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time audio streaming with the current active call."""
    await websocket.accept()
    
    try:
        # Get call manager
        call_manager = state.get_call_manager()
        if not call_manager:
            await websocket.close(code=1011, reason="Call manager not available")
            return
        
        # Check if there's an active call
        if not call_manager.has_active_call():
            await websocket.close(code=1008, reason="No active call")
            return
        
        call_session = call_manager.current_session
        logger.info(f"WebSocket connected to current call {call_session.call_id}")
        
        # Simple WebSocket message handling loop
        while call_manager.has_active_call() and call_session == call_manager.current_session:
            try:
                # Wait for messages with timeout
                message = await asyncio.wait_for(websocket.receive_text(), timeout=1.0)
                
                # Handle different message types
                if message == "ping":
                    await websocket.send_text("pong")
                elif message == "status":
                    status = {
                        "call_id": call_session.call_id,
                        "state": call_session.state.value,
                        "duration": (datetime.utcnow() - call_session.created_at).total_seconds()
                    }
                    await websocket.send_json(status)
                elif message == "metrics":
                    metrics = call_session.get_metrics()
                    await websocket.send_json(metrics)
                
            except asyncio.TimeoutError:
                # No message received, continue loop
                continue
            except WebSocketDisconnect:
                break
                
    except WebSocketDisconnect:
        logger.info(f"WebSocket disconnected from current call")
    except Exception as e:
        logger.error(f"Error in WebSocket connection: {e}")
        try:
            await websocket.close(code=1011, reason=f"Internal error: {str(e)}")
        except:
            pass


@app.websocket("/ws/call/{call_id}")
async def websocket_call_endpoint(websocket: WebSocket, call_id: str):
    """WebSocket endpoint for specific call ID (backward compatibility, deprecated)."""
    await websocket.accept()
    
    try:
        # Get call manager
        call_manager = state.get_call_manager()
        if not call_manager:
            await websocket.close(code=1011, reason="Call manager not available")
            return
        
        # Check if the specified call is the current active call
        if not call_manager.has_active_call() or call_manager.current_session.call_id != call_id:
            await websocket.close(code=1008, reason=f"Call {call_id} not found or not active")
            return
        
        # Redirect to current call logic
        call_session = call_manager.current_session
        logger.info(f"WebSocket connected to call {call_id}")
        
        # Simple WebSocket message handling loop (same as current call endpoint)
        while call_manager.has_active_call() and call_session == call_manager.current_session:
            try:
                # Wait for messages with timeout
                message = await asyncio.wait_for(websocket.receive_text(), timeout=1.0)
                
                # Handle different message types
                if message == "ping":
                    await websocket.send_text("pong")
                elif message == "status":
                    status = {
                        "call_id": call_session.call_id,
                        "state": call_session.state.value,
                        "duration": (datetime.utcnow() - call_session.created_at).total_seconds()
                    }
                    await websocket.send_json(status)
                elif message == "metrics":
                    metrics = call_session.get_metrics()
                    await websocket.send_json(metrics)
                
            except asyncio.TimeoutError:
                # No message received, continue loop
                continue
            except WebSocketDisconnect:
                break
                
    except WebSocketDisconnect:
        logger.info(f"WebSocket disconnected for call {call_id}")
    except Exception as e:
        logger.error(f"Error in WebSocket connection for call {call_id}: {e}")
        try:
            await websocket.close(code=1011, reason=f"Internal error: {str(e)}")
        except:
            pass


@app.websocket("/ws/conversation")
async def websocket_conversation_global_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time conversation history updates (all calls)."""
    await conversation_websocket_manager.connect(websocket)
    
    try:
        while True:
            try:
                # Wait for messages from client
                message = await websocket.receive_text()
                await conversation_websocket_manager.handle_client_message(websocket, message)
                
            except WebSocketDisconnect:
                break
            except Exception as e:
                logger.error(f"Error in conversation WebSocket: {e}")
                break
                
    except WebSocketDisconnect:
        pass
    finally:
        await conversation_websocket_manager.disconnect(websocket)


@app.websocket("/ws/conversation/{call_id}")
async def websocket_conversation_call_endpoint(websocket: WebSocket, call_id: str):
    """WebSocket endpoint for real-time conversation history updates for a specific call."""
    await conversation_websocket_manager.connect(websocket, call_id)
    
    try:
        while True:
            try:
                # Wait for messages from client
                message = await websocket.receive_text()
                await conversation_websocket_manager.handle_client_message(websocket, message)
                
            except WebSocketDisconnect:
                break
            except Exception as e:
                logger.error(f"Error in conversation WebSocket for call {call_id}: {e}")
                break
                
    except WebSocketDisconnect:
        pass
    finally:
        await conversation_websocket_manager.disconnect(websocket)


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "status": "running"
    }


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug,
        log_level=settings.log_level.lower()
    ) 