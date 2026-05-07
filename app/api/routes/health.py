"""Health check endpoints."""

from fastapi import APIRouter, status
from typing import Dict, Any
from datetime import datetime

from app.core.config import settings

router = APIRouter()


@router.get("/health", response_model=Dict[str, Any])
async def health_check():
    """Basic health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "version": settings.app_version,
        "service": settings.app_name
    }


@router.get("/health/ready", response_model=Dict[str, Any])
async def readiness_check():
    """Readiness check for all services."""
    from app.core import state

    call_manager = state.get_call_manager()
    data_loader = state.get_data_loader()
    
    # Check if services are initialized
    services_ready = {
        "call_manager": call_manager is not None and call_manager._initialized,
        "data_loader": data_loader is not None and data_loader._running,
    }
    
    # Get detailed status if available
    if call_manager:
        services_ready.update({
            "stt_service": call_manager.stt_service and call_manager.stt_service._initialized,
            "llm_service": call_manager.llm_service and call_manager.llm_service._initialized,
            "tts_service": call_manager.tts_service and call_manager.tts_service._initialized,
            "sip_connector": call_manager.sip_connector and call_manager.sip_connector._connected,
        })
    
    all_ready = all(services_ready.values())
    
    return {
        "ready": all_ready,
        "services": services_ready,
        "timestamp": datetime.utcnow().isoformat()
    }


@router.get("/health/live", response_model=Dict[str, Any])
async def liveness_check():
    """Liveness check endpoint."""
    return {
        "alive": True,
        "timestamp": datetime.utcnow().isoformat()
    } 