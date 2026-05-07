"""Call management endpoints for single call operation."""

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field
from typing import Dict, Any, Optional, List
from datetime import datetime

from app.core import state
from loguru import logger

router = APIRouter()


class PlaceCallRequest(BaseModel):
    """Request model for placing a call."""
    phone_number: Optional[str] = Field(None, description="Phone number to call")
    persona_id: str = Field(..., description="Persona ID to use")
    pretext_id: str = Field(..., description="Pretext ID to use")
    spoof_number: Optional[str] = Field(None, description="Optional spoof number")
    use_random_target: bool = Field(False, description="Use random phone number from loaded data")
    use_random_spoof: bool = Field(False, description="Use random spoof number from loaded data")
    dtmf_digits: Optional[str] = Field(None, description="DMTF Digits")
    lags: Optional[str] = Field(None, description="Lags")

class CallResponse(BaseModel):
    """Response model for call operations."""
    call_id: str
    status: str
    phone_number: str
    timestamp: str


class CallStatusResponse(BaseModel):
    """Response model for call status."""
    has_active_call: bool
    call_info: Optional[Dict[str, Any]] = None


@router.post("/call/place", response_model=CallResponse)
async def place_call(request: PlaceCallRequest):
    """Place an outbound call. Only one call can be active at a time."""
    call_manager = state.get_call_manager()
    data_loader = state.get_data_loader()
    
    if not call_manager or not call_manager._initialized:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Call manager not initialized"
        )
    
    if not data_loader:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Data loader not initialized"
        )
    
    # Check if there's already an active call
    if call_manager.has_active_call():
        current_session = call_manager.get_current_session_info()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Call already active: {current_session['call_id']} to {current_session['phone_number']}"
        )
    
    # Get phone number
    if request.use_random_target:
        phone_data = data_loader.get_random_phone_number()
        if not phone_data:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No phone numbers loaded"
            )
        phone_number = phone_data.get('number', phone_data.get('phone_number'))
    else:
        phone_number = request.phone_number
        if not phone_number:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Phone number required"
            )
    
    # Get spoof number
    spoof_number = None
    if request.use_random_spoof:
        spoof_number = data_loader.get_random_spoof_number()
    elif request.spoof_number:
        spoof_number = request.spoof_number
    
    # Validate persona and pretext
    persona = data_loader.get_persona(request.persona_id)
    if not persona:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Persona '{request.persona_id}' not found"
        )
    
    pretext = data_loader.get_pretext(request.pretext_id)
    if not pretext:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Pretext '{request.pretext_id}' not found"
        )
    
    try:
        # Place the call
        call_id = await call_manager.create_outbound_call(
            phone_number=phone_number,
            spoof_number=spoof_number,
            persona_id=request.persona_id,
            pretext_id=request.pretext_id,
            dtmf_digits=request.dtmf_digits,
            lags=request.lags
        )
        
        logger.info(f"Placed call {call_id} to {phone_number}")
        
        return CallResponse(
            call_id=call_id,
            status="calling",
            phone_number=phone_number,
            timestamp=datetime.utcnow().isoformat()
        )
        
    except RuntimeError as e:
        # Handle case where call manager prevents creating new call
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Failed to place call: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to place call: {str(e)}"
        )


@router.get("/call/status", response_model=CallStatusResponse)
async def get_call_status():
    """Get current call status."""
    call_manager = state.get_call_manager()
    if not call_manager:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Call manager not initialized"
        )
    
    has_active_call = call_manager.has_active_call()
    call_info = call_manager.get_current_session_info() if has_active_call else None
    
    return CallStatusResponse(
        has_active_call=has_active_call,
        call_info=call_info
    )


@router.get("/call/current", response_model=Dict[str, Any])
async def get_current_call():
    """Get details of the current active call."""
    call_manager = state.get_call_manager()
    if not call_manager:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Call manager not initialized"
        )
    
    call_info = call_manager.get_current_session_info()
    if not call_info:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active call"
        )
    
    return call_info


@router.delete("/call/current")
async def end_current_call():
    """End the current active call."""
    call_manager = state.get_call_manager()
    if not call_manager:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Call manager not initialized"
        )
    
    if not call_manager.has_active_call():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active call to end"
        )
    
    try:
        call_id = call_manager.current_session.call_id
        await call_manager.end_current_session()
        
        return {
            "status": "ended",
            "call_id": call_id,
            "timestamp": datetime.utcnow().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Failed to end current call: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to end call: {str(e)}"
        )


@router.get("/call/current/transcript", response_model=Dict[str, Any])
async def get_current_call_transcript():
    """Get transcript of the current call."""
    call_manager = state.get_call_manager()
    if not call_manager:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Call manager not initialized"
        )
    
    if not call_manager.has_active_call():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active call"
        )
    
    session = call_manager.current_session
    
    return {
        "call_id": session.call_id,
        "conversation": session.conversation_history,
        "timestamp": datetime.utcnow().isoformat()
    }


@router.get("/call/current/metrics", response_model=Dict[str, Any])
async def get_current_call_metrics():
    """Get metrics for the current call."""
    call_manager = state.get_call_manager()
    if not call_manager:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Call manager not initialized"
        )
    
    metrics = call_manager.get_current_session_metrics()
    if not metrics:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active call"
        )
    
    return metrics


# Backward compatibility endpoints (deprecated but maintained)
@router.get("/calls", response_model=List[Dict[str, Any]], deprecated=True)
async def list_calls():
    """List all active calls (backward compatibility - returns single call as list)."""
    call_manager = state.get_call_manager()
    if not call_manager:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Call manager not initialized"
        )
    
    return call_manager.get_active_sessions()


@router.get("/calls/{call_id}", response_model=Dict[str, Any], deprecated=True)
async def get_call(call_id: str):
    """Get details of a specific call (backward compatibility)."""
    call_manager = state.get_call_manager()
    if not call_manager:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Call manager not initialized"
        )
    
    metrics = call_manager.get_session_metrics(call_id)
    if not metrics:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Call '{call_id}' not found"
        )
    
    return metrics


@router.delete("/calls/{call_id}", deprecated=True)
async def end_call(call_id: str):
    """End an active call (backward compatibility)."""
    call_manager = state.get_call_manager()
    if not call_manager:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Call manager not initialized"
        )
    
    try:
        await call_manager.end_session(call_id)
        
        return {
            "status": "ended",
            "call_id": call_id,
            "timestamp": datetime.utcnow().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Failed to end call {call_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to end call: {str(e)}"
        )


@router.get("/calls/{call_id}/transcript", response_model=Dict[str, Any], deprecated=True)
async def get_call_transcript(call_id: str):
    """Get transcript of a call (backward compatibility)."""
    call_manager = state.get_call_manager()
    if not call_manager:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Call manager not initialized"
        )
    
    if not call_manager.current_session or call_manager.current_session.call_id != call_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Call '{call_id}' not found"
        )
    
    session = call_manager.current_session
    
    return {
        "call_id": call_id,
        "conversation": session.conversation_history,
        "timestamp": datetime.utcnow().isoformat()
    } 