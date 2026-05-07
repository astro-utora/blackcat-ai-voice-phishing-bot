"""Global application state management for single call operation."""

from typing import Optional, Dict, Any

from app.services.core.call_manager import CallManager
from app.services.core.data_loader import DataLoaderService

# Global instances
call_manager: Optional[CallManager] = None
data_loader: Optional[DataLoaderService] = None


def set_call_manager(manager: CallManager) -> None:
    """Set the global call manager instance."""
    global call_manager
    call_manager = manager


def set_data_loader(loader: DataLoaderService) -> None:
    """Set the global data loader instance."""
    global data_loader
    data_loader = loader


def get_call_manager() -> Optional[CallManager]:
    """Get the global call manager instance."""
    return call_manager


def get_data_loader() -> Optional[DataLoaderService]:
    """Get the global data loader instance."""
    return data_loader


# Convenience methods for single call operation
def has_active_call() -> bool:
    """Check if there's currently an active call."""
    if not call_manager:
        return False
    return call_manager.has_active_call()


def get_current_call_info() -> Optional[Dict[str, Any]]:
    """Get information about the current active call."""
    if not call_manager:
        return None
    return call_manager.get_current_session_info()


def get_current_call_metrics() -> Optional[Dict[str, Any]]:
    """Get metrics for the current active call."""
    if not call_manager:
        return None
    return call_manager.get_current_session_metrics()


async def end_current_call() -> bool:
    """End the current active call. Returns True if a call was ended."""
    if not call_manager or not call_manager.has_active_call():
        return False
    
    await call_manager.end_current_session()
    return True


def get_system_status() -> Dict[str, Any]:
    """Get overall system status."""
    status = {
        "services": {
            "call_manager": call_manager is not None and call_manager._initialized if call_manager else False,
            "data_loader": data_loader is not None if data_loader else False
        },
        "call": {
            "has_active_call": has_active_call(),
            "call_info": get_current_call_info()
        }
    }
    
    # Add service-specific status if available
    if call_manager and call_manager._initialized:
        status["services"]["stt"] = call_manager.stt_service is not None
        status["services"]["llm"] = call_manager.llm_service is not None  
        status["services"]["tts"] = call_manager.tts_service is not None
        status["services"]["sip"] = call_manager.sip_connector is not None
    
    return status 