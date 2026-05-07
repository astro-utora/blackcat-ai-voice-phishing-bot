"""Hybrid LLM provider that can switch between persona and standard modes."""

import asyncio
from typing import Optional, Dict, Any, List, Callable
from loguru import logger

from app.services.core.interfaces import LLMInterface
from app.services.providers.llm.phi3_llm import Phi3LLMService
from app.services.providers.llm.persona_llm import PersonaLLMService


class HybridLLMService(LLMInterface):
    """
    Hybrid LLM service that can dynamically switch between persona-based
    and standard LLM responses based on context or configuration.
    """
    
    def __init__(self, default_mode: str = "persona"):
        """
        Initialize hybrid LLM service.
        
        Args:
            default_mode: Default mode ('persona' or 'standard')
        """
        self.default_mode = default_mode
        self.phi3_service = Phi3LLMService()
        self.persona_service = PersonaLLMService()
        self._initialized = False
        
        # Session mode tracking
        self.session_modes: Dict[str, str] = {}
        
        # Unified callbacks
        self.response_callbacks: List[Callable] = []
        
        logger.info(f"HybridLLMService initialized with default mode: {default_mode}")
    
    async def initialize(self) -> None:
        """Initialize both LLM services."""
        if self._initialized:
            return
        
        try:
            # Initialize both services
            await self.phi3_service.initialize()
            await self.persona_service.initialize()
            
            # Register our callback handler with both services
            self.phi3_service.add_response_callback(self._handle_service_callback)
            self.persona_service.add_response_callback(self._handle_service_callback)
            
            self._initialized = True
            logger.info("HybridLLMService initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize HybridLLMService: {e}")
            raise
    
    async def shutdown(self) -> None:
        """Shutdown both LLM services."""
        logger.info("Shutting down HybridLLMService")
        
        await self.phi3_service.shutdown()
        await self.persona_service.shutdown()
        
        self.session_modes.clear()
        self._initialized = False
    
    def create_context(
        self,
        session_id: str,
        persona: Dict[str, Any],
        pretext: Dict[str, Any]
    ) -> Any:
        """
        Create conversation context for a session.
        Determines which mode to use based on persona configuration.
        """
        # Determine mode based on persona configuration
        use_persona_mode = persona.get('use_persona_mode', True)
        mode = "persona" if use_persona_mode else "standard"
        
        # Store mode for this session
        self.session_modes[session_id] = mode
        
        # Create context in appropriate service
        if mode == "persona":
            return self.persona_service.create_context(session_id, persona, pretext)
        else:
            return self.phi3_service.create_context(session_id, persona, pretext)
    
    async def generate_response(
        self,
        text: str,
        session_id: str,
        streaming: bool = True
    ) -> Dict[str, Any]:
        """
        Generate response using the appropriate service based on session mode.
        """
        # Determine which service to use
        mode = self.session_modes.get(session_id, self.default_mode)
        
        # Route to appropriate service
        if mode == "persona":
            response = await self.persona_service.generate_response(text, session_id, streaming=False)
        else:
            response = await self.phi3_service.generate_response(text, session_id, streaming)
        
        # Add mode information to response
        response["mode"] = mode
        
        return response
    
    def add_response_callback(self, callback: Callable) -> None:
        """Add callback for LLM responses."""
        self.response_callbacks.append(callback)
        logger.debug(f"Added response callback to hybrid service: {callback.__name__}")
    
    def clear_context(self, session_id: str) -> None:
        """Clear conversation context for a session."""
        # Clear from both services
        self.phi3_service.clear_context(session_id)
        self.persona_service.clear_context(session_id)
        
        # Clear mode tracking
        if session_id in self.session_modes:
            del self.session_modes[session_id]
        
        logger.info(f"Cleared hybrid context for session {session_id}")
    
    def get_status(self) -> Dict[str, Any]:
        """Get LLM service status."""
        phi3_status = self.phi3_service.get_status()
        persona_status = self.persona_service.get_status()
        
        return {
            "initialized": self._initialized,
            "provider": "hybrid",
            "default_mode": self.default_mode,
            "active_sessions": len(self.session_modes),
            "session_modes": dict(self.session_modes),
            "phi3_status": phi3_status,
            "persona_status": persona_status
        }
    
    @property
    def is_initialized(self) -> bool:
        """Check if service is initialized."""
        return self._initialized
    
    def set_session_mode(self, session_id: str, mode: str) -> None:
        """
        Dynamically change the mode for a specific session.
        
        Args:
            session_id: Session identifier
            mode: Mode to use ('persona' or 'standard')
        """
        if mode not in ["persona", "standard"]:
            raise ValueError(f"Invalid mode: {mode}. Must be 'persona' or 'standard'")
        
        self.session_modes[session_id] = mode
        logger.info(f"Set session {session_id} to {mode} mode")
    
    async def _handle_service_callback(self, response: Dict[str, Any]) -> None:
        """Handle callbacks from underlying services."""
        # Forward to our registered callbacks
        for callback in self.response_callbacks:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(response)
                else:
                    callback(response)
            except Exception as e:
                logger.error(f"Error in hybrid callback handler: {e}")


# For backwards compatibility
HybridLLM = HybridLLMService