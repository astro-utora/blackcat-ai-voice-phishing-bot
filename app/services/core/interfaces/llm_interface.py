"""Abstract interface for Language Model services."""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Callable, Optional


class LLMInterface(ABC):
    """Abstract base class for LLM services."""
    
    @abstractmethod
    async def initialize(self) -> None:
        """Initialize the LLM service."""
        pass
    
    @abstractmethod
    async def shutdown(self) -> None:
        """Shutdown the LLM service."""
        pass
    
    @abstractmethod
    def create_context(
        self,
        session_id: str,
        persona: Dict[str, Any],
        pretext: Dict[str, Any]
    ) -> Any:
        """Create conversation context for a session."""
        pass
    
    @abstractmethod
    async def generate_response(
        self,
        text: str,
        session_id: str,
        streaming: bool = True
    ) -> Dict[str, Any]:
        """
        Generate response for user input.
        
        Args:
            text: User input text
            session_id: Session ID for context
            streaming: Whether to stream tokens
            
        Returns:
            Response with generated text
        """
        pass
    
    @abstractmethod
    def add_response_callback(self, callback: Callable) -> None:
        """Add callback for LLM responses."""
        pass
    
    @abstractmethod
    def clear_context(self, session_id: str) -> None:
        """Clear conversation context for a session."""
        pass
    
    @abstractmethod
    def get_status(self) -> Dict[str, Any]:
        """Get LLM service status."""
        pass
    
    @property
    @abstractmethod
    def is_initialized(self) -> bool:
        """Check if service is initialized."""
        pass
    
    async def predict_response(
        self,
        partial_text: str,
        session_id: str,
        confidence_threshold: float = 0.7
    ) -> Optional[Dict[str, Any]]:
        """
        Predict likely response based on partial user input.
        
        Args:
            partial_text: Partial user input text
            session_id: Session ID for context
            confidence_threshold: Minimum confidence for prediction
            
        Returns:
            Predicted response with text and confidence, or None
        """
        pass