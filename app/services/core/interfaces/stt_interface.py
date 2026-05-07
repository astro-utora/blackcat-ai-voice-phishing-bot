"""Abstract interface for Speech-to-Text services."""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Callable, Optional
import numpy as np


class STTInterface(ABC):
    """Abstract base class for STT services."""
    
    @abstractmethod
    async def initialize(self) -> None:
        """Initialize the STT service."""
        pass
    
    @abstractmethod
    async def shutdown(self) -> None:
        """Shutdown the STT service."""
        pass
    
    @abstractmethod
    async def transcribe_audio(
        self,
        audio_data: np.ndarray,
        session_id: str
    ) -> Dict[str, Any]:
        """
        Transcribe audio data to text.
        
        Args:
            audio_data: Audio samples as numpy array
            session_id: Session ID for tracking
            
        Returns:
            Transcription result with text and metadata
        """
        pass
    
    @abstractmethod
    async def add_audio(self, audio_data: Dict[str, Any]) -> None:
        """
        Add audio data to processing queue.
        
        Args:
            audio_data: Dict containing 'audio' (numpy array), 'session_id', 'timestamp'
        """
        pass
    
    @abstractmethod
    def add_transcript_callback(self, callback: Callable) -> None:
        """Add callback for transcript results."""
        pass
    
    @abstractmethod
    def get_status(self) -> Dict[str, Any]:
        """Get STT service status."""
        pass
    
    @property
    @abstractmethod
    def is_initialized(self) -> bool:
        """Check if service is initialized."""
        pass