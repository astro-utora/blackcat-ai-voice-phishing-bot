"""Abstract interface for Text-to-Speech services."""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Callable, Optional
import numpy as np


class TTSInterface(ABC):
    """Abstract base class for TTS services."""
    
    @abstractmethod
    async def initialize(self) -> None:
        """Initialize the TTS service."""
        pass
    
    @abstractmethod
    async def shutdown(self) -> None:
        """Shutdown the TTS service."""
        pass
    
    @abstractmethod
    async def synthesize_text(
        self,
        text: str,
        session_id: str,
        streaming: bool = True,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Synthesize text to speech.
        
        Args:
            text: Text to synthesize
            session_id: Session ID for tracking
            streaming: Whether to stream audio chunks
            **kwargs: Provider-specific parameters (persona_id, voice_settings, audio_mixing, etc.)
            
        Returns:
            Synthesis result
        """
        pass
    
    @abstractmethod
    def set_speaker_voice(self, speaker_wav_path: str) -> None:
        """Set speaker voice for cloning."""
        pass
    
    @abstractmethod
    def set_voice_for_persona(
        self,
        persona_id: str,
        voice_file: Optional[str] = None
    ) -> None:
        """Set voice based on persona configuration."""
        pass
    
    @abstractmethod
    def add_audio_callback(self, callback: Callable) -> None:
        """Add callback for audio results."""
        pass
    
    @abstractmethod
    def get_status(self) -> Dict[str, Any]:
        """Get TTS service status."""
        pass
    
    @property
    @abstractmethod
    def is_initialized(self) -> bool:
        """Check if service is initialized."""
        pass