"""Service interfaces for modular AI components."""

from .stt_interface import STTInterface
from .llm_interface import LLMInterface
from .tts_interface import TTSInterface

__all__ = [
    "STTInterface",
    "LLMInterface",
    "TTSInterface"
]