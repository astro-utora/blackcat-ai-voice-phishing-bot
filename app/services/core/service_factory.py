"""Service factory for creating modular AI services."""

import os
from typing import Optional, Dict, Any
from loguru import logger

from app.core.config import settings
from app.services.core.interfaces import STTInterface, LLMInterface, TTSInterface

# Import providers
from app.services.providers.stt import WhisperSTTService, OpenAISTTService, AssemblyAISTTService
from app.services.providers.llm import VLLMLLMService, Phi3LLMService, PersonaLLMService, HybridLLMService
from app.services.providers.tts import CoquiTTSService, ElevenLabsTTSService


class ServiceFactory:
    """Factory for creating AI service instances."""
    
    # Registry of available providers
    STT_PROVIDERS = {
        "whisper": WhisperSTTService,
        "openai": OpenAISTTService,
        "assemblyai": AssemblyAISTTService,
        # Add more STT providers here
        # "google": GoogleSTTService,
        # "azure": AzureSTTService,
    }
    
    LLM_PROVIDERS = {
        "vllm": VLLMLLMService,
        "phi3": Phi3LLMService,
        "persona": PersonaLLMService,
        "hybrid": HybridLLMService,
        # Add more LLM providers here
        # "openai": OpenAILLMService,
        # "anthropic": AnthropicLLMService,
        # "ollama": OllamaLLMService,
    }
    
    TTS_PROVIDERS = {
        "coqui": CoquiTTSService,
        "elevenlabs": ElevenLabsTTSService,
        # Add more TTS providers here
        # "azure": AzureTTSService,
        # "google": GoogleTTSService,
    }
    
    @classmethod
    def create_stt_service(
        cls,
        provider: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None
    ) -> STTInterface:
        """
        Create an STT service instance.
        
        Args:
            provider: Provider name (default from settings)
            config: Optional provider-specific configuration
            
        Returns:
            STT service instance
        """
        provider = provider or getattr(settings, 'stt_provider', 'whisper')
        
        if provider not in cls.STT_PROVIDERS:
            raise ValueError(f"Unknown STT provider: {provider}")
        
        logger.info(f"Creating STT service with provider: {provider}")
        service_class = cls.STT_PROVIDERS[provider]
        
        # Pass config if the provider supports it
        if config and hasattr(service_class, '__init__'):
            try:
                return service_class(**config)
            except TypeError:
                # Provider doesn't accept config
                return service_class()
        
        return service_class()
    
    @classmethod
    def create_llm_service(
        cls,
        provider: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None
    ) -> LLMInterface:
        """
        Create an LLM service instance.
        
        Args:
            provider: Provider name (default from settings)
            config: Optional provider-specific configuration
            
        Returns:
            LLM service instance
        """
        provider = provider or getattr(settings, 'llm_provider', 'vllm')
        
        if provider not in cls.LLM_PROVIDERS:
            raise ValueError(f"Unknown LLM provider: {provider}")
        
        logger.info(f"Creating LLM service with provider: {provider}")
        service_class = cls.LLM_PROVIDERS[provider]
        
        # Pass config if the provider supports it
        if config and hasattr(service_class, '__init__'):
            try:
                return service_class(**config)
            except TypeError:
                # Provider doesn't accept config
                return service_class()
        
        return service_class()
    
    @classmethod
    def create_tts_service(
        cls,
        provider: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None
    ) -> TTSInterface:
        """
        Create a TTS service instance.
        
        Args:
            provider: Provider name (default from settings)
            config: Optional provider-specific configuration
            
        Returns:
            TTS service instance
        """
        provider = provider or getattr(settings, 'tts_provider', 'coqui')
        
        # Check if streaming optimization is enabled for ElevenLabs
        use_streaming = os.environ.get("USE_STREAMING_TTS", "false").lower() == "true"
        
        if provider == "elevenlabs" and use_streaming:
            # Use optimized streaming version
            from app.services.providers.tts.elevenlabs_streaming_tts import ElevenLabsStreamingTTSService
            logger.info("Creating TTS service with optimized streaming ElevenLabs provider")
            return ElevenLabsStreamingTTSService()
        
        if provider not in cls.TTS_PROVIDERS:
            raise ValueError(f"Unknown TTS provider: {provider}")
        
        logger.info(f"Creating TTS service with provider: {provider}")
        service_class = cls.TTS_PROVIDERS[provider]
        
        # Pass config if the provider supports it
        if config and hasattr(service_class, '__init__'):
            try:
                return service_class(**config)
            except TypeError:
                # Provider doesn't accept config
                return service_class()
        
        return service_class()
    
    @classmethod
    def get_available_providers(cls) -> Dict[str, list]:
        """Get list of available providers for each service type."""
        return {
            "stt": list(cls.STT_PROVIDERS.keys()),
            "llm": list(cls.LLM_PROVIDERS.keys()),
            "tts": list(cls.TTS_PROVIDERS.keys())
        }
    
    @classmethod
    def register_stt_provider(cls, name: str, provider_class: type):
        """Register a new STT provider."""
        if not issubclass(provider_class, STTInterface):
            raise TypeError(f"Provider class must implement STTInterface")
        
        cls.STT_PROVIDERS[name] = provider_class
        logger.info(f"Registered STT provider: {name}")
    
    @classmethod
    def register_llm_provider(cls, name: str, provider_class: type):
        """Register a new LLM provider."""
        if not issubclass(provider_class, LLMInterface):
            raise TypeError(f"Provider class must implement LLMInterface")
        
        cls.LLM_PROVIDERS[name] = provider_class
        logger.info(f"Registered LLM provider: {name}")
    
    @classmethod
    def register_tts_provider(cls, name: str, provider_class: type):
        """Register a new TTS provider."""
        if not issubclass(provider_class, TTSInterface):
            raise TypeError(f"Provider class must implement TTSInterface")
        
        cls.TTS_PROVIDERS[name] = provider_class
        logger.info(f"Registered TTS provider: {name}")