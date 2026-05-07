"""Configuration management utilities."""
import os
import yaml
from typing import Dict, Optional
import logging

logger = logging.getLogger(__name__)

class Config:
    """Configuration manager for the application."""
    
    def __init__(self, config_dir: str = None):
        self.config_dir = config_dir or os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 
            'config'
        )
        self._personas = None
        self._pretexts = None
        self._voice_mappings = None
        self._acronyms = None
    
    def load_yaml_file(self, filename: str) -> Optional[Dict]:
        """Load YAML configuration file."""
        try:
            filepath = os.path.join(self.config_dir, filename)
            with open(filepath, 'r') as f:
                return yaml.safe_load(f)
        except Exception as e:
            logger.error(f"Error loading {filename}: {e}")
            return None
    
    @property
    def personas(self) -> Dict:
        """Get personas configuration."""
        if self._personas is None:
            personas_config = self.load_yaml_file('personas.yaml')
            self._personas = personas_config.get('personas', {}) if personas_config else {}
        return self._personas
    
    @property
    def pretexts(self) -> Dict:
        """Get pretexts configuration."""
        if self._pretexts is None:
            pretexts_config = self.load_yaml_file('pretexts.yaml')
            self._pretexts = pretexts_config.get('pretexts', {}) if pretexts_config else {}
        return self._pretexts
    
    @property
    def voice_mappings(self) -> Dict:
        """Get voice to persona mappings."""
        if self._voice_mappings is None:
            mappings_config = self.load_yaml_file('voice_mappings.yaml')
            self._voice_mappings = mappings_config.get('voice_mappings', {}) if mappings_config else {}
        return self._voice_mappings
    
    @property
    def acronyms(self) -> Dict:
        """Get acronyms configuration."""
        if self._acronyms is None:
            acronyms_config = self.load_yaml_file('acronyms.yaml')
            self._acronyms = acronyms_config if acronyms_config else {}
        return self._acronyms

# Available TTS models
MODELS = {
    "eleven_flash_v2_5": "Flash v2.5 (Ultra-fast)",
    "eleven_turbo_v2_5": "Turbo v2.5 (Fast)",
    "eleven_multilingual_v2": "Multilingual v2",
    "eleven_monolingual_v1": "Monolingual v1"
}

# Voice settings presets
VOICE_PRESETS = {
    "default": {"stability": 0.5, "similarity_boost": 0.75, "style": 0.0, "use_speaker_boost": True},
    "stable": {"stability": 0.8, "similarity_boost": 0.85, "style": 0.0, "use_speaker_boost": True},
    "expressive": {"stability": 0.3, "similarity_boost": 0.65, "style": 0.5, "use_speaker_boost": True},
    "narrative": {"stability": 0.6, "similarity_boost": 0.7, "style": 0.3, "use_speaker_boost": True}
}