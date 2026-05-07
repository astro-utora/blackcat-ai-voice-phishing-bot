"""
Prompt Loading System
Loads prompts from YAML/JSON files for personas
"""

import os
import yaml
import json
from typing import Dict, Any, Optional
from pathlib import Path


class PromptLoader:
    """Loads and manages prompts from external files"""
    
    def __init__(self, prompts_dir: str = None):
        if prompts_dir is None:
            # Default to prompts directory relative to this file
            prompts_dir = os.path.join(os.path.dirname(__file__))
        self.prompts_dir = Path(prompts_dir)
        self._cache = {}
    
    def load_persona_prompts(self, persona_name: str) -> Dict[str, Any]:
        """Load all prompts for a specific persona"""
        if persona_name in self._cache:
            return self._cache[persona_name]
        
        persona_dir = self.prompts_dir / persona_name
        if not persona_dir.exists():
            # Return empty dict if persona directory doesn't exist
            return {}
        
        prompts = {}
        
        # Load all YAML and JSON files in the persona directory
        for file_path in persona_dir.iterdir():
            if file_path.suffix in ['.yaml', '.yml', '.json']:
                file_key = file_path.stem
                prompts[file_key] = self._load_file(file_path)
        
        self._cache[persona_name] = prompts
        return prompts
    
    def _load_file(self, file_path: Path) -> Dict[str, Any]:
        """Load a single prompt file"""
        with open(file_path, 'r', encoding='utf-8') as f:
            if file_path.suffix == '.json':
                return json.load(f)
            else:  # YAML
                return yaml.safe_load(f)
    
    def get_prompt(self, persona_name: str, prompt_type: str, prompt_key: str, 
                   default: str = None) -> str:
        """Get a specific prompt"""
        try:
            prompts = self.load_persona_prompts(persona_name)
            return prompts.get(prompt_type, {}).get(prompt_key, default)
        except Exception as e:
            print(f"Error loading prompt {persona_name}/{prompt_type}/{prompt_key}: {e}")
            return default
    
    def get_stage_prompts(self, persona_name: str, mode: str = 'text') -> Dict[str, Any]:
        """Get all stage prompts for a persona
        
        Args:
            persona_name: Name of the persona
            mode: 'text', 'voice', or 'voice_ssml' mode
        
        Returns:
            Dictionary of stage prompts for the specified mode
        """
        try:
            prompts = self.load_persona_prompts(persona_name)
            
            # First check for SSML-specific file if voice_ssml mode
            if mode == 'voice_ssml':
                ssml_prompts = prompts.get('stages_ssml', {})
                if 'voice_ssml' in ssml_prompts:
                    return ssml_prompts['voice_ssml']
            
            # Then check regular stages file
            stages = prompts.get('stages', {})
            
            # Check if stages has mode-specific sections
            if mode in stages:
                return stages[mode]
            # Fallback to flat structure for backward compatibility
            return stages
        except Exception:
            return {}
    
    def get_fallback_prompts(self, persona_name: str, mode: str = 'text') -> Dict[str, str]:
        """Get all fallback prompts for a persona
        
        Args:
            persona_name: Name of the persona
            mode: 'text', 'voice', or 'voice_ssml' mode
        
        Returns:
            Dictionary of fallback prompts for the specified mode
        """
        try:
            prompts = self.load_persona_prompts(persona_name)
            
            # First check for SSML-specific file if voice_ssml mode
            if mode == 'voice_ssml':
                ssml_fallbacks = prompts.get('fallbacks_ssml', {})
                if 'voice_ssml' in ssml_fallbacks:
                    return ssml_fallbacks['voice_ssml']
            
            # Then check regular fallbacks file
            fallbacks = prompts.get('fallbacks', {})
            
            # Check if fallbacks has mode-specific sections
            if mode in fallbacks:
                return fallbacks[mode]
            # Fallback to flat structure for backward compatibility
            return fallbacks
        except Exception:
            return {}
    
    def get_acknowledgements(self, persona_name: str, mode: str = 'text') -> Dict[str, Any]:
        """Get acknowledgements for a persona
        
        Args:
            persona_name: Name of the persona
            mode: 'text', 'voice', or 'voice_ssml' mode
        
        Returns:
            Dictionary of acknowledgements for the specified mode
        """
        try:
            prompts = self.load_persona_prompts(persona_name)
            
            # Check for SSML acknowledgements if voice_ssml mode
            if mode == 'voice_ssml':
                # First check in the stages file for acknowledgements_ssml
                stages = prompts.get('stages', {})
                if 'acknowledgements_ssml' in stages:
                    return stages['acknowledgements_ssml']
                
                # Also check for stages_ssml file (backward compatibility)
                ssml_prompts = prompts.get('stages_ssml', {})
                if 'acknowledgements_ssml' in ssml_prompts:
                    return ssml_prompts['acknowledgements_ssml']
            
            # Check regular acknowledgements
            stages = prompts.get('stages', {})
            if 'acknowledgements' in stages:
                return stages['acknowledgements']
            
            return {}
        except Exception:
            return {}
    
    def get_system_prompt(self, persona_name: str) -> str:
        """Get the system prompt for a persona"""
        try:
            prompts = self.load_persona_prompts(persona_name)
            system = prompts.get('system', {})
            if isinstance(system, dict):
                return system.get('prompt', '')
            return str(system) if system else ''
        except Exception:
            return ''


# Global prompt loader instance
prompt_loader = PromptLoader()