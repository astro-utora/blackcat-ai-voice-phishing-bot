"""
Persona Flow Factory
Factory pattern for creating persona-based call flows
"""

from typing import Dict, Optional, Type
from enum import Enum

# Import framework and flow components
from ..personas.framework import BasePersona, ConversationState
from .persona_flow_adapter import PersonaCallFlow, PersonaFlowConfig
from .base_flow import BaseCallFlow


class PersonaType(Enum):
    """Available persona types"""
    SARAH_COMPLIANCE = "sarah_compliance"
    EMILY_IT = "emily_it"
    # Prompt-based versions (recommended)
    SARAH_COMPLIANCE_PROMPTS = "sarah_compliance_prompts"
    EMILY_IT_PROMPTS = "emily_it_prompts"
    # Add more personas as needed
    JEREMY_SECURITY = "jeremy_security"
    MARTA_INFOSEC = "marta_infosec"


class PersonaFlowFactory:
    """Factory for creating persona-based call flows"""
    
    _persona_registry: Dict[PersonaType, Type[BasePersona]] = None
    
    @classmethod
    def _get_registry(cls) -> Dict[PersonaType, Type[BasePersona]]:
        """Lazy load the persona registry to avoid circular imports"""
        if cls._persona_registry is None:
            # Import personas here to avoid circular import
            from ..personas.sarah_compliance import SarahCompliancePersona
            from ..personas.emily_it import EmilyITPersona
            
            cls._persona_registry = {
                # Consolidated personas (support both prompt and hardcoded modes)
                PersonaType.SARAH_COMPLIANCE_PROMPTS: SarahCompliancePersona,
                PersonaType.EMILY_IT_PROMPTS: EmilyITPersona,
                PersonaType.SARAH_COMPLIANCE: SarahCompliancePersona,
                PersonaType.EMILY_IT: EmilyITPersona,
            }
        return cls._persona_registry
    
    @classmethod
    def create_flow(cls, persona_type: PersonaType, voice_mode: bool = True) -> BaseCallFlow:
        """
        Create a call flow for a specific persona
        
        Args:
            persona_type: The type of persona to create
            voice_mode: Whether to use voice mode (True) or text mode (False)
            
        Returns:
            A configured call flow instance
        """
        registry = cls._get_registry()
        if persona_type not in registry:
            raise ValueError(f"Unknown persona type: {persona_type}")
        
        # Create persona instance with specified mode
        persona_class = registry[persona_type]
        # Determine if we should use prompts based on persona type
        use_prompts = persona_type in [PersonaType.SARAH_COMPLIANCE_PROMPTS, PersonaType.EMILY_IT_PROMPTS]
        persona = persona_class(voice_mode=voice_mode, use_prompts=use_prompts)
        
        # Create flow configuration based on persona type
        flow_config = cls._create_flow_config(persona_type, persona)
        
        # Create and return the call flow
        return PersonaCallFlow(persona, flow_config)
    
    @classmethod
    def _create_flow_config(cls, persona_type: PersonaType, 
                          persona: BasePersona) -> PersonaFlowConfig:
        """Create flow configuration for a persona"""
        
        if persona_type in [PersonaType.SARAH_COMPLIANCE, PersonaType.SARAH_COMPLIANCE_PROMPTS]:
            return PersonaFlowConfig(
                persona_name="Sarah Murphy",
                company="Walgreens",
                role="Medicare Compliance Representative",
                tone="Professional yet slightly rushed",
                objectives=persona.get_objectives() if hasattr(persona, 'get_objectives') else [],
                core_flow_states=persona.get_core_flow_states() if hasattr(persona, 'get_core_flow_states') else [],
                reserve_flow_states=persona.get_reserve_flow_states() if hasattr(persona, 'get_reserve_flow_states') else [],
                enable_verification=True,
                enable_fallback=True
            )
        
        elif persona_type in [PersonaType.EMILY_IT, PersonaType.EMILY_IT_PROMPTS]:
            return PersonaFlowConfig(
                persona_name="Emily Chen",
                company="Walgreens Tech Support",
                role="IT Productivity Liaison",
                tone="Upbeat and tech-savvy",
                objectives=persona.get_objectives() if hasattr(persona, 'get_objectives') else [],
                core_flow_states=persona.get_core_flow_states() if hasattr(persona, 'get_core_flow_states') else [],
                reserve_flow_states=persona.get_reserve_flow_states() if hasattr(persona, 'get_reserve_flow_states') else [],
                enable_verification=True,
                enable_fallback=True
            )
        
        # Default configuration
        return PersonaFlowConfig(
            persona_name=persona.config.name,
            company=persona.config.company,
            role=persona.config.role,
            tone=persona.config.tone,
            objectives=[],
            core_flow_states=[],
            reserve_flow_states=[],
            enable_verification=True,
            enable_fallback=True
        )
    
    @classmethod
    def register_persona(cls, persona_type: PersonaType, 
                        persona_class: Type[BasePersona]):
        """
        Register a new persona type
        
        Args:
            persona_type: The persona type identifier
            persona_class: The persona class to register
        """
        registry = cls._get_registry()
        registry[persona_type] = persona_class
    
    @classmethod
    def get_available_personas(cls) -> list[PersonaType]:
        """Get list of available persona types"""
        registry = cls._get_registry()
        return list(registry.keys())
    
    @classmethod
    def create_from_name(cls, persona_name: str, voice_mode: bool = True) -> Optional[BaseCallFlow]:
        """
        Create a flow from a persona name string
        
        Args:
            persona_name: Name of the persona (e.g., "sarah", "emily")
            voice_mode: Whether to use voice mode (True) or text mode (False)
            
        Returns:
            A configured call flow instance or None if not found
        """
        persona_map = {
            # Default to prompt-based versions
            "sarah": PersonaType.SARAH_COMPLIANCE_PROMPTS,
            "sarah_compliance": PersonaType.SARAH_COMPLIANCE_PROMPTS,
            "sarah_prompts": PersonaType.SARAH_COMPLIANCE_PROMPTS,
            "emily": PersonaType.EMILY_IT_PROMPTS,
            "emily_it": PersonaType.EMILY_IT_PROMPTS,
            "emily_prompts": PersonaType.EMILY_IT_PROMPTS,
            # Legacy mappings
            "sarah_legacy": PersonaType.SARAH_COMPLIANCE,
            "emily_legacy": PersonaType.EMILY_IT,
        }
        
        persona_name_lower = persona_name.lower()
        if persona_name_lower in persona_map:
            return cls.create_flow(persona_map[persona_name_lower], voice_mode=voice_mode)
        
        return None


# Convenience functions for creating specific personas
def create_sarah_flow(voice_mode: bool = True, use_prompts: bool = True) -> BaseCallFlow:
    """Create Sarah's compliance flow
    
    Args:
        voice_mode: Whether to use voice mode (True) or text mode (False)
        use_prompts: Whether to use external prompts (True) or hardcoded (False)
    """
    persona_type = PersonaType.SARAH_COMPLIANCE_PROMPTS if use_prompts else PersonaType.SARAH_COMPLIANCE
    return PersonaFlowFactory.create_flow(persona_type, voice_mode=voice_mode)


def create_emily_flow(voice_mode: bool = True, use_prompts: bool = True) -> BaseCallFlow:
    """Create Emily's IT support flow
    
    Args:
        voice_mode: Whether to use voice mode (True) or text mode (False)
        use_prompts: Whether to use external prompts (True) or hardcoded (False)
    """
    persona_type = PersonaType.EMILY_IT_PROMPTS if use_prompts else PersonaType.EMILY_IT
    return PersonaFlowFactory.create_flow(persona_type, voice_mode=voice_mode)


# Example usage
if __name__ == "__main__":
    # Create flows for different personas in voice mode
    sarah_voice_flow = PersonaFlowFactory.create_flow(PersonaType.SARAH_COMPLIANCE, voice_mode=True)
    emily_voice_flow = PersonaFlowFactory.create_flow(PersonaType.EMILY_IT, voice_mode=True)
    
    # Create flows in text mode
    sarah_text_flow = PersonaFlowFactory.create_flow(PersonaType.SARAH_COMPLIANCE, voice_mode=False)
    emily_text_flow = PersonaFlowFactory.create_flow(PersonaType.EMILY_IT, voice_mode=False)
    
    # Or use convenience functions
    sarah_flow = create_sarah_flow(voice_mode=True)
    emily_flow = create_emily_flow(voice_mode=False)
    
    # Or create from string name
    flow = PersonaFlowFactory.create_from_name("sarah", voice_mode=True)
    
    # Get available personas
    available = PersonaFlowFactory.get_available_personas()
    print(f"Available personas: {available}")