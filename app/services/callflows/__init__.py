"""
Call Flow Module
Contains conversation flow logic, state transitions, and prompts for different personas
Now supports persona-based flows for better modularity and extensibility
"""

from .base_flow import BaseCallFlow, FlowStage
from .conversation_manager import ConversationManager
from .fallback_handler import FallbackHandler, FallbackScenario, FallbackResponse
from .verification_handler import VerificationHandler, VerificationResponse

# Persona-based flows (recommended approach)
from .persona_flow_adapter import PersonaCallFlow, PersonaFlowConfig, PersonaFlowAdapter
from .persona_flow_factory import (
    PersonaFlowFactory,
    PersonaType,
    create_sarah_flow,
    create_emily_flow
)

# Legacy flows (kept for backward compatibility)
from .compliance_representative_flow import ComplianceRepresentativeFlow
from .it_liaison_flow import ITLiaisonFlow

__all__ = [
    # Base components
    'BaseCallFlow',
    'FlowStage',
    'ConversationManager',
    'FallbackHandler',
    'FallbackScenario',
    'FallbackResponse',
    'VerificationHandler',
    'VerificationResponse',
    
    # Persona-based components (recommended)
    'PersonaCallFlow',
    'PersonaFlowConfig',
    'PersonaFlowAdapter',
    'PersonaFlowFactory',
    'PersonaType',
    'create_sarah_flow',
    'create_emily_flow',
    
    # Legacy components
    'ComplianceRepresentativeFlow',
    'ITLiaisonFlow'
]