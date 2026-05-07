"""
Base Call Flow Class
Defines the structure for conversation flows
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from ..personas.framework import ConversationState


@dataclass
class FlowStage:
    """Represents a stage in the conversation flow"""
    state: ConversationState
    prompt: str
    objectives: List[Dict[str, str]]  # List of objectives for this stage
    next_states: Dict[str, ConversationState] = None  # Conditional transitions
    validation_keywords: List[str] = None  # Keywords to validate responses
    acknowledgements: Dict[str, str] = field(default_factory=dict)  # Response acknowledgements
    fallback_enabled: bool = True  # Whether fallback handling is enabled for this stage
    max_retries: int = 2  # Maximum retry attempts before fallback escalation


class BaseCallFlow(ABC):
    """Base class for all call flows"""
    
    def __init__(self):
        self.stages = self._define_stages()
        self.core_flow = self._define_core_flow()
        self.reserve_flow = self._define_reserve_flow()
        self.fallback_responses = self._define_fallbacks()
    
    @abstractmethod
    def _define_stages(self) -> Dict[ConversationState, FlowStage]:
        """Define all conversation stages with prompts and objectives"""
        pass
    
    @abstractmethod
    def _define_core_flow(self) -> List[ConversationState]:
        """Define the core conversation flow sequence"""
        pass
    
    @abstractmethod
    def _define_reserve_flow(self) -> List[ConversationState]:
        """Define the reserve/backup flow sequence"""
        pass
    
    @abstractmethod
    def _define_fallbacks(self) -> Dict[str, str]:
        """Define fallback responses for various situations"""
        pass
    
    def get_stage(self, state: ConversationState) -> Optional[FlowStage]:
        """Get stage configuration for a given state"""
        return self.stages.get(state)
    
    def get_prompt(self, state: ConversationState) -> str:
        """Get the prompt for a specific state"""
        stage = self.get_stage(state)
        return stage.prompt if stage else ""
    
    def get_objectives(self, state: ConversationState) -> List[Dict[str, str]]:
        """Get objectives for a specific state"""
        stage = self.get_stage(state)
        return stage.objectives if stage else []
    
    def get_next_state(self, current_state: ConversationState, user_response: str = None) -> Optional[ConversationState]:
        """Determine the next state based on current state and user response"""
        # Check if current state is in core flow
        if current_state in self.core_flow:
            current_index = self.core_flow.index(current_state)
            if current_index < len(self.core_flow) - 1:
                return self.core_flow[current_index + 1]
        
        # Check if current state is in reserve flow
        elif current_state in self.reserve_flow:
            current_index = self.reserve_flow.index(current_state)
            if current_index < len(self.reserve_flow) - 1:
                return self.reserve_flow[current_index + 1]
        
        return None
    
    def should_transition_to_reserve(self, current_state: ConversationState) -> bool:
        """Check if we should transition from core to reserve flow"""
        if current_state in self.core_flow:
            current_index = self.core_flow.index(current_state)
            return current_index == len(self.core_flow) - 1
        return False