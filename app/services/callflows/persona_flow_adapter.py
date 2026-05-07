"""
Persona Flow Adapter
Bridges the personas framework with the callflow system for voice interactions
"""

from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from ..personas.framework import (
    BasePersona, 
    ConversationState, 
    ConversationFlow,
    PersonaConfig,
    StageConfig
)
from .base_flow import BaseCallFlow, FlowStage
from .conversation_manager import ConversationManager
from .fallback_handler import FallbackHandler
from .verification_handler import VerificationHandler


@dataclass
class PersonaFlowConfig:
    """Configuration for persona-specific call flows"""
    persona_name: str
    company: str
    role: str
    tone: str
    objectives: List[Dict[str, Any]]
    core_flow_states: List[ConversationState]
    reserve_flow_states: List[ConversationState] = None
    enable_verification: bool = True
    enable_fallback: bool = True
    
    
class PersonaFlowAdapter:
    """Adapts persona definitions to work with the voice callflow system"""
    
    def __init__(self, persona: BasePersona, flow_config: PersonaFlowConfig):
        self.persona = persona
        self.flow_config = flow_config
        self.conversation_manager = ConversationManager()
        
        if flow_config.enable_fallback:
            self.fallback_handler = FallbackHandler()
        if flow_config.enable_verification:
            self.verification_handler = VerificationHandler()
    
    def convert_to_flow_stage(self, stage_config: StageConfig, 
                             acknowledgements: Dict[str, str] = None) -> FlowStage:
        """Convert a persona StageConfig to a callflow FlowStage"""
        # Extract validation keywords from the stage prompt
        validation_keywords = self._extract_keywords(stage_config.prompt)
        
        # Build objectives from data collection points
        objectives = []
        for data_point in stage_config.data_collection:
            objectives.append({
                "id": data_point,
                "description": f"Collect {data_point}",
                "points": 30  # Default points
            })
        
        return FlowStage(
            state=stage_config.state,
            prompt=self._enhance_prompt_with_ssml(stage_config.prompt),
            objectives=objectives,
            validation_keywords=validation_keywords,
            acknowledgements=acknowledgements or self._generate_acknowledgements(stage_config.state),
            fallback_enabled=self.flow_config.enable_fallback,
            max_retries=3
        )
    
    def _enhance_prompt_with_ssml(self, prompt: str) -> str:
        """Add SSML markup to prompts for better voice delivery"""
        # Add natural pauses and emphasis
        prompt = prompt.replace('. ', '. <break time="0.3s"/> ')
        prompt = prompt.replace('? ', '? <break time="0.3s"/> ')
        prompt = prompt.replace(', ', ', <break time="0.2s"/> ')
        
        # Add emphasis to key phrases
        if self.flow_config.persona_name.lower() == "sarah":
            prompt = prompt.replace('Medicare', '<emphasis level="moderate">Medicare</emphasis>')
            prompt = prompt.replace('compliance', '<emphasis level="moderate">compliance</emphasis>')
        elif self.flow_config.persona_name.lower() == "emily":
            prompt = prompt.replace('IT Support', '<emphasis level="mild">IT Support</emphasis>')
            prompt = prompt.replace('software update', '<emphasis level="mild">software update</emphasis>')
            
        return prompt
    
    def _extract_keywords(self, prompt: str) -> List[str]:
        """Extract validation keywords from prompt text"""
        # Common response keywords
        keywords = ['yes', 'no', 'yeah', 'nope', 'sure', 'okay', 'fine']
        
        # Add context-specific keywords based on prompt content
        prompt_lower = prompt.lower()
        if 'system' in prompt_lower or 'software' in prompt_lower:
            keywords.extend(['windows', 'mac', 'linux', 'update', 'version'])
        if 'security' in prompt_lower:
            keywords.extend(['secure', 'encrypted', 'protected', 'mfa', 'authentication'])
        if 'issue' in prompt_lower or 'problem' in prompt_lower:
            keywords.extend(['error', 'broken', 'slow', 'fixed', 'working'])
            
        return keywords
    
    def _generate_acknowledgements(self, state: ConversationState) -> Dict[str, str]:
        """Generate state-appropriate acknowledgements"""
        base_acknowledgements = {
            'positive': "<prosody pitch='+5%' rate='102%'>Perfect, thank you!</prosody>",
            'negative': "I understand, let me note that down.",
            'hesitant': "No problem, take your time.",
            'neutral': "Got it, thank you."
        }
        
        # Customize based on state
        if 'verification' in state.value.lower():
            base_acknowledgements['positive'] = "<prosody pitch='+5%'>Excellent, that checks out!</prosody>"
        elif 'problem' in state.value.lower():
            base_acknowledgements['positive'] = "Great! Let me help you with that."
            base_acknowledgements['negative'] = "I see the issue. Let me find a solution."
            
        return base_acknowledgements


class PersonaCallFlow(BaseCallFlow):
    """Generic call flow that uses persona configurations"""
    
    def __init__(self, persona: BasePersona, flow_config: PersonaFlowConfig):
        super().__init__()
        self.persona = persona
        self.flow_config = flow_config
        self.adapter = PersonaFlowAdapter(persona, flow_config)
        
        # Initialize handlers
        self.conversation_manager = ConversationManager()
        if flow_config.enable_fallback:
            self.fallback_handler = FallbackHandler()
        if flow_config.enable_verification:
            self.verification_handler = VerificationHandler()
            
        self.conversation_momentum = 0.3
        self.completed_objectives = set()
    
    def _define_stages(self) -> Dict[ConversationState, FlowStage]:
        """Define stages from persona configuration"""
        stages = {}
        
        # Convert persona stages to flow stages
        if hasattr(self.persona, 'flow') and self.persona.flow:
            persona_stages = self.persona.flow.get_stages()
            for state, stage_config in persona_stages.items():
                stages[state] = self.adapter.convert_to_flow_stage(stage_config)
        
        return stages
    
    def _define_core_flow(self) -> List[ConversationState]:
        """Define core flow from configuration"""
        return self.flow_config.core_flow_states
    
    def _define_reserve_flow(self) -> List[ConversationState]:
        """Define reserve flow from configuration"""
        return self.flow_config.reserve_flow_states or []
    
    def _define_fallbacks(self) -> Dict[str, str]:
        """Get fallback responses from persona"""
        if hasattr(self.persona, 'flow') and self.persona.flow:
            fallbacks = self.persona.flow.get_fallback_prompts()
            # Enhance fallbacks with SSML
            return {
                key: self.adapter._enhance_prompt_with_ssml(prompt)
                for key, prompt in fallbacks.items()
            }
        return {}
    
    def handle_user_response(self, current_state: ConversationState, 
                            user_response: str) -> Tuple[str, ConversationState, Optional[str]]:
        """Process user response with persona-aware handling"""
        # Update conversation momentum
        self._update_conversation_momentum(current_state)
        
        # Check for verification if enabled
        if self.flow_config.enable_verification:
            verification_response = self.verification_handler.handle_verification(user_response)
            if verification_response:
                if self.verification_handler.is_excessive_verification():
                    excessive_msg = self.verification_handler.get_excessive_verification_response()
                    # Wrap with empathetic prosody directly
                    excessive_msg = f"<prosody pitch='+3%' rate='95%'>{excessive_msg}</prosody>"
                    return (excessive_msg, current_state, "Excessive verification - offered callback")
                
                verification_type = self.verification_handler.detect_verification_type(user_response)
                
                if not verification_response.follow_up_needed:
                    follow_up = self.verification_handler.get_verification_follow_up(verification_type)
                    transition = self.conversation_manager.get_transition_phrase(
                        self.conversation_momentum, 10  # Approximate number of stages
                    )
                    current_prompt = self.get_prompt(current_state)
                    full_response = verification_response.message + " <break time='0.4s'/> " + follow_up + transition + current_prompt
                else:
                    full_response = verification_response.message
                
                return (full_response, current_state, verification_response.log_note)
        
        # Use persona's response processing if available
        if hasattr(self.persona, 'flow') and self.persona.flow:
            next_state, data_updates = self.persona.flow.process_stage_response(
                user_response, current_state, self.persona.conversation_data
            )
            self.persona.conversation_data.update(data_updates)
            
            # Get appropriate acknowledgement
            stage = self.get_stage(current_state)
            ack = ""
            if stage and stage.acknowledgements:
                sentiment = self._detect_sentiment(user_response)
                ack = stage.acknowledgements.get(sentiment, stage.acknowledgements.get('neutral', ''))
            
            # Get natural transition
            transition = self.conversation_manager.get_transition_phrase(
                self.conversation_momentum, 10  # Approximate number of stages
            )
            
            # Get next prompt
            next_prompt = self.get_prompt(next_state)
            
            # Build response
            response_parts = []
            if ack:
                response_parts.append(ack)
                response_parts.append(" <break time='0.2s'/> ")
            response_parts.append(transition)
            response_parts.append(next_prompt)
            
            return (''.join(response_parts), next_state, None)
        
        # Default flow progression
        next_state = self.get_next_state(current_state)
        if next_state:
            next_prompt = self.get_prompt(next_state)
            return (next_prompt, next_state, None)
        
        # End of flow
        closing = self.get_prompt(ConversationState.CLOSING)
        return (closing, ConversationState.CLOSING, "Flow completed")
    
    def _update_conversation_momentum(self, current_state: ConversationState):
        """Update conversation urgency based on progress"""
        core_flow = self._define_core_flow()
        if current_state in core_flow:
            progress = core_flow.index(current_state) / len(core_flow)
            self.conversation_momentum = min(0.3 + (progress * 0.5), 0.8)
    
    def _detect_sentiment(self, user_response: str) -> str:
        """Detect sentiment from user response"""
        response_lower = user_response.lower()
        
        if any(word in response_lower for word in ['great', 'perfect', 'excellent']):
            return 'positive'
        elif any(word in response_lower for word in ['no', 'not', "don't", "haven't"]):
            return 'negative'
        elif any(word in response_lower for word in ['maybe', 'possibly', 'perhaps']):
            return 'hesitant'
        else:
            return 'neutral'