"""Persona-based LLM provider that integrates conversation flows and personas."""

import asyncio
import time
from typing import Optional, Dict, Any, List, Callable
from dataclasses import dataclass
from loguru import logger
import random

from app.services.core.interfaces import LLMInterface
from app.services.personas import framework
from app.services.personas.emily_it import ITLiaisonPersona, EmilyITPersona
from app.services.personas.sarah_compliance import SarahCompliancePersona
from app.services.personas.jeremy_security import JeremySecurityPersona
from app.services.personas.marta_infosec import MartaInfoSecPersona
from app.services.personas.badge_auditor import BadgeAuditorPersona
from app.services.callflows import (
    conversation_manager,
    persona_flow_factory,
    persona_flow_adapter
)
from app.services.callflows.compliance_representative_flow import ComplianceRepresentativeFlow
from app.services.callflows.it_liaison_flow import ITLiaisonFlow
from app.services.competition import (
    async_objective_assessor,
    scoring_system
)
from app.prompts.prompt_loader import prompt_loader


@dataclass
class PersonaContext:
    """Context for a persona-based conversation."""
    persona_id: str
    persona_instance: Any
    conversation_manager: Any
    flow_adapter: Any
    objective_assessor: Optional[Any] = None
    conversation_history: List[Dict[str, str]] = None
    current_state: str = "opening"
    collected_data: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.conversation_history is None:
            self.conversation_history = []
        if self.collected_data is None:
            self.collected_data = {}


class PersonaLLMService(LLMInterface):
    """
    Persona-based LLM service that uses conversation flows and personas.
    This service integrates with the existing stt_text_queue without modification.
    """
    
    def __init__(self):
        """Initialize the persona LLM service."""
        self._initialized = False
        self.contexts: Dict[str, PersonaContext] = {}
        self.response_callbacks: List[Callable] = []
        
        # Initialize persona factory
        self.persona_factory = persona_flow_factory.PersonaFlowFactory()
        
        # Initialize prompt loader
        self.prompts = None
        
        # Competition mode settings
        self.competition_mode = False
        self.objective_assessor = None
        self.scoring_system = None
        
        logger.info("PersonaLLMService initialized")
    
    async def initialize(self) -> None:
        """Initialize the LLM service."""
        if self._initialized:
            return
        
        try:
            # Load prompts
            self.prompts = prompt_loader
            
            # Initialize competition components if needed
            if self.competition_mode:
                self.objective_assessor = async_objective_assessor.AsyncObjectiveAssessor()
                self.scoring_system = scoring_system.ScoringSystem()
            
            self._initialized = True
            logger.info("PersonaLLMService initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize PersonaLLMService: {e}")
            raise
    
    async def shutdown(self) -> None:
        """Shutdown the LLM service."""
        logger.info("Shutting down PersonaLLMService")
        self.contexts.clear()
        self._initialized = False
    
    def create_context(
        self,
        session_id: str,
        persona: Dict[str, Any],
        pretext: Dict[str, Any]
    ) -> Any:
        """
        Create conversation context for a session.
        
        Args:
            session_id: Unique session identifier
            persona: Persona configuration
            pretext: Pretext/scenario configuration
        """
        try:
            # Get persona name to determine type
            persona_name = persona.get('name', '').lower() if persona else ''
            persona_id = persona.get('id', session_id)
            
            # Determine persona type from the 4 official IDs only
            if persona_id == 'sarah_compliance':
                persona_type = 'sarah'
            elif persona_id == 'emily_it':
                persona_type = 'emily'
            elif persona_id == 'jeremy_security':
                persona_type = 'jeremy'
            elif persona_id == 'marta_infosec':
                persona_type = 'marta'
            else:
                # Default to sarah for unknown personas
                persona_type = 'sarah'
                logger.warning(f"Unknown persona_id '{persona_id}', defaulting to sarah")
            
            # Create persona instance based on type
            persona_instance = self._create_persona_instance(persona_type, persona)
            
            # Create conversation manager for the persona
            conv_manager = self._create_conversation_manager(persona_type)
            
            # Create the appropriate callflow based on persona
            callflow = None
            if persona_type == 'sarah':
                # Use Compliance Representative Flow for Sarah
                callflow = ComplianceRepresentativeFlow(natural_mode=True)
                logger.info(f"Using ComplianceRepresentativeFlow for {persona_name or session_id}")
            elif persona_type == 'emily':
                # Use IT Liaison Flow for Emily
                callflow = ITLiaisonFlow(natural_mode=True)
                logger.info(f"Using ITLiaisonFlow for {persona_name or session_id}")
            
            # Create flow adapter - if we have a specific callflow, use it directly
            if callflow:
                # For specific callflows, we can use them directly
                flow_adapter = callflow
            else:
                # Fallback to generic flow adapter for other personas
                from app.services.callflows.persona_flow_adapter import PersonaFlowConfig
                from app.services.personas.framework import ConversationState
                flow_config = PersonaFlowConfig(
                    persona_name=persona.get('name', 'Assistant'),
                    company=persona.get('company', 'Tech Support'),
                    role=persona.get('role', 'Support Agent'),
                    tone=persona.get('tone', 'friendly'),
                    objectives=pretext.get('objectives', []),
                    core_flow_states=[ConversationState.OPENING],
                    enable_verification=True,
                    enable_fallback=True
                )
                
                flow_adapter = persona_flow_adapter.PersonaFlowAdapter(
                    persona=persona_instance,
                    flow_config=flow_config
                )
            
            # Create objective assessor if in competition mode
            obj_assessor = None
            if self.competition_mode and self.objective_assessor:
                obj_assessor = self.objective_assessor
                obj_assessor.set_objectives(pretext.get('objectives', []))
            
            # Create and store context
            context = PersonaContext(
                persona_id=persona_id,
                persona_instance=persona_instance,
                conversation_manager=conv_manager,
                flow_adapter=flow_adapter,
                objective_assessor=obj_assessor
            )
            
            self.contexts[session_id] = context
            
            logger.info(f"Created persona context for session {session_id} with persona {persona_id}")
            return context
            
        except Exception as e:
            logger.error(f"Error creating context for session {session_id}: {e}")
            raise
    
    async def generate_response(
        self,
        text: str,
        session_id: str,
        streaming: bool = True
    ) -> Dict[str, Any]:
        """
        Generate response for user input using persona-based conversation flow.
        This method is called by _process_stt_text() in CallSession when text
        is pulled from stt_text_queue.
        
        Args:
            text: User input text from stt_text_queue
            session_id: Session ID for context
            streaming: Whether to stream tokens (not used in persona mode)
            
        Returns:
            Response with generated text
        """
        start_time = time.time()
        
        try:
            # Get or create context
            if session_id not in self.contexts:
                # Try to extract persona from session_id if it contains one
                persona_id = "sarah_compliance"  # Default to Sarah
                if "emily" in session_id.lower():
                    persona_id = "emily_it"
                elif "jeremy" in session_id.lower():
                    persona_id = "jeremy_security"
                elif "marta" in session_id.lower():
                    persona_id = "marta_infosec"
                elif "sarah" in session_id.lower():
                    persona_id = "sarah_compliance"
                
                logger.warning(f"No context found for session {session_id}, creating with persona {persona_id}")
                self.create_context(
                    session_id,
                    {"id": persona_id, "type": persona_id.split('_')[0]},
                    {"objectives": []}
                )
            
            context = self.contexts[session_id]
            
            # Process through flow adapter
            response_text = await self._process_with_persona(text, context)
            
            # Update conversation history
            context.conversation_history.append({"role": "user", "content": text})
            context.conversation_history.append({"role": "assistant", "content": response_text})
            
            # Assess objectives if in competition mode
            if context.objective_assessor:
                assessment = await context.objective_assessor.assess_conversation(
                    context.conversation_history
                )
                if assessment:
                    logger.info(f"Objective assessment: {assessment}")
            
            # Calculate latency
            latency = time.time() - start_time
            
            # Prepare response
            response = {
                "text": response_text,
                "response": response_text,  # Add response field for compatibility
                "session_id": session_id,
                "latency": latency,
                "persona": context.persona_id,
                "state": context.current_state,
                "streaming": False,  # Persona responses are not streamed
                "type": "complete"  # Add type field for callback detection
            }
            
            # Notify callbacks
            for callback in self.response_callbacks:
                try:
                    if asyncio.iscoroutinefunction(callback):
                        await callback(response)
                    else:
                        callback(response)
                except Exception as e:
                    logger.error(f"Error in response callback: {e}")
            
            logger.debug(f"Generated persona response in {latency:.2f}s for session {session_id}")
            return response
            
        except Exception as e:
            logger.error(f"Error generating response for session {session_id}: {e}")
            # Return a fallback response
            return {
                "text": "I apologize, but I'm having some technical difficulties. Could you please repeat that?",
                "session_id": session_id,
                "error": str(e)
            }
    
    def add_response_callback(self, callback: Callable) -> None:
        """Add callback for LLM responses."""
        self.response_callbacks.append(callback)
        logger.debug(f"Added response callback: {callback.__name__}")
    
    def clear_context(self, session_id: str) -> None:
        """Clear conversation context for a session."""
        if session_id in self.contexts:
            del self.contexts[session_id]
            logger.info(f"Cleared context for session {session_id}")
    
    def get_status(self) -> Dict[str, Any]:
        """Get LLM service status."""
        return {
            "initialized": self._initialized,
            "provider": "persona",
            "active_sessions": len(self.contexts),
            "competition_mode": self.competition_mode,
            "available_personas": [
                "emily_it", "sarah_compliance", 
                "jeremy_security", "marta_infosec", 
                "badge_auditor"
            ]
        }
    
    @property
    def is_initialized(self) -> bool:
        """Check if service is initialized."""
        return self._initialized
    
    async def predict_response(
        self,
        partial_text: str,
        session_id: str,
        confidence_threshold: float = 0.7
    ) -> Optional[Dict[str, Any]]:
        """
        Predict likely response based on partial user input.
        
        Args:
            partial_text: Partial user input text
            session_id: Session ID for context
            confidence_threshold: Minimum confidence for prediction
            
        Returns:
            Predicted response with text and confidence, or None
        """
        try:
            if not partial_text or len(partial_text.strip()) < 3:
                return None
            
            # Get context if exists
            context = self.contexts.get(session_id)
            if not context:
                return None
            
            # Analyze partial text for intent patterns
            partial_lower = partial_text.lower()
            predicted_response = None
            confidence = 0.0
            
            # Common greeting patterns
            if any(greeting in partial_lower for greeting in ["hello", "hi", "hey", "good"]):
                if context.persona_id == "sarah_compliance":
                    predicted_response = "Hello! This is Sarah from the compliance department. How can I assist you today?"
                elif context.persona_id == "emily_it":
                    predicted_response = "Hi! This is Emily from IT support. What can I help you with?"
                else:
                    predicted_response = "Hello! How can I help you today?"
                confidence = 0.85
            
            # Question patterns
            elif "?" in partial_text or any(q in partial_lower for q in ["what", "where", "when", "why", "how", "who"]):
                predicted_response = "Let me check that for you."
                confidence = 0.75
            
            # Confirmation patterns
            elif any(word in partial_lower for word in ["yes", "yeah", "sure", "okay", "alright"]):
                predicted_response = "Great! Let me proceed with that."
                confidence = 0.8
            
            # Denial patterns
            elif any(word in partial_lower for word in ["no", "not", "don't", "won't", "can't"]):
                predicted_response = "I understand. Let me see what else I can help you with."
                confidence = 0.75
            
            # Help request patterns
            elif any(word in partial_lower for word in ["help", "assist", "support", "problem", "issue"]):
                predicted_response = "I'm here to help. Can you tell me more about what you're experiencing?"
                confidence = 0.85
            
            # Check if confidence meets threshold
            if confidence >= confidence_threshold and predicted_response:
                return {
                    "text": predicted_response,
                    "confidence": confidence,
                    "session_id": session_id,
                    "partial_input": partial_text,
                    "persona": context.persona_id
                }
            
            return None
            
        except Exception as e:
            logger.error(f"Error predicting response: {e}")
            return None
    
    # Private helper methods
    
    def _create_persona_instance(self, persona_type: str, config: Dict[str, Any]) -> Any:
        """Create a persona instance based on type."""
        persona_map = {
            "emily": EmilyITPersona,
            "emily_it": EmilyITPersona,  # Changed from ITLiaisonPersona to EmilyITPersona for consistency
            "emily_it_support": EmilyITPersona,  # Added for compatibility
            "sarah": SarahCompliancePersona,
            "sarah_compliance": SarahCompliancePersona,
            "jeremy": JeremySecurityPersona,
            "jeremy_security": JeremySecurityPersona,
            "jeremy_soc": JeremySecurityPersona,  # Added for compatibility
            "marta": MartaInfoSecPersona,
            "marta_infosec": MartaInfoSecPersona,
            "marta_endpoint": MartaInfoSecPersona,  # Added for compatibility
            "badge_auditor": BadgeAuditorPersona
        }
        
        PersonaClass = persona_map.get(persona_type)
        if not PersonaClass:
            logger.warning(f"Unknown persona type: {persona_type}, using Emily as default")
            PersonaClass = EmilyITPersona
        
        return PersonaClass()
    
    def _create_conversation_manager(self, persona_type: str) -> Any:
        """Create a conversation manager for the persona."""
        # Map persona types to conversation manager persona types
        persona_type_map = {
            "emily": conversation_manager.PersonaType.EMILY,
            "sarah": conversation_manager.PersonaType.SARAH
        }
        
        manager_type = persona_type_map.get(
            persona_type, 
            conversation_manager.PersonaType.EMILY
        )
        
        return conversation_manager.ConversationManager(persona_type=manager_type)
    
    async def _process_with_persona(self, text: str, context: PersonaContext) -> str:
        """Process user input through persona conversation flow."""
        try:
            # Check if flow_adapter is a specific callflow
            if isinstance(context.flow_adapter, ComplianceRepresentativeFlow):
                # ComplianceRepresentativeFlow has different signature
                from app.services.personas.framework import ConversationState
                
                # Get current state - properly handle string or enum
                if not context.current_state or context.current_state == "opening":
                    current_state = ConversationState.OPENING
                else:
                    # Try to convert string to enum
                    try:
                        if isinstance(context.current_state, str):
                            # Handle both enum name and value
                            current_state = ConversationState[context.current_state.upper()] if hasattr(ConversationState, context.current_state.upper()) else ConversationState.OPENING
                        else:
                            current_state = context.current_state
                    except (KeyError, AttributeError):
                        current_state = ConversationState.OPENING
                
                logger.debug(f"Current state before: {current_state}, context.current_state: {context.current_state}")
                logger.debug(f"Using ComplianceRepresentativeFlow for persona: {context.persona_id}")
                response_text, next_state, _ = context.flow_adapter.handle_user_response(current_state, text)
                logger.debug(f"Next state from flow: {next_state}")
                logger.debug(f"Response from flow (first 200 chars): '{response_text[:200] if response_text else 'None'}...'")
                
                # Update state
                if next_state:
                    context.current_state = str(next_state.value) if hasattr(next_state, 'value') else str(next_state)
                    logger.debug(f"Updated context.current_state to: {context.current_state}")
                
                # Return the response
                return response_text if response_text else self._generate_fallback_response(text, context)
            
            elif isinstance(context.flow_adapter, ITLiaisonFlow):
                # ITLiaisonFlow returns (state, response)
                next_state, response_text = context.flow_adapter.handle_user_response(text)
                
                # Update state
                if next_state:
                    context.current_state = str(next_state.value) if hasattr(next_state, 'value') else str(next_state)
                
                # Return the response
                return response_text if response_text else self._generate_fallback_response(text, context)
            
            # Use generic flow adapter to process input
            elif context.flow_adapter:
                if hasattr(context.flow_adapter, 'process_input'):
                    response = await context.flow_adapter.process_input(
                        text,
                        context.current_state,
                        context.collected_data
                    )
                else:
                    # Fallback for flow adapters without async process_input
                    response = context.flow_adapter.process_input(
                        text,
                        context.current_state,
                        context.collected_data
                    )
                
                # Update state if changed
                if hasattr(response, 'next_state'):
                    context.current_state = response.next_state
                
                # Extract response text
                if isinstance(response, dict):
                    return response.get('text', response.get('response', str(response)))
                elif hasattr(response, 'text'):
                    return response.text
                else:
                    return str(response)
            
            # Fallback to conversation manager
            elif context.conversation_manager:
                response = context.conversation_manager.generate_response(
                    text,
                    context=context.collected_data
                )
                return response
            
            # Final fallback
            else:
                return self._generate_fallback_response(text, context)
                
        except Exception as e:
            logger.error(f"Error processing with persona: {e}")
            return self._generate_fallback_response(text, context)
    
    def _generate_fallback_response(self, text: str, context: PersonaContext) -> str:
        """Generate a fallback response when normal processing fails."""
        fallback_responses = [
            "I understand. Let me help you with that.",
            "Thank you for that information. Could you tell me more?",
            "I see. Let me check on that for you.",
            "That's interesting. Can you provide more details?",
            "I appreciate your patience. Let me look into this."
        ]
        
        # Try to use persona-specific fallback if available
        if context.persona_instance and hasattr(context.persona_instance, 'get_fallback_response'):
            try:
                return context.persona_instance.get_fallback_response(text)
            except:
                pass
        
        return random.choice(fallback_responses)


# For backwards compatibility
PersonaLLM = PersonaLLMService