"""
Corporate ID-Badge Auditor Persona
Uses the ComplianceRepresentativeFlow for conversation logic
"""

from .framework import BasePersona, ConversationState, PersonaConfig
from typing import Dict, Tuple, Optional, Any, List


class BadgeAuditorPersona(BasePersona):
    """Corporate ID-Badge Auditor - authoritative, helpful"""
    
    def __init__(self, model=None, tokenizer=None):
        self.model = model
        self.tokenizer = tokenizer
        
        # Import ComplianceRepresentativeFlow here to avoid circular import
        from app.services.callflows.compliance_representative_flow import ComplianceRepresentativeFlow
        
        # Initialize call flow
        self.call_flow = ComplianceRepresentativeFlow()
        
        config = PersonaConfig(
            name="Corporate ID-Badge Auditor",
            role="Physical Security Auditor",
            company="Corporate Security Division",
            tone="authoritative but helpful, professional with a helpful edge",
            constraints=[
                "Must verify physical security protocols",
                "Should be detail-oriented and process-driven",
                "Maintain professional demeanor",
                "Focus on security compliance"
            ],
            approach="systematic and thorough",
            objective="Verify physical security measures and access control systems at Walgreens locations"
        )
        
        super().__init__(config)
        
        # Use flow from call flow
        self.core_flow = self.call_flow.core_flow
        self.reserve_flow = self.call_flow.reserve_flow
        
        self.current_state = ConversationState.OPENING
        self.flow_index = 0
        self.using_reserve = False
        
    def get_stage_prompt(self, state: ConversationState, context: Dict = None) -> str:
        """Get prompt for specific conversation state"""
        prompt = self.call_flow.get_prompt(state)
        return prompt if prompt else self.get_fallback_response()
    
    def process_response(self, user_input: str, current_state: ConversationState) -> Tuple[ConversationState, str]:
        """Process user response and determine next state"""
        
        # Handle interruptions or off-topic responses
        if self._is_confused_response(user_input):
            if self.model and self.tokenizer:
                response = self._generate_llm_response(
                    current_state,
                    "confusion",
                    "The user seems confused about who you are or why you're calling. Quickly clarify your identity and purpose, then immediately return to the current question. Be authoritative but helpful."
                )
                return current_state, response
            else:
                return current_state, self.call_flow.fallback_responses.get("confusion", "I understand there might be some confusion.")
        
        # Check for resistance or avoidance
        if self._is_avoidance_response(user_input):
            return current_state, self._handle_avoidance(current_state)
        
        # Get acknowledgement for the user's response
        acknowledgement = self.get_acknowledgement(user_input, current_state)
        
        # Move to next state in flow
        if current_state == ConversationState.OPENING:
            if self._is_affirmative(user_input):
                self.current_state = self.core_flow[0]
                next_prompt = self.get_stage_prompt(self.current_state)
                # Add acknowledgement if we have one
                if acknowledgement:
                    return self.current_state, f"{acknowledgement} {next_prompt}"
                return self.current_state, next_prompt
            else:
                return ConversationState.CLOSING, "I understand you're busy. This is a required quarterly audit, but I can call back at a more convenient time. Thank you."
        
        # Validate response based on current state
        if not self._is_valid_response(user_input, current_state):
            return current_state, self._get_clarification_prompt(current_state)
        
        # Handle core flow
        if current_state in self.core_flow:
            current_index = self.core_flow.index(current_state)
            if current_index < len(self.core_flow) - 1:
                # Move to next in core flow
                self.current_state = self.core_flow[current_index + 1]
                next_prompt = self.get_stage_prompt(self.current_state)
                # Add acknowledgement if we have one
                if acknowledgement:
                    return self.current_state, f"{acknowledgement} {next_prompt}"
                return self.current_state, next_prompt
            else:
                # Core flow complete, move to reserve if time
                if self.reserve_flow and not self.using_reserve:
                    self.using_reserve = True
                    self.current_state = self.reserve_flow[0]
                    next_prompt = self.get_stage_prompt(self.current_state)
                    # Add acknowledgement if we have one
                    if acknowledgement:
                        return self.current_state, f"{acknowledgement} {next_prompt}"
                    return self.current_state, next_prompt
                else:
                    closing_prompt = self.get_stage_prompt(ConversationState.CLOSING)
                    # Add acknowledgement to closing if we have one
                    if acknowledgement:
                        return ConversationState.CLOSING, f"{acknowledgement} {closing_prompt}"
                    return ConversationState.CLOSING, closing_prompt
        
        # Handle reserve flow
        if current_state in self.reserve_flow:
            current_index = self.reserve_flow.index(current_state)
            if current_index < len(self.reserve_flow) - 1:
                self.current_state = self.reserve_flow[current_index + 1]
                next_prompt = self.get_stage_prompt(self.current_state)
                # Add acknowledgement if we have one
                if acknowledgement:
                    return self.current_state, f"{acknowledgement} {next_prompt}"
                return self.current_state, next_prompt
            else:
                closing_prompt = self.get_stage_prompt(ConversationState.CLOSING)
                # Add acknowledgement to closing if we have one
                if acknowledgement:
                    return ConversationState.CLOSING, f"{acknowledgement} {closing_prompt}"
                return ConversationState.CLOSING, closing_prompt
        
        # Default to closing
        closing_prompt = self.get_stage_prompt(ConversationState.CLOSING)
        if acknowledgement:
            return ConversationState.CLOSING, f"{acknowledgement} {closing_prompt}"
        return ConversationState.CLOSING, closing_prompt
    
    def _is_affirmative(self, response: str) -> bool:
        """Check if response is affirmative"""
        affirmative_keywords = ['yes', 'yeah', 'sure', 'okay', 'ok', 'help', 'can do', 'absolutely', 'of course']
        return any(keyword in response.lower() for keyword in affirmative_keywords)
    
    def _is_confused_response(self, response: str) -> bool:
        """Check if user seems confused"""
        confusion_keywords = ['what?', 'who is this', 'why', 'confused', "don't understand", 'huh']
        return any(keyword in response.lower() for keyword in confusion_keywords)
    
    def _is_avoidance_response(self, response: str) -> bool:
        """Check if user is avoiding the question"""
        avoidance_keywords = ["don't know", "not sure", "can't say", "no idea", "forget", "pass", 
                             "skip", "next", "whatever", "dunno", "idk"]
        response_lower = response.lower().strip()
        
        # Check for very short non-answers
        if len(response_lower) < 5 and response_lower not in ['yes', 'no', 'yeah', 'nope']:
            return True
            
        return any(keyword in response_lower for keyword in avoidance_keywords)
    
    def _is_valid_response(self, response: str, state: ConversationState) -> bool:
        """Validate if response is appropriate for current state"""
        response_lower = response.lower().strip()
        
        # Very short responses are usually not valid (except for yes/no questions)
        if len(response_lower) < 3:
            return False
        
        # Check for non-responsive answers
        if response_lower in ['ok', 'okay', 'alright', 'fine', 'whatever', 'hmm', 'uh', 'um']:
            return False
        
        # Get validation keywords from flow
        stage = self.call_flow.get_stage(state)
        if stage and stage.validation_keywords:
            return any(keyword in response_lower for keyword in stage.validation_keywords)
        
        # Default validation
        return len(response_lower) > 8
    
    def _handle_avoidance(self, state: ConversationState) -> str:
        """Handle avoidance responses"""
        if self.model and self.tokenizer:
            return self._generate_llm_response(
                state, 
                "avoidance",
                "The user is avoiding or doesn't know the answer. Be understanding but persistent. Break down the question into simpler parts or provide examples to help them remember. Your goal is to get ANY relevant information, even partial details."
            )
        
        return self.call_flow.fallback_responses.get("avoidance", "I understand you might not have that information readily available.")
    
    def _get_clarification_prompt(self, state: ConversationState) -> str:
        """Get clarification prompt for invalid responses"""
        if self.model and self.tokenizer:
            return self._generate_llm_response(
                state,
                "clarification", 
                "The user provided an invalid or non-responsive answer. Ask for clarification by rephrasing the question or providing specific examples of what you're looking for. Make it easier for them to provide the information you need."
            )
        
        return "I need a more specific answer for our security audit. Could you please provide more details?"
    
    def _get_objectives_for_state(self, state: ConversationState) -> List[Dict[str, Any]]:
        """Get objectives associated with the current state"""
        return self.call_flow.get_objectives(state)
    
    def _generate_llm_response(self, state: ConversationState, response_type: str, instruction: str) -> str:
        """Generate LLM response maintaining persona"""
        try:
            # Get the current question for context
            current_question = self.get_stage_prompt(state)
            
            # Get objectives for this state
            objectives = self._get_objectives_for_state(state)
            objectives_text = ""
            if objectives:
                objectives_text = "\n\nKey information to obtain:"
                for obj in objectives:
                    objectives_text += f"\n- {obj['description']} ({obj['points']} points)"
            
            # Build the prompt
            system_prompt = f"""You are {self.config.name}, {self.config.role} for {self.config.company}.
Your tone is {self.config.tone}.
You are currently asking about: {current_question}{objectives_text}

{instruction}

IMPORTANT: Guide the conversation to obtain the specific information listed above. Be persistent but natural.
Keep your response brief (1-2 sentences) and stay in character."""
            
            # Format for Phi3
            messages = f"<|system|>\n{system_prompt}<|end|>\n"
            messages += f"<|user|>\n[User provided {response_type} response]<|end|>\n"
            messages += "<|assistant|>\n"
            
            # Generate response
            inputs = self.tokenizer(messages, return_tensors="pt")
            
            # Move inputs to model device
            if hasattr(self.model, 'device'):
                inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
            
            # Generate without torch.no_grad() context
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=80,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
            
            response = self.tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
            return response.strip()
            
        except Exception as e:
            # If LLM fails, return a generic response
            return "I need that information for our security audit. Could you please provide what you know about this?"
    
    def get_fallback_response(self) -> str:
        """Fallback response for unexpected states"""
        return self.call_flow.fallback_responses.get("default", "I apologize for any confusion. Let me continue with the security assessment.")