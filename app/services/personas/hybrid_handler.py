"""
Hybrid Conversation Handler
Combines structured flows with AI fallback for natural conversations
"""

from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass
from enum import Enum
import re
import torch
from .framework import ConversationState, BasePersona


class InterjectionType(Enum):
    """Types of interjections that might occur during structured flow"""
    CLARIFICATION = "clarification"  # "What do you mean by..."
    OBJECTION = "objection"  # "I don't think that's right"
    QUESTION = "question"  # "Why do you need this?"
    PERSONAL = "personal"  # "How's your day?" 
    TECHNICAL = "technical"  # "Can you explain how..."
    RESISTANCE = "resistance"  # "I don't have time"
    CONFUSION = "confusion"  # "I don't understand"
    OFF_TOPIC = "off_topic"  # Completely unrelated
    CONTINUATION = "continuation"  # Normal flow response


@dataclass
class InterjectionHandler:
    """Handles interjections and determines response strategy"""
    
    # Keywords that indicate different types of interjections
    INTERJECTION_PATTERNS = {
        InterjectionType.CLARIFICATION: [
            r"what do you mean",
            r"can you explain",
            r"i don't follow",
            r"clarify",
            r"what's that"
        ],
        InterjectionType.OBJECTION: [
            r"that's not right",
            r"i disagree",
            r"that's wrong",
            r"no, actually",
            r"incorrect"
        ],
        InterjectionType.QUESTION: [
            r"why do you",
            r"why are you",
            r"what's the purpose",
            r"why is this",
            r"how come"
        ],
        InterjectionType.PERSONAL: [
            r"how are you",
            r"how's your day",
            r"nice weather",
            r"did you watch",
            r"what do you think about"
        ],
        InterjectionType.TECHNICAL: [
            r"how does.*work",
            r"can you explain the",
            r"what technology",
            r"technical details",
            r"how is.*implemented"
        ],
        InterjectionType.RESISTANCE: [
            r"don't have time",
            r"too busy",
            r"call back later",
            r"not interested",
            r"leave me alone"
        ],
        InterjectionType.CONFUSION: [
            r"i'm confused",
            r"don't understand",
            r"what\?",
            r"huh\?",
            r"lost me"
        ]
    }
    
    def classify_interjection(self, user_input: str) -> InterjectionType:
        """Classify the type of interjection"""
        user_input_lower = user_input.lower().strip()
        
        # Check each pattern type
        for interjection_type, patterns in self.INTERJECTION_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, user_input_lower):
                    return interjection_type
        
        # Check if it's completely off-topic (no relevant keywords for current context)
        # This would need context awareness
        return InterjectionType.CONTINUATION
    
    def should_use_ai(self, interjection_type: InterjectionType, 
                      current_state: ConversationState) -> bool:
        """Determine if AI should handle this interjection"""
        
        # Always use AI for these types
        if interjection_type in [InterjectionType.PERSONAL, InterjectionType.OFF_TOPIC]:
            return True
        
        # Use AI for complex technical questions
        if interjection_type == InterjectionType.TECHNICAL:
            return True
        
        # For others, use structured responses if available
        return False
    
    def get_structured_response(self, interjection_type: InterjectionType, 
                              persona: BasePersona,
                              current_state: ConversationState) -> Optional[str]:
        """Get a structured response for common interjections"""
        
        if interjection_type == InterjectionType.CLARIFICATION:
            # Use persona's clarification fallback
            return persona.get_fallback_prompt("confusion")
        
        elif interjection_type == InterjectionType.RESISTANCE:
            # Use time pressure or resistance fallback
            return persona.get_fallback_prompt("resistance")
        
        elif interjection_type == InterjectionType.CONFUSION:
            # Restate in simpler terms
            return persona.get_fallback_prompt("confusion")
        
        elif interjection_type == InterjectionType.QUESTION:
            # Explain purpose based on persona
            return f"I understand your question. {persona.get_fallback_prompt('confusion')}"
        
        return None


class HybridConversationHandler:
    """Manages hybrid conversations with structured flow and AI fallback"""
    
    def __init__(self, persona: BasePersona, ai_model=None, ai_tokenizer=None):
        self.persona = persona
        self.ai_model = ai_model
        self.ai_tokenizer = ai_tokenizer
        self.interjection_handler = InterjectionHandler()
        self.conversation_context = []
        self.ai_enabled = ai_model is not None
    
    def process_response(self, user_input: str, current_state: ConversationState) -> Tuple[ConversationState, str, bool]:
        """
        Process user response with hybrid logic
        Returns: (new_state, response, used_ai)
        """
        
        # First, classify the interjection
        interjection_type = self.interjection_handler.classify_interjection(user_input)
        
        # If it's a normal continuation, use structured flow
        if interjection_type == InterjectionType.CONTINUATION:
            new_state, response = self.persona.process_response(user_input, current_state)
            return new_state, response, False
        
        # Check if we should use AI for this interjection
        should_use_ai = self.interjection_handler.should_use_ai(interjection_type, current_state)
        
        if should_use_ai and self.ai_enabled:
            # Generate AI response while maintaining persona
            response = self._generate_ai_response(user_input, current_state, interjection_type)
            # Stay in current state unless AI suggests otherwise
            return current_state, response, True
        else:
            # Try to get structured response for interjection
            structured_response = self.interjection_handler.get_structured_response(
                interjection_type, self.persona, current_state
            )
            
            if structured_response:
                # Return structured response, stay in current state
                return current_state, structured_response, False
            else:
                # Fallback to continuing the flow
                new_state, response = self.persona.process_response(user_input, current_state)
                return new_state, response, False
    
    def _generate_ai_response(self, user_input: str, current_state: ConversationState, 
                            interjection_type: InterjectionType) -> str:
        """Generate AI response that maintains persona while handling interjection"""
        
        if not self.ai_enabled:
            return "I understand your question. Let me continue with what we need to cover."
        
        # Build context-aware prompt
        system_prompt = self.persona.get_system_prompt()
        
        # Add interjection handling instructions
        interjection_prompt = f"""
The user has interjected with a {interjection_type.value}. 
Respond briefly while maintaining your persona, then guide back to the current task.
Current state: {current_state.value}
"""
        
        combined_prompt = f"{system_prompt}\n\n{interjection_prompt}"
        
        # Format for the model
        messages = f"<|system|>\n{combined_prompt}<|end|>\n"
        messages += f"<|user|>\n{user_input}<|end|>\n"
        messages += "<|assistant|>\n"
        
        # Generate response (simplified version)
        inputs = self.ai_tokenizer(messages, return_tensors="pt")
        
        with torch.no_grad():
            outputs = self.ai_model.generate(
                **inputs,
                max_new_tokens=100,  # Keep responses brief
                temperature=0.7,
                do_sample=True
            )
        
        response = self.ai_tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        return response.strip()
    
    def add_context(self, role: str, content: str):
        """Add to conversation context for better AI responses"""
        self.conversation_context.append({"role": role, "content": content})
        # Keep context limited
        if len(self.conversation_context) > 10:
            self.conversation_context = self.conversation_context[-10:]


# Example responses for common interjections
HYBRID_RESPONSE_TEMPLATES = {
    "personal_redirect": "{brief_acknowledgment} I appreciate the friendly chat! Now, {return_to_task}",
    "clarification_provided": "Of course! {explanation} Does that help clarify? {continue_prompt}",
    "objection_handled": "I understand your concern. {acknowledgment} {alternative_approach}",
    "resistance_addressed": "{empathy} {flexibility} {importance}",
}