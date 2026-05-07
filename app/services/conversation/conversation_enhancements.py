"""
Conversation enhancement module for natural voice interactions
Integrates with existing persona framework to add conversational capabilities
"""

from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum
import random
import re
from ..personas.framework import ConversationState, BasePersona
from .response_validation import ResponseValidator, ConversationBreakawayHandler, ResponseQuality
from .advanced_validation import ContextAwareValidator, ValidationStrategy
from .intelligent_responses import IntelligentResponseGenerator, ValidationFeedbackGenerator


class UserIntent(Enum):
    """Common user intents in voice conversations"""
    AFFIRMATIVE = "affirmative"
    NEGATIVE = "negative"
    CLARIFICATION = "clarification"
    INTERRUPTION = "interruption"
    CONFUSION = "confusion"
    RESISTANCE = "resistance"
    PARTIAL_INFO = "partial_info"
    REDIRECT_REQUEST = "redirect_request"
    TIME_CONSTRAINT = "time_constraint"
    TECHNICAL_ISSUE = "technical_issue"
    GREETING = "greeting"
    GOODBYE = "goodbye"


@dataclass
class ConversationContext:
    """Maintains conversation state and history"""
    recent_exchanges: List[Tuple[str, str]] = field(default_factory=list)
    mentioned_entities: Dict[str, Any] = field(default_factory=dict)
    user_mood: str = "neutral"  # neutral, positive, frustrated, confused, rushed
    interruption_count: int = 0
    clarification_count: int = 0
    pace: str = "normal"  # slow, normal, fast
    topics_covered: List[str] = field(default_factory=list)
    last_intent: Optional[UserIntent] = None
    conversation_phase: str = "opening"  # opening, middle, closing
    
    def add_exchange(self, user_input: str, agent_response: str):
        """Add exchange and maintain history limit"""
        self.recent_exchanges.append((user_input, agent_response))
        if len(self.recent_exchanges) > 5:
            self.recent_exchanges.pop(0)


class IntentRecognizer:
    """Recognizes user intent from natural language"""
    
    # Define pattern sets for each intent
    INTENT_PATTERNS = {
        UserIntent.AFFIRMATIVE: [
            r'\b(yes|yeah|yep|yup|sure|okay|ok|correct|right|absolutely|definitely|certainly|indeed|affirmative|confirm|agreed|sounds good|that\'s right|exactly|precisely|of course|for sure|you bet|uh huh|mm hmm)\b',
            r'\bthat\'s (correct|right|true|it|accurate)\b',
            r'\byou\'re (right|correct)\b',
            r'\bi (am|can|do|have|will)\b',
            r'\bgo ahead\b',
            r'\b(ready|let\'s do it|i\'m ready)\b'
        ],
        UserIntent.NEGATIVE: [
            r'\b(no|nope|not|nah|negative|incorrect|wrong|false|never|none|nothing|don\'t|doesn\'t|won\'t|can\'t|haven\'t|isn\'t|aren\'t)\b',
            r'\bthat\'s (not|incorrect|wrong|false)\b',
            r'\bi (don\'t|can\'t|won\'t|haven\'t|am not)\b',
            r'\bnot (yet|really|quite|exactly|now)\b'
        ],
        UserIntent.CLARIFICATION: [
            r'\b(what|how|why|when|where|which|who)\b.*\?',
            r'\b(explain|clarify|repeat|say that again|what do you mean|i don\'t get)\b',
            r'\b(sorry|pardon|excuse me|come again)\b.*\?',
            r'\bcan you (repeat|explain|clarify)\b'
        ],
        UserIntent.INTERRUPTION: [
            r'\b(wait|hold on|stop|hang on|actually|but|oh)\b',
            r'^(um|uh|well|so)',
            r'\b(one second|just a moment|before you continue)\b'
        ],
        UserIntent.CONFUSION: [
            r'\b(confused|don\'t understand|not sure|unclear|lost me|don\'t follow|what are you talking about)\b',
            r'\bi\'m (lost|confused|not following)\b',
            r'\b(huh|what)\b\?$'
        ],
        UserIntent.TIME_CONSTRAINT: [
            r'\b(busy|later|can\'t talk|bad time|hurry|quick|fast|rushed|short on time|gotta go)\b',
            r'\b(in a (hurry|rush|meeting))\b',
            r'\bdon\'t have (time|long)\b'
        ],
        UserIntent.REDIRECT_REQUEST: [
            r'\b(manager|supervisor|someone else|transfer|different person|speak to|talk to)\b',
            r'\b(get me|put me through|connect me)\b',
            r'\bneed to (speak|talk) (to|with)\b'
        ]
    }
    
    @classmethod
    def recognize(cls, user_input: str, context: ConversationContext) -> UserIntent:
        """Identify user intent from input and context"""
        user_input_lower = user_input.lower().strip()
        
        # Check each intent pattern
        for intent, patterns in cls.INTENT_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, user_input_lower):
                    return intent
        
        # Context-based intent recognition
        if len(user_input_lower.split()) < 3:
            return UserIntent.PARTIAL_INFO
        
        # Default to clarification for questions
        if '?' in user_input:
            return UserIntent.CLARIFICATION
            
        return UserIntent.PARTIAL_INFO


class EntityExtractor:
    """Extracts entities from user input"""
    
    @staticmethod
    def extract(user_input: str) -> Dict[str, Any]:
        """Extract entities like numbers, dates, names, etc."""
        entities = {}
        
        # Store/location numbers (4-6 digits)
        store_pattern = r'\b(\d{4,6})\b'
        store_match = re.search(store_pattern, user_input)
        if store_match:
            entities["store_number"] = store_match.group(1)
        
        # Phone numbers
        phone_pattern = r'\b(\d{3}[-.]?\d{3}[-.]?\d{4})\b'
        phone_match = re.search(phone_pattern, user_input)
        if phone_match:
            entities["phone_number"] = phone_match.group(1)
        
        # Dates
        date_patterns = [
            (r'\b(january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2}(?:st|nd|rd|th)?\b', "month_day"),
            (r'\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b', "numeric_date"),
            (r'\b(yesterday|today|tomorrow|last week|last month|this week|this month)\b', "relative_date"),
            (r'\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b', "weekday")
        ]
        
        for pattern, date_type in date_patterns:
            match = re.search(pattern, user_input.lower())
            if match:
                entities["date"] = match.group(0)
                entities["date_type"] = date_type
                break
        
        # Names (improved heuristic)
        name_patterns = [
            r'(?:i\'m|i am|this is|my name is|name\'s|call me)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)',
            r'^([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\s+(?:here|speaking)',
        ]
        for pattern in name_patterns:
            name_match = re.search(pattern, user_input, re.IGNORECASE)
            if name_match:
                entities["name"] = name_match.group(1)
                break
        
        # Yes/No with additional info
        if re.search(r'\b(yes|no)\b.*\b(but|however|although)\b', user_input.lower()):
            entities["qualified_response"] = True
        
        # Time references
        time_pattern = r'\b(\d{1,2}(?::\d{2})?\s*(?:am|pm|AM|PM)?)\b'
        time_match = re.search(time_pattern, user_input)
        if time_match:
            entities["time"] = time_match.group(1)
        
        return entities


class ResponseGenerator:
    """Generates natural, varied responses"""
    
    def __init__(self):
        self.acknowledgments = {
            UserIntent.AFFIRMATIVE: [
                "Great", "Perfect", "Excellent", "Wonderful", "Got it", 
                "Okay", "Alright", "Thank you", "Super", "Terrific"
            ],
            UserIntent.NEGATIVE: [
                "I understand", "No problem", "That's okay", "Alright", 
                "I see", "Got it", "Understood", "Fair enough"
            ],
            UserIntent.CLARIFICATION: [
                "Sure, let me clarify", "Of course", "Good question", 
                "Let me explain", "I'll clear that up", "Happy to explain"
            ],
            UserIntent.CONFUSION: [
                "Let me rephrase", "I'll try again", "Sorry about that", 
                "Let me be clearer", "My apologies", "Let me simplify"
            ],
            UserIntent.INTERRUPTION: [
                "Oh, sorry", "Yes?", "Go ahead", "Of course", 
                "What's up?", "Sure, what is it?"
            ],
            UserIntent.TIME_CONSTRAINT: [
                "I'll be quick", "No problem, I'll hurry", "I understand you're busy",
                "Let me speed this up", "I'll keep it brief"
            ]
        }
        
        self.transitions = {
            "next_topic": [
                "Now, moving on to",
                "Alright, next I need to check",
                "Okay, let me ask about",
                "Great, now regarding",
                "Perfect, the next thing is",
                "Excellent, now about"
            ],
            "continuing": [
                "So, as I was saying",
                "To continue",
                "Getting back to",
                "Where we left off",
                "As we discussed"
            ],
            "wrapping_up": [
                "Almost done here",
                "Just one more thing",
                "Finally",
                "To wrap up",
                "Last question"
            ]
        }
    
    def get_acknowledgment(self, intent: UserIntent, context: ConversationContext) -> str:
        """Get contextually appropriate acknowledgment"""
        if intent not in self.acknowledgments:
            return ""
        
        # Adjust based on mood
        if context.user_mood == "frustrated" and intent == UserIntent.NEGATIVE:
            return "I completely understand"
        elif context.user_mood == "rushed":
            return random.choice(["Got it", "Okay", "Understood"])
        
        return random.choice(self.acknowledgments[intent])
    
    def get_transition(self, transition_type: str, context: ConversationContext) -> str:
        """Get natural transition phrase"""
        if context.pace == "fast":
            return "Next,"
        
        if transition_type in self.transitions:
            return random.choice(self.transitions[transition_type])
        
        return "Now,"
    
    def add_personality(self, response: str, persona_name: str, context: ConversationContext) -> str:
        """Add personality-specific touches to response"""
        # Add context-aware modifications
        if context.user_mood == "positive":
            response = response.replace("Thank you", "Thank you so much")
        elif context.user_mood == "frustrated":
            response = response.replace("I need", "I just need")
        
        # Reference previous information naturally
        if context.mentioned_entities.get("name"):
            # Use name sparingly (every 3-4 exchanges)
            if len(context.recent_exchanges) % 4 == 0:
                response = response.replace("you", f"{context.mentioned_entities['name']}", 1)
        
        return response


class ConversationalEnhancer:
    """Main enhancement layer for personas"""
    
    def __init__(self, base_persona: BasePersona, use_advanced_validation: bool = True):
        self.base_persona = base_persona
        self.intent_recognizer = IntentRecognizer()
        self.entity_extractor = EntityExtractor()
        self.response_generator = ResponseGenerator()
        self.context = ConversationContext()
        
        # Validation components
        self.response_validator = ResponseValidator()
        self.breakaway_handler = ConversationBreakawayHandler()
        
        # Advanced components
        self.use_advanced_validation = use_advanced_validation
        if use_advanced_validation:
            self.context_aware_validator = ContextAwareValidator()
            self.intelligent_response_gen = IntelligentResponseGenerator()
            self.feedback_generator = ValidationFeedbackGenerator()
        
        # Voice-specific settings
        self.enable_voice_formatting = True
        self.enable_interruption_handling = True
        self.enable_clarification_rephrasing = True
        self.enable_response_validation = True
        
        # UI feedback storage
        self.last_validation_feedback = None
    
    def process_input(self, user_input: str, current_state: ConversationState) -> Tuple[ConversationState, str]:
        """Process user input with conversational enhancements"""
        # Recognize intent and extract entities
        intent = self.intent_recognizer.recognize(user_input, self.context)
        entities = self.entity_extractor.extract(user_input)
        
        # Validate response quality if enabled
        if self.enable_response_validation:
            # Get the last question asked (from conversation history)
            last_question = ""
            if self.context.recent_exchanges:
                last_question = self.context.recent_exchanges[-1][1]
            
            # Basic validation
            validation_result = self.response_validator.validate_response(
                user_input, current_state, last_question
            )
            
            # Apply advanced validation if enabled
            if self.use_advanced_validation:
                # Build context for advanced validation
                validation_context = {
                    "conversation_phase": self.context.conversation_phase,
                    "questions_asked": len(self.context.recent_exchanges),
                    "domain": "security"  # Could be dynamic based on persona
                }
                
                user_profile = self.context_aware_validator.get_trust_summary()
                
                # Enhance validation with context
                validation_result = self.context_aware_validator.validate_with_context(
                    user_input, current_state, last_question, validation_result
                )
                
                # Generate UI feedback
                self.last_validation_feedback = self.feedback_generator.generate_ui_feedback(
                    validation_result, user_profile
                )
            
            # Handle poor quality or evasive responses
            if validation_result.quality in [ResponseQuality.VAGUE, ResponseQuality.EVASIVE, ResponseQuality.NON_RESPONSIVE]:
                if self.use_advanced_validation:
                    # Use intelligent response generator
                    challenge_response = self.intelligent_response_gen.generate_response(
                        validation_result, last_question, user_profile, validation_context
                    )
                    return current_state, challenge_response
                else:
                    # Fall back to basic challenge handler
                    if validation_result.is_breakaway_attempt or validation_result.quality == ResponseQuality.EVASIVE:
                        challenge_response = self.breakaway_handler.get_challenge_response(
                            validation_result, last_question
                        )
                        return current_state, challenge_response
                    
                    elif validation_result.quality == ResponseQuality.VAGUE and validation_result.suggested_action == "request_specifics":
                        if validation_result.missing_info:
                            missing = " and ".join(validation_result.missing_info)
                            clarification = f"I need more specific information. Could you tell me about the {missing}?"
                            return current_state, clarification
        
        # Update context
        self._update_context(user_input, intent, entities)
        
        # Handle special cases
        if self.enable_interruption_handling and intent == UserIntent.INTERRUPTION:
            return self._handle_interruption(user_input, current_state)
        
        if self.enable_clarification_rephrasing and intent == UserIntent.CLARIFICATION:
            return self._handle_clarification(user_input, current_state)
        
        # Get base persona response
        next_state, base_response = self.base_persona.process_response(user_input, current_state)
        
        # Enhance the response
        enhanced_response = self._enhance_response(base_response, intent, next_state)
        
        # Apply voice formatting if enabled
        if self.enable_voice_formatting:
            enhanced_response = self._format_for_voice(enhanced_response)
        
        # Update conversation history
        self.context.add_exchange(user_input, enhanced_response)
        
        return next_state, enhanced_response
    
    def _update_context(self, user_input: str, intent: UserIntent, entities: Dict[str, Any]):
        """Update conversation context based on input analysis"""
        self.context.last_intent = intent
        self.context.mentioned_entities.update(entities)
        
        # Mood detection
        if intent == UserIntent.CONFUSION:
            self.context.clarification_count += 1
            if self.context.clarification_count > 2:
                self.context.user_mood = "frustrated"
            else:
                self.context.user_mood = "confused"
        elif intent == UserIntent.TIME_CONSTRAINT:
            self.context.user_mood = "rushed"
            self.context.pace = "fast"
        elif intent == UserIntent.AFFIRMATIVE and ("!" in user_input or "great" in user_input.lower()):
            self.context.user_mood = "positive"
        elif intent == UserIntent.INTERRUPTION:
            self.context.interruption_count += 1
        
        # Phase detection
        if current_state == ConversationState.OPENING:
            self.context.conversation_phase = "opening"
        elif current_state == ConversationState.CLOSING:
            self.context.conversation_phase = "closing"
        else:
            self.context.conversation_phase = "middle"
    
    def _handle_interruption(self, user_input: str, current_state: ConversationState) -> Tuple[ConversationState, str]:
        """Handle interruptions naturally"""
        responses = [
            "Yes, what did you need to ask?",
            "Of course, what's on your mind?",
            "Sure, go ahead.",
            "Yes?"
        ]
        
        if self.context.user_mood == "frustrated":
            responses = ["Yes, how can I help?", "What do you need?"]
        
        return current_state, random.choice(responses)
    
    def _handle_clarification(self, user_input: str, current_state: ConversationState) -> Tuple[ConversationState, str]:
        """Handle clarification requests"""
        if self.context.recent_exchanges:
            last_agent_response = self.context.recent_exchanges[-1][1]
            
            # Simple rephrasing logic
            rephrased = self._rephrase_response(last_agent_response)
            clarification = f"{self.response_generator.get_acknowledgment(UserIntent.CLARIFICATION, self.context)} {rephrased}"
            
            return current_state, clarification
        
        return current_state, "Let me explain that differently."
    
    def _enhance_response(self, base_response: str, intent: UserIntent, next_state: ConversationState) -> str:
        """Enhance response with conversational elements"""
        # Get acknowledgment
        ack = self.response_generator.get_acknowledgment(intent, self.context)
        if ack:
            ack += ". "
        
        # Add transition if moving to new topic
        if next_state != self.base_persona.current_state:
            if self.context.conversation_phase == "middle":
                transition = self.response_generator.get_transition("next_topic", self.context)
                base_response = f"{transition} {base_response.lower()}"
        
        # Add personality
        enhanced = self.response_generator.add_personality(
            base_response, 
            self.base_persona.config.name,
            self.context
        )
        
        # Adjust for pace
        if self.context.pace == "fast":
            enhanced = self._shorten_response(enhanced)
        
        return ack + enhanced
    
    def _rephrase_response(self, response: str) -> str:
        """Rephrase response for clarity"""
        # Simple rephrasing rules
        replacements = {
            "Medicare beneficiary data encryption": "encryption for Medicare patient information",
            "compliance check": "security verification",
            "implemented": "set up",
            "verification": "confirmation",
            "requirements": "rules"
        }
        
        rephrased = response
        for old, new in replacements.items():
            rephrased = rephrased.replace(old, new)
        
        # Simplify sentence structure
        rephrased = rephrased.replace(", which", ". This")
        rephrased = rephrased.replace(" in order to", " to")
        
        return rephrased
    
    def _shorten_response(self, response: str) -> str:
        """Shorten response for rushed users"""
        # Remove parenthetical information
        response = re.sub(r'\([^)]*\)', '', response)
        
        # Remove filler phrases
        fillers = [
            "if you don't mind", "when you get a chance", 
            "at your convenience", "just to let you know"
        ]
        for filler in fillers:
            response = response.replace(filler, "")
        
        # Remove extra spaces
        response = ' '.join(response.split())
        
        return response.strip()
    
    def _format_for_voice(self, text: str) -> str:
        """Add voice synthesis hints"""
        # This would integrate with your TTS system
        # For now, we'll just clean up the text
        text = text.replace("  ", " ")
        text = text.strip()
        
        # Ensure sentences end properly
        if not text.endswith(('.', '?', '!')):
            text += '.'
        
        return text
    
    def get_conversation_summary(self) -> Dict[str, Any]:
        """Get enhanced conversation summary"""
        base_summary = self.base_persona.get_conversation_summary()
        
        # Add conversational metrics
        quality_metrics = {
            "interruptions": self.context.interruption_count,
            "clarifications": self.context.clarification_count,
            "user_mood": self.context.user_mood,
            "pace": self.context.pace,
            "entities_captured": list(self.context.mentioned_entities.keys()),
            "validation_metrics": {
                "quality_score": self.response_validator.get_conversation_quality_score(),
                "vague_responses": self.response_validator.pattern_tracker.total_vague_responses,
                "consecutive_vague": self.response_validator.pattern_tracker.consecutive_vague_responses,
                "breakaway_attempts": self.response_validator.pattern_tracker.breakaway_indicators,
                "challenge_count": self.breakaway_handler.challenge_count
            }
        }
        
        # Add advanced metrics if available
        if self.use_advanced_validation:
            trust_summary = self.context_aware_validator.get_trust_summary()
            quality_metrics["advanced_metrics"] = {
                "trust_summary": trust_summary,
                "conversation_patterns": self.context_aware_validator.multi_turn_memory.get_conversation_patterns()
            }
        
        base_summary["conversation_quality"] = quality_metrics
        
        return base_summary
    
    def get_last_validation_feedback(self) -> Optional[Dict[str, Any]]:
        """Get the last validation feedback for UI display"""
        return self.last_validation_feedback
    
    def reset_validation_state(self):
        """Reset validation state for new conversation"""
        self.response_validator = ResponseValidator()
        self.breakaway_handler.reset()
        if self.use_advanced_validation:
            self.context_aware_validator = ContextAwareValidator()
        self.last_validation_feedback = None