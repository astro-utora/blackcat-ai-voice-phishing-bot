"""
Intelligent response generation based on validation insights
"""

from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum
import random
from .response_validation import ResponseQuality, ValidationResult
from .advanced_validation import TrustLevel, ValidationStrategy


class ResponseTone(Enum):
    """Tone adjustments for responses"""
    FRIENDLY = "friendly"
    PROFESSIONAL = "professional"
    FIRM = "firm"
    EMPATHETIC = "empathetic"
    ENCOURAGING = "encouraging"
    AUTHORITATIVE = "authoritative"


class ResponseTactic(Enum):
    """Tactics for handling different situations"""
    CLARIFY = "clarify"
    REPHRASE = "rephrase"
    EXAMPLE = "example"
    BREAK_DOWN = "break_down"
    ACKNOWLEDGE = "acknowledge"
    REDIRECT = "redirect"
    ESCALATE = "escalate"


@dataclass
class ResponseStrategy:
    """Strategy for generating an intelligent response"""
    tone: ResponseTone
    tactic: ResponseTactic
    personalization_level: float  # 0.0 to 1.0
    urgency: str  # low, medium, high
    include_rationale: bool = False
    use_user_name: bool = False
    reference_previous: bool = False


class IntelligentResponseGenerator:
    """Generates contextually appropriate responses based on validation"""
    
    def __init__(self):
        self.response_templates = self._initialize_templates()
        self.tone_modifiers = self._initialize_tone_modifiers()
        self.personalization_cache = {}
    
    def generate_response(self,
                         validation_result: ValidationResult,
                         original_question: str,
                         user_profile: Dict[str, Any],
                         context: Dict[str, Any]) -> str:
        """Generate intelligent response based on validation and context"""
        
        # Determine response strategy
        strategy = self._determine_strategy(validation_result, user_profile, context)
        
        # Get base response template
        base_response = self._get_base_response(
            validation_result, original_question, strategy
        )
        
        # Apply tone modifications
        toned_response = self._apply_tone(base_response, strategy.tone)
        
        # Add personalization
        personalized = self._personalize_response(
            toned_response, user_profile, strategy
        )
        
        # Add contextual elements
        final_response = self._add_contextual_elements(
            personalized, context, strategy
        )
        
        return final_response
    
    def _determine_strategy(self, 
                          validation_result: ValidationResult,
                          user_profile: Dict[str, Any],
                          context: Dict[str, Any]) -> ResponseStrategy:
        """Determine optimal response strategy"""
        
        quality = validation_result.quality
        trust_level = user_profile.get("trust_level", "unknown")
        stress_level = user_profile.get("stress_level", "normal")
        phase = context.get("conversation_phase", "data_collection")
        
        # Handle different quality levels
        if quality == ResponseQuality.EVASIVE:
            if stress_level == "high":
                return ResponseStrategy(
                    tone=ResponseTone.EMPATHETIC,
                    tactic=ResponseTactic.REDIRECT,
                    personalization_level=0.8,
                    urgency="low",
                    include_rationale=True
                )
            else:
                return ResponseStrategy(
                    tone=ResponseTone.FIRM,
                    tactic=ResponseTactic.CLARIFY,
                    personalization_level=0.3,
                    urgency="high",
                    include_rationale=True
                )
        
        elif quality == ResponseQuality.VAGUE:
            if trust_level == "high":
                return ResponseStrategy(
                    tone=ResponseTone.ENCOURAGING,
                    tactic=ResponseTactic.EXAMPLE,
                    personalization_level=0.6,
                    urgency="medium"
                )
            else:
                return ResponseStrategy(
                    tone=ResponseTone.PROFESSIONAL,
                    tactic=ResponseTactic.BREAK_DOWN,
                    personalization_level=0.4,
                    urgency="medium"
                )
        
        elif quality == ResponseQuality.PARTIAL:
            return ResponseStrategy(
                tone=ResponseTone.FRIENDLY,
                tactic=ResponseTactic.ACKNOWLEDGE,
                personalization_level=0.7,
                urgency="low",
                reference_previous=True
            )
        
        # Default strategy
        return ResponseStrategy(
            tone=ResponseTone.PROFESSIONAL,
            tactic=ResponseTactic.CLARIFY,
            personalization_level=0.5,
            urgency="medium"
        )
    
    def _get_base_response(self, 
                         validation_result: ValidationResult,
                         original_question: str,
                         strategy: ResponseStrategy) -> str:
        """Get base response template"""
        
        tactic = strategy.tactic
        quality = validation_result.quality
        
        # Select appropriate template based on tactic
        if tactic == ResponseTactic.CLARIFY:
            if validation_result.missing_info:
                missing = validation_result.missing_info[0]
                return f"I specifically need information about the {missing}. {original_question}"
            else:
                return f"Let me clarify what I'm looking for. {original_question}"
        
        elif tactic == ResponseTactic.EXAMPLE:
            examples = self._get_relevant_examples(original_question)
            return f"For example, I'm looking for details like {examples}. Can you help me with that?"
        
        elif tactic == ResponseTactic.BREAK_DOWN:
            sub_questions = self._break_down_question(original_question)
            return f"Let me break this down. First, {sub_questions[0]}"
        
        elif tactic == ResponseTactic.ACKNOWLEDGE:
            return f"Thank you for that information. Now, could you also tell me about {validation_result.missing_info[0] if validation_result.missing_info else 'the other details'}?"
        
        elif tactic == ResponseTactic.REDIRECT:
            return "I understand this might be challenging. Would it be better if I spoke with someone else who has this information?"
        
        elif tactic == ResponseTactic.ESCALATE:
            return "I'll need to note this as incomplete. My supervisor will follow up to get the necessary information."
        
        # Default
        return "Could you provide more specific details?"
    
    def _apply_tone(self, response: str, tone: ResponseTone) -> str:
        """Apply tone modifications to response"""
        
        tone_modifiers = self.tone_modifiers.get(tone, {})
        
        # Apply prefix
        prefix = random.choice(tone_modifiers.get("prefixes", [""]))
        
        # Apply suffix
        suffix = random.choice(tone_modifiers.get("suffixes", [""]))
        
        # Apply word replacements
        replacements = tone_modifiers.get("replacements", {})
        for old, new in replacements.items():
            response = response.replace(old, new)
        
        return f"{prefix}{response}{suffix}".strip()
    
    def _personalize_response(self, 
                            response: str,
                            user_profile: Dict[str, Any],
                            strategy: ResponseStrategy) -> str:
        """Add personalization to response"""
        
        if strategy.personalization_level < 0.3:
            return response
        
        # Add name if available and appropriate
        if strategy.use_user_name and user_profile.get("name"):
            name = user_profile["name"]
            response = response.replace("you", f"{name}", 1)
        
        # Adjust for communication style
        comm_style = user_profile.get("communication_style", "balanced")
        if comm_style == "concise" and strategy.personalization_level > 0.6:
            # Shorten for concise communicators
            response = self._shorten_response(response)
        elif comm_style == "verbose":
            # Add more context for verbose communicators
            if strategy.include_rationale:
                response += " This information helps us ensure compliance with regulations."
        
        # Add encouragement for improving users
        if user_profile.get("response_quality_trend") == "improving":
            encouragements = [
                " You're doing great with providing details.",
                " I appreciate your thoroughness.",
                " Thank you for being so helpful."
            ]
            response += random.choice(encouragements)
        
        return response
    
    def _add_contextual_elements(self, 
                               response: str,
                               context: Dict[str, Any],
                               strategy: ResponseStrategy) -> str:
        """Add contextual elements to response"""
        
        # Reference previous information if appropriate
        if strategy.reference_previous and context.get("previous_data"):
            prev_ref = f"Like you mentioned about {context['previous_data']}, "
            response = prev_ref + response.lower()
        
        # Add urgency indicators
        if strategy.urgency == "high":
            response = "I really need this information to proceed. " + response
        elif strategy.urgency == "low":
            response = "When you get a chance, " + response.lower()
        
        # Add rationale if requested
        if strategy.include_rationale:
            rationales = {
                "compliance": "This is required for our compliance audit.",
                "security": "This helps us maintain security standards.",
                "verification": "I need this to verify our records.",
                "assessment": "This is part of our standard assessment."
            }
            rationale = rationales.get(context.get("domain", "assessment"))
            response += f" {rationale}"
        
        return response
    
    def _initialize_templates(self) -> Dict[str, List[str]]:
        """Initialize response templates"""
        return {
            "clarification": [
                "I need more specific information about {topic}.",
                "Could you elaborate on {topic}?",
                "Let me be more specific about what I need."
            ],
            "encouragement": [
                "You're on the right track.",
                "That's helpful, and",
                "Good start, now"
            ],
            "firm_redirect": [
                "I must have this information to continue.",
                "This is a required part of the assessment.",
                "I cannot proceed without this information."
            ]
        }
    
    def _initialize_tone_modifiers(self) -> Dict[ResponseTone, Dict[str, Any]]:
        """Initialize tone modifiers"""
        return {
            ResponseTone.FRIENDLY: {
                "prefixes": ["Great! ", "Perfect! ", "Wonderful! "],
                "suffixes": [" Thanks!", " I appreciate your help.", ""],
                "replacements": {
                    "I need": "I'd love to get",
                    "must have": "would really help to have"
                }
            },
            ResponseTone.PROFESSIONAL: {
                "prefixes": ["", "Thank you. "],
                "suffixes": ["", " Please."],
                "replacements": {}
            },
            ResponseTone.FIRM: {
                "prefixes": ["I must clarify: ", "Please understand: "],
                "suffixes": [" This is required.", " This is important."],
                "replacements": {
                    "Could you": "You need to",
                    "I'd like": "I require"
                }
            },
            ResponseTone.EMPATHETIC: {
                "prefixes": ["I understand this is difficult. ", "I know you're busy. "],
                "suffixes": [" Take your time.", " No pressure."],
                "replacements": {
                    "I need": "It would help if you could share",
                    "required": "helpful"
                }
            },
            ResponseTone.ENCOURAGING: {
                "prefixes": ["You're doing great! ", "Almost there! "],
                "suffixes": [" You've got this!", " Keep going!"],
                "replacements": {}
            },
            ResponseTone.AUTHORITATIVE: {
                "prefixes": ["As required by policy, ", "Per regulations, "],
                "suffixes": [" This is mandatory.", " Compliance requires this."],
                "replacements": {
                    "Could you please": "You must",
                    "I'd appreciate": "You need to"
                }
            }
        }
    
    def _get_relevant_examples(self, question: str) -> str:
        """Get relevant examples for a question"""
        examples = {
            "badge": "the color, whether it has a photo, any logos or text",
            "access": "main entrance, side doors, server room, specific departments",
            "schedule": "9-5 Monday-Friday, 24/7 coverage, weekend hours",
            "vendor": "company name like SecureShred or Iron Mountain",
            "percentage": "25%, half of staff, most employees"
        }
        
        question_lower = question.lower()
        for key, example in examples.items():
            if key in question_lower:
                return example
        
        return "specific details or examples"
    
    def _break_down_question(self, question: str) -> List[str]:
        """Break down complex question into sub-questions"""
        if "badge" in question.lower():
            return [
                "what color are the badges?",
                "do they have employee photos?",
                "are there any logos or text on them?"
            ]
        elif "access" in question.lower():
            return [
                "which doors have card readers?",
                "are there any doors with keypads?",
                "how about the main entrance?"
            ]
        else:
            return ["can you start with the basics?"]
    
    def _shorten_response(self, response: str) -> str:
        """Shorten response for concise users"""
        # Remove parentheticals
        import re
        response = re.sub(r'\([^)]*\)', '', response)
        
        # Remove "please" and similar
        removes = ["please", "if you don't mind", "when you can"]
        for word in removes:
            response = response.replace(word, "")
        
        # Remove extra words
        response = response.replace("Could you", "Can you")
        response = response.replace("I would like to", "I need to")
        
        return response.strip()


class ValidationFeedbackGenerator:
    """Generates real-time feedback for UI based on validation"""
    
    @staticmethod
    def generate_ui_feedback(validation_result: ValidationResult,
                           user_profile: Dict[str, Any]) -> Dict[str, Any]:
        """Generate feedback for UI display"""
        
        quality = validation_result.quality
        confidence = validation_result.confidence
        
        # Determine indicator color
        if quality == ResponseQuality.INFORMATIVE:
            color = "green"
            icon = "✓"
        elif quality == ResponseQuality.PARTIAL:
            color = "yellow"
            icon = "⚠"
        elif quality in [ResponseQuality.VAGUE, ResponseQuality.EVASIVE]:
            color = "red"
            icon = "✗"
        else:
            color = "gray"
            icon = "?"
        
        # Generate message
        messages = {
            ResponseQuality.INFORMATIVE: "Good response captured",
            ResponseQuality.PARTIAL: "Partial information received",
            ResponseQuality.VAGUE: "More details needed",
            ResponseQuality.EVASIVE: "Response not acceptable",
            ResponseQuality.NON_RESPONSIVE: "Invalid response"
        }
        
        feedback = {
            "quality_indicator": {
                "color": color,
                "icon": icon,
                "text": messages.get(quality, "Processing...")
            },
            "confidence_score": round(confidence * 100),
            "missing_fields": validation_result.missing_info,
            "captured_data": list(validation_result.extracted_data.keys()),
            "user_status": {
                "trust_level": user_profile.get("trust_level", "unknown"),
                "cooperation": user_profile.get("cooperation_score", 0.5),
                "mood": user_profile.get("stress_level", "normal")
            }
        }
        
        # Add suggestions for agent
        if quality in [ResponseQuality.VAGUE, ResponseQuality.EVASIVE]:
            feedback["agent_hints"] = [
                f"Ask specifically about: {', '.join(validation_result.missing_info)}",
                f"Suggested action: {validation_result.suggested_action}"
            ]
        
        return feedback