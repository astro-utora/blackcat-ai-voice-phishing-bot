"""
Configuration for conversational enhancements
"""

from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class ConversationConfig:
    """Configuration for conversational behavior"""
    
    # Feature toggles
    enable_intent_recognition: bool = True
    enable_entity_extraction: bool = True
    enable_response_variations: bool = True
    enable_interruption_handling: bool = True
    enable_clarification_rephrasing: bool = True
    enable_voice_formatting: bool = True
    enable_context_tracking: bool = True
    
    # Behavioral settings
    max_clarification_attempts: int = 3
    conversation_history_limit: int = 5
    
    # Response timing (for voice systems)
    pause_after_acknowledgment_ms: int = 300
    pause_after_question_ms: int = 700
    pause_between_topics_ms: int = 500
    
    # Voice-specific settings
    enable_number_to_words: bool = True
    enable_ssml_tags: bool = False  # Speech Synthesis Markup Language
    speaking_rate: float = 1.0  # 0.5 to 2.0
    
    # Personality settings
    formality_level: str = "professional"  # casual, professional, formal
    empathy_level: str = "moderate"  # low, moderate, high
    humor_allowed: bool = False
    
    # Context awareness
    use_caller_name: bool = True
    name_usage_frequency: int = 4  # Use name every N exchanges
    reference_previous_info: bool = True
    
    # Error handling
    max_retry_on_confusion: int = 2
    escalation_threshold: int = 3  # Escalate after N failed attempts
    
    # Response variation weights
    variation_weights: Dict[str, float] = None
    
    def __post_init__(self):
        if self.variation_weights is None:
            self.variation_weights = {
                "acknowledgment": 0.8,  # 80% chance to vary acknowledgments
                "transition": 0.6,      # 60% chance to vary transitions
                "closing": 0.4          # 40% chance to vary closings
            }


@dataclass
class PersonaConversationStyle:
    """Defines conversational style for specific personas"""
    
    persona_name: str
    
    # Greeting variations
    greeting_templates: List[str] = None
    
    # Common phrases
    acknowledgment_phrases: List[str] = None
    transition_phrases: List[str] = None
    clarification_phrases: List[str] = None
    
    # Personality traits
    uses_fillers: bool = True  # "um", "uh", "well"
    uses_hedging: bool = True  # "I think", "perhaps", "maybe"
    uses_emphasis: bool = True  # "really", "definitely", "absolutely"
    
    # Speech patterns
    sentence_length_preference: str = "medium"  # short, medium, long
    uses_contractions: bool = True  # "I'm" vs "I am"
    uses_formal_language: bool = False
    
    def __post_init__(self):
        if self.greeting_templates is None:
            self.greeting_templates = [
                "Good {time_of_day}, this is {name} from {company}.",
                "Hi there, {name} calling from {company}.",
                "Hello, this is {name} with {company}."
            ]
        
        if self.acknowledgment_phrases is None:
            self.acknowledgment_phrases = [
                "Great", "Perfect", "Excellent", "Got it", "I see"
            ]
        
        if self.transition_phrases is None:
            self.transition_phrases = [
                "Now", "Next", "Moving on", "Alright", "So"
            ]
        
        if self.clarification_phrases is None:
            self.clarification_phrases = [
                "Let me clarify", "What I mean is", "In other words"
            ]


# Preset configurations for different scenarios
VOICE_BOT_CONFIG = ConversationConfig(
    enable_voice_formatting=True,
    enable_number_to_words=True,
    enable_ssml_tags=False,
    speaking_rate=0.95,
    pause_after_acknowledgment_ms=400,
    pause_after_question_ms=800,
    max_clarification_attempts=2,
    formality_level="professional",
    empathy_level="high"
)

CHAT_BOT_CONFIG = ConversationConfig(
    enable_voice_formatting=False,
    enable_number_to_words=False,
    pause_after_acknowledgment_ms=0,
    pause_after_question_ms=0,
    max_clarification_attempts=3,
    formality_level="professional",
    empathy_level="moderate"
)

QUICK_SURVEY_CONFIG = ConversationConfig(
    enable_interruption_handling=False,
    enable_response_variations=False,
    conversation_history_limit=3,
    formality_level="professional",
    empathy_level="low",
    use_caller_name=False
)

# Persona-specific styles
SARAH_STYLE = PersonaConversationStyle(
    persona_name="Sarah",
    greeting_templates=[
        "Good {time_of_day}, this is Sarah from Walgreens Medicare Security Verification.",
        "Hi, this is Sarah calling from Walgreens about Medicare compliance.",
        "Hello, Sarah here from Walgreens Medicare Security team."
    ],
    acknowledgment_phrases=[
        "Perfect", "Great, thank you", "Excellent", "Wonderful", "Got it"
    ],
    uses_fillers=False,  # Professional, no fillers
    uses_hedging=True,   # Softens requests
    sentence_length_preference="medium",
    uses_contractions=True,
    uses_formal_language=False
)