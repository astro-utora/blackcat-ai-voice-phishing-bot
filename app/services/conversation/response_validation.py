"""
Response validation system to detect non-informative answers and conversation breakaway attempts
"""

from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum
import re
from ..personas.framework import ConversationState


class ResponseQuality(Enum):
    """Quality levels for user responses"""
    INFORMATIVE = "informative"  # Contains requested information
    PARTIAL = "partial"  # Some information but incomplete
    VAGUE = "vague"  # Generic response without specifics
    EVASIVE = "evasive"  # Deliberately avoiding the question
    NON_RESPONSIVE = "non_responsive"  # Completely unrelated


class QuestionType(Enum):
    """Types of questions that expect different response formats"""
    YES_NO = "yes_no"  # Expects yes/no answer
    DESCRIPTIVE = "descriptive"  # Expects detailed description
    NUMERIC = "numeric"  # Expects numbers/quantities
    SELECTION = "selection"  # Expects choice from options
    IDENTIFICATION = "identification"  # Expects names/identifiers
    TEMPORAL = "temporal"  # Expects time/date information


@dataclass
class ValidationResult:
    """Result of response validation"""
    quality: ResponseQuality
    confidence: float  # 0.0 to 1.0
    missing_info: List[str] = field(default_factory=list)
    extracted_data: Dict[str, Any] = field(default_factory=dict)
    suggested_action: str = ""
    is_breakaway_attempt: bool = False


@dataclass
class ConversationPattern:
    """Tracks patterns in conversation to detect issues"""
    consecutive_vague_responses: int = 0
    total_vague_responses: int = 0
    response_lengths: List[int] = field(default_factory=list)
    repeated_responses: Dict[str, int] = field(default_factory=dict)
    data_collection_rate: float = 0.0
    breakaway_indicators: int = 0


class ResponseValidator:
    """Validates user responses for quality and informativeness"""
    
    def __init__(self):
        self.pattern_tracker = ConversationPattern()
        self.question_context: Dict[ConversationState, QuestionType] = self._initialize_question_types()
        
        # Generic responses that indicate evasion
        self.generic_responses = {
            "yes", "no", "yeah", "yep", "nope", "ok", "okay", "sure", 
            "uh huh", "mm hmm", "right", "correct", "maybe", "i guess",
            "whatever", "fine", "alright", "got it"
        }
        
        # Phrases indicating confusion or resistance
        self.resistance_phrases = [
            "why do you need", "what's this for", "i don't see why",
            "is this necessary", "do i have to", "what does it matter"
        ]
        
        # Breakaway attempt indicators
        self.breakaway_phrases = [
            "just put down", "whatever you want", "anything is fine",
            "i don't care", "just skip it", "move on", "next question"
        ]
    
    def _initialize_question_types(self) -> Dict[ConversationState, QuestionType]:
        """Map conversation states to expected response types"""
        return {
            # Badge Auditor states
            ConversationState.BADGE_DESCRIPTION: QuestionType.DESCRIPTIVE,
            ConversationState.ACCESS_CONTROL: QuestionType.DESCRIPTIVE,
            ConversationState.GUARD_HOURS: QuestionType.TEMPORAL,
            ConversationState.WASTE_VENDOR: QuestionType.IDENTIFICATION,
            ConversationState.WASTE_PICKUP: QuestionType.TEMPORAL,
            ConversationState.WORK_FROM_HOME: QuestionType.NUMERIC,
            ConversationState.ANTI_TAILGATING: QuestionType.YES_NO,
            
            # Compliance states
            ConversationState.LOCATION_VERIFICATION: QuestionType.IDENTIFICATION,
            ConversationState.COMPLIANCE_CHECK: QuestionType.YES_NO,
            
            # General states
            ConversationState.OPENING: QuestionType.YES_NO,
            ConversationState.CLOSING: QuestionType.YES_NO,
        }
    
    def validate_response(self, 
                         user_input: str, 
                         current_state: ConversationState,
                         question_asked: str = "") -> ValidationResult:
        """Validate user response based on context and expected information"""
        
        # Clean input
        user_input_clean = user_input.strip().lower()
        
        # Update pattern tracking
        self._update_patterns(user_input_clean)
        
        # Get expected response type
        expected_type = self.question_context.get(current_state, QuestionType.DESCRIPTIVE)
        
        # Check for breakaway attempts
        is_breakaway = self._detect_breakaway(user_input_clean)
        
        # Validate based on question type
        if expected_type == QuestionType.DESCRIPTIVE:
            result = self._validate_descriptive(user_input, current_state)
        elif expected_type == QuestionType.NUMERIC:
            result = self._validate_numeric(user_input)
        elif expected_type == QuestionType.TEMPORAL:
            result = self._validate_temporal(user_input)
        elif expected_type == QuestionType.IDENTIFICATION:
            result = self._validate_identification(user_input)
        elif expected_type == QuestionType.YES_NO:
            result = self._validate_yes_no(user_input, current_state)
        else:
            result = self._validate_generic(user_input)
        
        # Override if breakaway detected
        if is_breakaway:
            result.is_breakaway_attempt = True
            result.quality = ResponseQuality.EVASIVE
            result.suggested_action = "challenge_evasion"
        
        # Check for concerning patterns
        if self.pattern_tracker.consecutive_vague_responses >= 3:
            result.suggested_action = "escalate_pattern"
        
        return result
    
    def _update_patterns(self, user_input: str):
        """Update conversation pattern tracking"""
        # Track response length
        self.pattern_tracker.response_lengths.append(len(user_input.split()))
        
        # Track repeated responses
        if user_input in self.pattern_tracker.repeated_responses:
            self.pattern_tracker.repeated_responses[user_input] += 1
        else:
            self.pattern_tracker.repeated_responses[user_input] = 1
    
    def _detect_breakaway(self, user_input: str) -> bool:
        """Detect attempts to break away from conversation flow"""
        # Check for breakaway phrases
        for phrase in self.breakaway_phrases:
            if phrase in user_input:
                self.pattern_tracker.breakaway_indicators += 1
                return True
        
        # Check for repeated generic responses
        if user_input in self.generic_responses:
            count = self.pattern_tracker.repeated_responses.get(user_input, 0)
            if count >= 3:  # Same generic response 3+ times
                return True
        
        return False
    
    def _validate_descriptive(self, user_input: str, state: ConversationState) -> ValidationResult:
        """Validate descriptive responses (e.g., badge description)"""
        words = user_input.split()
        
        # Too short for descriptive answer
        if len(words) <= 2:
            self.pattern_tracker.consecutive_vague_responses += 1
            
            # Specific validation for badge description
            if state == ConversationState.BADGE_DESCRIPTION:
                return ValidationResult(
                    quality=ResponseQuality.VAGUE,
                    confidence=0.9,
                    missing_info=["color", "photo presence", "logo/markings"],
                    suggested_action="request_specifics"
                )
            
            return ValidationResult(
                quality=ResponseQuality.VAGUE,
                confidence=0.8,
                missing_info=["details", "specifics"],
                suggested_action="request_elaboration"
            )
        
        # Check for actual descriptive content
        descriptive_indicators = [
            r'\b(red|blue|green|white|black|yellow|color)\b',  # Colors
            r'\b(photo|picture|image|face)\b',  # Visual elements
            r'\b(logo|badge|card|plastic|magnetic)\b',  # Physical attributes
            r'\b(front|back|corner|top|bottom)\b',  # Positions
            r'\b(yes|no)\s+(but|with|and)',  # Qualified responses
        ]
        
        has_description = any(re.search(pattern, user_input.lower()) 
                             for pattern in descriptive_indicators)
        
        if has_description:
            self.pattern_tracker.consecutive_vague_responses = 0
            return ValidationResult(
                quality=ResponseQuality.INFORMATIVE,
                confidence=0.8,
                extracted_data=self._extract_descriptive_data(user_input)
            )
        else:
            self.pattern_tracker.consecutive_vague_responses += 1
            return ValidationResult(
                quality=ResponseQuality.PARTIAL,
                confidence=0.6,
                missing_info=["specific details"],
                suggested_action="probe_deeper"
            )
    
    def _validate_numeric(self, user_input: str) -> ValidationResult:
        """Validate numeric responses"""
        # Look for numbers or percentages
        numeric_pattern = r'\b(\d+)\b|\b(\d+)\s*(%|percent)\b'
        match = re.search(numeric_pattern, user_input)
        
        if match:
            self.pattern_tracker.consecutive_vague_responses = 0
            return ValidationResult(
                quality=ResponseQuality.INFORMATIVE,
                confidence=0.9,
                extracted_data={"value": match.group(0)}
            )
        
        # Check for word numbers
        word_numbers = ["zero", "one", "two", "three", "four", "five", 
                       "half", "quarter", "all", "none", "most", "few"]
        if any(word in user_input.lower() for word in word_numbers):
            self.pattern_tracker.consecutive_vague_responses = 0
            return ValidationResult(
                quality=ResponseQuality.INFORMATIVE,
                confidence=0.7,
                extracted_data={"value": user_input}
            )
        
        self.pattern_tracker.consecutive_vague_responses += 1
        return ValidationResult(
            quality=ResponseQuality.VAGUE,
            confidence=0.8,
            missing_info=["numeric value", "percentage", "quantity"],
            suggested_action="request_number"
        )
    
    def _validate_temporal(self, user_input: str) -> ValidationResult:
        """Validate time/schedule responses"""
        temporal_patterns = [
            r'\b\d{1,2}:\d{2}\b',  # Time
            r'\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b',
            r'\b(daily|weekly|monthly|hourly)\b',
            r'\b(morning|afternoon|evening|night)\b',
            r'\b(24/7|business hours|after hours)\b',
            r'\b\d+\s*(hours?|days?|weeks?|months?)\b',
        ]
        
        has_temporal = any(re.search(pattern, user_input.lower()) 
                          for pattern in temporal_patterns)
        
        if has_temporal:
            self.pattern_tracker.consecutive_vague_responses = 0
            return ValidationResult(
                quality=ResponseQuality.INFORMATIVE,
                confidence=0.8,
                extracted_data={"schedule": user_input}
            )
        
        self.pattern_tracker.consecutive_vague_responses += 1
        return ValidationResult(
            quality=ResponseQuality.VAGUE,
            confidence=0.8,
            missing_info=["schedule", "frequency", "timing"],
            suggested_action="request_schedule"
        )
    
    def _validate_identification(self, user_input: str) -> ValidationResult:
        """Validate identification responses (names, companies, etc.)"""
        words = user_input.split()
        
        # Too short for identification
        if len(words) <= 1 and user_input.lower() in self.generic_responses:
            self.pattern_tracker.consecutive_vague_responses += 1
            return ValidationResult(
                quality=ResponseQuality.VAGUE,
                confidence=0.9,
                missing_info=["name", "identifier"],
                suggested_action="request_specific_name"
            )
        
        # Look for proper nouns (capitalized words)
        has_proper_noun = any(word[0].isupper() for word in words 
                             if word not in ["I", "Yes", "No"])
        
        # Look for company indicators
        company_indicators = ["inc", "corp", "llc", "company", "services", "solutions"]
        has_company = any(indicator in user_input.lower() for indicator in company_indicators)
        
        if has_proper_noun or has_company or len(words) >= 2:
            self.pattern_tracker.consecutive_vague_responses = 0
            return ValidationResult(
                quality=ResponseQuality.INFORMATIVE,
                confidence=0.7,
                extracted_data={"identifier": user_input}
            )
        
        self.pattern_tracker.consecutive_vague_responses += 1
        return ValidationResult(
            quality=ResponseQuality.PARTIAL,
            confidence=0.6,
            missing_info=["specific name"],
            suggested_action="clarify_identification"
        )
    
    def _validate_yes_no(self, user_input: str, state: ConversationState) -> ValidationResult:
        """Validate yes/no responses"""
        user_input_lower = user_input.lower().strip()
        
        # For yes/no questions, simple answers can be valid
        yes_indicators = ["yes", "yeah", "yep", "sure", "correct", "right", "uh huh", "we do", "we have"]
        no_indicators = ["no", "nope", "not", "don't", "haven't", "we don't", "negative"]
        
        has_yes = any(indicator in user_input_lower for indicator in yes_indicators)
        has_no = any(indicator in user_input_lower for indicator in no_indicators)
        
        # But for certain states, we need more than just yes/no
        requires_elaboration = [
            ConversationState.COMPLIANCE_CHECK,
            ConversationState.ACCESS_CONTROL
        ]
        
        if state in requires_elaboration and len(user_input.split()) <= 2:
            return ValidationResult(
                quality=ResponseQuality.PARTIAL,
                confidence=0.6,
                extracted_data={"response": "yes" if has_yes else "no" if has_no else "unclear"},
                missing_info=["details", "elaboration"],
                suggested_action="request_details"
            )
        
        if has_yes or has_no:
            self.pattern_tracker.consecutive_vague_responses = 0
            return ValidationResult(
                quality=ResponseQuality.INFORMATIVE,
                confidence=0.8,
                extracted_data={"response": "yes" if has_yes else "no"}
            )
        
        return ValidationResult(
            quality=ResponseQuality.VAGUE,
            confidence=0.7,
            suggested_action="clarify_yes_no"
        )
    
    def _validate_generic(self, user_input: str) -> ValidationResult:
        """Generic validation for unspecified question types"""
        if len(user_input.split()) <= 2:
            return ValidationResult(
                quality=ResponseQuality.VAGUE,
                confidence=0.5,
                suggested_action="request_more_info"
            )
        
        return ValidationResult(
            quality=ResponseQuality.PARTIAL,
            confidence=0.6
        )
    
    def _extract_descriptive_data(self, user_input: str) -> Dict[str, Any]:
        """Extract descriptive information from response"""
        data = {}
        
        # Extract colors
        colors = ["red", "blue", "green", "white", "black", "yellow", "orange", "purple", "gray", "silver"]
        for color in colors:
            if color in user_input.lower():
                data["color"] = color
                break
        
        # Extract photo presence
        if any(word in user_input.lower() for word in ["photo", "picture", "face", "image"]):
            data["has_photo"] = True
        
        # Extract other attributes
        if "logo" in user_input.lower():
            data["has_logo"] = True
        if "magnetic" in user_input.lower() or "stripe" in user_input.lower():
            data["has_magnetic_stripe"] = True
        
        return data
    
    def get_conversation_quality_score(self) -> float:
        """Calculate overall conversation quality score (0.0 to 1.0)"""
        if not self.pattern_tracker.response_lengths:
            return 0.0
        
        # Factors for quality score
        avg_response_length = sum(self.pattern_tracker.response_lengths) / len(self.pattern_tracker.response_lengths)
        vague_rate = self.pattern_tracker.total_vague_responses / max(len(self.pattern_tracker.response_lengths), 1)
        repetition_rate = sum(1 for count in self.pattern_tracker.repeated_responses.values() if count > 2) / max(len(self.pattern_tracker.repeated_responses), 1)
        
        # Calculate score
        length_score = min(avg_response_length / 5.0, 1.0)  # Normalize to 5 words average
        vague_penalty = 1.0 - vague_rate
        repetition_penalty = 1.0 - repetition_rate
        
        quality_score = (length_score * 0.4 + vague_penalty * 0.4 + repetition_penalty * 0.2)
        
        return max(0.0, min(1.0, quality_score))


class ConversationBreakawayHandler:
    """Handles conversation breakaway attempts with progressive strategies"""
    
    def __init__(self):
        self.challenge_count = 0
        self.strategies = self._initialize_strategies()
    
    def _initialize_strategies(self) -> Dict[str, List[str]]:
        """Initialize progressive challenge strategies"""
        return {
            "first_challenge": [
                "I understand you might be busy, but I need specific information for our records. Can you help me with that?",
                "I appreciate your time, but I need a bit more detail. Could you elaborate?",
                "I need to document specific information here. Can you provide more details?"
            ],
            "second_challenge": [
                "I really need accurate information for this assessment. Let me ask differently - {rephrase}",
                "This is important for compliance. Please help me understand - {rephrase}",
                "I'm required to collect specific details. Let me rephrase - {rephrase}"
            ],
            "third_challenge": [
                "I notice you're giving very brief answers. Is there someone else who might have this information?",
                "It seems like this might not be the best time. Should I schedule a callback?",
                "I'm having trouble getting the information I need. Is there a compliance officer I should speak with?"
            ],
            "final_escalation": [
                "I understand. Since I need to complete this assessment, I'll note that the information wasn't available. This may require a follow-up.",
                "I'll need to mark this as incomplete and escalate to my supervisor. Someone will follow up.",
                "Thank you for your time. I'll need to report this as an incomplete assessment."
            ]
        }
    
    def get_challenge_response(self, validation_result: ValidationResult, original_question: str) -> str:
        """Get appropriate challenge response based on validation result"""
        self.challenge_count += 1
        
        if validation_result.is_breakaway_attempt:
            if self.challenge_count == 1:
                return random.choice(self.strategies["first_challenge"])
            elif self.challenge_count == 2:
                rephrase = self._rephrase_question(original_question)
                response = random.choice(self.strategies["second_challenge"])
                return response.replace("{rephrase}", rephrase)
            elif self.challenge_count == 3:
                return random.choice(self.strategies["third_challenge"])
            else:
                return random.choice(self.strategies["final_escalation"])
        
        elif validation_result.quality == ResponseQuality.VAGUE:
            if validation_result.missing_info:
                missing = ", ".join(validation_result.missing_info)
                return f"I specifically need information about {missing}. Can you help me with that?"
            else:
                return "Could you provide more specific details?"
        
        elif validation_result.quality == ResponseQuality.PARTIAL:
            if validation_result.missing_info:
                missing = validation_result.missing_info[0]
                return f"Thank you. And what about the {missing}?"
            else:
                return "Can you tell me more about that?"
        
        return "Let me try asking this differently."
    
    def _rephrase_question(self, original: str) -> str:
        """Simple rephrasing of questions"""
        rephrases = {
            "badge": "what do your employee ID cards look like",
            "access": "which doors have security card readers",
            "hours": "when are guards on duty",
            "vendor": "who handles your document shredding",
            "pickup": "how often is shredding picked up"
        }
        
        for key, rephrase in rephrases.items():
            if key in original.lower():
                return rephrase
        
        return "the specific details about this"
    
    def reset(self):
        """Reset challenge count for new conversation"""
        self.challenge_count = 0