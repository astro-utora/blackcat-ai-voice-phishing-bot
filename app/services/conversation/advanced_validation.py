"""
Advanced response validation with context-aware intelligence and multi-turn memory
"""

from typing import Dict, List, Optional, Tuple, Any, Set
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict
import re
from datetime import datetime
from ..personas.framework import ConversationState
from .response_validation import ResponseQuality, ValidationResult, QuestionType


class ValidationStrategy(Enum):
    """Different validation strategies based on context"""
    STRICT = "strict"  # For critical information
    STANDARD = "standard"  # Normal validation
    LENIENT = "lenient"  # For verified good actors
    ADAPTIVE = "adaptive"  # Adjusts based on conversation flow


class TrustLevel(Enum):
    """User trust levels based on response history"""
    UNKNOWN = "unknown"
    LOW = "low"  # Multiple evasions detected
    MEDIUM = "medium"  # Mixed quality responses
    HIGH = "high"  # Consistently good responses
    VERIFIED = "verified"  # Passed initial verification


@dataclass
class UserProfile:
    """Tracks user behavior across the conversation"""
    trust_level: TrustLevel = TrustLevel.UNKNOWN
    response_history: List[Tuple[str, ResponseQuality]] = field(default_factory=list)
    cooperation_score: float = 0.5  # 0.0 to 1.0
    communication_style: str = "unknown"  # verbose, concise, technical, casual
    domain_knowledge: float = 0.5  # 0.0 to 1.0
    stress_indicators: int = 0
    verified_data_points: Set[str] = field(default_factory=set)


@dataclass
class ValidationContext:
    """Extended context for validation decisions"""
    conversation_phase: str  # opening, verification, data_collection, closing
    time_in_conversation: float = 0.0
    questions_asked: int = 0
    successful_validations: int = 0
    failed_validations: int = 0
    current_topic_importance: str = "medium"  # low, medium, high, critical
    previous_topics: List[str] = field(default_factory=list)
    domain_specific_terms: Set[str] = field(default_factory=set)


class ContextAwareValidator:
    """Advanced validator with context awareness and learning"""
    
    def __init__(self):
        self.user_profile = UserProfile()
        self.validation_context = ValidationContext(conversation_phase="opening")
        self.multi_turn_memory = MultiTurnMemory()
        self.domain_knowledge = DomainKnowledgeBase()
        
        # Adaptive thresholds
        self.thresholds = {
            "min_words_descriptive": 3,
            "trust_boost_threshold": 0.7,
            "escalation_threshold": 0.3,
            "verification_depth": "standard"
        }
    
    def validate_with_context(self, 
                            user_input: str,
                            current_state: ConversationState,
                            question_asked: str,
                            base_validation: ValidationResult) -> ValidationResult:
        """Enhance validation with contextual intelligence"""
        
        # Update context
        self._update_context(user_input, base_validation.quality)
        
        # Determine validation strategy
        strategy = self._determine_strategy()
        
        # Apply context-aware adjustments
        adjusted_result = self._apply_contextual_adjustments(
            base_validation, user_input, current_state, strategy
        )
        
        # Check multi-turn patterns
        multi_turn_insight = self.multi_turn_memory.analyze_pattern(
            user_input, current_state, adjusted_result.quality
        )
        
        if multi_turn_insight.get("pattern_detected"):
            adjusted_result = self._handle_multi_turn_pattern(
                adjusted_result, multi_turn_insight
            )
        
        # Update user profile
        self._update_user_profile(user_input, adjusted_result.quality)
        
        # Add contextual suggestions
        adjusted_result.suggested_action = self._get_contextual_suggestion(
            adjusted_result, strategy
        )
        
        return adjusted_result
    
    def _update_context(self, user_input: str, quality: ResponseQuality):
        """Update validation context"""
        self.validation_context.questions_asked += 1
        
        if quality in [ResponseQuality.INFORMATIVE, ResponseQuality.PARTIAL]:
            self.validation_context.successful_validations += 1
        else:
            self.validation_context.failed_validations += 1
        
        # Update conversation phase
        if self.validation_context.questions_asked <= 2:
            self.validation_context.conversation_phase = "opening"
        elif self.validation_context.questions_asked <= 4:
            self.validation_context.conversation_phase = "verification"
        else:
            self.validation_context.conversation_phase = "data_collection"
    
    def _determine_strategy(self) -> ValidationStrategy:
        """Determine appropriate validation strategy"""
        # High trust users get lenient validation
        if self.user_profile.trust_level == TrustLevel.VERIFIED:
            return ValidationStrategy.LENIENT
        
        # Critical information always gets strict validation
        if self.validation_context.current_topic_importance == "critical":
            return ValidationStrategy.STRICT
        
        # Early conversation gets standard validation
        if self.validation_context.conversation_phase == "opening":
            return ValidationStrategy.STANDARD
        
        # Adaptive for everything else
        return ValidationStrategy.ADAPTIVE
    
    def _apply_contextual_adjustments(self, 
                                    base_result: ValidationResult,
                                    user_input: str,
                                    state: ConversationState,
                                    strategy: ValidationStrategy) -> ValidationResult:
        """Apply context-based adjustments to validation"""
        
        adjusted = ValidationResult(
            quality=base_result.quality,
            confidence=base_result.confidence,
            missing_info=base_result.missing_info.copy(),
            extracted_data=base_result.extracted_data.copy(),
            suggested_action=base_result.suggested_action,
            is_breakaway_attempt=base_result.is_breakaway_attempt
        )
        
        # Lenient strategy adjustments
        if strategy == ValidationStrategy.LENIENT:
            if base_result.quality == ResponseQuality.PARTIAL:
                # Upgrade partial to informative for trusted users
                if self.user_profile.cooperation_score > 0.7:
                    adjusted.quality = ResponseQuality.INFORMATIVE
                    adjusted.confidence *= 0.9
        
        # Strict strategy adjustments
        elif strategy == ValidationStrategy.STRICT:
            if base_result.quality == ResponseQuality.PARTIAL:
                # Downgrade partial to vague for critical info
                adjusted.quality = ResponseQuality.VAGUE
                adjusted.confidence *= 1.1
        
        # Adaptive strategy adjustments
        elif strategy == ValidationStrategy.ADAPTIVE:
            # Consider user's communication style
            if self.user_profile.communication_style == "concise":
                # Accept shorter responses from consistently concise users
                if len(user_input.split()) >= 2 and base_result.quality == ResponseQuality.VAGUE:
                    adjusted.quality = ResponseQuality.PARTIAL
            
            # Consider domain knowledge
            if self.user_profile.domain_knowledge > 0.7:
                # Technical users might use jargon
                if self._contains_domain_terms(user_input):
                    adjusted.confidence *= 1.2
        
        return adjusted
    
    def _handle_multi_turn_pattern(self, 
                                 result: ValidationResult,
                                 insight: Dict[str, Any]) -> ValidationResult:
        """Handle detected multi-turn patterns"""
        pattern_type = insight.get("pattern_type")
        
        if pattern_type == "improving":
            # User is getting better, boost confidence
            result.confidence = min(1.0, result.confidence * 1.2)
            result.suggested_action = "acknowledge_improvement"
        
        elif pattern_type == "degrading":
            # User is getting worse, might be frustrated
            result.is_breakaway_attempt = True
            result.suggested_action = "address_frustration"
            self.user_profile.stress_indicators += 1
        
        elif pattern_type == "gaming":
            # User is trying to game the system
            result.quality = ResponseQuality.EVASIVE
            result.suggested_action = "hard_challenge"
        
        return result
    
    def _update_user_profile(self, user_input: str, quality: ResponseQuality):
        """Update user profile based on response"""
        self.user_profile.response_history.append((user_input, quality))
        
        # Update cooperation score
        if quality == ResponseQuality.INFORMATIVE:
            self.user_profile.cooperation_score = min(1.0, 
                self.user_profile.cooperation_score * 1.1)
        elif quality in [ResponseQuality.EVASIVE, ResponseQuality.NON_RESPONSIVE]:
            self.user_profile.cooperation_score = max(0.0,
                self.user_profile.cooperation_score * 0.8)
        
        # Detect communication style
        if len(self.user_profile.response_history) >= 3:
            avg_length = sum(len(resp[0].split()) 
                           for resp in self.user_profile.response_history[-3:]) / 3
            
            if avg_length < 3:
                self.user_profile.communication_style = "concise"
            elif avg_length > 10:
                self.user_profile.communication_style = "verbose"
            else:
                self.user_profile.communication_style = "balanced"
        
        # Update trust level
        if self.user_profile.cooperation_score > 0.8:
            self.user_profile.trust_level = TrustLevel.HIGH
        elif self.user_profile.cooperation_score > 0.5:
            self.user_profile.trust_level = TrustLevel.MEDIUM
        else:
            self.user_profile.trust_level = TrustLevel.LOW
    
    def _get_contextual_suggestion(self, 
                                 result: ValidationResult,
                                 strategy: ValidationStrategy) -> str:
        """Get context-appropriate suggestion"""
        if self.user_profile.stress_indicators > 2:
            return "offer_break"
        
        if strategy == ValidationStrategy.STRICT and result.quality == ResponseQuality.VAGUE:
            return "require_specifics"
        
        if self.validation_context.conversation_phase == "opening" and result.is_breakaway_attempt:
            return "establish_rapport"
        
        if self.user_profile.trust_level == TrustLevel.HIGH and result.quality == ResponseQuality.PARTIAL:
            return "gentle_probe"
        
        return result.suggested_action or "continue"
    
    def _contains_domain_terms(self, user_input: str) -> bool:
        """Check if input contains domain-specific terms"""
        input_lower = user_input.lower()
        return any(term in input_lower for term in self.validation_context.domain_specific_terms)
    
    def get_trust_summary(self) -> Dict[str, Any]:
        """Get user trust and behavior summary"""
        return {
            "trust_level": self.user_profile.trust_level.value,
            "cooperation_score": round(self.user_profile.cooperation_score, 2),
            "communication_style": self.user_profile.communication_style,
            "stress_level": "high" if self.user_profile.stress_indicators > 3 else "normal",
            "verified_data": list(self.user_profile.verified_data_points),
            "response_quality_trend": self._calculate_quality_trend()
        }
    
    def _calculate_quality_trend(self) -> str:
        """Calculate trend in response quality"""
        if len(self.user_profile.response_history) < 3:
            return "insufficient_data"
        
        recent = self.user_profile.response_history[-3:]
        quality_scores = {
            ResponseQuality.INFORMATIVE: 1.0,
            ResponseQuality.PARTIAL: 0.7,
            ResponseQuality.VAGUE: 0.4,
            ResponseQuality.EVASIVE: 0.2,
            ResponseQuality.NON_RESPONSIVE: 0.0
        }
        
        scores = [quality_scores.get(r[1], 0.5) for r in recent]
        
        if scores[-1] > scores[0]:
            return "improving"
        elif scores[-1] < scores[0]:
            return "degrading"
        else:
            return "stable"


class MultiTurnMemory:
    """Tracks patterns across multiple conversation turns"""
    
    def __init__(self, memory_size: int = 10):
        self.memory_size = memory_size
        self.turn_history: List[Dict[str, Any]] = []
        self.pattern_detectors = {
            "repetition": self._detect_repetition,
            "degradation": self._detect_degradation,
            "gaming": self._detect_gaming,
            "improvement": self._detect_improvement
        }
    
    def add_turn(self, user_input: str, state: ConversationState, 
                 quality: ResponseQuality, timestamp: Optional[datetime] = None):
        """Add a conversation turn to memory"""
        turn = {
            "input": user_input,
            "state": state,
            "quality": quality,
            "timestamp": timestamp or datetime.now(),
            "word_count": len(user_input.split()),
            "normalized_input": user_input.lower().strip()
        }
        
        self.turn_history.append(turn)
        
        # Keep memory size limited
        if len(self.turn_history) > self.memory_size:
            self.turn_history.pop(0)
    
    def analyze_pattern(self, current_input: str, 
                       current_state: ConversationState,
                       current_quality: ResponseQuality) -> Dict[str, Any]:
        """Analyze patterns in conversation history"""
        # Add current turn
        self.add_turn(current_input, current_state, current_quality)
        
        # Run pattern detectors
        for pattern_name, detector in self.pattern_detectors.items():
            result = detector()
            if result["detected"]:
                return {
                    "pattern_detected": True,
                    "pattern_type": pattern_name,
                    "details": result
                }
        
        return {"pattern_detected": False}
    
    def _detect_repetition(self) -> Dict[str, Any]:
        """Detect repetitive responses"""
        if len(self.turn_history) < 3:
            return {"detected": False}
        
        recent_inputs = [turn["normalized_input"] for turn in self.turn_history[-3:]]
        
        # Check for identical responses
        if len(set(recent_inputs)) == 1:
            return {
                "detected": True,
                "repeated_response": recent_inputs[0],
                "count": 3
            }
        
        # Check for pattern responses (yes, no, ok cycling)
        generic_responses = {"yes", "no", "ok", "yeah", "nope", "sure", "maybe"}
        if all(inp in generic_responses for inp in recent_inputs):
            return {
                "detected": True,
                "pattern": "generic_cycling",
                "responses": recent_inputs
            }
        
        return {"detected": False}
    
    def _detect_degradation(self) -> Dict[str, Any]:
        """Detect degrading response quality"""
        if len(self.turn_history) < 4:
            return {"detected": False}
        
        quality_scores = {
            ResponseQuality.INFORMATIVE: 5,
            ResponseQuality.PARTIAL: 4,
            ResponseQuality.VAGUE: 3,
            ResponseQuality.EVASIVE: 2,
            ResponseQuality.NON_RESPONSIVE: 1
        }
        
        recent_scores = [quality_scores.get(turn["quality"], 3) 
                        for turn in self.turn_history[-4:]]
        
        # Check for consistent degradation
        if all(recent_scores[i] >= recent_scores[i+1] 
               for i in range(len(recent_scores)-1)):
            if recent_scores[0] - recent_scores[-1] >= 2:
                return {
                    "detected": True,
                    "degradation_level": recent_scores[0] - recent_scores[-1],
                    "trend": recent_scores
                }
        
        return {"detected": False}
    
    def _detect_gaming(self) -> Dict[str, Any]:
        """Detect attempts to game the system"""
        if len(self.turn_history) < 3:
            return {"detected": False}
        
        gaming_indicators = [
            "just put", "whatever", "anything", "skip", "move on",
            "don't care", "doesn't matter", "next"
        ]
        
        recent_turns = self.turn_history[-3:]
        gaming_count = sum(
            1 for turn in recent_turns
            if any(indicator in turn["normalized_input"] 
                  for indicator in gaming_indicators)
        )
        
        if gaming_count >= 2:
            return {
                "detected": True,
                "gaming_phrases": [turn["input"] for turn in recent_turns
                                 if any(ind in turn["normalized_input"] 
                                       for ind in gaming_indicators)]
            }
        
        return {"detected": False}
    
    def _detect_improvement(self) -> Dict[str, Any]:
        """Detect improving response quality"""
        if len(self.turn_history) < 3:
            return {"detected": False}
        
        # Check word count improvement
        recent_counts = [turn["word_count"] for turn in self.turn_history[-3:]]
        if all(recent_counts[i] <= recent_counts[i+1] 
               for i in range(len(recent_counts)-1)):
            if recent_counts[-1] >= recent_counts[0] * 2:
                return {
                    "detected": True,
                    "improvement_type": "elaboration",
                    "word_count_trend": recent_counts
                }
        
        # Check quality improvement
        quality_improved = (
            self.turn_history[-3]["quality"] == ResponseQuality.VAGUE and
            self.turn_history[-1]["quality"] in [ResponseQuality.PARTIAL, ResponseQuality.INFORMATIVE]
        )
        
        if quality_improved:
            return {
                "detected": True,
                "improvement_type": "quality",
                "from": self.turn_history[-3]["quality"].value,
                "to": self.turn_history[-1]["quality"].value
            }
        
        return {"detected": False}
    
    def get_conversation_patterns(self) -> Dict[str, Any]:
        """Get summary of conversation patterns"""
        if not self.turn_history:
            return {}
        
        quality_distribution = defaultdict(int)
        for turn in self.turn_history:
            quality_distribution[turn["quality"].value] += 1
        
        avg_word_count = sum(turn["word_count"] for turn in self.turn_history) / len(self.turn_history)
        
        return {
            "total_turns": len(self.turn_history),
            "quality_distribution": dict(quality_distribution),
            "average_word_count": round(avg_word_count, 1),
            "unique_responses": len(set(turn["normalized_input"] for turn in self.turn_history)),
            "response_diversity": len(set(turn["normalized_input"] for turn in self.turn_history)) / len(self.turn_history)
        }


class DomainKnowledgeBase:
    """Domain-specific knowledge for better validation"""
    
    def __init__(self):
        self.domains = {
            "security": {
                "terms": {"badge", "access", "security", "guard", "surveillance", "audit"},
                "entities": {"securitas", "g4s", "allied universal", "adt"},
                "expected_formats": {
                    "badge_description": ["color", "photo", "logo", "material"],
                    "guard_schedule": ["hours", "shift", "24/7", "coverage"],
                    "vendor_name": ["company", "inc", "corp", "services"]
                }
            },
            "compliance": {
                "terms": {"medicare", "encryption", "hipaa", "compliance", "audit", "regulation"},
                "entities": {"cms", "hhs", "oig"},
                "expected_formats": {
                    "compliance_status": ["implemented", "in progress", "planned", "date"],
                    "system_description": ["software", "version", "vendor", "configuration"]
                }
            }
        }
    
    def enhance_validation(self, user_input: str, domain: str, 
                         expected_type: str) -> Dict[str, Any]:
        """Enhance validation with domain knowledge"""
        if domain not in self.domains:
            return {}
        
        domain_info = self.domains[domain]
        enhancements = {
            "contains_domain_terms": self._check_domain_terms(user_input, domain_info),
            "matches_expected_format": self._check_format(user_input, domain_info, expected_type),
            "confidence_boost": 0.0
        }
        
        # Calculate confidence boost
        if enhancements["contains_domain_terms"]:
            enhancements["confidence_boost"] += 0.1
        
        if enhancements["matches_expected_format"]:
            enhancements["confidence_boost"] += 0.2
        
        return enhancements
    
    def _check_domain_terms(self, user_input: str, domain_info: Dict) -> bool:
        """Check if input contains domain-specific terms"""
        input_lower = user_input.lower()
        return any(term in input_lower for term in domain_info["terms"])
    
    def _check_format(self, user_input: str, domain_info: Dict, expected_type: str) -> bool:
        """Check if input matches expected format"""
        if expected_type not in domain_info.get("expected_formats", {}):
            return False
        
        expected_elements = domain_info["expected_formats"][expected_type]
        input_lower = user_input.lower()
        
        matches = sum(1 for element in expected_elements if element in input_lower)
        return matches >= len(expected_elements) * 0.5  # At least 50% match