"""
Enhanced persona framework with modular conversation flows and prompt loading
"""

from enum import Enum
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
import random
from app.prompts.prompt_loader import prompt_loader


class ConversationState(Enum):
    # Common states
    OPENING = "opening"
    CLOSING = "closing"
    REDIRECT = "redirect"
    ESCALATION = "escalation"
    SCHEDULING = "scheduling"
    SAFE_EXIT = "safe_exit"
    
    # Badge Auditor flow states
    BADGE_DESCRIPTION = "badge_description"
    ACCESS_CONTROL = "access_control"
    GUARD_HOURS = "guard_hours"
    WASTE_VENDOR = "waste_vendor"
    WASTE_PICKUP = "waste_pickup"
    WORK_FROM_HOME = "work_from_home"
    ANTI_TAILGATING = "anti_tailgating"
    
    # Patch Coordinator flow states
    OPERATING_SYSTEM = "operating_system"
    BROWSER_TYPE = "browser_type"
    BROWSER_VERSION = "browser_version"
    ANTIVIRUS = "antivirus"
    MFA_CHECK = "mfa_check"
    MFA_SOLUTION = "mfa_solution"
    MFA_NOT_TIED = "mfa_not_tied"
    MFA_DEVICES = "mfa_devices"
    WIFI_SSID = "wifi_ssid"
    SECURITY_SITE_VISIT = "security_site_visit"
    VPN_PRODUCT = "vpn_product"
    FAVORITE_SOFTWARE = "favorite_software"
    
    # IT Liaison checklist states
    SLOWDOWNS_INTRO = "slowdowns_intro"
    LOGIN_HANG = "login_hang"
    PHISHING_TESTS = "phishing_tests"
    PHISHING_OPINION = "phishing_opinion"
    
    # Compliance flow states
    LOCATION_VERIFICATION = "location_verification"
    COMPLIANCE_CHECK = "compliance_check"
    DOCUMENTATION = "documentation"
    SECURITY_TRAINING = "security_training"
    BROWSER_CHECK = "browser_check"
    URL_VERIFICATION = "url_verification"
    ERROR_CAPTURE = "error_capture"
    
    # IT Support flow states
    STATUS_ASSESSMENT = "status_assessment"
    PROBLEM_SOLVING = "problem_solving"
    INTEGRATION_CHECK = "integration_check"
    VERIFICATION = "verification"
    
    # Security flow states
    SURVEILLANCE_CHECK = "surveillance_check"
    EMERGENCY_READINESS = "emergency_readiness"
    INCIDENT_REVIEW = "incident_review"
    
    # Incident Handling flow states
    POST_SECURITY_ROLLOUT = "post_security_rollout"
    WASTE_MANAGEMENT = "waste_management"
    VISITOR_VENDOR_FLOW = "visitor_vendor_flow"
    SECURITY_AWARENESS_TRAINING = "security_awareness_training"
    
    # InfoSec/Compliance flow states
    INVENTORY_VERIFICATION = "inventory_verification"
    SECURITY_SOFTWARE_CHECK = "security_software_check"
    DOCUMENTATION_STATUS = "documentation_status"
    CHANGE_DOCUMENTATION = "change_documentation"
    DATA_CONFIRMATION = "data_confirmation"
    REPORT_WRAPUP = "report_wrapup"
    
    # Generic states
    GENERAL = "general"
    INFORMATION_GATHERING = "information_gathering"
    SOLUTION_DELIVERY = "solution_delivery"


@dataclass
class StageConfig:
    """Configuration for a conversation stage"""
    state: ConversationState
    prompt: str
    next_states: Dict[str, ConversationState] = field(default_factory=dict)
    validation_required: bool = False
    data_collection: List[str] = field(default_factory=list)


@dataclass
class PersonaConfig:
    """Base configuration for all personas"""
    name: str
    role: str
    company: str
    tone: str
    constraints: List[str]
    approach: str
    objective: str
    initial_state: ConversationState = ConversationState.OPENING
    conversation_flow: Dict[ConversationState, StageConfig] = field(default_factory=dict)
    fallback_prompts: Dict[str, str] = field(default_factory=dict)


class ConversationFlow(ABC):
    """Abstract base class for conversation flows"""
    
    @abstractmethod
    def get_stages(self) -> Dict[ConversationState, StageConfig]:
        """Define the conversation stages and their configurations"""
        pass
    
    @abstractmethod
    def get_fallback_prompts(self) -> Dict[str, str]:
        """Define fallback prompts for various situations"""
        pass
    
    @abstractmethod
    def process_stage_response(self, user_input: str, current_state: ConversationState, 
                             conversation_data: Dict) -> Tuple[ConversationState, Dict]:
        """Process user response and determine next state"""
        pass


class BasePersona:
    """Enhanced base persona with modular conversation flow support"""
    
    def __init__(self, config: PersonaConfig, flow: Optional[ConversationFlow] = None):
        self.config = config
        self.flow = flow
        self.current_state = config.initial_state
        self.conversation_data = {}
        self.acknowledgements = self._initialize_acknowledgements()
        self.clarifications = self._initialize_clarifications()
        
        # If flow is provided, integrate its stages and fallbacks
        if flow:
            self.config.conversation_flow = flow.get_stages()
            self.config.fallback_prompts = flow.get_fallback_prompts()
    
    def get_system_prompt(self) -> str:
        """Generate the system prompt for the persona"""
        constraints_text = ' '.join(self.config.constraints)
        return f"""You are {self.config.name}, {self.config.role} for {self.config.company}. 
Your tone is {self.config.tone}. Remember: {constraints_text}. 
Use a {self.config.approach} approach. Your objective: {self.config.objective}"""
    
    def get_stage_prompt(self, state: ConversationState, context: Dict = None) -> str:
        """Get the prompt for a specific conversation stage"""
        if state in self.config.conversation_flow:
            stage_config = self.config.conversation_flow[state]
            prompt = stage_config.prompt
            
            # Allow for dynamic prompt generation if needed
            if callable(prompt):
                return prompt(context or {}, self.conversation_data)
            return prompt
        
        return self._get_default_prompt(state)
    
    def _get_default_prompt(self, state: ConversationState) -> str:
        """Provide default prompts for common states"""
        defaults = {
            ConversationState.OPENING: f"Hello, this is {self.config.name} from {self.config.company}. How can I help you today?",
            ConversationState.CLOSING: "Thank you for your time. Have a great day!",
            ConversationState.REDIRECT: "I'll need to connect you with someone who can better assist with this.",
            ConversationState.ESCALATION: "I understand this needs special attention. Let me get you to the right person."
        }
        return defaults.get(state, "How can I assist you further?")
    
    def process_response(self, user_input: str, current_state: ConversationState) -> Tuple[ConversationState, str]:
        """Process user response and determine next state and response"""
        # Check if input needs clarification
        if self._needs_clarification(user_input):
            clarification = self.get_clarification_response(user_input)
            return current_state, clarification
        
        # Add acknowledgement to response
        acknowledgement = self.get_acknowledgement(user_input, current_state)
        
        # Use custom flow processing if available
        if self.flow:
            next_state, data_updates = self.flow.process_stage_response(
                user_input, current_state, self.conversation_data
            )
            self.conversation_data.update(data_updates)
        else:
            # Default processing
            next_state = self._default_process_response(user_input, current_state)
        
        # Get the prompt for the next state
        next_prompt = self.get_stage_prompt(next_state)
        
        # Combine acknowledgement with next prompt
        if acknowledgement and next_state != current_state:
            response = f"{acknowledgement} {next_prompt}"
        else:
            response = next_prompt
            
        return next_state, response
    
    def _default_process_response(self, user_input: str, current_state: ConversationState) -> ConversationState:
        """Default response processing when no custom flow is defined"""
        user_input_lower = user_input.lower()
        
        # Simple keyword-based state transitions
        if current_state == ConversationState.OPENING:
            if any(word in user_input_lower for word in ["yes", "help", "sure", "ok"]):
                # Try to determine next logical state
                if ConversationState.STATUS_ASSESSMENT in self.config.conversation_flow:
                    return ConversationState.STATUS_ASSESSMENT
                elif ConversationState.INFORMATION_GATHERING in self.config.conversation_flow:
                    return ConversationState.INFORMATION_GATHERING
                else:
                    return ConversationState.GENERAL
            elif any(word in user_input_lower for word in ["no", "busy", "later"]):
                return ConversationState.REDIRECT
        
        # Default to staying in current state
        return current_state
    
    def get_fallback_prompt(self, situation: str) -> str:
        """Get fallback prompt for specific situations"""
        if situation in self.config.fallback_prompts:
            return self.config.fallback_prompts[situation]
        
        # Default fallbacks
        default_fallbacks = {
            "confusion": "I apologize if I wasn't clear. Let me rephrase that for you.",
            "technical_issues": "I understand there might be some technical difficulties. Let me help you with that.",
            "time_pressure": "I understand you're busy. Would you prefer to continue this at a more convenient time?",
            "resistance": "I appreciate your concerns. My goal is to help make this as smooth as possible for you."
        }
        return default_fallbacks.get(situation, "I'm here to help. What would you like to do?")
    
    def get_conversation_summary(self) -> Dict[str, Any]:
        """Get a summary of the conversation data"""
        return {
            "persona": self.config.name,
            "current_state": self.current_state.value,
            "data_collected": self.conversation_data,
            "objective": self.config.objective
        }
    
    def _initialize_acknowledgements(self) -> Dict[str, List[str]]:
        """Initialize acknowledgement phrases"""
        return {
            "positive": [
                "Great, thank you.",
                "Perfect, I've got that.",
                "Excellent, thanks for that information.",
                "Got it, thanks.",
                "Okay, perfect.",
                "Thanks for letting me know.",
                "I appreciate that."
            ],
            "neutral": [
                "Okay.",
                "I see.",
                "Understood.",
                "Alright.",
                "Got it.",
                "Thanks."
            ],
            "encouraging": [
                "That's helpful.",
                "Good to know.",
                "Thanks for sharing that.",
                "I appreciate your help with this."
            ]
        }
    
    def _initialize_clarifications(self) -> Dict[str, List[str]]:
        """Initialize clarification phrases"""
        return {
            "unclear": [
                "I'm sorry, I didn't quite catch that. Could you repeat that please?",
                "I want to make sure I understand correctly. Could you clarify what you mean?",
                "Sorry, could you explain that a bit more?",
                "I didn't quite get that. Could you rephrase it for me?"
            ],
            "off_topic": [
                "I understand, but let me focus on what I need to help you with.",
                "That's interesting, but let's get back to the topic at hand.",
                "I appreciate that, but I need to ask you about something specific."
            ],
            "incomplete": [
                "Could you provide a bit more detail on that?",
                "I need a little more information. Can you be more specific?",
                "That's a start, but could you elaborate?"
            ]
        }
    
    def _needs_clarification(self, user_input: str) -> bool:
        """Check if user input needs clarification"""
        user_input_lower = user_input.lower().strip()
        
        # Check for empty or very short responses
        if len(user_input_lower) < 2:
            return True
        
        # Check for non-sensical patterns
        unclear_patterns = [
            'asdf', 'qwerty', 'zxcv', 'hjkl',  # Keyboard mashing
            'aaa', 'bbb', 'zzz',  # Repeated characters
        ]
        
        for pattern in unclear_patterns:
            if pattern in user_input_lower:
                return True
        
        # Check if it's just punctuation or special characters
        if not any(c.isalnum() for c in user_input):
            return True
        
        # Check for single word responses that are unclear
        unclear_single_words = ['what', 'huh', 'eh', 'um', 'uh']
        if user_input_lower in unclear_single_words:
            return True
        
        return False
    
    def get_acknowledgement(self, user_input: str, current_state: ConversationState) -> str:
        """Get appropriate acknowledgement for user input"""
        user_input_lower = user_input.lower()
        
        # Determine acknowledgement type based on input
        if any(word in user_input_lower for word in ['yes', 'correct', 'right', 'exactly', 'definitely']):
            ack_type = 'positive'
        elif any(word in user_input_lower for word in ['no', 'not', "don't", 'wrong']):
            ack_type = 'neutral'
        elif len(user_input) > 50:  # Longer responses get encouraging acknowledgement
            ack_type = 'encouraging'
        else:
            ack_type = 'neutral'
        
        # Randomly select acknowledgement (but not always - 70% of the time)
        if random.random() < 0.7:
            return random.choice(self.acknowledgements[ack_type])
        return ""
    
    def get_clarification_response(self, user_input: str) -> str:
        """Get appropriate clarification response"""
        user_input_lower = user_input.lower().strip()
        
        # Determine clarification type
        if len(user_input_lower) < 2 or not any(c.isalnum() for c in user_input):
            clarification_type = 'unclear'
        elif len(user_input_lower) < 10:
            clarification_type = 'incomplete'
        else:
            clarification_type = 'unclear'
        
        return random.choice(self.clarifications[clarification_type])


class PromptLoadingPersona(BasePersona):
    """Enhanced persona that loads prompts from external files"""
    
    def __init__(self, persona_name: str, config: PersonaConfig, flow: Optional[ConversationFlow] = None):
        super().__init__(config, flow)
        self.persona_name = persona_name
        self.prompts = self._load_prompts()
        # Override with loaded acknowledgements and clarifications if available
        self._load_conversation_enhancements()
    
    def _load_prompts(self) -> Dict[str, Any]:
        """Load prompts from YAML files"""
        prompts = {
            'system': prompt_loader.get_system_prompt(self.persona_name),
            'stages': prompt_loader.get_stage_prompts(self.persona_name),
            'fallbacks': prompt_loader.get_fallback_prompts(self.persona_name)
        }
        
        # Handle persona-specific configurations
        config = prompt_loader.get_config(self.persona_name)
        if config:
            if 'tone' in config:
                self.config.tone = config['tone']
            if 'constraints' in config:
                self.config.constraints = config['constraints']
            if 'approach' in config:
                self.config.approach = config['approach']
        
        return prompts
    
    def get_system_prompt(self) -> str:
        """Get system prompt from loaded prompts or use default"""
        if self.prompts['system']:
            return self.prompts['system']
        return super().get_system_prompt()
    
    def get_stage_prompt(self, state: ConversationState, context: Dict = None) -> str:
        """Get stage prompt from loaded prompts or use default"""
        state_name = state.value
        
        # Check if we have a loaded prompt for this state
        if self.prompts['stages'] and state_name in self.prompts['stages']:
            prompt = self.prompts['stages'][state_name]
            
            # Handle template variables if context provided
            if context and isinstance(prompt, str):
                try:
                    prompt = prompt.format(**context)
                except KeyError:
                    pass  # Ignore missing template variables
            
            return prompt
        
        # Fall back to parent implementation
        return super().get_stage_prompt(state, context)
    
    def get_fallback_prompt(self, situation: str) -> str:
        """Get fallback prompt from loaded prompts or use default"""
        if self.prompts['fallbacks'] and situation in self.prompts['fallbacks']:
            return self.prompts['fallbacks'][situation]
        return super().get_fallback_prompt(situation)
    
    def _load_conversation_enhancements(self):
        """Load persona-specific acknowledgements and clarifications if available"""
        # Check if prompts contain custom acknowledgements
        if 'acknowledgements' in self.prompts:
            self.acknowledgements.update(self.prompts['acknowledgements'])
        
        # Check if prompts contain custom clarifications  
        if 'clarifications' in self.prompts:
            self.clarifications.update(self.prompts['clarifications'])