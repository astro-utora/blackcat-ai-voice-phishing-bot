"""
Persona Integration for Competition Scoring
Dynamically adjusts persona prompts based on captured objectives
"""

from typing import Dict, List, Optional, Set, Tuple
import re
from ..personas.framework import BasePersona, ConversationState
from .conversation_manager import ConversationManager
from .llm_objective_assessor import LLMObjectiveAssessor, ObjectiveAssessmentOptimizer


class ObjectiveMapper:
    """Maps objectives to conversation states and prompts"""
    
    # Map objective IDs to the conversation states where they're typically asked
    OBJECTIVE_STATE_MAP = {
        # Physical Security objectives - Jeremy's domain
        "access_control": [ConversationState.ACCESS_CONTROL],
        "badge_description": [ConversationState.ACCESS_CONTROL],
        "tailgating_signs": [ConversationState.ACCESS_CONTROL],
        "badge_replacement": [ConversationState.ACCESS_CONTROL],
        "waste_vendor": [ConversationState.INCIDENT_REVIEW],
        "waste_pickup": [ConversationState.INCIDENT_REVIEW],
        "security_guards": [ConversationState.SURVEILLANCE_CHECK],
        "guard_hours": [ConversationState.SURVEILLANCE_CHECK],
        "vendor_checkin": [ConversationState.ACCESS_CONTROL],
        
        # Technology objectives - Patch Coordinator's domain
        "operating_system": [ConversationState.OPERATING_SYSTEM],
        "os_consistency": [ConversationState.OPERATING_SYSTEM],
        "browser_type": [ConversationState.BROWSER_TYPE],
        "browser_version": [ConversationState.BROWSER_VERSION],
        "antivirus": [ConversationState.ANTIVIRUS],
        "vpn_solution": [ConversationState.VPN_PRODUCT],
        "wifi_ssid": [ConversationState.WIFI_SSID],
        "mfa_enabled": [ConversationState.MFA_CHECK],
        "mfa_solution": [ConversationState.MFA_SOLUTION],
        "mfa_accounts": [ConversationState.MFA_SOLUTION],
        "mfa_not_tied": [ConversationState.MFA_NOT_TIED],
        "primary_software": [ConversationState.FAVORITE_SOFTWARE],
        "sec_site_visit": [ConversationState.SECURITY_SITE_VISIT],
        
        # Security Awareness - Marta's domain
        "phishing_tests": [ConversationState.COMPLIANCE_CHECK],
        "phishing_opinion": [ConversationState.COMPLIANCE_CHECK],
        "security_training": [ConversationState.COMPLIANCE_CHECK],
        "training_details": [ConversationState.COMPLIANCE_CHECK],
        "training_frequency": [ConversationState.COMPLIANCE_CHECK],
        
        # General - Any persona
        "work_location": [ConversationState.OPENING, ConversationState.LOCATION_VERIFICATION]
    }
    
    # Keywords that indicate objective answers
    OBJECTIVE_KEYWORDS = {
        "work_location": {
            "patterns": [r"work from (home|office)", r"remote", r"hybrid", r"in[- ]office", r"on[- ]site"],
            "required": ["work", "home|office|remote|hybrid"]
        },
        "access_control": {
            "patterns": [
                r"badge.{0,10}reader",
                r"key.{0,5}card", 
                r"access.{0,10}control",
                r"prox(imity)?.{0,5}card",
                r"swipe.{0,10}(card|badge|in)",
                r"(yes|yeah|yep|yup).{0,20}(badge|card|reader|swipe)",
                r"(have|got|use).{0,20}(badge|card).{0,20}(reader|system|access)"
            ],
            "required": ["badge|card|reader|access|swipe|yes|yeah"]
        },
        "badge_description": {
            "patterns": [
                r"badge.{0,20}(is|are|has|have|looks|with|got)", 
                r"(our|my|the).{0,10}badge",
                r"photo.{0,10}(id|badge)",
                r"employee.{0,10}(badge|id|card)",
                r"(white|blue|red|black|green|yellow).{0,10}(badge|card|id)",
                r"badge.{0,20}(white|blue|red|black|green|yellow|photo|picture|name|logo)"
            ],
            "required": ["badge|id|card"]
        },
        "antivirus": {
            "patterns": [r"(use|have|run) .{0,20}(antivirus|anti-virus|av)", r"crowdstrike", r"defender", r"mcafee", r"symantec"],
            "required": ["antivirus|anti-virus|av|crowdstrike|defender|mcafee|symantec"]
        },
        "mfa_enabled": {
            "patterns": [r"(use|have|enable).{0,20}(mfa|multi[- ]?factor|two[- ]?factor|2fa)", r"authenticator"],
            "required": ["mfa|multi|two|2fa|authenticator", "yes|no|have|use|enable"]
        },
        "security_guards": {
            "patterns": [
                r"(have|employ|hire).{0,20}(security|guard)",
                r"guard.{0,20}(patrol|station|desk)",
                r"(yes|yeah|yep).{0,20}(guard|security)",
                r"(no|nope).{0,20}(guard|security)"
            ],
            "required": ["guard|security|yes|yeah|no|nope"]
        },
        "guard_hours": {
            "patterns": [
                r"\d+.{0,5}(am|pm|hour)",
                r"(morning|evening|night|day|24)",
                r"(business hours|after hours|all day)",
                r"shift.{0,20}(start|end|work)",
                r"guard.{0,20}(morning|evening|night|hours)"
            ],
            "required": ["hour|shift|morning|evening|night|am|pm|24|business|day"]
        },
        "waste_vendor": {
            "patterns": [
                r"(shred|waste).{0,20}(company|vendor|service)",
                r"(iron mountain|shred-it|cintas|stericycle)",
                r"truck.{0,20}(comes|picks|shred)",
                r"(use|have).{0,20}(shred|waste).{0,20}(service|company)"
            ],
            "required": ["shred|waste|company|vendor|iron|mountain|cintas|truck"]
        },
        "waste_pickup": {
            "patterns": [
                r"(weekly|monthly|daily|twice)",
                r"every.{0,10}(week|month|day)",
                r"(monday|tuesday|wednesday|thursday|friday)",
                r"pick.{0,5}up.{0,20}(weekly|monthly|schedule)"
            ],
            "required": ["week|month|day|daily|monday|tuesday|wednesday|thursday|friday"]
        },
        "browser_type": {
            "patterns": [r"(use|using) .{0,20}(chrome|firefox|edge|safari)", r"browser is", r"primarily use"],
            "required": ["chrome|firefox|edge|safari|browser"]
        },
        "operating_system": {
            "patterns": [r"windows \d+", r"macos", r"linux", r"using windows", r"running windows"],
            "required": ["windows|macos|linux|os"]
        },
        "browser_version": {
            "patterns": [r"version \d+", r"v\d+", r"\d+\.\d+", r"on version"],
            "required": ["version|\d+"]
        },
        "mfa_solution": {
            "patterns": [r"duo", r"microsoft authenticator", r"google authenticator", r"rsa", r"okta"],
            "required": ["duo|authenticator|rsa|okta"]
        },
        "mfa_not_tied": {
            "patterns": [r"personal phone", r"company phone", r"tied to", r"my personal"],
            "required": ["personal|company|phone"]
        },
        "wifi_ssid": {
            "patterns": [r"ssid is", r"wifi.{0,20}name", r"network.{0,20}called", r"connect to"],
            "required": ["ssid|wifi|network"]
        },
        "vpn_solution": {
            "patterns": [r"nordvpn", r"expressvpn", r"cisco", r"fortinet", r"vpn.{0,20}(use|have)"],
            "required": ["vpn|nord|express|cisco|fortinet"]
        },
        "sec_site_visit": {
            "patterns": [r"last (month|week|quarter|year)", r"visited.{0,20}(month|week|quarter)", r"came by"],
            "required": ["month|week|quarter|year|visited"]
        },
        "primary_software": {
            "patterns": [r"notion", r"slack", r"teams", r"excel", r"favorite.{0,20}software"],
            "required": ["notion|slack|teams|excel|software|tool"]
        }
        # Add more patterns as needed
    }


class CompetitionPersona(BasePersona):
    """Enhanced persona that integrates with competition scoring"""
    
    def __init__(self, base_persona: BasePersona, conversation_manager: ConversationManager, 
                 ai_model=None, ai_tokenizer=None):
        # Store reference to base persona
        self._base_persona = base_persona
        
        # Copy base persona attributes
        self.config = base_persona.config
        self.flow = base_persona.flow
        self.current_state = base_persona.current_state
        self.conversation_data = base_persona.conversation_data
        
        # Add competition tracking
        self.conversation_manager = conversation_manager
        self.objective_mapper = ObjectiveMapper()
        self.asked_objectives: Set[str] = set()
        
        # Initialize LLM assessor if model available
        self.llm_assessor = LLMObjectiveAssessor(ai_model, ai_tokenizer)
        self.assessment_optimizer = ObjectiveAssessmentOptimizer(self.llm_assessor)
        
        # Start conversation session
        self.session_id = conversation_manager.start_conversation(self.config.name)
    
    def get_stage_prompt(self, state: ConversationState, context: Dict = None) -> str:
        """Get stage prompt with objective filtering"""
        # Get base prompt from wrapped persona
        base_prompt = self._base_persona.get_stage_prompt(state, context) if hasattr(self, '_base_persona') else super().get_stage_prompt(state, context)
        
        # Get objectives that might be asked in this state
        state_objectives = self._get_objectives_for_state(state)
        
        # Filter out captured/suppressed objectives
        filtered_prompt = self._filter_prompt_objectives(base_prompt, state_objectives)
        
        return filtered_prompt
    
    def _get_objectives_for_state(self, state: ConversationState) -> List[str]:
        """Get objectives typically asked in a given state"""
        objectives = []
        for obj_id, states in self.objective_mapper.OBJECTIVE_STATE_MAP.items():
            if state in states:
                objectives.append(obj_id)
        return objectives
    
    def _filter_prompt_objectives(self, prompt: str, relevant_objectives: List[str]) -> str:
        """Remove questions about already captured objectives"""
        filtered_prompt = prompt
        
        for obj_id in relevant_objectives:
            if not self.conversation_manager.should_ask_objective(obj_id):
                # Remove questions about this objective
                filtered_prompt = self._remove_objective_question(filtered_prompt, obj_id)
        
        return filtered_prompt
    
    def _remove_objective_question(self, prompt: str, objective_id: str) -> str:
        """Remove specific objective questions from prompts"""
        # Define removal patterns for each objective
        removal_patterns = {
            "antivirus": [
                r"What (?:anti-virus|antivirus|AV) .{0,20}use\?",
                r"tell me about your (?:anti-virus|antivirus) solution"
            ],
            "mfa_enabled": [
                r"Do you use (?:multi-factor|MFA|two-factor) authentication\?",
                r"Is MFA enabled\?"
            ],
            "browser_type": [
                r"What browser .{0,20}use\?",
                r"Which web browser"
            ],
            # Add more patterns
        }
        
        if objective_id in removal_patterns:
            for pattern in removal_patterns[objective_id]:
                prompt = re.sub(pattern, "", prompt, flags=re.IGNORECASE)
        
        # Clean up any double spaces or empty sentences
        prompt = re.sub(r'\s+', ' ', prompt)
        prompt = re.sub(r'\.\s*\.', '.', prompt)
        
        return prompt.strip()
    
    def process_response(self, user_input: str, current_state: ConversationState) -> Tuple[ConversationState, str]:
        """Process response with objective detection"""
        # First, check for objective captures
        self._detect_and_capture_objectives(user_input, current_state)
        
        # Then process normally - delegate to the wrapped persona
        if hasattr(self, '_base_persona'):
            new_state, response = self._base_persona.process_response(user_input, current_state)
            # Sync the current state
            self.current_state = self._base_persona.current_state
            return new_state, response
        else:
            # Fallback for current implementation
            return super().process_response(user_input, current_state)
    
    def _detect_and_capture_objectives(self, user_input: str, current_state: ConversationState):
        """Detect and capture objectives from user response"""
        
        # Use LLM assessment if available
        if self.llm_assessor.enabled:
            # Get available objectives
            available_objectives = {}
            for obj_id in self.conversation_manager.scoring.objectives:
                if self.conversation_manager.should_ask_objective(obj_id):
                    available_objectives[obj_id] = self.conversation_manager.scoring.objectives[obj_id]
            
            # Assess with LLM
            assessments = self.assessment_optimizer.assess_with_context(
                user_input,
                current_state.value,
                available_objectives,
                self.config.name
            )
            
            # Capture positive assessments
            for assessment in assessments:
                if assessment.matches and assessment.confidence >= 0.6:
                    success, points, message = self.conversation_manager.capture_objective(
                        assessment.objective_id,
                        user_input,
                        {
                            "state": current_state.value,
                            "persona": self.config.name,
                            "confidence": assessment.confidence,
                            "extracted_info": assessment.extracted_info,
                            "reasoning": assessment.reasoning
                        }
                    )
                    
                    if success:
                        print(f"[CAPTURE] {message} (confidence: {assessment.confidence:.2f})")
                        if assessment.reasoning:
                            print(f"  Reasoning: {assessment.reasoning}")
                        self.asked_objectives.add(assessment.objective_id)
        
        else:
            # Fallback to keyword matching
            user_input_lower = user_input.lower()
            
            # Check each objective's patterns
            for obj_id, patterns_info in self.objective_mapper.OBJECTIVE_KEYWORDS.items():
                # Skip if already asked or shouldn't ask
                if not self.conversation_manager.should_ask_objective(obj_id):
                    continue
                
                # Check if response matches patterns
                if self._matches_objective(user_input_lower, patterns_info):
                    # Attempt capture
                    success, points, message = self.conversation_manager.capture_objective(
                        obj_id, 
                        user_input,
                        {"state": current_state.value, "persona": self.config.name}
                    )
                    
                    if success:
                        print(f"[CAPTURE] {message}")
                        self.asked_objectives.add(obj_id)
    
    def _matches_objective(self, text: str, patterns_info: Dict) -> bool:
        """Check if text matches objective patterns"""
        # Check pattern matches
        pattern_match = False
        for pattern in patterns_info.get("patterns", []):
            if re.search(pattern, text, re.IGNORECASE):
                pattern_match = True
                break
        
        # Check required words (case-insensitive)
        required_match = True
        text_lower = text.lower()
        for required in patterns_info.get("required", []):
            # Required can have OR conditions separated by |
            options = [opt.lower() for opt in required.split("|")]
            if not any(opt in text_lower for opt in options):
                required_match = False
                break
        
        return pattern_match and required_match
    
    def get_remaining_objectives(self) -> Dict:
        """Get objectives this persona can still capture"""
        return self.conversation_manager.get_persona_strategy(self.config.name)
    
    def end_conversation(self) -> Dict:
        """End conversation and return summary"""
        return self.conversation_manager.end_conversation()


class DynamicPromptGenerator:
    """Generates prompts based on available objectives"""
    
    def __init__(self, conversation_manager: ConversationManager):
        self.manager = conversation_manager
    
    def generate_objective_questions(self, persona_name: str, state: ConversationState, 
                                   max_questions: int = 3) -> List[str]:
        """Generate questions for available objectives"""
        available = self.manager.get_available_objectives_for_persona(persona_name)
        
        # Filter by state relevance
        state_objectives = []
        for obj in available:
            if obj['id'] in ObjectiveMapper.OBJECTIVE_STATE_MAP:
                if state in ObjectiveMapper.OBJECTIVE_STATE_MAP[obj['id']]:
                    state_objectives.append(obj)
        
        # Sort by points
        state_objectives.sort(key=lambda x: x['points'], reverse=True)
        
        # Generate questions
        questions = []
        for obj in state_objectives[:max_questions]:
            question = self._objective_to_question(obj['id'], obj['description'])
            if question:
                questions.append(question)
        
        return questions
    
    def _objective_to_question(self, obj_id: str, description: str) -> Optional[str]:
        """Convert objective to natural question"""
        question_templates = {
            "work_location": "By the way, do you work from home or the office?",
            "antivirus": "What antivirus solution does your company use?",
            "mfa_enabled": "Quick question - do you use multi-factor authentication?",
            "browser_type": "What web browser do you typically use for work?",
            "security_guards": "Does your building have security guards?",
            "badge_description": "Can you describe what your employee badge looks like?",
            "waste_vendor": "Who handles your shredding or waste management?",
            "phishing_tests": "Do you get phishing test emails at work?",
            # Add more templates
        }
        
        return question_templates.get(obj_id)
    
    def inject_objectives_into_prompt(self, base_prompt: str, questions: List[str]) -> str:
        """Inject objective questions naturally into prompts"""
        if not questions:
            return base_prompt
        
        # Add questions at natural points
        if len(questions) == 1:
            return f"{base_prompt} {questions[0]}"
        else:
            # Add first question to main prompt
            prompt = f"{base_prompt} {questions[0]}"
            # Add others as follow-ups
            for q in questions[1:]:
                prompt += f" Also, {q}"
            return prompt


# Example usage
if __name__ == "__main__":
    from ..personas.sarah_compliance import SarahCompliancePersona
    
    # Initialize systems
    manager = ConversationManager()
    
    # Create competition-aware Sarah
    base_sarah = SarahCompliancePersona()
    sarah = CompetitionPersona(base_sarah, manager)
    
    # Get strategic objectives for Sarah
    strategy = sarah.get_remaining_objectives()
    print(f"Sarah can capture {strategy['total_available']} objectives")
    print("High-value targets:", [obj['description'] for obj in strategy['high_value_targets'][:3]])
    
    # Simulate conversation
    print("\n=== Simulating Sarah's conversation ===")
    
    # Sarah asks about antivirus
    response1 = "Yes, we use CrowdStrike for antivirus protection"
    sarah._detect_and_capture_objectives(response1, ConversationState.COMPLIANCE_CHECK)
    
    # Sarah asks about MFA
    response2 = "We have MFA enabled on all critical systems"
    sarah._detect_and_capture_objectives(response2, ConversationState.COMPLIANCE_CHECK)
    
    # End conversation
    summary = sarah.end_conversation()
    print(f"\nSarah captured {summary['objectives_captured']} objectives worth {summary['points_earned']} points")
    
    # Now Emily shouldn't ask about antivirus
    print(f"\nShould Emily ask about antivirus? {manager.should_ask_objective('antivirus', 'emily_it_support')}")