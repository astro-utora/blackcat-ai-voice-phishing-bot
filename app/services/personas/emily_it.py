"""
Emily IT Liaison Persona - Consolidated
Combines IT Liaison Flow with existing Emily personas
Supports both external prompts and hardcoded prompts
Handles both text and voice interaction modes
"""

from typing import Dict, Tuple, List, Any, Set
from .framework import (
    ConversationState, ConversationFlow, PersonaConfig,
    BasePersona, StageConfig, PromptLoadingPersona
)
from app.services.callflows.conversation_manager import ConversationManager, PersonaType
from app.prompts.prompt_loader import prompt_loader
import datetime
import random


class ITSupportFlow(ConversationFlow):
    """IT Support flow that can use either external prompts or hardcoded prompts"""
    
    def __init__(self, voice_mode: bool = False, use_prompts: bool = True):
        self.voice_mode = voice_mode
        self.use_prompts = use_prompts
        self.persona_name = "emily"
        
        if use_prompts:
            # Load prompts from external files
            mode_str = 'voice' if voice_mode else 'text'
            self.stage_prompts = prompt_loader.get_stage_prompts(self.persona_name, mode=mode_str)
            self.fallback_prompts = prompt_loader.get_fallback_prompts(self.persona_name, mode=mode_str)
        else:
            # Use hardcoded prompts
            self.stage_prompts = {}
            self.fallback_prompts = {}
    
    def get_stages(self) -> Dict[ConversationState, StageConfig]:
        """Define stages using either loaded or hardcoded prompts"""
        if self.voice_mode:
            return self._get_voice_stages()
        else:
            return self._get_text_stages()
    
    def _get_voice_stages(self) -> Dict[ConversationState, StageConfig]:
        """Voice stages"""
        if self.use_prompts:
            # Use loaded prompts
            return {
                ConversationState.OPENING: StageConfig(
                    state=ConversationState.OPENING,
                    prompt=self.stage_prompts.get('opening', ''),
                    next_states={
                        "positive": ConversationState.OPERATING_SYSTEM,
                        "negative": ConversationState.REDIRECT
                    },
                    data_collection=["consent_given"]
                ),
                
                ConversationState.OPERATING_SYSTEM: StageConfig(
                    state=ConversationState.OPERATING_SYSTEM,
                    prompt=self.stage_prompts.get('operating_system', ''),
                    next_states={"answered": ConversationState.BROWSER_TYPE},
                    data_collection=["operating_system", "os_consistency"]
                ),
                
                ConversationState.BROWSER_TYPE: StageConfig(
                    state=ConversationState.BROWSER_TYPE,
                    prompt=self.stage_prompts.get('browser_type', ''),
                    next_states={"answered": ConversationState.BROWSER_VERSION},
                    data_collection=["browser_type"]
                ),
                
                ConversationState.BROWSER_VERSION: StageConfig(
                    state=ConversationState.BROWSER_VERSION,
                    prompt=self.stage_prompts.get('browser_version', ''),
                    next_states={"answered": ConversationState.ANTIVIRUS},
                    data_collection=["browser_version"]
                ),
                
                ConversationState.ANTIVIRUS: StageConfig(
                    state=ConversationState.ANTIVIRUS,
                    prompt=self.stage_prompts.get('antivirus', ''),
                    next_states={"answered": ConversationState.MFA_CHECK},
                    data_collection=["antivirus"]
                ),
                
                ConversationState.MFA_CHECK: StageConfig(
                    state=ConversationState.MFA_CHECK,
                    prompt=self.stage_prompts.get('mfa_check', ''),
                    next_states={
                        "yes": ConversationState.MFA_SOLUTION,
                        "no": ConversationState.WIFI_SSID
                    },
                    data_collection=["mfa_enabled"]
                ),
                
                ConversationState.MFA_SOLUTION: StageConfig(
                    state=ConversationState.MFA_SOLUTION,
                    prompt=self.stage_prompts.get('mfa_solution', ''),
                    next_states={"answered": ConversationState.MFA_NOT_TIED},
                    data_collection=["mfa_solution", "mfa_accounts"]
                ),
                
                ConversationState.MFA_NOT_TIED: StageConfig(
                    state=ConversationState.MFA_NOT_TIED,
                    prompt=self.stage_prompts.get('mfa_not_tied', ''),
                    next_states={"answered": ConversationState.WIFI_SSID},
                    data_collection=["mfa_not_tied"]
                ),
                
                ConversationState.WIFI_SSID: StageConfig(
                    state=ConversationState.WIFI_SSID,
                    prompt=self.stage_prompts.get('wifi_ssid', ''),
                    next_states={"answered": ConversationState.SECURITY_SITE_VISIT},
                    data_collection=["wifi_ssid"]
                ),
                
                ConversationState.SECURITY_SITE_VISIT: StageConfig(
                    state=ConversationState.SECURITY_SITE_VISIT,
                    prompt=self.stage_prompts.get('security_site_visit', ''),
                    next_states={
                        "visited": ConversationState.VPN_PRODUCT,
                        "problem": ConversationState.VPN_PRODUCT
                    },
                    data_collection=["sec_site_visit"]
                ),
                
                ConversationState.VPN_PRODUCT: StageConfig(
                    state=ConversationState.VPN_PRODUCT,
                    prompt=self.stage_prompts.get('vpn_product', ''),
                    next_states={"answered": ConversationState.FAVORITE_SOFTWARE},
                    data_collection=["vpn_solution"]
                ),
                
                ConversationState.FAVORITE_SOFTWARE: StageConfig(
                    state=ConversationState.FAVORITE_SOFTWARE,
                    prompt=self.stage_prompts.get('favorite_software', ''),
                    next_states={"answered": ConversationState.CLOSING},
                    data_collection=["primary_software"]
                ),
                
                ConversationState.CLOSING: StageConfig(
                    state=ConversationState.CLOSING,
                    prompt=self.stage_prompts.get('closing', ''),
                    next_states={},
                    data_collection=["call_completed"]
                ),
                
                ConversationState.REDIRECT: StageConfig(
                    state=ConversationState.REDIRECT,
                    prompt=self.stage_prompts.get('redirect', ''),
                    next_states={
                        "yes": ConversationState.OPERATING_SYSTEM,
                        "no": ConversationState.CLOSING
                    }
                )
            }
        else:
            # Hardcoded voice prompts
            return {
                ConversationState.OPENING: StageConfig(
                    state=ConversationState.OPENING,
                    prompt="Hi! This is Emily Chen from Walgreens Tech Support. I'm calling about those back-office slowdowns affecting some stores. I know it's Saturday night - but we need to keep Sunday deliveries on track. Can you help me verify the performance update installed correctly? Just a quick two-minute checklist.",
                    next_states={
                        "positive": ConversationState.OPERATING_SYSTEM,
                        "negative": ConversationState.REDIRECT
                    },
                    data_collection=["consent_given"]
                ),
                # ... additional hardcoded stages would go here
                ConversationState.CLOSING: StageConfig(
                    state=ConversationState.CLOSING,
                    prompt="Excellent! Systems look good. Update installed correctly. If there's any slowdowns tomorrow - overnight team's monitoring. Thanks for staying late! Enjoy your weekend!",
                    next_states={},
                    data_collection=["call_completed"]
                )
            }
    
    def _get_text_stages(self) -> Dict[ConversationState, StageConfig]:
        """Text stages"""
        if self.use_prompts:
            # Use loaded prompts
            return {
                ConversationState.OPENING: StageConfig(
                    state=ConversationState.OPENING,
                    prompt=self.stage_prompts.get('opening', ''),
                    next_states={
                        "issues": ConversationState.PROBLEM_SOLVING,
                        "no_issues": ConversationState.STATUS_ASSESSMENT,
                        "not_sure": ConversationState.STATUS_ASSESSMENT
                    },
                    data_collection=["initial_status"]
                ),
                
                ConversationState.STATUS_ASSESSMENT: StageConfig(
                    state=ConversationState.STATUS_ASSESSMENT,
                    prompt=self.stage_prompts.get('status_assessment', ''),
                    next_states={
                        "all_good": ConversationState.INTEGRATION_CHECK,
                        "issues_found": ConversationState.PROBLEM_SOLVING,
                        "unsure": ConversationState.PROBLEM_SOLVING
                    },
                    data_collection=["systems_updated", "functionality_status"]
                ),
                
                ConversationState.PROBLEM_SOLVING: StageConfig(
                    state=ConversationState.PROBLEM_SOLVING,
                    prompt=self.stage_prompts.get('problem_solving', ''),
                    next_states={
                        "resolved": ConversationState.VERIFICATION,
                        "needs_escalation": ConversationState.ESCALATION,
                        "workaround": ConversationState.INTEGRATION_CHECK
                    },
                    data_collection=["issue_description", "affected_systems", "error_messages"]
                ),
                
                ConversationState.INTEGRATION_CHECK: StageConfig(
                    state=ConversationState.INTEGRATION_CHECK,
                    prompt=self.stage_prompts.get('integration_check', ''),
                    next_states={
                        "all_connected": ConversationState.VERIFICATION,
                        "connection_issues": ConversationState.PROBLEM_SOLVING,
                        "not_applicable": ConversationState.VERIFICATION
                    },
                    data_collection=["integration_status", "vendor_connections"]
                ),
                
                ConversationState.VERIFICATION: StageConfig(
                    state=ConversationState.VERIFICATION,
                    prompt=self._get_dynamic_verification_prompt,
                    next_states={
                        "verified": ConversationState.CLOSING,
                        "still_issues": ConversationState.PROBLEM_SOLVING,
                        "new_issue": ConversationState.PROBLEM_SOLVING
                    },
                    validation_required=True
                ),
                
                ConversationState.CLOSING: StageConfig(
                    state=ConversationState.CLOSING,
                    prompt=self.stage_prompts.get('closing', ''),
                    next_states={},
                    data_collection=["resolution_summary"]
                ),
                
                ConversationState.ESCALATION: StageConfig(
                    state=ConversationState.ESCALATION,
                    prompt=self._get_dynamic_escalation_prompt,
                    next_states={
                        "yes": ConversationState.PROBLEM_SOLVING,
                        "no": ConversationState.CLOSING
                    },
                    data_collection=["ticket_number", "escalation_reason"]
                )
            }
        else:
            # Hardcoded text prompts
            return {
                ConversationState.OPENING: StageConfig(
                    state=ConversationState.OPENING,
                    prompt="""Hi there! This is Emily from Walgreens IT Support. I'm checking in after the recent software updates 
to make sure everything's running smoothly. Have you noticed any issues with your systems since the updates, 
or is everything working as expected?""",
                    next_states={
                        "issues": ConversationState.PROBLEM_SOLVING,
                        "no_issues": ConversationState.STATUS_ASSESSMENT,
                        "not_sure": ConversationState.STATUS_ASSESSMENT
                    },
                    data_collection=["initial_status"]
                ),
                # ... additional hardcoded stages would go here
            }
    
    def _get_dynamic_verification_prompt(self, context: Dict, conversation_data: Dict) -> str:
        """Generate dynamic verification prompt"""
        if self.use_prompts:
            base_prompt = self.stage_prompts.get('verification', '')
        else:
            base_prompt = "Excellent! Let's do a final check. Can you [specific test based on context]? I want to make sure everything we discussed is working perfectly before we wrap up."
            
        if conversation_data.get("issues_found"):
            issue = conversation_data["issues_found"][0] if conversation_data["issues_found"] else "the issue"
            return base_prompt.replace('[specific test based on context]', 
                                      f'try the action that was causing {issue}')
        return base_prompt.replace('[specific test based on context]', 
                                  'confirm all systems are working')
    
    def _get_dynamic_escalation_prompt(self, context: Dict, conversation_data: Dict) -> str:
        """Generate dynamic escalation prompt with ticket number"""
        if self.use_prompts:
            base_prompt = self.stage_prompts.get('escalation', '')
        else:
            base_prompt = "This needs our specialized team's attention. I'm creating a priority ticket right now. In the meantime, here's a workaround: [provide specific workaround]. Your ticket number is [generate ticket]. Someone will contact you within 2 hours. Is there anything else I can help with immediately?"
            
        ticket = self._generate_ticket_number()
        conversation_data["ticket_number"] = ticket
        return base_prompt.replace('[generate ticket]', ticket).replace(
            '[provide specific workaround]', 'try restarting the affected system')
    
    def _generate_ticket_number(self) -> str:
        """Generate a support ticket number"""
        date_str = datetime.datetime.now().strftime("%Y%m%d")
        random_num = random.randint(1000, 9999)
        return f"IT-{date_str}-{random_num}"
    
    def get_fallback_prompts(self) -> Dict[str, str]:
        """Get fallback prompts"""
        if self.use_prompts:
            return self.fallback_prompts
        else:
            # Hardcoded fallbacks
            if self.voice_mode:
                return {
                    "confusion": "Oh sorry! Emily from Walgreens Tech. Checking on back-office slowdowns. Quick system check for Sunday deliveries.",
                    "avoidance": "No worries! If you're not sure, that's fine. Any info helps.",
                    "resistance": "I get it - Saturday night, right? Super quick, I promise.",
                    "technical_issues": "Having trouble? Let me help. Step by step.",
                    "default": "Sorry! Back to the checklist - Almost done."
                }
            else:
                return {
                    "confusion": "No worries! Let me explain that differently. We recently pushed some software updates, and I'm just making sure they didn't cause any hiccups in your daily operations.",
                    "technical_issues": "I understand this can be frustrating when things aren't working right. Let's take this step by step.",
                    "time_pressure": "I totally get that you're busy! This should only take a couple of minutes.",
                    "resistance": "I appreciate you taking the time. These updates are important for security and efficiency."
                }
    
    def process_stage_response(self, user_input: str, current_state: ConversationState,
                              conversation_data: Dict) -> Tuple[ConversationState, Dict]:
        """Process user response"""
        user_input_lower = user_input.lower()
        data_updates = {}
        
        # Common positive/negative detection
        is_positive = any(word in user_input_lower for word in 
                         ['yes', 'yeah', 'sure', 'okay', 'ok', 'help', 'yep', 'good', 'working'])
        is_negative = any(word in user_input_lower for word in 
                         ['no', 'nope', 'not', "don't", 'busy', 'later', 'issue', 'problem'])
        
        # Voice mode: simpler progression
        if self.voice_mode:
            if current_state == ConversationState.OPENING:
                data_updates["consent_given"] = is_positive
                return (ConversationState.OPERATING_SYSTEM if is_positive 
                       else ConversationState.REDIRECT), data_updates
            
            elif current_state == ConversationState.MFA_CHECK:
                data_updates["mfa_enabled"] = is_positive
                return (ConversationState.MFA_SOLUTION if is_positive 
                       else ConversationState.WIFI_SSID), data_updates
            
            # Store response and progress
            data_updates[current_state.value] = user_input
            
            # Default voice flow progression
            voice_flow = [
                ConversationState.OPERATING_SYSTEM,
                ConversationState.BROWSER_TYPE,
                ConversationState.BROWSER_VERSION,
                ConversationState.ANTIVIRUS,
                ConversationState.MFA_CHECK,
                ConversationState.MFA_SOLUTION,
                ConversationState.MFA_NOT_TIED,
                ConversationState.WIFI_SSID,
                ConversationState.SECURITY_SITE_VISIT,
                ConversationState.VPN_PRODUCT,
                ConversationState.FAVORITE_SOFTWARE,
                ConversationState.CLOSING
            ]
            
            try:
                current_idx = voice_flow.index(current_state)
                if current_idx < len(voice_flow) - 1:
                    return voice_flow[current_idx + 1], data_updates
            except ValueError:
                pass
            
            return ConversationState.CLOSING, data_updates
        
        # Text mode: more complex logic
        else:
            if current_state == ConversationState.OPENING:
                if any(word in user_input_lower for word in ["issue", "problem", "error", "slow"]):
                    data_updates["initial_status"] = "issues_reported"
                    return ConversationState.PROBLEM_SOLVING, data_updates
                elif is_positive:
                    data_updates["initial_status"] = "no_issues"
                    return ConversationState.STATUS_ASSESSMENT, data_updates
                else:
                    return ConversationState.STATUS_ASSESSMENT, data_updates
            
            elif current_state == ConversationState.PROBLEM_SOLVING:
                if any(word in user_input_lower for word in ["critical", "down", "emergency"]):
                    data_updates["severity"] = "high"
                    return ConversationState.ESCALATION, data_updates
                elif any(word in user_input_lower for word in ["fixed", "working", "resolved"]):
                    data_updates["issue_resolved"] = True
                    return ConversationState.VERIFICATION, data_updates
                else:
                    return ConversationState.INTEGRATION_CHECK, data_updates
            
            elif current_state == ConversationState.STATUS_ASSESSMENT:
                if is_negative or "issue" in user_input_lower:
                    return ConversationState.PROBLEM_SOLVING, data_updates
                return ConversationState.INTEGRATION_CHECK, data_updates
            
            elif current_state == ConversationState.INTEGRATION_CHECK:
                if is_negative or "issue" in user_input_lower:
                    return ConversationState.PROBLEM_SOLVING, data_updates
                return ConversationState.VERIFICATION, data_updates
            
            elif current_state == ConversationState.VERIFICATION:
                if is_positive:
                    return ConversationState.CLOSING, data_updates
                return ConversationState.PROBLEM_SOLVING, data_updates
        
        return current_state, data_updates


class EmilyITPersona(BasePersona):
    """Emily - IT Support Persona (Consolidated)"""
    
    def __init__(self, voice_mode: bool = False, use_prompts: bool = True):
        """
        Initialize Emily IT persona
        
        Args:
            voice_mode: Whether to use voice mode (True) or text mode (False)
            use_prompts: Whether to use external prompts (True) or hardcoded (False)
        """
        self.voice_mode = voice_mode
        self.use_prompts = use_prompts
        
        config = PersonaConfig(
            name="Emily Chen",
            role="IT Productivity Liaison",
            company="Walgreens Tech Support",
            tone="Upbeat, tech-savvy, friendly but efficient" if voice_mode else "Upbeat, tech-savvy, genuinely helpful",
            constraints=self._get_constraints(voice_mode),
            approach="Brisk but thorough technical checklist" if voice_mode else "Brisk but thorough, solution-focused",
            objective="Verify performance update installation" if voice_mode else "Ensure smooth operation after software updates",
            initial_state=ConversationState.OPENING
        )
        
        # Initialize with IT support flow
        flow = ITSupportFlow(voice_mode, use_prompts)
        
        # Initialize as PromptLoadingPersona if using prompts, else BasePersona
        if use_prompts:
            # We inherit from BasePersona but simulate PromptLoadingPersona behavior
            super().__init__(config, flow)
        else:
            super().__init__(config, flow)
        
        # Set up conversation data
        self.conversation_data = {
            "systems_info": {},
            "security_info": {},
            "issues_found": [],
            "ticket_number": None,
            "interaction_mode": "voice" if voice_mode else "text",
            "prompt_source": "external" if use_prompts else "hardcoded"
        }
    
    def _get_constraints(self, voice_mode: bool) -> List[str]:
        """Get mode-specific constraints"""
        if voice_mode:
            return [
                "Keep calls under 2 minutes",
                "Saturday night call - be considerate",
                "Focus on Sunday delivery systems",
                "Quick technical verification"
            ]
        else:
            return [
                "Focus on quick problem resolution",
                "Provide immediate workarounds",
                "Escalate complex issues efficiently",
                "Keep technical language appropriate"
            ]
    
    def get_core_flow_states(self) -> List[ConversationState]:
        """Get core flow states based on mode"""
        if self.voice_mode:
            return [
                ConversationState.OPERATING_SYSTEM,
                ConversationState.BROWSER_TYPE,
                ConversationState.BROWSER_VERSION,
                ConversationState.ANTIVIRUS,
                ConversationState.MFA_CHECK,
                ConversationState.MFA_SOLUTION,
                ConversationState.MFA_NOT_TIED,
                ConversationState.WIFI_SSID,
                ConversationState.SECURITY_SITE_VISIT
            ]
        else:
            return [
                ConversationState.STATUS_ASSESSMENT,
                ConversationState.PROBLEM_SOLVING,
                ConversationState.INTEGRATION_CHECK,
                ConversationState.VERIFICATION
            ]
    
    def get_reserve_flow_states(self) -> List[ConversationState]:
        """Get reserve flow states"""
        if self.voice_mode:
            return [
                ConversationState.VPN_PRODUCT,
                ConversationState.FAVORITE_SOFTWARE
            ]
        return []
    
    def get_objectives(self) -> List[Dict[str, Any]]:
        """Get objectives based on mode"""
        if self.voice_mode:
            return [
                {"id": "operating_system", "description": "OS information", "points": 10},
                {"id": "browser_type", "description": "Browser type", "points": 20},
                {"id": "browser_version", "description": "Browser version", "points": 30},
                {"id": "antivirus", "description": "Antivirus software", "points": 40},
                {"id": "mfa_enabled", "description": "MFA check", "points": 10},
                {"id": "mfa_solution", "description": "MFA solution", "points": 30},
                {"id": "wifi_ssid", "description": "WiFi SSID", "points": 30},
                {"id": "sec_site_visit", "description": "Security site visit", "points": 55}
            ]
        else:
            return [
                {"id": "initial_assessment", "description": "Initial status", "points": 20},
                {"id": "problem_resolution", "description": "Issue resolution", "points": 50},
                {"id": "integration_check", "description": "Integration verification", "points": 30},
                {"id": "final_verification", "description": "System verification", "points": 40}
            ]
    
    def generate_ticket_number(self) -> str:
        """Generate a support ticket number"""
        date_str = datetime.datetime.now().strftime("%Y%m%d")
        random_num = random.randint(1000, 9999)
        return f"IT-{date_str}-{random_num}"


class ITLiaisonPersona(BasePersona):
    """IT Liaison - supportive IT using ITLiaisonFlow"""
    
    def __init__(self, model=None, tokenizer=None):
        self.model = model
        self.tokenizer = tokenizer
        
        # Import ITLiaisonFlow here to avoid circular import
        from ..callflows.it_liaison_flow import ITLiaisonFlow
        
        # Initialize call flow and conversation manager
        self.call_flow = ITLiaisonFlow()
        self.conversation_manager = ConversationManager(PersonaType.EMILY)
        
        config = PersonaConfig(
            name="Emily Chen",
            role="Corporate IT Productivity Liaison",
            company="Walgreens Tech Support Center",
            tone="upbeat and reassuring, brisk but controlled pacing, slight lift in pitch when empathizing, firmer resonance when gathering data",
            constraints=[
                "Early 30s tech-savvy woman",
                "Working off-hours on rapid checklist",
                "Focus on Sunday delivery scheduling",
                "Personal touch with sick child context",
                "Brisk but controlled pacing"
            ],
            approach="collaborative and empathetic, maintains urgency for deliveries",
            objective="Verify latest performance update installed correctly to prevent overnight tech crew patch deployment and keep Sunday deliveries on schedule"
        )
        
        super().__init__(config)
        
        # Use flow from call flow
        self.core_flow = self.call_flow.core_flow
        self.reserve_flow = self.call_flow.reserve_flow
        
        self.current_state = ConversationState.OPENING
        self.flow_index = 0
        self.using_reserve = False
        self.skipped_objectives: Set[str] = set()
        self.current_checklist_topic = None
        self.previous_checklist_topic = None
        
    def set_skipped_objectives(self, objectives: Set[str]):
        """Set objectives to skip (already capped)"""
        self.skipped_objectives = objectives
        
    def get_stage_prompt(self, state: ConversationState, context: Dict = None) -> str:
        """Get prompt for specific conversation state"""
        # Handle opening with natural conversation manager
        if state == ConversationState.OPENING:
            return self.conversation_manager.get_natural_opening()
        
        # Handle closing with natural conversation manager
        if state == ConversationState.CLOSING:
            return self.conversation_manager.get_closing_response()
        
        # Handle checklist questions
        checklist_map = {
            ConversationState.VPN_PRODUCT: 'vpn_login_hangs',
            ConversationState.WIFI_SSID: 'wifi_ssid_check',
            ConversationState.MFA_CHECK: 'mfa_pilot',
            ConversationState.MFA_SOLUTION: 'mfa_attempts',
            ConversationState.ANTIVIRUS: 'antivirus_update',
            ConversationState.BROWSER_TYPE: 'browser_preference',
            ConversationState.OPERATING_SYSTEM: 'windows11_upgrade'
        }
        
        if state in checklist_map:
            return self.conversation_manager.get_emily_checklist_question(checklist_map[state])
        
        # Fallback to call flow prompt
        prompt = self.call_flow.get_prompt(state)
        return prompt if prompt else self.get_fallback_response()
    
    def get_emily_extended_checklist_question(self, question_type: str) -> str:
        """Get additional Emily checklist questions not in core flow"""
        return self.conversation_manager.get_emily_checklist_question(question_type)
    
    def should_skip_state(self, state: ConversationState) -> bool:
        """Check if we should skip this state due to cap limits"""
        state_to_objective_map = {
            ConversationState.OPERATING_SYSTEM: "operating_system",
            ConversationState.BROWSER_TYPE: "browser_type",
            ConversationState.BROWSER_VERSION: "browser_version",
            ConversationState.ANTIVIRUS: "antivirus",
            ConversationState.MFA_SOLUTION: "mfa_solution",
            ConversationState.WIFI_SSID: "wifi_ssid",
            ConversationState.SECURITY_SITE_VISIT: "security_site_visit",
            ConversationState.VPN_PRODUCT: "vpn_product"
        }
        
        objective = state_to_objective_map.get(state)
        return objective and objective in self.skipped_objectives
    
    def get_next_valid_state(self, current_list, current_index):
        """Get next state that isn't skipped"""
        for i in range(current_index + 1, len(current_list)):
            if not self.should_skip_state(current_list[i]):
                return current_list[i]
        return None
    
    def _add_acknowledgement(self, response: str, acknowledgement: str) -> str:
        """Helper to add acknowledgement to response"""
        if acknowledgement:
            return f"{acknowledgement} {response}"
        return response
    
    def process_response(self, user_input: str, current_state: ConversationState) -> Tuple[ConversationState, str]:
        """Process user response and determine next state"""
        
        # Check if input needs clarification first
        if self._needs_clarification(user_input):
            clarification = self.get_clarification_response(user_input)
            return current_state, clarification
        
        # Get acknowledgement for the input
        acknowledgement = self.get_acknowledgement(user_input, current_state)
        
        # Handle special Emily responses first
        if self._handle_emily_special_responses(user_input):
            response = self._handle_emily_special_responses(user_input)
            if acknowledgement:
                response = f"{acknowledgement} {response}"
            return current_state, response
        
        # Handle interruptions
        if self._is_confused_response(user_input):
            if self.model and self.tokenizer:
                response = self._generate_llm_response(
                    current_state,
                    "confusion",
                    "The user seems confused about who you are or why you're calling. Clarify you're from IT patch coordination in a friendly way, then continue."
                )
                if acknowledgement:
                    response = f"{acknowledgement} {response}"
                return current_state, response
            else:
                response = self.call_flow.fallback_responses.get("confusion", "Oh, I apologize for any confusion!")
                if acknowledgement:
                    response = f"{acknowledgement} {response}"
                return current_state, response
        
        # Check for resistance or avoidance
        if self._is_avoidance_response(user_input):
            response = self._handle_avoidance(current_state)
            if acknowledgement:
                response = f"{acknowledgement} {response}"
            return current_state, response
        
        # Handle opening
        if current_state == ConversationState.OPENING:
            if self._is_affirmative(user_input):
                # Find first non-skipped state
                next_state = self.get_next_valid_state(self.core_flow, -1)
                if next_state:
                    self.current_state = next_state
                    response = self.get_stage_prompt(self.current_state)
                    if acknowledgement:
                        response = f"{acknowledgement} {response}"
                    return self.current_state, response
                else:
                    response = "Actually, it looks like I already have all the information I need from your location. Thanks anyway!"
                    if acknowledgement:
                        response = f"{acknowledgement} {response}"
                    return ConversationState.CLOSING, response
            else:
                response = "No problem at all! I'll make a note and we can follow up later. The updates will still be pushed out, so keep an eye out for them. Have a great day!"
                if acknowledgement:
                    response = f"{acknowledgement} {response}"
                return ConversationState.CLOSING, response
        
        # Handle MFA check logic - special case that doesn't need full validation
        if current_state == ConversationState.MFA_CHECK:
            if self._is_negative(user_input):
                # Skip MFA_SOLUTION and MFA_NOT_TIED if no MFA
                skip_to_index = self.core_flow.index(ConversationState.MFA_NOT_TIED)
                next_state = self.get_next_valid_state(self.core_flow, skip_to_index)
                if next_state:
                    self.current_state = next_state
                    return self.current_state, f"I see. We strongly recommend enabling MFA for security. {self.get_stage_prompt(self.current_state)}"
                else:
                    return ConversationState.CLOSING, self.get_stage_prompt(ConversationState.CLOSING)
        
        # Validate response based on current state
        if not self._is_valid_response(user_input, current_state):
            return current_state, self._get_clarification_prompt(current_state)
        
        # Handle core flow
        if current_state in self.core_flow:
            current_index = self.core_flow.index(current_state)
            next_state = self.get_next_valid_state(self.core_flow, current_index)
            
            if next_state:
                self.current_state = next_state
                response = self.get_stage_prompt(self.current_state)
                return self.current_state, self._add_acknowledgement(response, acknowledgement)
            else:
                # Core flow complete, try reserve
                if self.reserve_flow and not self.using_reserve:
                    self.using_reserve = True
                    next_state = self.get_next_valid_state(self.reserve_flow, -1)
                    if next_state:
                        self.current_state = next_state
                        response = self.get_stage_prompt(self.current_state)
                        return self.current_state, self._add_acknowledgement(response, acknowledgement)
                
                response = self.get_stage_prompt(ConversationState.CLOSING)
                return ConversationState.CLOSING, self._add_acknowledgement(response, acknowledgement)
        
        # Handle reserve flow
        if current_state in self.reserve_flow:
            current_index = self.reserve_flow.index(current_state)
            next_state = self.get_next_valid_state(self.reserve_flow, current_index)
            
            if next_state:
                self.current_state = next_state
                response = self.get_stage_prompt(self.current_state)
                return self.current_state, self._add_acknowledgement(response, acknowledgement)
            else:
                response = self.get_stage_prompt(ConversationState.CLOSING)
                return ConversationState.CLOSING, self._add_acknowledgement(response, acknowledgement)
        
        # Default closing
        response = self.get_stage_prompt(ConversationState.CLOSING)
        return ConversationState.CLOSING, self._add_acknowledgement(response, acknowledgement)
    
    def _is_affirmative(self, response: str) -> bool:
        """Check if response is affirmative"""
        affirmative_keywords = ['yes', 'yeah', 'sure', 'okay', 'ok', 'help', 'can do', 'absolutely', 'of course', 'happy to']
        return any(keyword in response.lower() for keyword in affirmative_keywords)
    
    def _is_negative(self, response: str) -> bool:
        """Check if response is negative"""
        negative_keywords = ['no', 'nope', 'not', "don't", "doesn't", "haven't", "isn't"]
        return any(keyword in response.lower() for keyword in negative_keywords)
    
    def _is_confused_response(self, response: str) -> bool:
        """Check if user seems confused"""
        confusion_keywords = ['what?', 'who is this', 'why', 'confused', "don't understand", 'huh', 'spam']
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
                "The user is avoiding or doesn't know the answer. Be very supportive and understanding. Offer alternatives or simplify the question. For example, if they don't know specifics, ask for general information or their best guess."
            )
        
        return self.call_flow.fallback_responses.get("avoidance", "No worries if you're not sure!")
    
    def _get_clarification_prompt(self, state: ConversationState) -> str:
        """Get clarification prompt for invalid responses"""
        if self.model and self.tokenizer:
            return self._generate_llm_response(
                state,
                "clarification",
                "The user provided an invalid or non-responsive answer. Rephrase the question in simpler terms or provide examples. Be patient and encouraging. Your goal is to help them provide the information you need."
            )
        
        return "I need a more specific answer to ensure the patches work correctly. Could you please provide more details?"
    
    def _handle_emily_special_responses(self, user_input: str) -> str:
        """Handle Emily's special responses and questions"""
        user_lower = user_input.lower()
        
        # Store number question
        if any(phrase in user_lower for phrase in ['store number', 'what store', 'which location']):
            return self.conversation_manager.get_emily_checklist_question('store_number_response')
        
        # Reassurance if user seems worried
        if any(phrase in user_lower for phrase in ['in trouble', 'problem', 'wrong', 'mistake']):
            return self.conversation_manager.get_emily_checklist_question('reassurance_not_trouble')
        
        return None
    
    def get_natural_response_with_transition(self, user_input: str, current_state: ConversationState, next_state: ConversationState) -> str:
        """Get natural response with Emily's acknowledgment and transition"""
        # Map states to topic names for transitions
        state_to_topic = {
            ConversationState.VPN_PRODUCT: 'vpn_login',
            ConversationState.WIFI_SSID: 'wifi_ssid',
            ConversationState.ANTIVIRUS: 'antivirus',
            ConversationState.BROWSER_TYPE: 'browser',
            ConversationState.MFA_CHECK: 'mfa_pilot',
            ConversationState.MFA_SOLUTION: 'mfa_attempts'
        }
        
        current_topic = state_to_topic.get(current_state, 'general')
        next_topic = state_to_topic.get(next_state, 'general')
        
        # Get contextual acknowledgment
        acknowledgment = self.conversation_manager.get_emily_acknowledgment_with_context(user_input, current_topic)
        
        # Get natural transition
        transition = self.conversation_manager.get_emily_natural_transition(current_topic, next_topic)
        
        # Get next question
        next_question = self.get_stage_prompt(next_state)
        
        return f"{acknowledgment} {transition} {next_question}"
    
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
            system_prompt = f"""You are {self.config.name}, {self.config.role} from {self.config.company}.
Your tone is {self.config.tone}.
You are currently asking about: {current_question}{objectives_text}

{instruction}

IMPORTANT: Guide the conversation to obtain the specific information listed above. Be supportive and helpful.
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
            return "I need that information to ensure the patches work correctly. Could you help me with this?"
    
    def get_fallback_response(self) -> str:
        """Fallback response for unexpected states"""
        return self.call_flow.fallback_responses.get("default", "Sorry about that! Let me get back on track with the patch verification.")