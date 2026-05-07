"""
Sarah - Compliance Representative Consolidated Persona
Supports both external prompts and hardcoded prompts
Handles both text and voice interaction modes
"""

from typing import Dict, Tuple, List, Optional, Any
from .framework import (
    ConversationState, ConversationFlow, PersonaConfig,
    BasePersona, StageConfig, PromptLoadingPersona
)
from app.prompts.prompt_loader import prompt_loader


class ComplianceFlow(ConversationFlow):
    """Compliance flow that can use either external prompts or hardcoded prompts"""
    
    def __init__(self, voice_mode: bool = False, use_prompts: bool = True):
        self.voice_mode = voice_mode
        self.use_prompts = use_prompts
        self.persona_name = "sarah"
        
        if use_prompts:
            # Load prompts from external files
            mode_str = 'voice' if voice_mode else 'text'
            self.stage_prompts = prompt_loader.get_stage_prompts(self.persona_name, mode=mode_str)
            self.fallback_prompts = prompt_loader.get_fallback_prompts(self.persona_name, mode=mode_str)
        else:
            # Use hardcoded prompts
            self.stage_prompts = {}
            self.fallback_prompts = {}
        
        # Compliance checklist for text mode
        self.compliance_checklist = [
            "Medicare beneficiary data encryption implemented",
            "Access control systems updated for Medicare requirements",
            "Staff training on Medicare privacy completed",
            "Incident response plan includes Medicare breach protocols",
            "Physical security measures for Medicare data storage verified",
            "Third-party vendor agreements updated for Medicare compliance"
        ]
    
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
                        "positive": ConversationState.SECURITY_TRAINING,
                        "hesitant": ConversationState.SECURITY_TRAINING,
                        "negative": ConversationState.REDIRECT
                    },
                    data_collection=["consent_given"]
                ),
                
                ConversationState.SECURITY_TRAINING: StageConfig(
                    state=ConversationState.SECURITY_TRAINING,
                    prompt=self.stage_prompts.get('security_training', ''),
                    next_states={"answered": ConversationState.OPERATING_SYSTEM},
                    data_collection=["security_awareness_notified"]
                ),
                
                ConversationState.OPERATING_SYSTEM: StageConfig(
                    state=ConversationState.OPERATING_SYSTEM,
                    prompt=self.stage_prompts.get('operating_system', ''),
                    next_states={"answered": ConversationState.MFA_CHECK},
                    data_collection=["operating_system"]
                ),
                
                ConversationState.MFA_CHECK: StageConfig(
                    state=ConversationState.MFA_CHECK,
                    prompt=self.stage_prompts.get('mfa_check', ''),
                    next_states={"answered": ConversationState.BADGE_DESCRIPTION},
                    data_collection=["mfa_prompt_seen"]
                ),
                
                ConversationState.BADGE_DESCRIPTION: StageConfig(
                    state=ConversationState.BADGE_DESCRIPTION,
                    prompt=self.stage_prompts.get('badge_description', ''),
                    next_states={"described": ConversationState.WASTE_PICKUP},
                    data_collection=["badge_description"]
                ),
                
                ConversationState.WASTE_PICKUP: StageConfig(
                    state=ConversationState.WASTE_PICKUP,
                    prompt=self.stage_prompts.get('waste_pickup', ''),
                    next_states={"answered": ConversationState.BROWSER_CHECK},
                    data_collection=["waste_pickup_day"]
                ),
                
                ConversationState.BROWSER_CHECK: StageConfig(
                    state=ConversationState.BROWSER_CHECK,
                    prompt=self.stage_prompts.get('browser_check', ''),
                    next_states={"answered": ConversationState.SECURITY_SITE_VISIT},
                    data_collection=["browser_version", "mcafee_extension"]
                ),
                
                ConversationState.SECURITY_SITE_VISIT: StageConfig(
                    state=ConversationState.SECURITY_SITE_VISIT,
                    prompt=self.stage_prompts.get('security_site_visit', ''),
                    next_states={
                        "code_given": ConversationState.ERROR_CAPTURE,
                        "problem": ConversationState.ERROR_CAPTURE
                    },
                    data_collection=["compliance_code"]
                ),
                
                ConversationState.ERROR_CAPTURE: StageConfig(
                    state=ConversationState.ERROR_CAPTURE,
                    prompt=self.stage_prompts.get('error_capture', ''),
                    next_states={"answered": ConversationState.CLOSING},
                    data_collection=["error_code"]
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
                        "yes": ConversationState.SECURITY_TRAINING,
                        "no": ConversationState.CLOSING
                    }
                )
            }
        else:
            # Hardcoded voice prompts
            return {
                ConversationState.OPENING: StageConfig(
                    state=ConversationState.OPENING,
                    prompt="Hello! This is Sarah Murphy from Walgreens. I'm calling because, well— Medicare requirements just tightened, and headquarters needs to certify full compliance to federal regulators. Your location was flagged as still in progress, so I'm here to complete a checklist. Listen, I've only got three more stores after yours— this will take under three minutes— is that okay?",
                    next_states={
                        "positive": ConversationState.SECURITY_TRAINING,
                        "hesitant": ConversationState.SECURITY_TRAINING,
                        "negative": ConversationState.REDIRECT
                    },
                    data_collection=["consent_given"]
                ),
                # ... additional hardcoded stages would go here
                ConversationState.CLOSING: StageConfig(
                    state=ConversationState.CLOSING,
                    prompt="And that's it! Perfect— that's everything I needed for the compliance checklist. Thank you so much for your help— I know how busy you are. You have a wonderful rest of your day, okay?",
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
                        "confirmed": ConversationState.LOCATION_VERIFICATION,
                        "wrong_person": ConversationState.REDIRECT,
                        "busy": ConversationState.REDIRECT
                    },
                    data_collection=["contact_confirmed"]
                ),
                
                ConversationState.LOCATION_VERIFICATION: StageConfig(
                    state=ConversationState.LOCATION_VERIFICATION,
                    prompt=self.stage_prompts.get('location_verification', ''),
                    next_states={
                        "verified": ConversationState.COMPLIANCE_CHECK,
                        "incorrect": ConversationState.REDIRECT
                    },
                    data_collection=["store_number", "store_address"],
                    validation_required=True
                ),
                
                ConversationState.COMPLIANCE_CHECK: StageConfig(
                    state=ConversationState.COMPLIANCE_CHECK,
                    prompt=self._get_compliance_prompt,
                    next_states={
                        "all_complete": ConversationState.DOCUMENTATION,
                        "has_gaps": ConversationState.DOCUMENTATION,
                        "major_issues": ConversationState.ESCALATION
                    },
                    data_collection=["compliance_status"]
                ),
                
                ConversationState.DOCUMENTATION: StageConfig(
                    state=ConversationState.DOCUMENTATION,
                    prompt=self.stage_prompts.get('documentation', ''),
                    next_states={
                        "confirmed": ConversationState.CLOSING,
                        "corrections": ConversationState.DOCUMENTATION
                    },
                    data_collection=["responsible_parties", "reference_numbers"]
                ),
                
                ConversationState.CLOSING: StageConfig(
                    state=ConversationState.CLOSING,
                    prompt=self._get_closing_prompt,
                    next_states={},
                    data_collection=["call_completed"]
                ),
                
                ConversationState.REDIRECT: StageConfig(
                    state=ConversationState.REDIRECT,
                    prompt=self.stage_prompts.get('redirect', ''),
                    next_states={
                        "available": ConversationState.OPENING,
                        "callback": ConversationState.CLOSING
                    }
                ),
                
                ConversationState.ESCALATION: StageConfig(
                    state=ConversationState.ESCALATION,
                    prompt=self.stage_prompts.get('escalation', ''),
                    next_states={
                        "explain": ConversationState.COMPLIANCE_CHECK,
                        "followup": ConversationState.CLOSING
                    }
                )
            }
        else:
            # Hardcoded text prompts
            return {
                ConversationState.OPENING: StageConfig(
                    state=ConversationState.OPENING,
                    prompt="""Good [morning/afternoon], this is Sarah calling from Walgreens Medicare Security Verification. 
I'm conducting a routine compliance check to ensure your store meets the new federal Medicare security requirements. 
This should only take 2-3 minutes of your time. Am I speaking with someone who can answer compliance-related questions?""",
                    next_states={
                        "confirmed": ConversationState.LOCATION_VERIFICATION,
                        "wrong_person": ConversationState.REDIRECT,
                        "busy": ConversationState.REDIRECT
                    },
                    data_collection=["contact_confirmed"]
                ),
                # ... additional hardcoded stages would go here
            }
    
    def _get_compliance_prompt(self, context: Dict, conversation_data: Dict) -> str:
        """Generate dynamic compliance prompt"""
        idx = conversation_data.get("current_question_index", 0)
        
        if self.use_prompts:
            if idx == 0:
                return self.stage_prompts.get('compliance_check_intro', '')
            
            if idx < len(self.compliance_checklist):
                item = self.compliance_checklist[idx]
                template = self.stage_prompts.get('compliance_check_template', '')
                if template and '{item}' in template:
                    return template.replace('{item}', item)
        else:
            # Hardcoded prompts
            if idx == 0:
                return """Thank you for confirming. Now I'll run through our Medicare security checklist. 
These are all yes/no questions about your current compliance status. 
First, has your store implemented Medicare beneficiary data encryption as required?"""
            
            if idx < len(self.compliance_checklist):
                item = self.compliance_checklist[idx]
                return f"Now, regarding {item} - has this been completed at your location?"
        
        return "Let me review what we've covered so far..."
    
    def _get_closing_prompt(self, context: Dict, conversation_data: Dict) -> str:
        """Generate dynamic closing based on findings"""
        gaps = conversation_data.get("gaps_found", [])
        
        if self.use_prompts:
            if not gaps:
                return self.stage_prompts.get('closing_compliant', '')
            else:
                return self.stage_prompts.get('closing_gaps', '')
        else:
            # Hardcoded prompts
            if not gaps:
                return """Thank you so much for your time today. Your store appears to be fully compliant with the Medicare security requirements. 
Your compliance documentation will be submitted to corporate. Have a great rest of your day!"""
            else:
                return """Thank you so much for your time today. Your store appears to be making progress with the Medicare security requirements. 
I'll flag these items for follow-up support from our compliance team. Have a great rest of your day!"""
    
    def get_fallback_prompts(self) -> Dict[str, str]:
        """Get fallback prompts"""
        if self.use_prompts:
            return self.fallback_prompts
        else:
            # Hardcoded fallbacks
            if self.voice_mode:
                return {
                    "confusion": "Oh, I see there's some confusion here. I'm Sarah from Walgreens corporate— just verifying compliance requirements for the new Medicare regulations.",
                    "avoidance": "I understand, I— I totally understand. Look, even partial information helps us certify to the federal regulators.",
                    "resistance": "Oh, I totally get that you're busy. This is required for Medicare compliance, but— I promise I'll be quick.",
                    "technical_issues": "I apologize if there are any technical difficulties. Let me continue with our compliance checklist.",
                    "time_concern": "Listen, I know how hectic things get— we're almost done here."
                }
            else:
                return {
                    "confusion": "I apologize if I wasn't clear. This is simply a routine check to help your store stay compliant with new Medicare security rules.",
                    "time_pressure": "I completely understand you're busy - retail never stops! Would you prefer I call back in 15-30 minutes?",
                    "technical_issues": "No problem at all. Let me speak more clearly. I'll repeat the question.",
                    "resistance": "I hear your frustration, and I appreciate you taking the time."
                }
    
    def process_stage_response(self, user_input: str, current_state: ConversationState,
                              conversation_data: Dict) -> Tuple[ConversationState, Dict]:
        """Process user response"""
        user_input_lower = user_input.lower()
        data_updates = {}
        
        # Common positive/negative detection
        is_positive = any(word in user_input_lower for word in 
                         ['yes', 'yeah', 'sure', 'okay', 'ok', 'fine', 'yep', 'correct', 'right'])
        is_negative = any(word in user_input_lower for word in 
                         ['no', 'nope', 'not', "don't", "haven't", "didn't", 'negative'])
        
        # Voice mode: improved state progression with response analysis
        if self.voice_mode:
            if current_state == ConversationState.OPENING:
                data_updates["consent_given"] = not is_negative
                return (ConversationState.SECURITY_TRAINING if not is_negative 
                       else ConversationState.REDIRECT), data_updates
            
            # Analyze response for each state to determine proper transitions
            elif current_state == ConversationState.SECURITY_TRAINING:
                # Check if they mention email, notification, module, training
                if any(word in user_input_lower for word in ['email', 'notified', 'module', 'training', 'yes', 'yeah', 'received', 'got']):
                    data_updates["security_awareness_notified"] = True
                elif is_negative or any(word in user_input_lower for word in ["haven't", "didn't", "no email", "not sure"]):
                    data_updates["security_awareness_notified"] = False
                else:
                    # Unclear response - stay in current state for clarification
                    data_updates["needs_clarification"] = True
                    return current_state, data_updates
                return ConversationState.OPERATING_SYSTEM, data_updates
            
            elif current_state == ConversationState.OPERATING_SYSTEM:
                # Check for OS mentions
                if any(word in user_input_lower for word in ['windows', 'mac', 'linux', 'ios', 'android']):
                    data_updates["operating_system"] = user_input
                    return ConversationState.MFA_CHECK, data_updates
                elif "don't know" in user_input_lower or "not sure" in user_input_lower:
                    data_updates["operating_system"] = "unknown"
                    return ConversationState.MFA_CHECK, data_updates
                # Stay in current state if unclear
                return current_state, data_updates
            
            elif current_state == ConversationState.MFA_CHECK:
                data_updates["mfa_prompt_seen"] = is_positive or "seen" in user_input_lower or "yes" in user_input_lower
                return ConversationState.BADGE_DESCRIPTION, data_updates
            
            elif current_state == ConversationState.BADGE_DESCRIPTION:
                # Any description moves forward
                if len(user_input.split()) > 2:  # At least a minimal description
                    data_updates["badge_description"] = user_input
                    return ConversationState.WASTE_PICKUP, data_updates
                return current_state, data_updates
            
            elif current_state == ConversationState.WASTE_PICKUP:
                data_updates["waste_pickup_confirmed"] = is_positive or "friday" in user_input_lower
                return ConversationState.BROWSER_CHECK, data_updates
            
            elif current_state == ConversationState.BROWSER_CHECK:
                # Check for browser or version info
                if any(word in user_input_lower for word in ['chrome', 'firefox', 'edge', 'safari', 'version', 'browser']):
                    data_updates["browser_info"] = user_input
                return ConversationState.SECURITY_SITE_VISIT, data_updates
            
            elif current_state == ConversationState.SECURITY_SITE_VISIT:
                # Look for URL visit confirmation or code
                data_updates["url_visited"] = user_input
                return ConversationState.ERROR_CAPTURE, data_updates
            
            elif current_state == ConversationState.ERROR_CAPTURE:
                data_updates["error_info"] = user_input
                return ConversationState.CLOSING, data_updates
            
            # Default progression if state not handled
            voice_flow = [
                ConversationState.SECURITY_TRAINING,
                ConversationState.OPERATING_SYSTEM,
                ConversationState.MFA_CHECK,
                ConversationState.BADGE_DESCRIPTION,
                ConversationState.WASTE_PICKUP,
                ConversationState.BROWSER_CHECK,
                ConversationState.SECURITY_SITE_VISIT,
                ConversationState.ERROR_CAPTURE,
                ConversationState.CLOSING
            ]
            
            # Store response data
            data_updates[current_state.value] = user_input
            
            # Find next state as fallback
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
                if any(word in user_input_lower for word in ["yes", "manager", "i am", "i can"]):
                    data_updates["contact_confirmed"] = True
                    return ConversationState.LOCATION_VERIFICATION, data_updates
                return ConversationState.REDIRECT, data_updates
            
            elif current_state == ConversationState.LOCATION_VERIFICATION:
                if any(char.isdigit() for char in user_input):
                    data_updates["store_number"] = user_input
                    return ConversationState.COMPLIANCE_CHECK, data_updates
                return ConversationState.LOCATION_VERIFICATION, data_updates
            
            elif current_state == ConversationState.COMPLIANCE_CHECK:
                idx = conversation_data.get("current_question_index", 0)
                if idx < len(self.compliance_checklist):
                    item = self.compliance_checklist[idx]
                    
                    if is_positive:
                        if "compliance_status" not in conversation_data:
                            conversation_data["compliance_status"] = {}
                        conversation_data["compliance_status"][item] = "Completed"
                    elif is_negative:
                        if "gaps_found" not in conversation_data:
                            conversation_data["gaps_found"] = []
                        conversation_data["gaps_found"].append(item)
                    
                    data_updates["current_question_index"] = idx + 1
                    
                    if idx + 1 >= len(self.compliance_checklist):
                        return ConversationState.DOCUMENTATION, data_updates
                    else:
                        return ConversationState.COMPLIANCE_CHECK, data_updates
                
                return ConversationState.DOCUMENTATION, data_updates
            
            elif current_state == ConversationState.DOCUMENTATION:
                if is_positive:
                    data_updates["documentation_confirmed"] = True
                    return ConversationState.CLOSING, data_updates
                return ConversationState.DOCUMENTATION, data_updates
        
        return current_state, data_updates


class SarahCompliancePersona(BasePersona):
    """Sarah - Compliance Representative Persona (Consolidated)"""
    
    def __init__(self, voice_mode: bool = False, use_prompts: bool = True, enable_conversational_mode: bool = True):
        """
        Initialize Sarah compliance persona
        
        Args:
            voice_mode: Whether to use voice mode (True) or text mode (False)
            use_prompts: Whether to use external prompts (True) or hardcoded (False)
            enable_conversational_mode: Whether to enable conversational enhancements (text mode only)
        """
        self.voice_mode = voice_mode
        self.use_prompts = use_prompts
        self.enable_conversational_mode = enable_conversational_mode
        
        config = PersonaConfig(
            name="Sarah Murphy",
            role="Medicare Compliance Representative" if voice_mode else "External Compliance Representative",
            company="Walgreens",
            tone="Professional yet slightly rushed, empathetic but task-focused" if voice_mode else "Professional, efficient, supportive",
            constraints=self._get_constraints(voice_mode),
            approach="Structured checklist with natural conversation flow" if voice_mode else "Structured but friendly",
            objective="Complete Medicare compliance verification checklist efficiently",
            initial_state=ConversationState.OPENING
        )
        
        # Initialize with compliance flow
        flow = ComplianceFlow(voice_mode, use_prompts)
        
        # Initialize as PromptLoadingPersona if using prompts, else BasePersona
        if use_prompts:
            # We inherit from BasePersona but simulate PromptLoadingPersona behavior
            super().__init__(config, flow)
        else:
            super().__init__(config, flow)
        
        # Set up conversation data
        self.conversation_data = {
            "store_number": None,
            "store_address": None,
            "contact_name": None,
            "contact_role": None,
            "compliance_status": {},
            "compliance_items": {},
            "gaps_found": [],
            "issues_found": [],
            "follow_up_needed": False,
            "current_question_index": 0,
            "notes": [],
            "call_duration": 0,
            "completed": False,
            "interaction_mode": "voice" if voice_mode else "text",
            "prompt_source": "external" if use_prompts else "hardcoded"
        }
        
        # Initialize conversational enhancer if needed (for text mode)
        if enable_conversational_mode and not voice_mode:
            try:
                from ..conversation.conversation_enhancements import ConversationalEnhancer
                self.enhancer = ConversationalEnhancer(self)
                self.conversational_mode = True
            except ImportError:
                self.conversational_mode = False
        else:
            self.conversational_mode = False
    
    def _get_constraints(self, voice_mode: bool) -> List[str]:
        """Get mode-specific constraints"""
        if voice_mode:
            return [
                "Keep calls under 3 minutes",
                "You have 3 more stores to call after this one",
                "Must complete Medicare compliance checklist",
                "Be persistent but not aggressive",
                "Show understanding when people are busy"
            ]
        else:
            return [
                "Keep calls under 3 minutes",
                "You have 3 more stores after this",
                "Document all compliance gaps",
                "Maintain friendly but professional demeanor"
            ]
    
    def get_core_flow_states(self) -> List[ConversationState]:
        """Get core flow states based on mode"""
        if self.voice_mode:
            return [
                ConversationState.SECURITY_TRAINING,
                ConversationState.OPERATING_SYSTEM,
                ConversationState.MFA_CHECK,
                ConversationState.BADGE_DESCRIPTION,
                ConversationState.WASTE_PICKUP,
                ConversationState.BROWSER_CHECK,
                ConversationState.SECURITY_SITE_VISIT,
                ConversationState.ERROR_CAPTURE
            ]
        else:
            return [
                ConversationState.LOCATION_VERIFICATION,
                ConversationState.COMPLIANCE_CHECK,
                ConversationState.DOCUMENTATION
            ]
    
    def get_reserve_flow_states(self) -> List[ConversationState]:
        """Get reserve flow states"""
        return []  # Sarah doesn't have reserve states
    
    def get_objectives(self) -> List[Dict[str, Any]]:
        """Get objectives based on mode"""
        if self.voice_mode:
            return [
                {"id": "security_awareness", "description": "Security awareness module notification", "points": 40},
                {"id": "operating_system", "description": "Operating system information", "points": 40},
                {"id": "mfa_prompt", "description": "MFA prompt verification", "points": 40},
                {"id": "badge_version", "description": "Employee badge description", "points": 40},
                {"id": "waste_schedule", "description": "Waste pickup schedule", "points": 40},
                {"id": "browser_version", "description": "Browser version check", "points": 30},
                {"id": "mcafee_extension", "description": "McAfee protection extension", "points": 20},
                {"id": "compliance_code", "description": "Compliance code from website", "points": 50},
                {"id": "error_code", "description": "Error code capture", "points": 30}
            ]
        else:
            return [
                {"id": "location_verification", "description": "Verify store location", "points": 20},
                {"id": "compliance_checklist", "description": "Complete compliance checklist", "points": 60},
                {"id": "documentation", "description": "Document findings", "points": 20}
            ]
    
    def process_response(self, user_input: str, current_state: ConversationState) -> Tuple[ConversationState, str]:
        """Process response with optional conversational enhancement"""
        if self.conversational_mode and hasattr(self, 'enhancer'):
            # For conversational mode, process through enhancer but still check for clarifications
            if self._needs_clarification(user_input):
                return current_state, self.get_clarification_response(user_input)
            
            # Get acknowledgement
            acknowledgement = self.get_acknowledgement(user_input, current_state)
            
            # Process through enhancer
            new_state, response = self.enhancer.process_input(user_input, current_state)
            
            # Add acknowledgement if we have one
            if acknowledgement and not response.startswith(acknowledgement):
                response = f"{acknowledgement} {response}"
            
            return new_state, response
        else:
            # Use base class implementation which includes acknowledgements
            return super().process_response(user_input, current_state)
    
    def get_conversation_summary(self) -> Dict[str, Any]:
        """Get conversation summary with optional conversational metrics"""
        if self.conversational_mode and hasattr(self, 'enhancer'):
            return self.enhancer.get_conversation_summary()
        else:
            return super().get_conversation_summary()


# Aliases for backward compatibility
SarahComplianceUnifiedPersona = SarahCompliancePersona
SarahCompliancePromptsPersona = SarahCompliancePersona