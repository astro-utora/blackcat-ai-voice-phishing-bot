"""
Incident Handling Call Flow for Jeremy Persona
Physical security compliance checklist flow
"""

from typing import Dict, List, Optional, Tuple
from loguru import logger
from .base_flow import BaseCallFlow, FlowStage
from .conversation_manager import ConversationManager, PersonaType
from ..personas.framework import ConversationState
from .fallback_handler import FallbackHandler, FallbackScenario, FallbackResponse
from .verification_handler import VerificationHandler, VerificationResponse
from app.prompts.prompt_loader import prompt_loader


class IncidentHandlingFlow(BaseCallFlow):
    """Call flow for incident handling security compliance checklist (Jeremy persona)
    
    This flow handles physical security compliance checks with a checklist-like format
    """
    
    def __init__(self, natural_mode: bool = True):
        # Import here to avoid circular import
        from ..personas.jeremy_security import JeremySecurityPersona
        
        # Initialize attributes needed by _define_stages() BEFORE calling super().__init__()
        self.natural_mode = natural_mode
        
        # Load SSML prompts and acknowledgements first
        self.ssml_prompts = prompt_loader.get_stage_prompts('jeremy', mode='voice_ssml')
        self.ssml_fallbacks = prompt_loader.get_fallback_prompts('jeremy', mode='voice_ssml')
        self.ssml_acknowledgements = prompt_loader.get_acknowledgements('jeremy', mode='voice_ssml')
        
        # Initialize conversation manager
        self.conversation_manager = ConversationManager(PersonaType.JEREMY)
        
        # Initialize objectives mapping (needed by _define_stages)
        self._init_objectives_map()
        
        # Now call super().__init__() which will call _define_stages()
        super().__init__()
        
        # Initialize Jeremy persona with voice mode and SSML prompts
        self.persona = JeremySecurityPersona()
        
        # Initialize handlers
        self.fallback_handler = FallbackHandler()
        self.verification_handler = self._create_jeremy_verification_handler()
        
        # State tracking
        self.current_retries = {}
        self.completed_objectives = set()
        self.conversation_log = []
        self.previous_state = None
        self.conversation_momentum = 0.3  # Start with low urgency
        self.followup_asked = {}
    
    def _create_jeremy_verification_handler(self):
        """Create a verification handler with Jeremy-specific responses"""
        handler = VerificationHandler()
        
        # Override responses with Jeremy-specific ones
        handler.responses['contact_info'] = VerificationResponse(
            message=(
                "<prosody pitch='-2%'>Of course—</prosody><break time='0.3s'/> "
                "<emphasis level='medium'>I'm Jeremy from Walgreens Security Operations.</emphasis> <break time='0.4s'/> "
                "<prosody rate='105%'>We're conducting post-rollout security compliance checks</prosody> "
                "<break time='0.3s'/><emphasis level='mild'>to ensure all locations meet the new requirements.</emphasis>"
            ),
            confidence_level='high',
            follow_up_needed=False,
            log_note="Contact information provided - Jeremy Security Operations"
        )
        
        handler.responses['department'] = VerificationResponse(
            message=(
                "<prosody rate='105%'>Security Operations—</prosody><break time='0.3s'/> "
                "<emphasis level='moderate'>we're handling the compliance verifications</emphasis> "
                "<prosody pitch='-2%'>after the recent security rollout.</prosody> "
                "<break time='0.4s'/><prosody rate='108%'>Corporate flagged your location</prosody> "
                "<emphasis level='mild'>for a follow-up check.</emphasis>"
            ),
            confidence_level='high',
            follow_up_needed=False,
            log_note="Department clarified - Security Operations"
        )
        
        handler.responses['authorization'] = VerificationResponse(
            message=(
                "<prosody pitch='-2%'>Corporate flagged several locations—</prosody><break time='0.3s'/> "
                "<emphasis level='moderate'>including yours</emphasis> "
                "<prosody rate='105%'>for possible slowdowns after the security rollout.</prosody> <break time='0.4s'/> "
                "<prosody pitch='-2%'>We need to verify compliance</prosody> "
                "<emphasis level='mild'>before next week's patch.</emphasis>"
            ),
            confidence_level='high',
            follow_up_needed=False,
            log_note="Authorization explained - Corporate security compliance"
        )
        
        handler.responses['weekend_timing'] = VerificationResponse(
            message=(
                "<prosody rate='95%' pitch='-3%'>I understand, weekend calls aren't ideal—</prosody><break time='0.4s'/> "
                "<emphasis level='moderate'>but we need this done before Monday's patch,</emphasis> "
                "<prosody pitch='-2%'>and I have several more stores to check.</prosody> <break time='0.3s'/> "
                "<prosody rate='108%'>This is just a quick checklist,</prosody> "
                "<emphasis level='mild'>should only take a few minutes.</emphasis>"
            ),
            confidence_level='high',
            follow_up_needed=False,
            log_note="Weekend timing explained - Patch deadline Monday"
        )
        
        return handler
    
    def _init_objectives_map(self):
        """Initialize objectives mapping for the incident handling checklist"""
        self.objectives_map = {
            ConversationState.POST_SECURITY_ROLLOUT: [
                {"id": "badge_bottlenecks", "description": "Have the new badge readers or anti-tailgating signs created any bottlenecks during shift changes?", "points": 30},
                {"id": "badge_replacement", "description": "What process is your location using for badge replacement? Are lost badges still taking more than a day to re-issue?", "points": 20}
            ],
            ConversationState.WASTE_MANAGEMENT: [
                {"id": "pickup_schedule", "description": "Has the Friday dumpster pickup caused any overflow or timing issues? What company is picking up trash or shreds?", "points": 30},
                {"id": "shredding_bins", "description": "Have the shredding bins filled up faster, or is the new pick-up working fine?", "points": 20},
                {"id": "security_hours", "description": "Do the overnight security guard hours still match the truck deliveries?", "points": 20}
            ],
            ConversationState.VISITOR_VENDOR_FLOW: [
                {"id": "checkin_process", "description": "How smooth is the vendor check-in process with the new digital log?", "points": 30},
                {"id": "delays", "description": "Are there any delays for the janitorial crew or supply reps?", "points": 20}
            ],
            ConversationState.SECURITY_AWARENESS_TRAINING: [
                {"id": "training_module", "description": "Have they taken the new security-awareness module?", "points": 30},
                {"id": "phishing_tests", "description": "Do they get phishing tests at work?", "points": 20},
                {"id": "phishing_feedback", "description": "What do you think about the phishing tests? Are they challenging?", "points": 10}
            ]
        }
    
    def _define_stages(self) -> Dict[ConversationState, FlowStage]:
        """Define all conversation stages using SSML prompts from external files"""
        stages = {}
        
        # Map of state names to their YAML keys
        state_prompt_map = {
            ConversationState.OPENING: 'opening',
            ConversationState.POST_SECURITY_ROLLOUT: 'post_security_rollout',
            ConversationState.WASTE_MANAGEMENT: 'waste_management',
            ConversationState.VISITOR_VENDOR_FLOW: 'visitor_vendor_flow',
            ConversationState.SECURITY_AWARENESS_TRAINING: 'security_awareness_training',
            ConversationState.CLOSING: 'closing'
        }
        
        # Create stages from SSML prompts
        for state, prompt_key in state_prompt_map.items():
            prompt = self.ssml_prompts.get(prompt_key, '')
            objectives = self.objectives_map.get(state, [])
            
            # Get state-specific acknowledgements
            acknowledgements = self._get_acknowledgements_for_state(state)
            
            # Get validation keywords from persona
            validation_keywords = self._get_validation_keywords(state)
            
            stages[state] = FlowStage(
                state=state,
                prompt=prompt,
                objectives=objectives,
                validation_keywords=validation_keywords,
                acknowledgements=acknowledgements,
                fallback_enabled=True,
                max_retries=3
            )
        
        return stages
    
    def _get_acknowledgements_for_state(self, state: ConversationState) -> Dict[str, str]:
        """Get SSML acknowledgements for a specific state"""
        acknowledgements = {}
        
        # Map states to acknowledgement keys
        state_ack_map = {
            ConversationState.OPENING: 'default',
            ConversationState.POST_SECURITY_ROLLOUT: 'security_rollout',
            ConversationState.WASTE_MANAGEMENT: 'waste_management',
            ConversationState.VISITOR_VENDOR_FLOW: 'visitor_flow',
            ConversationState.SECURITY_AWARENESS_TRAINING: 'security_training'
        }
        
        state_key = state_ack_map.get(state, 'default')
        
        # Build acknowledgements from SSML data
        if 'positive' in self.ssml_acknowledgements:
            acknowledgements['positive'] = self.ssml_acknowledgements['positive'].get(
                state_key, self.ssml_acknowledgements['positive'].get('default', '')
            )
        
        if 'negative' in self.ssml_acknowledgements:
            acknowledgements['negative'] = self.ssml_acknowledgements['negative'].get(
                state_key, self.ssml_acknowledgements['negative'].get('default', '')
            )
        
        if 'checking' in self.ssml_acknowledgements:
            acknowledgements['checking'] = self.ssml_acknowledgements['checking'].get(
                state_key, self.ssml_acknowledgements['checking'].get('default', '')
            )
        
        # Add state-specific acknowledgements
        if state == ConversationState.POST_SECURITY_ROLLOUT:
            acknowledgements['bottleneck_yes'] = self.ssml_acknowledgements.get('bottleneck_yes', {}).get('security_rollout', '')
            acknowledgements['bottleneck_no'] = self.ssml_acknowledgements.get('bottleneck_no', {}).get('security_rollout', '')
            acknowledgements['badge_issue'] = self.ssml_acknowledgements.get('badge_issue', {}).get('security_rollout', '')
        
        elif state == ConversationState.WASTE_MANAGEMENT:
            acknowledgements['friday_yes'] = self.ssml_acknowledgements.get('positive', {}).get('waste_management', '')
            acknowledgements['overflow'] = self.ssml_acknowledgements.get('overflow', {}).get('waste_management', '')
            acknowledgements['guard_match'] = self.ssml_acknowledgements.get('positive', {}).get('waste_management', '')
        
        elif state == ConversationState.VISITOR_VENDOR_FLOW:
            acknowledgements['smooth'] = self.ssml_acknowledgements.get('positive', {}).get('visitor_flow', '')
            acknowledgements['delays'] = self.ssml_acknowledgements.get('delays', {}).get('visitor_flow', '')
        
        elif state == ConversationState.SECURITY_AWARENESS_TRAINING:
            acknowledgements['training_yes'] = self.ssml_acknowledgements.get('positive', {}).get('security_training', '')
            acknowledgements['phishing_yes'] = self.ssml_acknowledgements.get('positive', {}).get('phishing_tests', '')
            acknowledgements['challenging'] = self.ssml_acknowledgements.get('positive', {}).get('phishing_feedback', '')
        
        return acknowledgements
    
    def _get_validation_keywords(self, state: ConversationState) -> List[str]:
        """Get validation keywords for a state"""
        keywords_map = {
            ConversationState.OPENING: ['yes', 'yeah', 'sure', 'okay', 'ok', 'fine', 'no', 'busy', 'later'],
            ConversationState.POST_SECURITY_ROLLOUT: ['badge', 'reader', 'bottleneck', 'shift', 'replacement', 'lost', 'day', 'process', 'slow'],
            ConversationState.WASTE_MANAGEMENT: ['friday', 'pickup', 'overflow', 'trash', 'shred', 'dumpster', 'guard', 'truck', 'delivery'],
            ConversationState.VISITOR_VENDOR_FLOW: ['vendor', 'visitor', 'checkin', 'digital', 'log', 'smooth', 'delay', 'janitor', 'supply'],
            ConversationState.SECURITY_AWARENESS_TRAINING: ['training', 'module', 'awareness', 'phishing', 'test', 'challenging', 'yes', 'no'],
            ConversationState.CLOSING: []
        }
        
        return keywords_map.get(state, [])
    
    def _define_core_flow(self) -> List[ConversationState]:
        """Define the core conversation flow"""
        return [
            ConversationState.POST_SECURITY_ROLLOUT,      # 1. Post-security rollout checks
            ConversationState.WASTE_MANAGEMENT,           # 2. Waste management system
            ConversationState.VISITOR_VENDOR_FLOW,        # 3. Visitor and vendor flow
            ConversationState.SECURITY_AWARENESS_TRAINING # 4. Security awareness training
        ]
    
    def _define_reserve_flow(self) -> List[ConversationState]:
        """Define the reserve flow for additional questions"""
        return []
    
    def _define_fallbacks(self) -> Dict[str, str]:
        """Define fallback responses from SSML prompts"""
        return self.ssml_fallbacks
    
    def handle_user_response(self, current_state: ConversationState, user_response: str) -> Tuple[str, ConversationState, Optional[str]]:
        """Process user response with natural conversation flow"""
        logger.debug(f"IncidentHandlingFlow.handle_user_response - state: {current_state}, input: '{user_response}'")
        
        # Handle initial greeting if no user response (conversation start)
        if not user_response or user_response.strip() == "":
            opening_prompt = self.get_prompt(ConversationState.OPENING)
            logger.debug(f"Returning opening prompt for empty input")
            return (opening_prompt, ConversationState.OPENING, "Conversation initiated")
        
        # Update conversation momentum based on progress
        self._update_conversation_momentum(current_state)
        
        # First check for verification questions
        verification_response = self.verification_handler.handle_verification(user_response)
        
        if verification_response:
            # Handle excessive verification attempts
            if self.verification_handler.is_excessive_verification():
                excessive_msg = self.verification_handler.get_excessive_verification_response()
                excessive_msg = f"<prosody pitch='-2%' rate='95%'>{excessive_msg}</prosody>"
                return (excessive_msg, current_state, "Excessive verification - offered callback")
            
            # Get verification type for follow-up
            verification_type = self.verification_handler.detect_verification_type(user_response)
            
            # Build response with natural transition if not needed
            if not verification_response.follow_up_needed:
                follow_up = self.verification_handler.get_verification_follow_up(verification_type)
                current_prompt = self.get_prompt(current_state)
                full_response = verification_response.message + " <break time='0.4s'/> " + follow_up + " <break time='0.3s'/> " + current_prompt
            else:
                full_response = verification_response.message
            
            return (full_response, current_state, verification_response.log_note)
        
        # Check for specific response patterns
        response_lower = user_response.lower()
        
        # Check for "I don't know" responses
        dont_know_patterns = [
            "i don't know", "i dont know", "don't know", "dont know",
            "no idea", "not sure", "i'm not sure", "im not sure",
            "i have no idea", "no clue", "i dunno", "dunno"
        ]
        
        if any(pattern in response_lower for pattern in dont_know_patterns):
            # Move to next item in checklist
            next_state = self.get_next_state(current_state)
            if next_state:
                dont_know_response = (
                    "<prosody rate='98%' pitch='-2%'>That's alright,</prosody> <break time='0.3s'/> "
                    "<prosody rate='105%'>let's continue with the checklist.</prosody> <break time='0.4s'/> "
                )
                next_prompt = self.get_prompt(next_state)
                return (dont_know_response + next_prompt, next_state, "User doesn't know - moving to next item")
        
        # Check for fallback scenarios
        scenario = self.fallback_handler.detect_scenario(user_response)
        
        if scenario:
            fallback_response = self.fallback_handler.get_response(scenario)
            
            # Handle different fallback actions
            if fallback_response.action == 'exit':
                closing_msg = f"<prosody pitch='-2%' rate='95%'>{fallback_response.message}</prosody>"
                return (closing_msg, ConversationState.CLOSING, fallback_response.log_note)
            
            elif fallback_response.action == 'continue':
                next_state = self.get_next_state(current_state)
                if next_state:
                    next_prompt = self.get_prompt(next_state)
                    return (fallback_response.message + " <break time='0.4s'/> " + next_prompt,
                           next_state, fallback_response.log_note)
        
        # Handle state-specific follow-ups
        follow_up_prompt = self._handle_checklist_followup(current_state, user_response)
        if follow_up_prompt:
            return (follow_up_prompt, current_state, "Follow-up question")
        
        # Handle OPENING state
        if current_state == ConversationState.OPENING:
            consent_words = ['yes', 'yeah', 'sure', 'okay', 'fine', 'go ahead', 'alright', 'sounds good']
            is_consent = any(word in response_lower for word in consent_words)
            
            if is_consent:
                logger.debug(f"Detected consent in OPENING state: '{user_response}'")
                next_state = self.core_flow[0] if self.core_flow else ConversationState.POST_SECURITY_ROLLOUT
                next_prompt = self.get_prompt(next_state)
                ack = "<prosody pitch='-2%' rate='102%'>Alright, let's get started.</prosody> <break time='0.3s'/>"
                return (f"{ack}{next_prompt}", next_state, "User consented - starting checklist")
            
            # If user greets back
            greeting_words = ['hello', 'hi', 'hey', 'good morning', 'good afternoon', 'good evening', 'speaking']
            is_greeting = any(word in response_lower for word in greeting_words)
            
            if is_greeting:
                logger.debug(f"Detected greeting in OPENING state: '{user_response}'")
                continuation = self.ssml_prompts.get('opening_continuation', '')
                return (continuation, ConversationState.OPENING, "Greeting acknowledged - presenting checklist")
            
            next_state = self.core_flow[0] if self.core_flow else ConversationState.POST_SECURITY_ROLLOUT
        else:
            next_state = self.get_next_state(current_state)
        
        if next_state:
            # Get contextual acknowledgement
            stage = self.get_stage(current_state)
            ack = ""
            
            if stage and stage.acknowledgements:
                # Handle state-specific acknowledgements
                if current_state == ConversationState.POST_SECURITY_ROLLOUT:
                    if 'bottleneck' in response_lower or 'slow' in response_lower:
                        ack = self.ssml_acknowledgements.get('positive', {}).get('bottleneck_noted', '')
                    elif 'badge' in response_lower and ('lost' in response_lower or 'replace' in response_lower):
                        ack = self.ssml_acknowledgements.get('positive', {}).get('badge_noted', '')
                    else:
                        ack = self.conversation_manager.get_contextual_acknowledgment(user_response)
                
                elif current_state == ConversationState.WASTE_MANAGEMENT:
                    if 'friday' in response_lower:
                        ack = self.ssml_acknowledgements.get('positive', {}).get('friday_noted', '')
                    elif 'overflow' in response_lower or 'problem' in response_lower:
                        ack = self.ssml_acknowledgements.get('positive', {}).get('overflow_noted', '')
                    else:
                        ack = self.conversation_manager.get_contextual_acknowledgment(user_response)
                
                elif current_state == ConversationState.VISITOR_VENDOR_FLOW:
                    if 'smooth' in response_lower or 'fine' in response_lower or 'good' in response_lower:
                        ack = self.ssml_acknowledgements.get('positive', {}).get('smooth_noted', '')
                    elif 'delay' in response_lower or 'slow' in response_lower:
                        ack = self.ssml_acknowledgements.get('positive', {}).get('delay_noted', '')
                    else:
                        ack = self.conversation_manager.get_contextual_acknowledgment(user_response)
                
                elif current_state == ConversationState.SECURITY_AWARENESS_TRAINING:
                    if any(word in response_lower for word in ['yes', 'yeah', 'taken', 'completed']):
                        ack = self.ssml_acknowledgements.get('positive', {}).get('training_noted', '')
                    elif 'phishing' in response_lower:
                        ack = self.ssml_acknowledgements.get('positive', {}).get('phishing_noted', '')
                    else:
                        ack = self.conversation_manager.get_contextual_acknowledgment(user_response)
                
                # Default acknowledgement logic if not handled above
                elif any(word in response_lower for word in ['yes', 'yeah', 'sure', 'okay', 'yep', 'correct', 'right']):
                    ack = stage.acknowledgements.get('positive', '')
                elif any(word in response_lower for word in ['no', 'nope', 'not', 'negative', "don't", "haven't"]):
                    ack = stage.acknowledgements.get('negative', '')
                else:
                    ack = self.conversation_manager.get_contextual_acknowledgment(user_response)
            
            # Get next prompt
            next_prompt = self.get_prompt(next_state)
            
            # Build complete response
            response_parts = []
            if ack:
                response_parts.append(ack)
                response_parts.append(" <break time='0.3s'/> ")
            response_parts.append(next_prompt)
            
            # Update state tracking
            self.previous_state = current_state
            
            final_response = ''.join(response_parts)
            logger.debug(f"Final response (first 200 chars): '{final_response[:200]}...'")
            
            return (final_response, next_state, None)
        
        # End of flow
        closing = self.get_prompt(ConversationState.CLOSING)
        closing = f"<prosody pitch='-2%' rate='98%'>{closing}</prosody>"
        return (closing, ConversationState.CLOSING, "Flow completed")
    
    def _handle_checklist_followup(self, current_state: ConversationState, user_response: str) -> Optional[str]:
        """Handle follow-up questions for checklist items based on response content"""
        response_lower = user_response.lower()
        
        # Don't ask the same follow-up twice for the same state
        if current_state in self.followup_asked:
            return None
        
        # Check for responses that warrant follow-ups
        if current_state == ConversationState.POST_SECURITY_ROLLOUT:
            # If they mention bottlenecks, ask about badge replacement
            if 'bottleneck' in response_lower or 'slow' in response_lower or 'problem' in response_lower:
                if 'badge_replacement' not in self.followup_asked:
                    self.followup_asked['badge_replacement'] = True
                    return self.ssml_prompts.get('badge_replacement_followup', 
                        "<prosody rate='98%'>I see.</prosody> <break time='0.3s'/> "
                        "And what about the badge replacement process? <break time='0.2s'/> "
                        "<prosody rate='95%'>Are lost badges still taking more than a day to re-issue?</prosody>")
        
        elif current_state == ConversationState.WASTE_MANAGEMENT:
            # If they mention Friday or pickup issues, ask about shredding
            if 'friday' in response_lower or 'pickup' in response_lower:
                if 'shredding' not in self.followup_asked:
                    self.followup_asked['shredding'] = True
                    return self.ssml_prompts.get('shredding_followup',
                        "<prosody rate='98%'>Got it.</prosody> <break time='0.3s'/> "
                        "<prosody rate='95%'>Have the shredding bins filled up faster, or is the new pick-up working fine?</prosody>")
            
            # If they mention shredding, ask about guard hours
            if 'shred' in response_lower:
                if 'guard_hours' not in self.followup_asked:
                    self.followup_asked['guard_hours'] = True
                    return self.ssml_prompts.get('guard_hours_followup',
                        "<prosody rate='98%'>Okay.</prosody> <break time='0.3s'/> "
                        "<prosody rate='95%'>Do the overnight security guard hours still match the truck deliveries, "
                        "or have you noticed any gaps?</prosody>")
        
        elif current_state == ConversationState.VISITOR_VENDOR_FLOW:
            # If they mention the digital log working well, ask about specific delays
            if 'smooth' in response_lower or 'fine' in response_lower or 'good' in response_lower:
                if 'delays' not in self.followup_asked:
                    self.followup_asked['delays'] = True
                    return self.ssml_prompts.get('vendor_delays_followup',
                        "<prosody rate='98%'>Good to hear.</prosody> <break time='0.3s'/> "
                        "<prosody rate='95%'>Are there any delays specifically for the janitorial crew or supply reps?</prosody>")
        
        elif current_state == ConversationState.SECURITY_AWARENESS_TRAINING:
            # If they've taken the training, ask about phishing tests
            if any(word in response_lower for word in ['yes', 'taken', 'completed', 'done']):
                if 'phishing' not in self.followup_asked:
                    self.followup_asked['phishing'] = True
                    return self.ssml_prompts.get('phishing_tests_followup',
                        "<prosody rate='98%'>Great!</prosody> <break time='0.3s'/> "
                        "We also want to see if we're protecting our stores from phishing. <break time='0.2s'/> "
                        "<prosody rate='95%'>Do you get phishing tests at work?</prosody>")
            
            # If they mention phishing tests, ask for feedback
            if 'phishing' in response_lower and 'yes' in response_lower:
                if 'phishing_feedback' not in self.followup_asked:
                    self.followup_asked['phishing_feedback'] = True
                    return self.ssml_prompts.get('phishing_feedback_followup',
                        "<prosody rate='98%'>Awesome.</prosody> <break time='0.3s'/> "
                        "<prosody rate='95%'>What do you think about the phishing tests? Are they challenging?</prosody>")
        
        return None
    
    def _update_conversation_momentum(self, current_state: ConversationState):
        """Update conversation urgency based on progress"""
        core_flow = self._define_core_flow()
        if current_state in core_flow:
            progress = core_flow.index(current_state) / len(core_flow)
            # Gradually increase urgency as we progress
            self.conversation_momentum = min(0.3 + (progress * 0.5), 0.8)
    
    def get_retry_prompt(self, current_state: ConversationState, retry_count: int) -> str:
        """Generate natural retry prompt based on retry count"""
        stage = self.get_stage(current_state)
        if not stage:
            return ""
        
        if retry_count == 1:
            # First retry - gentle clarification
            clarifications = [
                "<prosody pitch='-2%' rate='98%'>Sorry, I didn't catch that—</prosody> <break time='0.3s'/> ",
                "<prosody pitch='-2%'>Let me ask that again—</prosody> <break time='0.2s'/> ",
                "<prosody pitch='-2%'>Could you repeat that?</prosody> <break time='0.3s'/> "
            ]
            return clarifications[retry_count % len(clarifications)] + stage.prompt
        elif retry_count == 2:
            # Second retry - simplify
            return "<prosody rate='95%' pitch='-3%'>Let me rephrase—</prosody> <break time='0.3s'/> " + self.fallback_handler.get_simplified_prompt(stage.prompt)
        else:
            # Final retry - move on
            return "<prosody pitch='-2%' rate='98%'>Let's just move on to the next item—</prosody> <break time='0.3s'/> I'll make a note for follow-up."