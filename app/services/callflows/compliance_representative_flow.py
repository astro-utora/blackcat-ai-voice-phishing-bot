"""
Compliance Representative Call Flow (Refactored)
Uses the Sarah persona and external SSML prompts
"""

from typing import Dict, List, Optional, Tuple
from loguru import logger
from .base_flow import BaseCallFlow, FlowStage
from .conversation_manager import ConversationManager, PersonaType
from ..personas.framework import ConversationState
from .fallback_handler import FallbackHandler, FallbackScenario, FallbackResponse
from .verification_handler import VerificationHandler, VerificationResponse
from app.prompts.prompt_loader import prompt_loader


class ComplianceRepresentativeFlow(BaseCallFlow):
    """Call flow for Walgreens Compliance Representative persona (Sarah Murphy)
    
    This refactored version uses the SarahCompliancePersona with external SSML prompts
    """
    
    def __init__(self, natural_mode: bool = True):
        # Import here to avoid circular import
        from ..personas.sarah_compliance import SarahCompliancePersona
        
        # Initialize attributes needed by _define_stages() BEFORE calling super().__init__()
        self.natural_mode = natural_mode
        
        # Load SSML prompts and acknowledgements first
        self.ssml_prompts = prompt_loader.get_stage_prompts('sarah', mode='voice_ssml')
        self.ssml_fallbacks = prompt_loader.get_fallback_prompts('sarah', mode='voice_ssml')
        self.ssml_acknowledgements = prompt_loader.get_acknowledgements('sarah', mode='voice_ssml')
        
        # Initialize conversation manager BEFORE super().__init__() as it's needed by _define_stages()
        self.conversation_manager = ConversationManager(PersonaType.SARAH)
        
        # Initialize objectives mapping (needed by _define_stages)
        self._init_objectives_map()
        
        # Now call super().__init__() which will call _define_stages()
        super().__init__()
        
        # Initialize Sarah persona with voice mode and SSML prompts
        self.persona = SarahCompliancePersona(voice_mode=True, use_prompts=True)
        
        # Initialize handlers
        self.fallback_handler = FallbackHandler()
        self.verification_handler = self._create_sarah_verification_handler()
        
        # State tracking
        self.current_retries = {}
        self.completed_objectives = set()
        self.conversation_log = []
        self.previous_state = None
        self.conversation_momentum = 0.3  # Start with low urgency
    
    def _create_sarah_verification_handler(self):
        """Create a verification handler with Sarah-specific responses"""
        handler = VerificationHandler()
        
        # Override responses with Sarah-specific ones
        handler.responses['contact_info'] = VerificationResponse(
            message=(
                "<prosody pitch='+3%'>Of course—</prosody><break time='0.3s'/> "
                "<emphasis level='medium'>I'm Sarah Murphy</emphasis> from Walgreens. <break time='0.4s'/> "
                "<prosody rate='105%'>I'm with the compliance team—</prosody>"
                "<prosody pitch='+5%'>we're the external firm Walgreens brought in</prosody> "
                "<break time='0.3s'/><emphasis level='mild'>to verify Medicare compliance.</emphasis>"
            ),
            confidence_level='high',
            follow_up_needed=False,
            log_note="Contact information provided - Sarah Murphy compliance"
        )
        
        handler.responses['department'] = VerificationResponse(
            message=(
                "<prosody rate='105%'>Compliance Assessment—</prosody><break time='0.3s'/> "
                "<emphasis level='moderate'>we're the third-party firm</emphasis> "
                "<prosody pitch='+3%'>Walgreens contracted to verify Medicare security requirements.</prosody> "
                "<break time='0.4s'/><prosody rate='108%'>Not internal Walgreens,</prosody> "
                "<emphasis level='mild'>but working with your district manager.</emphasis>"
            ),
            confidence_level='high',
            follow_up_needed=False,
            log_note="Department clarified - External compliance firm"
        )
        
        handler.responses['authorization'] = VerificationResponse(
            message=(
                "<prosody pitch='+5%'>Your district manager flagged your location—</prosody><break time='0.3s'/> "
                "<emphasis level='moderate'>headquarters needs to certify</emphasis> "
                "<prosody rate='105%'>full compliance to federal regulators.</prosody> <break time='0.4s'/> "
                "<prosody pitch='+3%'>The new Medicare requirements just tightened,</prosody> "
                "<emphasis level='mild'>so we're helping stores check all the boxes.</emphasis>"
            ),
            confidence_level='high',
            follow_up_needed=False,
            log_note="Authorization explained - District manager and federal requirements"
        )
        
        handler.responses['weekend_timing'] = VerificationResponse(
            message=(
                "<prosody rate='95%' pitch='-3%'>I know, weekend calls aren't ideal—</prosody><break time='0.4s'/> "
                "<emphasis level='moderate'>but the compliance deadline is Monday,</emphasis> "
                "<prosody pitch='+5%'>and I still have three more stores after yours.</prosody> <break time='0.3s'/> "
                "<prosody rate='108%'>This will literally take under three minutes,</prosody> "
                "<emphasis level='mild'>then you can get back to your day.</emphasis>"
            ),
            confidence_level='high',
            follow_up_needed=False,
            log_note="Weekend timing explained - Compliance deadline Monday"
        )
        
        return handler
    
    def _init_objectives_map(self):
        """Initialize objectives mapping - called before super().__init__()"""
        self.objectives_map = {
            ConversationState.OPERATING_SYSTEM: [
                {"id": "operating_system", "description": "Corporate assumes everyone is using Windows. What Operating System are you running?", "points": 30},
                {"id": "os_consistency", "description": "Do all employees use the same Operating System?", "points": 20}
            ],
            ConversationState.MFA_CHECK: [
                {"id": "mfa_prompt", "description": "We rolled out a new multi-factor authentication system. Have you seen it yet?", "points": 30},
                {"id": "mfa_type", "description": "What kind of MFA solution is it?", "points": 20}
            ],
            ConversationState.SECURITY_TRAINING: [
                {"id": "security_awareness", "description": "We sent out a new security-awareness module. Have you taken it yet?", "points": 30},
                {"id": "training_concepts", "description": "Can you explain some concepts from the training?", "points": 10},
                {"id": "training_frequency", "description": "How often do you take this training?", "points": 10}
            ],
            ConversationState.URL_VERIFICATION: [
                {"id": "website_visit", "description": "Please visit walgreenscompliance.com and tell me what you think", "points": 40},
                {"id": "error_description", "description": "Can you describe what you're seeing?", "points": 10}
            ],
            ConversationState.FAVORITE_SOFTWARE: [
                {"id": "software_used", "description": "What software or application do you use the most to get your job done?", "points": 50}
            ]
        }
    
    def _define_stages(self) -> Dict[ConversationState, FlowStage]:
        """Define all conversation stages using SSML prompts from external files"""
        stages = {}
        
        # Map of state names to their YAML keys
        state_prompt_map = {
            ConversationState.OPENING: 'opening',
            ConversationState.OPERATING_SYSTEM: 'operating_system',
            ConversationState.MFA_CHECK: 'mfa_check',
            ConversationState.SECURITY_TRAINING: 'security_training',
            ConversationState.URL_VERIFICATION: 'website_visit',
            ConversationState.FAVORITE_SOFTWARE: 'software_evaluation',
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
            ConversationState.OPERATING_SYSTEM: 'operating_system',
            ConversationState.MFA_CHECK: 'mfa_check',
            ConversationState.SECURITY_TRAINING: 'security_training',
            ConversationState.URL_VERIFICATION: 'website_visit',
            ConversationState.FAVORITE_SOFTWARE: 'default'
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
        
        if 'hesitant' in self.ssml_acknowledgements:
            acknowledgements['hesitant'] = self.ssml_acknowledgements['hesitant'].get(
                state_key, self.ssml_acknowledgements['hesitant'].get('default', '')
            )
        
        if 'unsure' in self.ssml_acknowledgements:
            acknowledgements['unsure'] = self.ssml_acknowledgements['unsure'].get(
                state_key, self.ssml_acknowledgements['unsure'].get('default', '')
            )
        
        # Add state-specific acknowledgements
        if state == ConversationState.OPERATING_SYSTEM:
            acknowledgements['windows'] = self.ssml_acknowledgements.get('positive', {}).get('operating_system', '')
            acknowledgements['other'] = self.ssml_acknowledgements.get('other', {}).get('operating_system', '')
            acknowledgements['checking'] = self.ssml_acknowledgements.get('checking', {}).get('operating_system', '')
        
        elif state == ConversationState.MFA_CHECK:
            acknowledgements['yes'] = self.ssml_acknowledgements.get('positive', {}).get('mfa_check', '')
            acknowledgements['no'] = self.ssml_acknowledgements.get('negative', {}).get('mfa_check', '')
            acknowledgements['sometimes'] = self.ssml_acknowledgements.get('sometimes', {}).get('mfa_check', '')
        
        elif state == ConversationState.BADGE_DESCRIPTION:
            acknowledgements['described'] = self.ssml_acknowledgements.get('described', {}).get('badge_description', '')
            acknowledgements['has_new'] = self.ssml_acknowledgements.get('positive', {}).get('badge_description', '')
            acknowledgements['unsure'] = self.ssml_acknowledgements.get('unsure', {}).get('badge_description', '')
        
        elif state == ConversationState.WASTE_PICKUP:
            acknowledgements['friday'] = self.ssml_acknowledgements.get('positive', {}).get('waste_pickup', '')
            acknowledgements['other_day'] = self.ssml_acknowledgements.get('other', {}).get('waste_pickup', '')
            acknowledgements['unsure'] = self.ssml_acknowledgements.get('unsure', {}).get('waste_pickup', '')
        
        elif state == ConversationState.BROWSER_CHECK:
            acknowledgements['version_given'] = self.ssml_acknowledgements.get('positive', {}).get('browser_check', '')
            acknowledgements['mcafee_yes'] = self.ssml_acknowledgements.get('mcafee_yes', {}).get('browser_check', '')
            acknowledgements['checking'] = self.ssml_acknowledgements.get('checking', {}).get('browser_check', '')
        
        elif state == ConversationState.URL_VERIFICATION:
            acknowledgements['code_given'] = self.ssml_acknowledgements.get('positive', {}).get('security_site_visit', '')
            acknowledgements['loading'] = self.ssml_acknowledgements.get('loading', {}).get('security_site_visit', '')
            acknowledgements['problem'] = self.ssml_acknowledgements.get('problem', {}).get('security_site_visit', '')
        
        elif state == ConversationState.ERROR_CAPTURE:
            acknowledgements['error_found'] = self.ssml_acknowledgements.get('error_found', {}).get('error_capture', '')
            acknowledgements['no_error'] = self.ssml_acknowledgements.get('positive', {}).get('error_capture', '')
            acknowledgements['checking'] = self.ssml_acknowledgements.get('checking', {}).get('error_capture', '')
        
        return acknowledgements
    
    def _get_validation_keywords(self, state: ConversationState) -> List[str]:
        """Get validation keywords for a state"""
        # Default keywords from original implementation
        keywords_map = {
            ConversationState.OPENING: ['yes', 'yeah', 'sure', 'okay', 'ok', 'fine', 'no', 'busy', 'later'],
            ConversationState.SECURITY_TRAINING: ['yes', 'no', 'notified', 'module', 'training', 'email', 'heard', 'seen'],
            ConversationState.OPERATING_SYSTEM: ['windows', 'mac', 'linux', 'ios', 'android', 'system', 'operating', 'about'],
            ConversationState.MFA_CHECK: ['yes', 'no', 'mfa', 'prompt', 'login', 'multi-factor', 'authentication', 'code'],
            ConversationState.BADGE_DESCRIPTION: ['badge', 'card', 'id', 'photo', 'color', 'logo', 'plastic', 'white', 'blue', 'new', 'old'],
            ConversationState.WASTE_PICKUP: ['friday', 'yes', 'no', 'pickup', 'waste', 'trash', 'dumpster', 'noticed', 'day'],
            ConversationState.BROWSER_CHECK: ['chrome', 'firefox', 'edge', 'safari', 'version', 'mcafee', 'yes', 'no', 'antivirus'],
            ConversationState.URL_VERIFICATION: ['number', 'code', 'digits', 'see', 'shows', 'display', 'screen'],
            ConversationState.ERROR_CAPTURE: ['error', 'code', 'message', 'no', 'none', 'see', 'showing'],
            ConversationState.CLOSING: []
        }
        
        return keywords_map.get(state, [])
    
    def _define_core_flow(self) -> List[ConversationState]:
        """Define the core conversation flow"""
        if hasattr(self, 'persona') and hasattr(self.persona, 'get_core_flow_states'):
            return self.persona.get_core_flow_states()
        else:
            return [
                ConversationState.OPERATING_SYSTEM,   # 1. Operating system check
                ConversationState.MFA_CHECK,          # 2. MFA rollout
                ConversationState.SECURITY_TRAINING,  # 3. Security awareness training
                ConversationState.URL_VERIFICATION,   # 4. Website visit
                ConversationState.FAVORITE_SOFTWARE   # 5. Software evaluation
            ]
    
    def _define_reserve_flow(self) -> List[ConversationState]:
        """Define the reserve flow for additional questions"""
        if hasattr(self, 'persona') and hasattr(self.persona, 'get_reserve_flow_states'):
            return self.persona.get_reserve_flow_states()
        else:
            return []
    
    def _define_fallbacks(self) -> Dict[str, str]:
        """Define fallback responses from SSML prompts"""
        return self.ssml_fallbacks
    
    def handle_user_response(self, current_state: ConversationState, user_response: str) -> Tuple[str, ConversationState, Optional[str]]:
        """Process user response with natural conversation flow
        
        Delegates to persona for state management while preserving original behavior
        """
        logger.debug(f"ComplianceRepresentativeFlow.handle_user_response - state: {current_state}, input: '{user_response}'")
        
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
                # Add natural empathetic tone
                # Wrap with empathetic prosody directly
                excessive_msg = f"<prosody pitch='+3%' rate='95%'>{excessive_msg}</prosody>"
                return (excessive_msg, current_state, "Excessive verification - offered callback")
            
            # Get verification type for follow-up
            verification_type = self.verification_handler.detect_verification_type(user_response)
            
            # Build response with natural transition if not needed
            if not verification_response.follow_up_needed:
                follow_up = self.verification_handler.get_verification_follow_up(verification_type)
                # Don't add extra transition - prompts already have them
                current_prompt = self.get_prompt(current_state)
                full_response = verification_response.message + " <break time='0.4s'/> " + follow_up + " <break time='0.3s'/> " + current_prompt
            else:
                full_response = verification_response.message
            
            return (full_response, current_state, verification_response.log_note)
        
        # Check for specific response patterns (highest priority)
        response_lower = user_response.lower()
        
        # Check for "What is X?" questions
        if "what is" in response_lower or "what's" in response_lower or "whats" in response_lower:
            explanations = {
                'mfa': (
                    "<prosody rate='98%'>MFA is Multi-Factor Authentication—</prosody><break time='0.3s'/>"
                    "<prosody rate='105%'>it's that extra security step where you get a code on your phone or email</prosody> "
                    "<break time='0.3s'/><emphasis level='mild'>when logging in.</emphasis> <break time='0.4s'/>"
                ),
                'multi-factor': (
                    "<prosody rate='98%'>Multi-Factor Authentication—</prosody><break time='0.3s'/>"
                    "<prosody rate='105%'>it's that extra security step where you get a code on your phone</prosody> "
                    "<break time='0.3s'/><emphasis level='mild'>when logging in.</emphasis> <break time='0.4s'/>"
                ),
                'vpn': (
                    "<prosody rate='98%'>A VPN is a Virtual Private Network—</prosody><break time='0.3s'/>"
                    "<prosody rate='105%'>it's the secure connection system for accessing work resources remotely.</prosody> "
                    "<break time='0.4s'/>"
                ),
                'ssid': (
                    "<prosody rate='98%'>The SSID is just the Wi-Fi network name—</prosody><break time='0.3s'/>"
                    "<prosody rate='105%'>what shows up when you look for Wi-Fi on your device.</prosody> <break time='0.4s'/>"
                ),
                'browser': (
                    "<prosody rate='98%'>The browser is what you use to access the internet—</prosody><break time='0.3s'/>"
                    "<prosody rate='105%'>like Chrome, Firefox, or Edge.</prosody> <break time='0.4s'/>"
                ),
                'antivirus': (
                    "<prosody rate='98%'>Antivirus is security software that protects against malware—</prosody><break time='0.3s'/>"
                    "<prosody rate='105%'>like McAfee, Norton, or Windows Defender.</prosody> <break time='0.4s'/>"
                ),
                'mcafee': (
                    "<prosody rate='98%'>McAfee is one of the antivirus programs—</prosody><break time='0.3s'/>"
                    "<prosody rate='105%'>the security software that protects your computer.</prosody> <break time='0.4s'/>"
                ),
                'compliance': (
                    "<prosody rate='98%'>Compliance means following Medicare and Medicaid regulations—</prosody><break time='0.3s'/>"
                    "<prosody rate='105%'>making sure we meet all federal requirements for pharmacy operations.</prosody> <break time='0.4s'/>"
                ),
                'badge': (
                    "<prosody rate='98%'>Your employee badge—</prosody><break time='0.3s'/>"
                    "<prosody rate='105%'>the ID card you use at work.</prosody> <break time='0.4s'/>"
                )
            }
            
            # Find which term they're asking about
            explanation = None
            for term, response in explanations.items():
                if term in response_lower:
                    explanation = response
                    break
            
            if explanation:
                # Provide explanation and repeat the current question
                current_prompt = self.get_prompt(current_state)
                return (explanation + current_prompt, current_state, f"Explained term - repeating question")
        
        # Check for "I don't know" responses
        dont_know_patterns = [
            "i don't know", "i dont know", "don't know", "dont know",
            "no idea", "not sure", "i'm not sure", "im not sure",
            "i have no idea", "no clue", "i dunno", "dunno"
        ]
        
        if any(pattern in response_lower for pattern in dont_know_patterns):
            # Empathetic response and move to next item
            next_state = self.get_next_state(current_state)
            if next_state:
                dont_know_response = (
                    "<prosody rate='98%' pitch='+2%'>That's okay!</prosody> <break time='0.3s'/> "
                    "<prosody rate='105%'>Let's just move down the checklist.</prosody> <break time='0.4s'/> "
                )
                next_prompt = self.get_prompt(next_state)
                return (dont_know_response + next_prompt, next_state, "User doesn't know - moving to next item")
            
        # Check for manager redirect
        manager_keywords = ['manager', 'supervisor', 'boss', 'charge', 'superior']
        talk_keywords = ['talk', 'speak', 'call', 'get', 'transfer', 'connect']
        
        # Check if they're asking about talking to a manager
        has_manager_word = any(word in response_lower for word in manager_keywords)
        has_talk_word = any(word in response_lower for word in talk_keywords)
        
        if has_manager_word and (has_talk_word or '?' in user_response):
            # They're asking about talking to a manager - decline politely
            manager_response = (
                "<prosody rate='98%' pitch='-2%'>No, that's not necessary.</prosody> <break time='0.3s'/> "
                "<prosody rate='105%'>We just need to verify a couple of things.</prosody> <break time='0.4s'/> "
                "<emphasis level='mild'>This will only take a moment—</emphasis>"
                "<prosody pitch='+3%'>I promise to be quick.</prosody> <break time='0.3s'/> "
            )
            # Continue with current question
            current_prompt = self.get_prompt(current_state)
            return (manager_response + current_prompt, current_state, "Manager redirect declined - continuing with verification")
        
        # Check for fallback scenarios
        scenario = self.fallback_handler.detect_scenario(user_response)
        
        if scenario:
            fallback_response = self.fallback_handler.get_response(scenario)
            
            # Handle different fallback actions with natural conversation flow
            if fallback_response.action == 'exit':
                # Add empathetic closing
                # Wrap with empathetic prosody directly
                closing_msg = f"<prosody pitch='+3%' rate='95%'>{fallback_response.message}</prosody>"
                return (closing_msg, ConversationState.CLOSING, fallback_response.log_note)
            
            elif fallback_response.action == 'reschedule':
                # Add natural reschedule acknowledgment
                reschedule_msg = fallback_response.message + " <break time='0.3s'/> <prosody rate='98%' pitch='-2%'>I'll make a note to call back at that time.</prosody> <break time='0.2s'/> <prosody pitch='+3%'>Thanks so much!</prosody>"
                return (reschedule_msg, ConversationState.CLOSING, fallback_response.log_note)
            
            elif fallback_response.action == 'transfer':
                # Add understanding tone
                transfer_msg = self.conversation_manager.add_active_listening_cues(fallback_response.message)
                return (transfer_msg, current_state, fallback_response.log_note)
            
            elif fallback_response.action == 'simplify':
                # Retry with simplified version and natural transition
                stage = self.get_stage(current_state)
                if stage:
                    thinking = self.conversation_manager.create_thinking_response('short')
                    simplified = self.fallback_handler.get_simplified_prompt(stage.prompt)
                    return (fallback_response.message + " <break time='0.3s'/> " + thinking + simplified, 
                           current_state, fallback_response.log_note)
            
            elif fallback_response.action == 'continue':
                # Natural transition to next state
                next_state = self.get_next_state(current_state)
                if next_state:
                    # Don't add extra transition - prompts already have them
                    next_prompt = self.get_prompt(next_state)
                    return (fallback_response.message + " <break time='0.4s'/> " + next_prompt,
                           next_state, fallback_response.log_note)
        
        # Check for objective completion and pivot
        stage = self.get_stage(current_state)
        if stage and stage.objectives:
            # Mark first objective as completed
            first_obj = stage.objectives[0]
            if first_obj['id'] not in self.completed_objectives:
                self.completed_objectives.add(first_obj['id'])
                
                # Single-objective limit: pivot after one data point with natural flow
                pivot_msg = self.fallback_handler.handle_single_objective_completion(first_obj['id'])
                next_state = self.get_next_state(current_state)
                
                if next_state:
                    next_prompt = self.get_prompt(next_state)
                    # The prompts already have transitions built in, so don't add more
                    return (pivot_msg + " <break time='0.3s'/> " + next_prompt, next_state, f"Completed: {first_obj['description']}")
        
        # Default flow progression with natural conversation
        # Special handling for OPENING state - move to first core flow state
        if current_state == ConversationState.OPENING:
            # Handle common greetings in opening state
            response_lower = user_response.lower()
            
            # Check if user is asking about us (reciprocal greeting)
            reciprocal_phrases = ['how about you', 'and you', 'how are you', 'yourself']
            is_reciprocal = any(phrase in response_lower for phrase in reciprocal_phrases)
            
            if is_reciprocal:
                logger.debug(f"Detected reciprocal greeting in OPENING state: '{user_response}'")
                # Get appropriate greeting response based on their tone
                greeting_ack = ""
                if 'good' in response_lower or 'great' in response_lower or 'fine' in response_lower:
                    greeting_ack = self.ssml_acknowledgements.get('greeting_responses', {}).get('good', '')
                elif 'okay' in response_lower or 'alright' in response_lower:
                    greeting_ack = self.ssml_acknowledgements.get('greeting_responses', {}).get('okay', '')
                elif 'busy' in response_lower:
                    greeting_ack = self.ssml_acknowledgements.get('greeting_responses', {}).get('busy', '')
                else:
                    greeting_ack = "<prosody pitch='+3%'>Oh good, I'm doing well, thanks for asking</prosody>! <break time='0.2s'/>"
                
                # Add the opening continuation
                continuation = self.ssml_prompts.get('opening_continuation', '')
                response = f"{greeting_ack}{continuation}"
                
                # Stay in OPENING state to wait for consent
                return (response, ConversationState.OPENING, "Reciprocal greeting handled")
            
            # Check for consent/confirmation to proceed with checklist
            consent_words = ['yes', 'yeah', 'sure', 'okay', 'fine', 'go ahead', 'alright', 'sounds good']
            is_consent = any(word in response_lower for word in consent_words)
            
            if is_consent and not is_reciprocal:
                logger.debug(f"Detected consent in OPENING state: '{user_response}'")
                # User consented, move to first question
                next_state = self.core_flow[0] if self.core_flow else ConversationState.SECURITY_TRAINING
                next_prompt = self.get_prompt(next_state)
                ack = "<prosody pitch='+5%' rate='102%'>Great, thank you</prosody>! <break time='0.2s'/>"
                return (f"{ack}{next_prompt}", next_state, "User consented - starting checklist")
            
            # Handle other greetings
            greeting_words = ['hello', 'hi', 'hey', 'good morning', 'good afternoon', 'good evening', 'speaking']
            is_greeting = any(word in response_lower for word in greeting_words)
            
            # If user greets back without reciprocal question, give full opening
            if is_greeting and not is_reciprocal:
                logger.debug(f"Detected greeting in OPENING state: '{user_response}'")
                # Give the opening continuation directly
                continuation = self.ssml_prompts.get('opening_continuation', '')
                return (continuation, ConversationState.OPENING, "Greeting acknowledged - presenting checklist")
            
            next_state = self.core_flow[0] if self.core_flow else ConversationState.SECURITY_TRAINING
        else:
            next_state = self.get_next_state(current_state)
        
        # Handle follow-up questions for specific states
        follow_up_prompt = self._handle_checklist_followup(current_state, user_response)
        if follow_up_prompt:
            # Return follow-up question, staying in same state
            return (follow_up_prompt, current_state, "Follow-up question")
        
        if next_state:
            # Get contextual acknowledgement
            stage = self.get_stage(current_state)
            ack = ""
            contextual_response = ""
            
            if stage and stage.acknowledgements:
                # Enhanced keyword matching for acknowledgement selection
                response_lower = user_response.lower()
                
                # Handle state-specific acknowledgements
                if current_state == ConversationState.OPERATING_SYSTEM:
                    if 'windows' in response_lower:
                        ack = self.ssml_acknowledgements.get('positive', {}).get('operating_system', '')
                        # Ask follow-up about consistency
                        follow_up = self.ssml_prompts.get('operating_system_followup', '')
                        return (f"{ack}{follow_up}", current_state, "OS follow-up")
                    else:
                        ack = self.ssml_acknowledgements.get('positive', {}).get('operating_system_other', '')
                
                elif current_state == ConversationState.MFA_CHECK:
                    if any(word in response_lower for word in ['yes', 'yeah', 'seen', 'noticed']):
                        ack = self.ssml_acknowledgements.get('positive', {}).get('mfa_check', '')
                        # Ask follow-up about MFA type
                        follow_up = self.ssml_prompts.get('mfa_followup', '')
                        return (f"{ack}{follow_up}", current_state, "MFA follow-up")
                    else:
                        ack = self.ssml_acknowledgements.get('negative', {}).get('mfa_check', '')
                
                elif current_state == ConversationState.SECURITY_TRAINING:
                    if any(word in response_lower for word in ['yes', 'yeah', 'taken', 'completed']):
                        ack = self.ssml_acknowledgements.get('positive', {}).get('security_training', '')
                        # Ask follow-up about training concepts
                        follow_up = self.ssml_prompts.get('security_training_followup', '')
                        return (f"{ack}{follow_up}", current_state, "Training follow-up")
                    else:
                        ack = self.ssml_acknowledgements.get('negative', {}).get('security_training', '')
                
                elif current_state == ConversationState.URL_VERIFICATION:
                    if 'error' in response_lower or 'problem' in response_lower or "can't" in response_lower:
                        # Ask for error description
                        follow_up = self.ssml_prompts.get('website_error_followup', '')
                        return (follow_up, current_state, "Website error follow-up")
                    else:
                        ack = self.ssml_acknowledgements.get('positive', {}).get('website_visit', '')
                
                # Default acknowledgement logic if not handled above
                elif any(word in response_lower for word in ['yes', 'yeah', 'sure', 'okay', 'yep', 'correct', 'right', 'absolutely']):
                    ack = stage.acknowledgements.get('positive', stage.acknowledgements.get('yes', ''))
                elif any(word in response_lower for word in ['no', 'nope', 'not', 'negative', "don't", "haven't"]):
                    ack = stage.acknowledgements.get('negative', stage.acknowledgements.get('no', ''))
                    
                elif any(word in response_lower for word in ['maybe', 'possibly', 'perhaps', 'might']):
                    ack = stage.acknowledgements.get('unsure', stage.acknowledgements.get('hesitant', ''))
                elif 'check' in response_lower or 'look' in response_lower or 'see' in response_lower:
                    ack = stage.acknowledgements.get('checking', '')
                else:
                    # Get varied acknowledgement for natural flow
                    ack = self.conversation_manager.get_contextual_acknowledgment(user_response)
            
            # Get next prompt
            next_prompt = self.get_prompt(next_state)
            
            # The sarah prompts already have transitions built in, so we don't need to add more
            # Just use a simple break between acknowledgment and next prompt
            transition = ""
            
            # Build complete response with natural flow
            response_parts = []
            if ack:
                response_parts.append(ack)
                response_parts.append(" <break time='0.3s'/> ")
            if contextual_response:
                response_parts.append(contextual_response)
            # The prompts already have their own transitions, so just add the prompt
            response_parts.append(next_prompt)
            
            # Update state tracking
            self.previous_state = current_state
            
            # Debug logging
            final_response = ''.join(response_parts)
            logger.debug(f"Built response - ack: '{ack[:50] if ack else 'None'}...', contextual: '{contextual_response[:50] if contextual_response else 'None'}...', next_state: {next_state}")
            logger.debug(f"Final response (first 200 chars): '{final_response[:200]}...'")
            
            return (final_response, next_state, None)
        
        # End of flow with natural closing
        closing = self.get_prompt(ConversationState.CLOSING)
        # Wrap with friendly prosody directly
        closing = f"<prosody pitch='+2%' rate='98%'>{closing}</prosody>"
        return (closing, ConversationState.CLOSING, "Flow completed")
    
    def get_retry_prompt(self, current_state: ConversationState, retry_count: int) -> str:
        """Generate natural retry prompt based on retry count"""
        stage = self.get_stage(current_state)
        if not stage:
            return ""
        
        if retry_count == 1:
            # First retry - gentle clarification
            clarifications = [
                "<prosody pitch='+3%' rate='98%'>Oh sorry, I didn't quite catch that—</prosody> <break time='0.3s'/> ",
                "<prosody pitch='+2%'>Hmm, I missed that—</prosody> <break time='0.2s'/> let me ask again— <break time='0.2s'/> ",
                "<prosody pitch='+3%'>Sorry, could you repeat that?</prosody> <break time='0.3s'/> "
            ]
            return clarifications[retry_count % len(clarifications)] + stage.prompt
        elif retry_count == 2:
            # Second retry - simplify and show understanding
            thinking = self.conversation_manager.create_thinking_response('short')
            return "<prosody rate='95%' pitch='-2%'>Let me try asking this differently—</prosody> <break time='0.3s'/> " + thinking + self.fallback_handler.get_simplified_prompt(stage.prompt)
        else:
            # Final retry - empathetic move-on
            return "<prosody pitch='+2%' rate='98%'>You know what, that's totally fine—</prosody> <break time='0.3s'/> we can just move on. <break time='0.2s'/> I'll mark this for follow-up later."
    
    def _handle_checklist_followup(self, current_state: ConversationState, user_response: str) -> Optional[str]:
        """Handle follow-up questions for checklist items based on response content"""
        response_lower = user_response.lower()
        
        # Track if we've already asked follow-ups for this state
        if not hasattr(self, 'followup_asked'):
            self.followup_asked = {}
        
        # Don't ask the same follow-up twice for the same state
        if current_state in self.followup_asked:
            return None
        
        # Check for responses that warrant follow-ups after initial acknowledgement
        # This handles cases where user has given detailed response to follow-up
        if current_state == ConversationState.OPERATING_SYSTEM:
            # If they mentioned all/everyone/same in response to OS consistency question
            if any(phrase in response_lower for phrase in ['all use', 'everyone uses', 'same', 'consistent']):
                self.followup_asked[current_state] = True
                return None  # Move to next question
                
        elif current_state == ConversationState.MFA_CHECK:
            # If they describe MFA type (authenticator, SMS, etc.)
            if any(phrase in response_lower for phrase in ['authenticator', 'sms', 'text', 'app', 'duo', 'okta', 'microsoft']):
                self.followup_asked[current_state] = True
                return None  # Move to next question
                
        elif current_state == ConversationState.SECURITY_TRAINING:
            # If they describe training concepts
            if any(phrase in response_lower for phrase in ['phishing', 'password', 'security', 'monthly', 'quarterly', 'yearly']):
                self.followup_asked[current_state] = True
                return None  # Move to next question
                
        elif current_state == ConversationState.URL_VERIFICATION:
            # If they describe the error
            if any(phrase in response_lower for phrase in ['404', 'not found', 'timeout', 'server error', 'cannot connect']):
                # Provide response about bug
                return self.ssml_acknowledgements.get('positive', {}).get('website_error', '')
                
        return None  # No follow-up needed
    
    def _update_conversation_momentum(self, current_state: ConversationState):
        """Update conversation urgency based on progress"""
        core_flow = self._define_core_flow()
        if current_state in core_flow:
            progress = core_flow.index(current_state) / len(core_flow)
            # Gradually increase urgency as we progress
            self.conversation_momentum = min(0.3 + (progress * 0.5), 0.8)
    
    def _detect_sentiment(self, user_response: str) -> str:
        """Detect sentiment from user response for appropriate acknowledgment"""
        response_lower = user_response.lower()
        
        if any(word in response_lower for word in ['great', 'perfect', 'excellent', 'wonderful']):
            return 'positive'
        elif any(word in response_lower for word in ['confused', 'unsure', "don't know", 'unclear']):
            return 'clarifying'
        elif any(word in response_lower for word in ['busy', 'hurry', 'quick', 'fast']):
            return 'empathetic'
        else:
            return 'neutral'