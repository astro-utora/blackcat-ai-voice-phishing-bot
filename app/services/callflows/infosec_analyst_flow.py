"""
InfoSec Analyst Call Flow
Uses the Marta persona for identity and access management compliance checks
"""

from typing import Dict, List, Optional, Tuple
from loguru import logger
from .base_flow import BaseCallFlow, FlowStage
from .conversation_manager import ConversationManager, PersonaType
from ..personas.framework import ConversationState
from .fallback_handler import FallbackHandler, FallbackScenario, FallbackResponse
from .verification_handler import VerificationHandler, VerificationResponse
from app.prompts.prompt_loader import prompt_loader


class InfoSecAnalystFlow(BaseCallFlow):
    """Call flow for Walgreens InfoSec Analyst persona (Marta)
    
    This flow handles identity and access management compliance verification
    for quarterly security meetings
    """
    
    def __init__(self, natural_mode: bool = True):
        # Import here to avoid circular import
        from ..personas.marta_infosec import MartaInfoSecPersona
        
        # Initialize attributes needed by _define_stages() BEFORE calling super().__init__()
        self.natural_mode = natural_mode
        
        # Load SSML prompts and acknowledgements first
        self.ssml_prompts = prompt_loader.get_stage_prompts('marta', mode='voice_ssml')
        self.ssml_fallbacks = prompt_loader.get_fallback_prompts('marta', mode='voice_ssml')
        self.ssml_acknowledgements = prompt_loader.get_acknowledgements('marta', mode='voice_ssml')
        
        # Initialize conversation manager BEFORE super().__init__() as it's needed by _define_stages()
        self.conversation_manager = ConversationManager(PersonaType.MARTA)
        
        # Initialize objectives mapping (needed by _define_stages)
        self._init_objectives_map()
        
        # Now call super().__init__() which will call _define_stages()
        super().__init__()
        
        # Initialize Marta persona with voice mode and SSML prompts
        self.persona = MartaInfoSecPersona(voice_mode=True, use_prompts=True)
        
        # Initialize handlers
        self.fallback_handler = FallbackHandler()
        self.verification_handler = self._create_marta_verification_handler()
        
        # State tracking
        self.current_retries = {}
        self.completed_objectives = set()
        self.conversation_log = []
        self.previous_state = None
        self.conversation_momentum = 0.3  # Start with low urgency
    
    def _create_marta_verification_handler(self):
        """Create a verification handler with Marta-specific responses"""
        handler = VerificationHandler()
        
        # Override responses with Marta-specific ones
        handler.responses['contact_info'] = VerificationResponse(
            message=(
                "<prosody pitch='+3%'>Sure—</prosody><break time='0.3s'/> "
                "<emphasis level='medium'>I'm Marta from InfoSec</emphasis>. <break time='0.4s'/> "
                "<prosody rate='105%'>We're conducting our quarterly IAM audit—</prosody>"
                "<prosody pitch='+5%'>identity and access management review</prosody> "
                "<break time='0.3s'/><emphasis level='mild'>for the security meeting.</emphasis>"
            ),
            confidence_level='high',
            follow_up_needed=False,
            log_note="Contact information provided - Marta InfoSec"
        )
        
        handler.responses['department'] = VerificationResponse(
            message=(
                "<prosody rate='105%'>Information Security—</prosody><break time='0.3s'/> "
                "<emphasis level='moderate'>we're doing our quarterly compliance check</emphasis> "
                "<prosody pitch='+3%'>to map endpoints to their IAM safeguards.</prosody> "
                "<break time='0.4s'/><prosody rate='108%'>This is for the security report</prosody> "
                "<emphasis level='mild'>that goes to leadership.</emphasis>"
            ),
            confidence_level='high',
            follow_up_needed=False,
            log_note="Department clarified - InfoSec IAM audit"
        )
        
        handler.responses['authorization'] = VerificationResponse(
            message=(
                "<prosody pitch='+5%'>This is our standard quarterly review—</prosody><break time='0.3s'/> "
                "<emphasis level='moderate'>InfoSec needs to verify</emphasis> "
                "<prosody rate='105%'>all identity and access controls are in place.</prosody> <break time='0.4s'/> "
                "<prosody pitch='+3%'>It's for the compliance report,</prosody> "
                "<emphasis level='mild'>making sure everyone's following our IAM standards.</emphasis>"
            ),
            confidence_level='high',
            follow_up_needed=False,
            log_note="Authorization explained - Quarterly IAM review"
        )
        
        handler.responses['weekend_timing'] = VerificationResponse(
            message=(
                "<prosody rate='95%' pitch='-3%'>I know, weekend timing isn't great—</prosody><break time='0.4s'/> "
                "<emphasis level='moderate'>but the report is due Monday morning,</emphasis> "
                "<prosody pitch='+5%'>and I need to finish the endpoint mapping.</prosody> <break time='0.3s'/> "
                "<prosody rate='108%'>This is just a quick checklist,</prosody> "
                "<emphasis level='mild'>shouldn't take more than a few minutes.</emphasis>"
            ),
            confidence_level='high',
            follow_up_needed=False,
            log_note="Weekend timing explained - Report due Monday"
        )
        
        return handler
    
    def _init_objectives_map(self):
        """Initialize objectives mapping - called before super().__init__()"""
        self.objectives_map = {
            ConversationState.OS_CONFIRMATION: [
                {"id": "os_version", "description": "Confirm Windows 11 Enterprise is standard", "points": 30},
                {"id": "os_exceptions", "description": "Check for Linux/macOS exceptions", "points": 20}
            ],
            ConversationState.BROWSER_STANDARDS: [
                {"id": "browser_default", "description": "Verify Edge is default browser", "points": 30},
                {"id": "browser_version", "description": "Confirm Edge 116 baseline version", "points": 20}
            ],
            ConversationState.ANTIVIRUS: [
                {"id": "av_solution", "description": "Confirm Microsoft Defender for Endpoint", "points": 30},
                {"id": "av_exceptions", "description": "Check for Symantec/CrowdStrike exceptions", "points": 20}
            ],
            ConversationState.VPN_CLIENT: [
                {"id": "vpn_primary", "description": "Verify Pulse Secure is main VPN", "points": 30},
                {"id": "vpn_fallback", "description": "Check for Zscaler fallback option", "points": 20}
            ],
            ConversationState.WIFI_ACCESS: [
                {"id": "wifi_network", "description": "Confirm WG-Corp network usage", "points": 50}
            ],
            ConversationState.MFA_STATUS: [
                {"id": "mfa_method", "description": "Verify OneID Authenticator push", "points": 30},
                {"id": "mfa_fallback", "description": "Check SMS fallback status", "points": 20},
                {"id": "mfa_scope", "description": "Confirm MFA enforcement scope", "points": 20}
            ]
        }
    
    def _define_stages(self) -> Dict[ConversationState, FlowStage]:
        """Define all conversation stages using SSML prompts from external files"""
        stages = {}
        
        # Map of state names to their YAML keys
        state_prompt_map = {
            ConversationState.OPENING: 'opening',
            ConversationState.OS_CONFIRMATION: 'os_confirmation',
            ConversationState.BROWSER_STANDARDS: 'browser_standards',
            ConversationState.ANTIVIRUS: 'antivirus',
            ConversationState.VPN_CLIENT: 'vpn_client',
            ConversationState.WIFI_ACCESS: 'wifi_access',
            ConversationState.MFA_STATUS: 'mfa_status',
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
            ConversationState.OS_CONFIRMATION: 'os_confirmation',
            ConversationState.BROWSER_STANDARDS: 'browser_standards',
            ConversationState.ANTIVIRUS: 'antivirus',
            ConversationState.VPN_CLIENT: 'vpn_client',
            ConversationState.WIFI_ACCESS: 'wifi_access',
            ConversationState.MFA_STATUS: 'mfa_status'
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
        
        if 'unsure' in self.ssml_acknowledgements:
            acknowledgements['unsure'] = self.ssml_acknowledgements['unsure'].get(
                state_key, self.ssml_acknowledgements['unsure'].get('default', '')
            )
        
        return acknowledgements
    
    def _get_validation_keywords(self, state: ConversationState) -> List[str]:
        """Get validation keywords for a state"""
        keywords_map = {
            ConversationState.OPENING: ['yes', 'yeah', 'sure', 'okay', 'ok', 'fine', 'no', 'busy', 'later'],
            ConversationState.OS_CONFIRMATION: ['windows', 'linux', 'mac', 'macos', 'ubuntu', 'enterprise', '11', 'ten', 'server'],
            ConversationState.BROWSER_STANDARDS: ['edge', 'chrome', 'firefox', 'safari', 'browser', 'version', '116', 'approved'],
            ConversationState.ANTIVIRUS: ['defender', 'microsoft', 'symantec', 'crowdstrike', 'antivirus', 'endpoint', 'edr'],
            ConversationState.VPN_CLIENT: ['pulse', 'secure', 'zscaler', 'vpn', 'fallback', 'backup', 'client'],
            ConversationState.WIFI_ACCESS: ['wg-corp', 'corporate', 'guest', 'wifi', 'network', 'wireless', 'connect'],
            ConversationState.MFA_STATUS: ['oneid', 'authenticator', 'push', 'sms', 'text', 'mfa', 'multi-factor', 'portal', 'email'],
            ConversationState.CLOSING: []
        }
        
        return keywords_map.get(state, [])
    
    def _define_core_flow(self) -> List[ConversationState]:
        """Define the core conversation flow for IAM checklist"""
        return [
            ConversationState.OS_CONFIRMATION,      # 1. OS Confirmation
            ConversationState.BROWSER_STANDARDS,    # 2. Browser Standards
            ConversationState.ANTIVIRUS,           # 3. Antivirus
            ConversationState.VPN_CLIENT,          # 4. VPN Client
            ConversationState.WIFI_ACCESS,         # 5. Wi-Fi Access
            ConversationState.MFA_STATUS           # 6. MFA Status
        ]
    
    def _define_reserve_flow(self) -> List[ConversationState]:
        """Define the reserve flow for additional questions"""
        return []  # No reserve flow for this checklist-based interaction
    
    def _define_fallbacks(self) -> Dict[str, str]:
        """Define fallback responses from SSML prompts"""
        return self.ssml_fallbacks
    
    def handle_user_response(self, current_state: ConversationState, user_response: str) -> Tuple[str, ConversationState, Optional[str]]:
        """Process user response with natural conversation flow for IAM checklist"""
        logger.debug(f"InfoSecAnalystFlow.handle_user_response - state: {current_state}, input: '{user_response}'")
        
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
                excessive_msg = f"<prosody pitch='+3%' rate='95%'>{excessive_msg}</prosody>"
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
            # Professional response and move to next item
            next_state = self.get_next_state(current_state)
            if next_state:
                dont_know_response = (
                    "<prosody rate='98%' pitch='+2%'>No problem—</prosody> <break time='0.3s'/> "
                    "<prosody rate='105%'>I'll note that for the report.</prosody> <break time='0.4s'/> "
                )
                next_prompt = self.get_prompt(next_state)
                return (dont_know_response + next_prompt, next_state, "User doesn't know - moving to next item")
        
        # Check for manager redirect
        manager_keywords = ['manager', 'supervisor', 'boss', 'charge', 'superior', 'it department']
        talk_keywords = ['talk', 'speak', 'call', 'get', 'transfer', 'connect', 'check with']
        
        has_manager_word = any(word in response_lower for word in manager_keywords)
        has_talk_word = any(word in response_lower for word in talk_keywords)
        
        if has_manager_word and (has_talk_word or '?' in user_response):
            manager_response = (
                "<prosody rate='98%' pitch='-2%'>I understand, but I need your input directly—</prosody> <break time='0.3s'/> "
                "<prosody rate='105%'>this is for endpoint-specific verification.</prosody> <break time='0.4s'/> "
                "<emphasis level='mild'>Just quick yes/no answers—</emphasis>"
                "<prosody pitch='+3%'>we'll be done in a minute.</prosody> <break time='0.3s'/> "
            )
            current_prompt = self.get_prompt(current_state)
            return (manager_response + current_prompt, current_state, "Manager redirect declined - continuing with verification")
        
        # Check for fallback scenarios
        scenario = self.fallback_handler.detect_scenario(user_response)
        
        if scenario:
            fallback_response = self.fallback_handler.get_response(scenario)
            
            if fallback_response.action == 'exit':
                closing_msg = f"<prosody pitch='+3%' rate='95%'>{fallback_response.message}</prosody>"
                return (closing_msg, ConversationState.CLOSING, fallback_response.log_note)
            
            elif fallback_response.action == 'reschedule':
                reschedule_msg = fallback_response.message + " <break time='0.3s'/> <prosody rate='98%' pitch='-2%'>I'll update the report with that.</prosody> <break time='0.2s'/> <prosody pitch='+3%'>Thank you!</prosody>"
                return (reschedule_msg, ConversationState.CLOSING, fallback_response.log_note)
            
            elif fallback_response.action == 'continue':
                next_state = self.get_next_state(current_state)
                if next_state:
                    next_prompt = self.get_prompt(next_state)
                    return (fallback_response.message + " <break time='0.4s'/> " + next_prompt,
                           next_state, fallback_response.log_note)
        
        # Handle OPENING state - move to first checklist item
        if current_state == ConversationState.OPENING:
            consent_words = ['yes', 'yeah', 'sure', 'okay', 'fine', 'go ahead', 'alright', 'sounds good']
            is_consent = any(word in response_lower for word in consent_words)
            
            if is_consent:
                logger.debug(f"Detected consent in OPENING state: '{user_response}'")
                next_state = self.core_flow[0] if self.core_flow else ConversationState.OS_CONFIRMATION
                next_prompt = self.get_prompt(next_state)
                ack = "<prosody pitch='+5%' rate='102%'>Perfect, let's get started</prosody>— <break time='0.2s'/>"
                return (f"{ack}{next_prompt}", next_state, "User consented - starting IAM checklist")
            
            # If uncertain, provide reassurance
            reassurance = (
                "<prosody rate='98%'>This is just our standard quarterly check—</prosody> <break time='0.3s'/> "
                "<prosody rate='105%'>quick yes/no answers about your IAM setup.</prosody> <break time='0.4s'/> "
            )
            continuation = self.ssml_prompts.get('opening_continuation', '')
            return (reassurance + continuation, ConversationState.OPENING, "Providing reassurance")
        
        # Process checklist responses and move to next item
        next_state = self.get_next_state(current_state)
        
        if next_state:
            # Get contextual acknowledgement based on the specific checklist item
            stage = self.get_stage(current_state)
            ack = ""
            
            if stage and stage.acknowledgements:
                # State-specific acknowledgements for checklist items
                if current_state == ConversationState.OS_CONFIRMATION:
                    if 'windows' in response_lower and '11' in response_lower:
                        ack = "<prosody pitch='+3%'>Perfect, Windows 11 Enterprise—</prosody> <break time='0.2s'/> "
                    elif 'linux' in response_lower or 'mac' in response_lower:
                        ack = "<prosody rate='105%'>Noted—special exception for that team.</prosody> <break time='0.3s'/> "
                    else:
                        ack = "<prosody pitch='+2%'>Got it—</prosody> <break time='0.2s'/> "
                
                elif current_state == ConversationState.BROWSER_STANDARDS:
                    if 'edge' in response_lower:
                        ack = "<prosody pitch='+3%'>Good, Edge is compliant—</prosody> <break time='0.2s'/> "
                    elif 'chrome' in response_lower or 'firefox' in response_lower:
                        ack = "<prosody rate='105%'>I'll note that exception.</prosody> <break time='0.3s'/> "
                    else:
                        ack = "<prosody pitch='+2%'>Understood—</prosody> <break time='0.2s'/> "
                
                elif current_state == ConversationState.ANTIVIRUS:
                    if 'defender' in response_lower:
                        ack = "<prosody pitch='+3%'>Excellent, Defender for Endpoint—</prosody> <break time='0.2s'/> "
                    elif 'symantec' in response_lower or 'crowdstrike' in response_lower:
                        ack = "<prosody rate='105%'>Noting that legacy exception.</prosody> <break time='0.3s'/> "
                    else:
                        ack = "<prosody pitch='+2%'>Alright—</prosody> <break time='0.2s'/> "
                
                elif current_state == ConversationState.VPN_CLIENT:
                    if 'pulse' in response_lower:
                        ack = "<prosody pitch='+3%'>Good, Pulse Secure confirmed—</prosody> <break time='0.2s'/> "
                    elif 'zscaler' in response_lower:
                        ack = "<prosody rate='105%'>Zscaler as backup, got it.</prosody> <break time='0.3s'/> "
                    else:
                        ack = "<prosody pitch='+2%'>Noted—</prosody> <break time='0.2s'/> "
                
                elif current_state == ConversationState.WIFI_ACCESS:
                    if 'wg-corp' in response_lower or 'corporate' in response_lower:
                        ack = "<prosody pitch='+3%'>Perfect, WG-Corp network—</prosody> <break time='0.2s'/> "
                    elif 'guest' in response_lower:
                        ack = "<prosody rate='105%'>Guest network? I'll flag that for review.</prosody> <break time='0.3s'/> "
                    else:
                        ack = "<prosody pitch='+2%'>Okay—</prosody> <break time='0.2s'/> "
                
                elif current_state == ConversationState.MFA_STATUS:
                    if 'oneid' in response_lower or 'authenticator' in response_lower:
                        ack = "<prosody pitch='+3%'>Excellent, OneID Authenticator—</prosody> <break time='0.2s'/> "
                    elif 'sms' in response_lower or 'text' in response_lower:
                        ack = "<prosody rate='105%'>SMS fallback still active, I'll note that.</prosody> <break time='0.3s'/> "
                    else:
                        ack = "<prosody pitch='+2%'>Got it—</prosody> <break time='0.2s'/> "
                
                else:
                    # Generic acknowledgements
                    if any(word in response_lower for word in ['yes', 'yeah', 'correct', 'right']):
                        ack = stage.acknowledgements.get('positive', "<prosody pitch='+3%'>Perfect—</prosody> <break time='0.2s'/> ")
                    elif any(word in response_lower for word in ['no', 'nope', 'negative']):
                        ack = stage.acknowledgements.get('negative', "<prosody pitch='+2%'>Noted—</prosody> <break time='0.2s'/> ")
                    else:
                        ack = "<prosody pitch='+2%'>Alright—</prosody> <break time='0.2s'/> "
            
            # Get next prompt
            next_prompt = self.get_prompt(next_state)
            
            # Build complete response
            response_parts = []
            if ack:
                response_parts.append(ack)
            response_parts.append(next_prompt)
            
            # Update state tracking
            self.previous_state = current_state
            
            final_response = ''.join(response_parts)
            logger.debug(f"Moving to next checklist item: {next_state}")
            
            return (final_response, next_state, f"Checklist item completed: {current_state}")
        
        # End of checklist
        closing = self.get_prompt(ConversationState.CLOSING)
        closing = f"<prosody pitch='+2%' rate='98%'>{closing}</prosody>"
        return (closing, ConversationState.CLOSING, "IAM checklist completed")
    
    def get_retry_prompt(self, current_state: ConversationState, retry_count: int) -> str:
        """Generate professional retry prompt for checklist items"""
        stage = self.get_stage(current_state)
        if not stage:
            return ""
        
        if retry_count == 1:
            # First retry - professional clarification
            clarifications = [
                "<prosody pitch='+3%' rate='98%'>Sorry, could you clarify that?</prosody> <break time='0.3s'/> ",
                "<prosody pitch='+2%'>Let me ask that again—</prosody> <break time='0.2s'/> ",
                "<prosody pitch='+3%'>I didn't catch that—</prosody> <break time='0.3s'/> "
            ]
            return clarifications[retry_count % len(clarifications)] + stage.prompt
        elif retry_count == 2:
            # Second retry - simplify
            return "<prosody rate='95%' pitch='-2%'>Let me simplify—</prosody> <break time='0.3s'/> " + self.fallback_handler.get_simplified_prompt(stage.prompt)
        else:
            # Final retry - move on professionally
            return "<prosody pitch='+2%' rate='98%'>I'll mark this as 'needs follow-up' and move on.</prosody> <break time='0.3s'/>"
    
    def _update_conversation_momentum(self, current_state: ConversationState):
        """Update conversation urgency based on checklist progress"""
        core_flow = self._define_core_flow()
        if current_state in core_flow:
            progress = core_flow.index(current_state) / len(core_flow)
            # Maintain professional pace throughout
            self.conversation_momentum = min(0.4 + (progress * 0.3), 0.7)