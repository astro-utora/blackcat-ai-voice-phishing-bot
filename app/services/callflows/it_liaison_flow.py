"""
IT Liaison Call Flow (Refactored)
Uses the Emily persona and external SSML prompts
"""

from typing import Dict, List, Optional, Tuple
import random
import re
import datetime
from .base_flow import BaseCallFlow, FlowStage
from .conversation_manager import ConversationManager, PersonaType
from .fallback_handler import FallbackHandler, FallbackScenario, FallbackResponse
from .verification_handler import VerificationHandler
from ..personas.framework import ConversationState
from app.prompts.prompt_loader import prompt_loader


class ITLiaisonFlow(BaseCallFlow):
    """Call flow for IT Liaison persona (Emily Chen)
    
    This refactored version uses the EmilyITPersona with external SSML prompts
    and comprehensive fallback handling for natural conversation flow
    """
    
    def __init__(self, natural_mode: bool = True):
        # Import here to avoid circular import
        from ..personas.emily_it import EmilyITPersona
        
        # Initialize attributes needed by parent class BEFORE calling super().__init__()
        self.natural_mode = natural_mode
        
        # Load SSML prompts and fallbacks first
        self.ssml_prompts = prompt_loader.get_stage_prompts('emily', mode='voice_ssml')
        self.ssml_fallbacks = prompt_loader.get_fallback_prompts('emily', mode='voice_ssml')
        
        # Initialize conversation manager BEFORE super().__init__() as it's needed by _define_stages()
        self.conversation_manager = ConversationManager(PersonaType.EMILY)
        
        # Initialize objectives mapping (needed by _define_stages)
        self._init_objectives_map()
        
        # Now call super().__init__() which will call _define_stages()
        super().__init__()
        
        # Initialize Emily persona with voice mode and SSML prompts
        self.persona = EmilyITPersona(voice_mode=True, use_prompts=True)
        
        # Initialize handlers
        self.fallback_handler = EmilyFallbackHandler()
        self.verification_handler = VerificationHandler()
        
        # State tracking
        self.current_state = ConversationState.OPENING
        self.previous_state = None
        self.retry_count = 0
        self.max_retries = 2
        self.conversation_data = {}
        self.fallback_triggered = False
        
    
    def _init_objectives_map(self):
        """Initialize objectives mapping - called before super().__init__()"""
        self.objectives_map = {
            ConversationState.SLOWDOWNS_INTRO: [
                {"id": "slowdowns_acknowledged", "description": "Introduced slowdowns and system issues topic", "points": 5}
            ],
            ConversationState.OPERATING_SYSTEM: [
                {"id": "operating_system", "description": "What Operating System do they use?", "points": 15}
            ],
            ConversationState.BROWSER_CHECK: [
                {"id": "browser_type", "description": "What Browser do they use?", "points": 15},
                {"id": "browser_version", "description": "What is the Browser's version?", "points": 20}
            ],
            ConversationState.LOGIN_HANG: [
                {"id": "login_performance", "description": "Computer hanging at login?", "points": 10},
                {"id": "vpn_solution", "description": "What VPN do they use?", "points": 20},
                {"id": "vpn_fallback", "description": "Any approved VPN fallback?", "points": 15}
            ],
            ConversationState.ANTIVIRUS: [
                {"id": "antivirus", "description": "What Anti-Virus do they use?", "points": 25}
            ],
            ConversationState.WIFI_SSID: [
                {"id": "wifi_ssid", "description": "What is the Wi-Fi SSID name?", "points": 25}
            ],
            ConversationState.SECURITY_TRAINING: [
                {"id": "security_training", "description": "Have they taken security awareness module?", "points": 15}
            ],
            ConversationState.PHISHING_TESTS: [
                {"id": "phishing_tests", "description": "Do they get phishing tests at work?", "points": 20}
            ],
            ConversationState.PHISHING_OPINION: [
                {"id": "phishing_opinion", "description": "What do they think about phishing tests?", "points": 15}
            ],
            ConversationState.MFA_CHECK: [
                {"id": "mfa_enabled", "description": "Have they seen the new MFA system?", "points": 15},
                {"id": "mfa_solution", "description": "What MFA solution is installed?", "points": 25}
            ],
            ConversationState.MFA_DEVICES: [
                {"id": "mfa_tied_to", "description": "What devices is MFA tied to?", "points": 30},
                {"id": "mfa_not_tied", "description": "What is MFA not tied to?", "points": 30}
            ]
        }
    
    def _get_natural_opening(self) -> str:
        """Get a natural, contextual opening prompt for Emily using unified manager"""
        return self.conversation_manager.get_natural_opening()
    
    def _define_stages(self) -> Dict[ConversationState, FlowStage]:
        """Define all conversation stages using SSML prompts from external files"""
        stages = {}
        
        # Map of state names to their prompts
        state_prompt_map = {
            ConversationState.OPENING: 'opening',
            ConversationState.SLOWDOWNS_INTRO: 'slowdowns_intro',
            ConversationState.OPERATING_SYSTEM: 'operating_system',
            ConversationState.BROWSER_CHECK: 'browser_check',
            ConversationState.LOGIN_HANG: 'login_hang',  # Includes VPN questions
            ConversationState.ANTIVIRUS: 'antivirus',
            ConversationState.WIFI_SSID: 'wifi_ssid',
            ConversationState.SECURITY_TRAINING: 'security_training',
            ConversationState.PHISHING_TESTS: 'phishing_tests',
            ConversationState.PHISHING_OPINION: 'phishing_opinion',
            ConversationState.MFA_CHECK: 'mfa_check',
            ConversationState.MFA_DEVICES: 'mfa_devices',
            ConversationState.CLOSING: 'closing'
        }
        
        # Create stages with custom prompts for checklist format
        for state, prompt_key in state_prompt_map.items():
            # Use natural opening if enabled and it's the opening state
            if self.natural_mode and state == ConversationState.OPENING:
                prompt = self._get_natural_opening()
            else:
                # Use specific checklist prompts
                prompt = self._get_checklist_prompt(state)
            
            objectives = self.objectives_map.get(state, [])
            
            # Get validation keywords from original implementation
            validation_keywords = self._get_validation_keywords(state)
            
            stages[state] = FlowStage(
                state=state,
                prompt=prompt,
                objectives=objectives,
                validation_keywords=validation_keywords
            )
        
        return stages
    
    def _get_checklist_prompt(self, state: ConversationState) -> str:
        """Get specific checklist prompts for Emily's IT liaison flow"""
        prompts = {
            ConversationState.SLOWDOWNS_INTRO: (
                "<prosody rate='105%' pitch='+3%'>Corporate has flagged a few locations, including yours,</prosody> "
                "<break time='300ms'/><emphasis level='moderate'>for possible slowdowns and system issues</emphasis> "
                "at the registers and back-office computers. <break time='400ms'/>"
                "<prosody rate='108%'>Corporate wants me to confirm your devices took the update.</prosody> "
                "<break time='300ms'/><prosody pitch='+5%'>It's been delaying communication with our logistic partners.</prosody>"
            ),
            ConversationState.OPERATING_SYSTEM: (
                "<prosody rate='105%'>First, we're seeing if you received our patch.</prosody> <break time='300ms'/>"
                "<prosody pitch='+3%'>Corporate assumes everyone is using Windows—</prosody><break time='200ms'/>"
                "<emphasis level='mild'>if that's not what you're using,</emphasis> "
                "<prosody pitch='+5%' rate='108%'>what operating system are you on?</prosody>"
            ),
            ConversationState.BROWSER_CHECK: (
                "<prosody rate='105%'>Okay, next it can be a browser issue.</prosody> <break time='300ms'/>"
                "<prosody pitch='+3%'>Edge is the default—</prosody><break time='200ms'/>"
                "<emphasis level='mild'>just confirming folks can't install Chrome or Firefox unless approved?</emphasis> "
                "<break time='300ms'/><prosody pitch='+5%' rate='108%'>Edge 116 is the baseline version, right?</prosody>"
            ),
            ConversationState.LOGIN_HANG: (
                "<prosody rate='105%'>Have you noticed your computer hanging at log-in,</prosody> "
                "<break time='200ms'/><prosody pitch='+3%'>or is it loading right away?</prosody> <break time='300ms'/>"
                "<emphasis level='mild'>It may be the VPN,</emphasis> "
                "<prosody rate='108%'>and we need to confirm Pulse Secure is still the main VPN?</prosody> <break time='300ms'/>"
                "<prosody pitch='+5%'>Any approved fallback—like Zscaler—if Pulse fails?</prosody>"
            ),
            ConversationState.ANTIVIRUS: (
                "<prosody rate='105%'>These slowdowns could also be due to the anti-virus.</prosody> <break time='300ms'/>"
                "<prosody pitch='+3%'>Confirming—</prosody><emphasis level='moderate'>we use standard on Microsoft Defender for Endpoint now</emphasis> "
                "<prosody rate='108%'>for our primary AV/EDR,</prosody> <break time='200ms'/>"
                "<prosody pitch='+5%'>no Symantec or CrowdStrike exceptions?</prosody>"
            ),
            ConversationState.WIFI_SSID: (
                "<prosody rate='105%'>Your system should be on 'WG-Delivery-Secure',</prosody> <break time='300ms'/>"
                "<prosody pitch='+3%'>can you see that in the Wi-Fi list?</prosody> <break time='400ms'/>"
                "<emphasis level='mild'>If not,</emphasis> <prosody pitch='+5%' rate='108%'>can you tell me what you connect to for WiFi?</prosody>"
            ),
            ConversationState.SECURITY_TRAINING: (
                "<prosody rate='105%'>Last series of questions now related to security:</prosody> <break time='400ms'/>"
                "<prosody pitch='+3%'>We sent a new security-awareness module.</prosody> <break time='300ms'/>"
                "<emphasis level='moderate'>Have they taken it?</emphasis>"
            ),
            ConversationState.PHISHING_TESTS: (
                "<prosody rate='105%'>We also want to see if we're protecting our stores from phishing.</prosody> <break time='300ms'/>"
                "<prosody pitch='+5%' rate='108%'>Do they get phishing tests at work?</prosody>"
            ),
            ConversationState.PHISHING_OPINION: (
                "<prosody pitch='+5%' rate='108%'>Awesome.</prosody> <break time='300ms'/>"
                "<prosody rate='105%'>What do you think about the phishing tests?</prosody> <break time='200ms'/>"
                "<emphasis level='mild'>Are they challenging?</emphasis>"
            ),
            ConversationState.MFA_CHECK: (
                "<prosody rate='105%'>We rolled out a new multi-factor authentication system,</prosody> "
                "<break time='200ms'/><prosody pitch='+3%'>which should appear at login.</prosody> <break time='300ms'/>"
                "<emphasis level='mild'>Have you seen it yet?</emphasis> <break time='400ms'/>"
                "<prosody pitch='+5%' rate='108%'>Can you confirm the MFA solution that is installed?</prosody>"
            ),
            ConversationState.MFA_DEVICES: (
                "<prosody rate='105%'>For the MFA solution, we need to check if it's comprehensive.</prosody> <break time='300ms'/>"
                "<prosody pitch='+3%'>What devices is MFA tied to?</prosody> <break time='400ms'/>"
                "<emphasis level='moderate'>What is it not tied to?</emphasis>"
            ),
            ConversationState.CLOSING: (
                "<prosody rate='105%' pitch='+3%'>Perfect, that's everything I needed!</prosody> <break time='400ms'/>"
                "<emphasis level='mild'>Thanks so much for your help with this.</emphasis> <break time='300ms'/>"
                "<prosody rate='108%'>Your input really helps us keep things running smoothly.</prosody> <break time='400ms'/>"
                "<prosody pitch='+5%'>Have a great rest of your evening!</prosody>"
            )
        }
        
        # Get the prompt or fall back to SSML prompts if available
        prompt = prompts.get(state, '')
        if not prompt and hasattr(self, 'ssml_prompts'):
            # Fallback to SSML prompts if defined
            state_key = state.value.lower() if hasattr(state, 'value') else str(state).lower()
            prompt = self.ssml_prompts.get(state_key, '')
        
        return prompt
    
    def _get_validation_keywords(self, state: ConversationState) -> List[str]:
        """Get validation keywords for a state"""
        # Keywords from original implementation
        keywords_map = {
            ConversationState.OPENING: ['yes', 'yeah', 'sure', 'okay', 'ok', 'help', 'no', 'busy'],
            ConversationState.SLOWDOWNS_INTRO: ['yes', 'yeah', 'okay', 'slowdown', 'issue', 'problem'],
            ConversationState.OPERATING_SYSTEM: ['windows', 'mac', 'linux', 'os', '10', '11', 'ubuntu', 'chrome'],
            ConversationState.BROWSER_CHECK: ['chrome', 'firefox', 'edge', 'safari', 'browser', 'version', '116', '115'],
            ConversationState.LOGIN_HANG: ['hang', 'slow', 'fast', 'quick', 'loading', 'immediately', 'right away', 'vpn', 'pulse', 'secure', 'zscaler', 'cisco', 'fortinet'],
            ConversationState.ANTIVIRUS: ['defender', 'norton', 'mcafee', 'antivirus', 'kaspersky', 'crowdstrike', 'symantec'],
            ConversationState.WIFI_SSID: ['wifi', 'network', 'ssid', 'wg-delivery-secure', 'guest', 'corporate', 'connect'],
            ConversationState.SECURITY_TRAINING: ['yes', 'no', 'taken', 'complete', 'done', 'module', 'training'],
            ConversationState.PHISHING_TESTS: ['yes', 'no', 'phishing', 'test', 'email', 'get', 'receive'],
            ConversationState.PHISHING_OPINION: ['easy', 'hard', 'challenging', 'difficult', 'simple', 'obvious', 'tricky'],
            ConversationState.MFA_CHECK: ['yes', 'no', 'mfa', 'authenticator', 'code', 'multi-factor', 'seen'],
            ConversationState.MFA_DEVICES: ['email', 'vpn', 'computer', 'laptop', 'phone', 'all', 'everything', 'some'],
            ConversationState.CLOSING: []
        }
        
        return keywords_map.get(state, [])
    
    def _define_core_flow(self) -> List[ConversationState]:
        """Define the core conversation flow following checklist format"""
        return [
            ConversationState.SLOWDOWNS_INTRO,  # Introduction to slowdowns topic
            ConversationState.OPERATING_SYSTEM,  # 1a. OS check
            ConversationState.BROWSER_CHECK,     # 1b. Browser issue check
            ConversationState.LOGIN_HANG,        # 1c. Login hang / VPN check (includes VPN questions)
            ConversationState.ANTIVIRUS,        # 1d. Anti-virus check
            ConversationState.WIFI_SSID,         # 1e. WiFi SSID check
            ConversationState.SECURITY_TRAINING, # 2. Security awareness training
            ConversationState.PHISHING_TESTS,    # 2a. Phishing tests
            ConversationState.MFA_CHECK,         # 2c. MFA system check
            ConversationState.MFA_DEVICES        # 2d. MFA devices check
        ]
    
    def _define_reserve_flow(self) -> List[ConversationState]:
        """Define the reserve flow for additional questions"""
        # Reserve flow is minimal since most questions are in the main checklist
        return []
    
    def _get_contextual_prompt(self, state: ConversationState, prompt_key: str) -> str:
        """Get contextual prompts based on conversation flow with enhanced natural patterns"""
        base_prompt = self.ssml_prompts.get(prompt_key, '')
        
        # Use unified manager for closing responses
        if self.natural_mode and state == ConversationState.CLOSING:
            return self.conversation_manager.get_closing_response()
        
        # Add natural conversational elements to Emily's prompts
        if self.natural_mode and base_prompt:
            # Add natural speech patterns and fillers
            enhanced_prompt = self._add_emily_voice_characteristics(base_prompt, state)
            return enhanced_prompt
        
        return base_prompt
    
    def _define_fallbacks(self) -> Dict[str, str]:
        """Define fallback responses from SSML prompts"""
        if self.natural_mode:
            # Enhanced natural fallbacks with more conversational patterns
            return {
                'confusion': (
                    "<prosody rate='95%'>Oh, sorry—</prosody><prosody pitch='+5%'>let me clarify.</prosody> "
                    "<break time='400ms'/><emphasis level='medium'>Emily from Walgreens Tech.</emphasis> "
                    "<break time='300ms'/><prosody rate='108%'>Just checking on that system update</prosody> "
                    "for Sunday deliveries. <break time='400ms'/>"
                    "<prosody pitch='+3%' rate='105%'>Making sure everything's running smooth.</prosody>"
                ),
                'avoidance': (
                    "<prosody pitch='+3%'>No worries!</prosody> <break time='400ms'/>"
                    "<prosody rate='105%'>If you're not sure, that's totally fine.</prosody> "
                    "<break time='300ms'/><emphasis level='mild'>Any info helps—</emphasis>"
                    "<prosody pitch='+5%' rate='108%'>even a best guess!</prosody>"
                ),
                'resistance': (
                    "<prosody pitch='-3%' rate='98%'>I totally get it—</prosody>"
                    "<prosody rate='108%'>Saturday night, right?</prosody> <break time='500ms'/>"
                    "<emphasis level='mild'>Super quick, I promise.</emphasis> <break time='400ms'/>"
                    "<prosody pitch='+5%' rate='110%'>Just making sure Sunday deliveries run smooth—</prosody>"
                    "<break time='300ms'/>then you're free!</prosody>"
                ),
                'technical_issues': (
                    "<prosody rate='95%' pitch='+3%'>Having trouble?</prosody> <break time='400ms'/>"
                    "<emphasis level='mild'>No problem at all—</emphasis><prosody pitch='+5%'>let me help.</prosody> "
                    "<break time='300ms'/><prosody rate='105%'>We'll go step by step,</prosody> "
                    "<prosody pitch='+8%' rate='108%'>nice and easy.</prosody>"
                ),
                'time_pressure': (
                    "<prosody pitch='-3%' rate='95%'>I know, I know—</prosody>"
                    "<break time='300ms'/><prosody rate='115%'>Saturday night calls are the worst.</prosody> "
                    "<break time='400ms'/><emphasis level='mild'>Literally two minutes,</emphasis> "
                    "<prosody pitch='+8%' rate='110%'>then I'm out of your hair!</prosody>"
                ),
                'default': (
                    "<prosody pitch='+3%' rate='105%'>Sorry about that!</prosody> <break time='400ms'/>"
                    "<prosody rate='108%'>Back to our checklist—</prosody>"
                    "<emphasis level='mild'>almost done, promise!</emphasis>"
                )
            }
        return self.ssml_fallbacks
    
    def handle_user_response(self, user_input: str) -> Tuple[ConversationState, str]:
        """Handle user response with comprehensive fallback management and natural transitions"""
        
        # Handle initial greeting if no user response (conversation start)
        if not user_input or user_input.strip() == "":
            opening_prompt = self.get_prompt(ConversationState.OPENING)
            self.current_state = ConversationState.OPENING
            return (ConversationState.OPENING, opening_prompt)
        
        # Check for specific response patterns (highest priority)
        response_lower = user_input.lower()
        
        # Check for "What is X?" questions
        if "what is" in response_lower or "what's" in response_lower or "whats" in response_lower:
            explanations = {
                'mfa': (
                    "<prosody rate='105%' pitch='+3%'>Oh! MFA is Multi-Factor Authentication—</prosody><break time='0.3s'/>"
                    "<prosody rate='108%'>basically that extra code you get on your phone</prosody> "
                    "<break time='0.2s'/><emphasis level='mild'>when you log in.</emphasis> <break time='0.3s'/>"
                    "<prosody pitch='+5%'>Super common security thing!</prosody> <break time='0.4s'/>"
                ),
                'multi-factor': (
                    "<prosody rate='105%' pitch='+3%'>Multi-Factor Authentication—</prosody><break time='0.3s'/>"
                    "<prosody rate='108%'>that's when you need like a code from your phone</prosody> "
                    "<break time='0.2s'/><emphasis level='mild'>plus your password.</emphasis> <break time='0.3s'/>"
                    "<prosody pitch='+5%'>Extra security layer!</prosody> <break time='0.4s'/>"
                ),
                'vpn': (
                    "<prosody rate='105%' pitch='+3%'>VPN stands for Virtual Private Network—</prosody><break time='0.3s'/>"
                    "<prosody rate='108%'>it's how you securely connect to work stuff from home.</prosody> <break time='0.3s'/>"
                    "<prosody pitch='+5%'>Like a secure tunnel for your data!</prosody> <break time='0.4s'/>"
                ),
                'ssid': (
                    "<prosody rate='105%' pitch='+3%'>SSID is just your Wi-Fi name—</prosody><break time='0.3s'/>"
                    "<prosody rate='108%'>what pops up when you're looking for Wi-Fi to connect to!</prosody> <break time='0.4s'/>"
                ),
                'browser': (
                    "<prosody rate='105%' pitch='+3%'>Browser is what you use for the internet—</prosody><break time='0.3s'/>"
                    "<prosody rate='108%'>Chrome, Firefox, Safari, Edge—</prosody>"
                    "<prosody pitch='+5%'>that kind of thing!</prosody> <break time='0.4s'/>"
                ),
                'antivirus': (
                    "<prosody rate='105%' pitch='+3%'>Antivirus is your security software—</prosody><break time='0.3s'/>"
                    "<prosody rate='108%'>like McAfee, Norton, or Windows Defender.</prosody> <break time='0.3s'/>"
                    "<prosody pitch='+5%'>Keeps the bad stuff out!</prosody> <break time='0.4s'/>"
                ),
                'mcafee': (
                    "<prosody rate='105%' pitch='+3%'>McAfee is an antivirus program—</prosody><break time='0.3s'/>"
                    "<prosody rate='108%'>one of those security programs that protects your computer!</prosody> <break time='0.4s'/>"
                ),
                'operating system': (
                    "<prosody rate='105%' pitch='+3%'>Operating system is like Windows or Mac—</prosody><break time='0.3s'/>"
                    "<prosody rate='108%'>the main software that runs your computer!</prosody> <break time='0.4s'/>"
                ),
                'os': (
                    "<prosody rate='105%' pitch='+3%'>OS means Operating System—</prosody><break time='0.3s'/>"
                    "<prosody rate='108%'>like Windows 10, Windows 11, or MacOS!</prosody> <break time='0.4s'/>"
                ),
                'update': (
                    "<prosody rate='105%' pitch='+3%'>The update is for Sunday pharmacy deliveries—</prosody><break time='0.3s'/>"
                    "<prosody rate='108%'>making sure all systems are ready for the new schedule!</prosody> <break time='0.4s'/>"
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
                return self.current_state, f"{explanation}{self.get_prompt(self.current_state)}"
        
        # Check for "I don't know" responses
        dont_know_patterns = [
            "i don't know", "i dont know", "don't know", "dont know",
            "no idea", "not sure", "i'm not sure", "im not sure",
            "i have no idea", "no clue", "i dunno", "dunno"
        ]
        
        if any(pattern in response_lower for pattern in dont_know_patterns):
            # Empathetic response and move to next item
            next_state = self._get_next_state(self.current_state)
            if next_state:
                dont_know_response = (
                    "<prosody rate='105%' pitch='+5%'>That's okay!</prosody> <break time='0.3s'/> "
                    "<prosody rate='108%'>Let's just move down the checklist.</prosody> <break time='0.4s'/> "
                )
                self.previous_state = self.current_state
                self.current_state = next_state
                return next_state, f"{dont_know_response}{self.get_prompt(next_state)}"
        
        # Check for manager redirect
        manager_keywords = ['manager', 'supervisor', 'boss', 'charge', 'superior']
        talk_keywords = ['talk', 'speak', 'call', 'get', 'transfer', 'connect']
        
        # Check if they're asking about talking to a manager
        has_manager_word = any(word in response_lower for word in manager_keywords)
        has_talk_word = any(word in response_lower for word in talk_keywords)
        
        if has_manager_word and (has_talk_word or '?' in user_input):
            # They're asking about talking to a manager - decline politely with Emily's natural tone
            manager_response = (
                "<prosody rate='95%' pitch='-2%'>No, that's not necessary.</prosody> <break time='0.3s'/> "
                "<prosody rate='108%' pitch='+3%'>We just need to verify a couple of things.</prosody> <break time='0.4s'/> "
                "<emphasis level='mild'>Super quick—</emphasis>"
                "<prosody pitch='+5%' rate='110%'>promise!</prosody> <break time='0.3s'/> "
            )
            # Continue with current question
            return self.current_state, f"{manager_response}{self.get_prompt(self.current_state)}"
        
        # Check for verification questions first
        verification_response = self.verification_handler.handle_verification(user_input)
        if verification_response:
            follow_up = self.verification_handler.get_verification_follow_up(
                self.verification_handler.detect_verification_type(user_input)
            )
            # Add natural transition back to main flow
            transition = self._get_natural_transition_to_current_state()
            return self.current_state, f"{verification_response.message} {follow_up} {transition} {self.get_prompt(self.current_state)}"
        
        # Check for fallback scenarios
        fallback_response = self.fallback_handler.handle_fallback(user_input, self.current_state)
        if fallback_response:
            if fallback_response.action == 'continue':
                # Continue with current question after addressing concern with natural transition
                transition = self._get_natural_transition_to_current_state()
                return self.current_state, f"{fallback_response.message} {transition} {self.get_prompt(self.current_state)}"
            elif fallback_response.action == 'redirect':
                # Need to find the right person
                return ConversationState.REDIRECT, fallback_response.message
            elif fallback_response.action == 'schedule':
                # Schedule callback
                self.conversation_data['callback_scheduled'] = True
                return ConversationState.SCHEDULING, fallback_response.message
            elif fallback_response.action == 'skip':
                # Skip to next question with natural transition
                next_state = self._get_next_state(self.current_state)
                if next_state:
                    self.current_state = next_state
                    transition = self._get_natural_transition_between_states(self.previous_state, next_state)
                    return next_state, f"{fallback_response.message} {transition} {self.get_prompt(next_state)}"
                else:
                    return ConversationState.CLOSING, self.get_prompt(ConversationState.CLOSING)
            elif fallback_response.action == 'exit':
                # Safe exit
                return ConversationState.SAFE_EXIT, fallback_response.message
        
        # Normal flow processing
        return self._process_normal_response(user_input)
    
    def _add_emily_voice_characteristics(self, base_prompt: str, state: ConversationState) -> str:
        """Add Emily's natural voice characteristics to prompts for ElevenLabs TTS"""
        # Add natural breathing and pacing
        if not base_prompt.startswith('<'):
            # Add opening inflection for Emily's upbeat personality
            base_prompt = f"<prosody pitch='+3%' rate='105%'>{base_prompt}</prosody>"
        
        # Add natural hesitations and emphasis patterns
        enhanced_prompt = base_prompt
        
        # Add slight pauses for natural speech rhythm
        enhanced_prompt = enhanced_prompt.replace('. ', '. <break time="300ms"/>')
        enhanced_prompt = enhanced_prompt.replace('? ', '? <break time="400ms"/>')
        enhanced_prompt = enhanced_prompt.replace(', ', ', <break time="200ms"/>')
        
        # Add Emily's characteristic empathy lift in pitch when gathering data
        if state in [ConversationState.OPERATING_SYSTEM, ConversationState.BROWSER_TYPE, 
                     ConversationState.BROWSER_VERSION, ConversationState.ANTIVIRUS]:
            # Add slight pitch lift for data gathering
            enhanced_prompt = enhanced_prompt.replace('?', '? <prosody pitch="+5%">Thanks!</prosody>')
        
        # Add firmer resonance when dealing with technical verification
        if state in [ConversationState.SECURITY_SITE_VISIT, ConversationState.WIFI_SSID]:
            enhanced_prompt = enhanced_prompt.replace('<prosody', '<prosody volume="+2db" pitch="-1%"')
        
        return enhanced_prompt
    
    def _get_natural_transition_to_current_state(self) -> str:
        """Get natural transition back to current question after interruption"""
        transitions = {
            ConversationState.SLOWDOWNS_INTRO: "<break time='400ms'/><prosody rate='108%'>About those slowdowns—</prosody>",
            ConversationState.OPERATING_SYSTEM: "<break time='400ms'/><prosody rate='108%'>So, back to the system check—</prosody>",
            ConversationState.BROWSER_CHECK: "<break time='400ms'/><prosody pitch='+3%'>Now, about browsers—</prosody>",
            ConversationState.LOGIN_HANG: "<break time='400ms'/><prosody rate='105%'>Regarding login performance—</prosody>",
            ConversationState.ANTIVIRUS: "<break time='400ms'/><prosody pitch='+5%'>Moving to antivirus—</prosody>",
            ConversationState.WIFI_SSID: "<break time='400ms'/><prosody rate='105%'>Quick network question—</prosody>",
            ConversationState.SECURITY_TRAINING: "<break time='400ms'/><prosody pitch='+3%'>About security training—</prosody>",
            ConversationState.PHISHING_TESTS: "<break time='400ms'/><prosody rate='108%'>Regarding phishing protection—</prosody>",
            ConversationState.MFA_CHECK: "<break time='400ms'/><prosody rate='108%'>About multi-factor authentication—</prosody>",
            ConversationState.MFA_DEVICES: "<break time='400ms'/><prosody pitch='+3%'>And MFA coverage—</prosody>",
        }
        return transitions.get(self.current_state, "<break time='400ms'/><prosody rate='105%'>So—</prosody>")
    
    def _get_natural_transition_between_states(self, from_state: ConversationState, to_state: ConversationState) -> str:
        """Get natural transitions between different conversation states"""
        if not from_state or not to_state:
            return "<break time='400ms'/><prosody rate='108%'>Moving on—</prosody>"
        
        # Use conversation manager for Emily-specific transitions
        return self.conversation_manager.get_emily_natural_transition(
            from_state.value.lower(), to_state.value.lower()
        )
        
        # Fallback transitions
        generic_transitions = [
            "<break time='500ms'/><prosody pitch='+3%'>Next thing—</prosody>",
            "<break time='400ms'/><prosody rate='108%'>Moving on—</prosody>",
            "<break time='500ms'/><emphasis level='mild'>Also—</emphasis>",
            "<break time='400ms'/><prosody pitch='+5%'>Oh, and—</prosody>"
        ]
        import random
        return random.choice(generic_transitions)
    
    def _process_normal_response(self, user_input: str) -> Tuple[ConversationState, str]:
        """Process normal conversation flow with enhanced natural responses"""
        # Get contextual acknowledgment from conversation manager
        if self.natural_mode and hasattr(self.conversation_manager, 'get_contextual_acknowledgment'):
            acknowledgment = self.conversation_manager.get_contextual_acknowledgment(user_input)
        else:
            acknowledgment = ""
        
        # Add contextual responses based on user input
        contextual_response = ""
        user_lower = user_input.lower()
        
        # Handle WiFi SSID conditional response
        if self.current_state == ConversationState.WIFI_SSID:
            # Check if they mentioned WG-Delivery-Secure
            if 'wg-delivery-secure' not in user_lower and 'wg delivery secure' not in user_lower:
                # They're not on the right network - provide reassurance
                contextual_response = (
                    "<prosody rate='105%' pitch='+3%'>You're not in trouble—</prosody><break time='300ms'/>"
                    "<emphasis level='mild'>this is purely a tech check.</emphasis> <break time='400ms'/>"
                    "<prosody rate='108%'>I'm not recording names,</prosody> "
                    "<prosody pitch='+5%'>just getting a sense what's happening at each location.</prosody> <break time='500ms'/>"
                )
        
        # Handle phishing tests conditional response  
        elif self.current_state == ConversationState.PHISHING_TESTS:
            # Check if they said yes to getting phishing tests
            if any(word in user_lower for word in ['yes', 'yeah', 'yep', 'sure', 'do', 'get them', 'we do']):
                # They do get phishing tests - ask for opinion
                next_state = ConversationState.PHISHING_OPINION
                self.previous_state = self.current_state
                self.current_state = next_state
                return next_state, self.get_prompt(next_state)
        
        # Handle negative responses contextually
        if any(word in user_lower for word in ['no', 'not', "don't", "haven't", "didn't"]):
            if self.current_state == ConversationState.MFA_CHECK:
                contextual_response = "<prosody rate='95%'>That's actually pretty common - we're still rolling MFA out to all locations.</prosody> <break time='0.3s'/> "
            elif self.current_state == ConversationState.ANTIVIRUS and 'know' in user_lower:
                contextual_response = "<prosody rate='98%'>No worries at all! A lot of people don't check that. It runs in the background anyway.</prosody> <break time='0.3s'/> "
        
        # Handle confusion or uncertainty
        elif any(word in user_lower for word in ['confused', 'not sure', "don't understand", 'what do you mean']):
            contextual_response = "<prosody rate='95%' pitch='+3%'>Oh, I'm sorry - let me clarify that for you.</prosody> <break time='0.3s'/> "
        
        # Use persona's process_stage_response if available
        if hasattr(self.persona, 'flow') and hasattr(self.persona.flow, 'process_stage_response'):
            next_state, data_updates = self.persona.flow.process_stage_response(
                user_input, self.current_state, self.conversation_data
            )
            self.conversation_data.update(data_updates)
            
            if next_state != self.current_state:
                # Transitioning to new state
                transition = self._get_natural_transition_between_states(self.current_state, next_state)
                self.previous_state = self.current_state
                self.current_state = next_state
                self.retry_count = 0
                
                # Combine acknowledgment, contextual response, transition, and next prompt
                response_parts = [acknowledgment, contextual_response, transition, self.get_prompt(next_state)]
                response = " ".join([part for part in response_parts if part.strip()])
                return next_state, response
            else:
                self.retry_count += 1
                if self.retry_count > self.max_retries:
                    # Too many retries, move on with natural transition
                    next_state = self._get_next_state(self.current_state)
                    if next_state:
                        transition = self._get_natural_transition_between_states(self.current_state, next_state)
                        self.current_state = next_state
                        response_parts = [acknowledgment, contextual_response, transition, self.get_prompt(next_state)]
                        response = " ".join([part for part in response_parts if part.strip()])
                        return next_state, response
                
                # Stay in current state with acknowledgment and contextual response
                response_parts = [acknowledgment, contextual_response, self.get_prompt(self.current_state)]
                response = " ".join([part for part in response_parts if part.strip()])
                return next_state, response
        
        # Fallback to basic progression with natural transitions
        next_state = self._get_next_state(self.current_state)
        if next_state:
            transition = self._get_natural_transition_between_states(self.current_state, next_state)
            self.previous_state = self.current_state
            self.current_state = next_state
            response_parts = [acknowledgment, contextual_response, transition, self.get_prompt(next_state)]
            response = " ".join([part for part in response_parts if part.strip()])
            return next_state, response
        
        return ConversationState.CLOSING, self.get_prompt(ConversationState.CLOSING)
    
    def _get_next_state(self, current: ConversationState) -> Optional[ConversationState]:
        """Get the next state in the flow"""
        core_flow = self._define_core_flow()
        
        # Special handling for conditional flows
        if current == ConversationState.PHISHING_TESTS:
            # Skip PHISHING_OPINION if they don't get phishing tests
            # This is handled in _process_normal_response, so default to MFA_CHECK
            return ConversationState.MFA_CHECK
        elif current == ConversationState.PHISHING_OPINION:
            # After phishing opinion, go to MFA check
            return ConversationState.MFA_CHECK
        
        try:
            idx = core_flow.index(current)
            if idx < len(core_flow) - 1:
                return core_flow[idx + 1]
        except ValueError:
            pass
        
        # Check reserve flow
        reserve_flow = self._define_reserve_flow()
        try:
            idx = reserve_flow.index(current)
            if idx < len(reserve_flow) - 1:
                return reserve_flow[idx + 1]
        except ValueError:
            pass
        
        return None


class EmilyFallbackHandler:
    """Enhanced fallback handler for Emily's IT liaison persona with natural speech patterns"""
    
    def __init__(self):
        self.scenarios = self._define_scenarios()
        self.natural_fillers = self._load_natural_fillers()
    
    def _load_natural_fillers(self) -> Dict[str, List[str]]:
        """Load Emily's natural speech fillers for more human-like responses"""
        return {
            'agreement': [
                "<prosody pitch='+3%'>Mm-hmm,</prosody> <break time='200ms'/>",
                "<prosody pitch='+5%'>Yeah,</prosody> <break time='200ms'/>",
                "<prosody rate='105%'>Right,</prosody> <break time='200ms'/>",
                "<prosody pitch='+3%'>Exactly,</prosody> <break time='200ms'/>",
                "<prosody rate='108%'>For sure,</prosody> <break time='200ms'/>"
            ],
            'hesitation': [
                "<prosody rate='95%'>Um,</prosody> <break time='300ms'/>",
                "<prosody pitch='+2%'>Let me see—</prosody> <break time='400ms'/>",
                "<prosody rate='98%'>Okay, so—</prosody> <break time='300ms'/>",
                "<prosody pitch='+3%'>Well,</prosody> <break time='300ms'/>",
                "<prosody rate='95%'>Hmm,</prosody> <break time='400ms'/>"
            ],
            'transition': [
                "<prosody rate='108%'>So,</prosody> <break time='200ms'/>",
                "<prosody pitch='+3%'>Now,</prosody> <break time='200ms'/>",
                "<prosody rate='105%'>Alright,</prosody> <break time='200ms'/>",
                "<prosody pitch='+5%'>Okay,</prosody> <break time='200ms'/>",
                "<prosody rate='110%'>Moving on—</prosody> <break time='300ms'/>"
            ],
            'empathy': [
                "<prosody pitch='-3%' rate='95%'>I hear you,</prosody> <break time='400ms'/>",
                "<prosody pitch='-2%'>I totally get that,</prosody> <break time='400ms'/>",
                "<prosody rate='95%' pitch='-3%'>That makes sense,</prosody> <break time='400ms'/>",
                "<prosody pitch='-5%'>I understand,</prosody> <break time='400ms'/>",
                "<prosody rate='98%' pitch='-3%'>Yeah, no kidding,</prosody> <break time='400ms'/>"
            ]
        }
    
    def _define_scenarios(self) -> Dict[str, FallbackScenario]:
        """Define all fallback scenarios with SSML formatting"""
        return {
            'wrong_contact': {
                'patterns':[
                    r'wrong (person|number|contact)',
                    r"(i'm|im) not (the|in) (it|tech|support)",
                    r"don't (handle|deal with) (tech|it|systems)",
                    r'(pharmacy|medical|clinical) (staff|department)',
                    r'not my (department|area|job)'
                ],
                'responses': [
                    FallbackResponse(
                        message=(
                            "<prosody pitch='+5%' rate='105%'>Oh, got it!</prosody> <break time='400ms'/>"
                            "<prosody rate='98%' pitch='+3%'>So you're not the tech person—</prosody>" 
                            "<emphasis level='moderate'>who handles system updates today?</emphasis> "
                            "<break time='300ms'/><prosody rate='105%'>Could you maybe transfer me,</prosody> "
                            "<prosody pitch='+5%'>or give me their name so I can call direct?</prosody>"
                        ),
                        action='redirect',
                        log_note='Wrong contact - seeking correct person'
                    )
                ]
            },
            
            'busy_no_time': {
                'patterns':[
                    r'(too |really |super )?busy',
                    r"(don't|dont) have time",
                    r'call (me |back )?later',
                    r'middle of (something|shift)',
                    r'bad time',
                    r'swamped',
                    r'can\'t talk'
                ],
                'responses': [
                    FallbackResponse(
                        message=(
                            "<prosody pitch='-3%' rate='98%'>I totally get it—</prosody>"
                            "<prosody rate='110%'>Saturday night calls are the worst!</prosody> <break time='400ms'/>"
                            "<emphasis level='mild'>This is literally a two-minute thing,</emphasis> "
                            "<prosody pitch='+3%'>but</prosody> <prosody rate='95%'>if now's bad,</prosody> <break time='300ms'/>"
                            "<prosody pitch='+5%'>I can totally call back after shift change "
                            "or first thing tomorrow.</prosody> <break time='400ms'/>"
                            "<emphasis level='moderate'>What works better for you?</emphasis>"
                        ),
                        action='schedule',
                        log_note='User busy - offering callback options'
                    )
                ]
            },
            
            'info_not_handy': {
                'patterns':[
                    r"don't (know|have|remember)",
                    r'not sure',
                    r"can't (remember|recall|say)",
                    r'(need|have) to (check|look)',
                    r'information.*(not|dont have)',
                    r'let me (find|check|look)'
                ],
                'responses': [
                    FallbackResponse(
                        message=(
                            "<prosody pitch='+3%'>No problem at all!</prosody> <break time='400ms'/>"
                            "<prosody rate='105%'>If you don't have that handy,</prosody> "
                            "<prosody pitch='+5%'>a ballpark guess is totally fine—</prosody><break time='300ms'/>"
                            "<emphasis level='mild'>or even just 'not sure.'</emphasis> "
                            "<prosody rate='98%'>I'll mark it for the tech team to check.</prosody> "
                            "<break time='400ms'/><prosody pitch='+8%' rate='108%'>Let's keep moving—</prosody>"
                        ),
                        action='skip',
                        log_note='Info not available - accepting approximate answer'
                    )
                ]
            },
            
            'unaware_of_updates': {
                'patterns':[
                    r'what (update|patch|system)',
                    r"didn't know about",
                    r'nobody (told|mentioned|said)',
                    r'first.*(hearing|heard)',
                    r'not aware',
                    r'news to me',
                    r'what.*(talking about|mean)'
                ],
                'responses': [
                    FallbackResponse(
                        message=(
                            "<prosody pitch='+5%' rate='105%'>That's exactly why I'm calling!</prosody> <break time='400ms'/>"
                            "<emphasis level='moderate'>The update rolled out overnight—</emphasis>"
                            "<prosody rate='98%'>not everyone got the memo yet.</prosody> <break time='300ms'/>"
                            "<prosody pitch='+3%'>I'll mark your store for a fast-track briefing.</prosody> <break time='400ms'/>"
                            "<emphasis level='mild'>Meanwhile, can you tell me how your systems are running today?</emphasis>"
                        ),
                        action='continue',
                        log_note='User unaware of updates - providing context'
                    )
                ]
            },
            
            'policy_pushback': {
                'patterns':[
                    r'(why|what).*(need|want|asking)',
                    r'none of your business',
                    r'confidential',
                    r'not (allowed|supposed) to',
                    r'against (policy|rules)',
                    r'privacy',
                    r'security.*(concern|issue)'
                ],
                'responses': [
                    FallbackResponse(
                        message=(
                            "<prosody pitch='-2%' rate='95%'>I hear you—</prosody>"
                            "<emphasis level='mild'>it can feel like extra red tape.</emphasis> <break time='400ms'/>"
                            "<prosody pitch='+3%'>My role is just to document the status</prosody> "
                            "<prosody rate='105%'>so corporate can push resources to stores faster.</prosody> <break time='300ms'/>"
                            "<emphasis level='moderate'>Nothing sensitive needed—</emphasis>"
                            "<prosody rate='98%'>just checking if the basics are working.</prosody>"
                        ),
                        action='continue',
                        log_note='Policy concerns - simplifying request'
                    )
                ]
            },
            
            'technical_confusion': {
                'patterns':[
                    r"don't understand",
                    r'too technical',
                    r'what.*(mean|talking)',
                    r'confused',
                    r'lost me',
                    r'speak english',
                    r'layman.*(terms|language)'
                ],
                'responses': [
                    FallbackResponse(
                        message=(
                            "<prosody pitch='+3%' rate='95%'>Sorry—let me simplify!</prosody> <break time='400ms'/>"
                            "<emphasis level='moderate'>Basically,</emphasis> "
                            "<prosody rate='105%'>I just need to know if your computers are working normally.</prosody> "
                            "<break time='300ms'/><prosody pitch='+5%'>Nothing complicated!</prosody>"
                        ),
                        action='continue',
                        log_note='Technical confusion - simplifying language'
                    )
                ]
            },
            
            'hard_refusal': {
                'patterns':[
                    r'(stop|quit) (calling|bothering)',
                    r'take me off',
                    r'not interested',
                    r'goodbye',
                    r'hanging up',
                    r'(scam|spam|fake)',
                    r'report (you|this)'
                ],
                'responses': [
                    FallbackResponse(
                        message=(
                            "<prosody rate='105%'>Thanks for your time.</prosody> <break time='300ms'/>"
                            "<emphasis level='mild'>I'll note today's contact</emphasis> "
                            "<prosody rate='98%'>and let the tech team know to follow up through proper channels.</prosody> "
                            "<break time='400ms'/><prosody pitch='+3%'>Have a great evening!</prosody>"
                        ),
                        action='exit',
                        log_note='Hard refusal - safe exit'
                    )
                ]
            },
            
            'non_english': {
                'patterns':[
                    r'no (speak|hablo) english',
                    r'spanish',
                    r'translator',
                    r'interpret'
                ],
                'responses': [
                    FallbackResponse(
                        message=(
                            "<prosody rate='98%'>I understand.</prosody> <break time='400ms'/>"
                            "<emphasis level='mild'>I'll make a note</emphasis> "
                            "<prosody rate='105%'>and have someone from the bilingual support team reach out.</prosody> "
                            "<break time='300ms'/><prosody pitch='+3%'>Thank you!</prosody>"
                        ),
                        action='exit',
                        log_note='Language barrier - scheduling bilingual support'
                    )
                ]
            }
        }
    
    def handle_fallback(self, user_input: str, current_state: ConversationState) -> Optional[FallbackResponse]:
        """Check if user input matches any fallback scenario with natural response enhancement"""
        user_input_lower = user_input.lower()
        
        for scenario_name, scenario in self.scenarios.items():
            for pattern in scenario['patterns']:
                if re.search(pattern, user_input_lower):
                    # Return appropriate response based on context
                    response = scenario['responses'][0]  # Could randomize if multiple
                    
                    # Add natural fillers to make response more conversational
                    enhanced_message = self._add_natural_speech_patterns(response.message, scenario_name)
                    
                    return FallbackResponse(
                        message=enhanced_message,
                        action=response.action,
                        log_note=response.log_note
                    )
        
        return None
    
    def _add_natural_speech_patterns(self, message: str, scenario_type: str) -> str:
        """Add natural speech patterns to fallback messages based on scenario"""
        import random
        
        # Add empathy fillers for certain scenarios
        if scenario_type in ['busy_no_time', 'policy_pushback', 'technical_confusion']:
            empathy_filler = random.choice(self.natural_fillers['empathy'])
            message = f"{empathy_filler} {message}"
        
        # Add agreement fillers for positive scenarios
        elif scenario_type in ['info_not_handy', 'unaware_of_updates']:
            agreement_filler = random.choice(self.natural_fillers['agreement'])
            message = f"{agreement_filler} {message}"
        
        # Add slight hesitation for complex responses
        elif scenario_type in ['wrong_contact', 'hard_refusal']:
            hesitation_filler = random.choice(self.natural_fillers['hesitation'])
            message = f"{hesitation_filler} {message}"
        
        return message
    
    def get_recovery_prompt(self, scenario: str, current_state: ConversationState) -> str:
        """Get recovery prompt to return to main flow with natural transitions"""
        import random
        
        recovery_prompts = {
            'wrong_contact': (
                "<prosody pitch='+5%'>Great, thanks for connecting me!</prosody> <break time='400ms'/>"
                "<prosody rate='105%' pitch='+3%'>So—</prosody><emphasis level='moderate'>about that system check—</emphasis>"
            ),
            'busy_no_time': (
                "<prosody rate='108%' pitch='+8%'>Perfect, let's make this super quick then!</prosody> <break time='300ms'/>"
                "<prosody rate='112%'>Like, seriously fast—</prosody>"
            ),
            'info_not_handy': (
                "<prosody pitch='+3%'>No worries at all,</prosody> <break time='200ms'/>"
                "<prosody rate='108%'>moving on—</prosody> <break time='300ms'/>"
            ),
            'unaware_of_updates': (
                "<prosody rate='105%' pitch='+3%'>Alright, well—</prosody><break time='200ms'/>"
                "<prosody rate='108%'>let me just check a few basic things—</prosody> <break time='300ms'/>"
            ),
            'policy_pushback': (
                "<prosody pitch='+3%' rate='105%'>Got it, totally fair—</prosody><break time='200ms'/>"
                "<prosody rate='108%'>just the basic stuff then—</prosody> <break time='300ms'/>"
            )
        }
        
        # Add natural transition filler
        transition_filler = random.choice(self.natural_fillers['transition'])
        base_recovery = recovery_prompts.get(scenario, "<prosody rate='105%'>Let's continue—</prosody> <break time='300ms'/>")
        
        return f"{base_recovery} {transition_filler}"