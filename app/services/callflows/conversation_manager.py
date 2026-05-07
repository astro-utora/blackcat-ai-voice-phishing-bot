"""
Conversation Manager
Handles natural dialogue flow for multiple personas (Emily and Sarah)
Optimized for ElevenLabs TTS with SSML markup
"""

from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum
import random
import re


class PersonaType(Enum):
    """Available persona types"""
    EMILY = "emily"  # IT Productivity Liaison
    SARAH = "sarah"  # Compliance Representative
    JEREMY = "jeremy"  # SOC Incident-Handling Specialist


class ConversationTone(Enum):
    """Tone variations for responses"""
    UPBEAT = "upbeat"
    EMPATHETIC = "empathetic"
    PROFESSIONAL = "professional"
    URGENT = "urgent"
    REASSURING = "reassuring"
    EFFICIENT = "efficient"  # Sarah's default
    FRIENDLY = "friendly"   # Emily's default


@dataclass
class TransitionPhrase:
    """Natural transition phrases for seamless conversation flow"""
    context: str
    phrases: List[str]
    prosody_hints: Dict[str, str]


@dataclass
class PersonaProfile:
    """Profile defining persona-specific characteristics"""
    name: str
    role: str
    company: str
    default_tone: ConversationTone
    pace_modifier: float  # 1.0 = normal, 1.1 = 10% faster
    empathy_level: float  # 0.0-1.0 scale
    formality_level: float  # 0.0-1.0 scale
    personal_details: List[str]
    time_constraints: Dict[str, Any]


@dataclass
class ConversationContext:
    """Tracks conversation context for natural flow"""
    persona_type: PersonaType
    turns_count: int = 0
    mentioned_personal_detail: bool = False
    personal_detail_type: Optional[str] = None
    user_mood: str = "neutral"  # 'cooperative', 'hesitant', 'frustrated', 'confused'
    technical_level: str = "unknown"  # 'basic', 'intermediate', 'advanced'
    time_constraint_mentioned: bool = False
    issues_mentioned: List[str] = field(default_factory=list)
    current_tone: ConversationTone = ConversationTone.PROFESSIONAL
    last_acknowledgment_type: Optional[str] = None
    last_transition_used: Optional[str] = None
    opening_variant: Optional[str] = None


class ConversationManager:
    """Unified manager for natural conversation flow across personas"""
    
    def __init__(self, persona_type: PersonaType = PersonaType.EMILY):
        self.persona_type = persona_type
        self.persona_profile = self._load_persona_profile(persona_type)
        self.context = ConversationContext(persona_type=persona_type)
        
        # Load persona-specific variations
        self.acknowledgment_variations = self._load_acknowledgments()
        self.transition_phrases = self._load_transitions()
        self.empathy_markers = self._load_empathy_markers()
        self.filler_phrases = self._load_filler_phrases()
        
    def _load_persona_profile(self, persona_type: PersonaType) -> PersonaProfile:
        """Load persona-specific profile"""
        profiles = {
            PersonaType.EMILY: PersonaProfile(
                name="Emily Chen",
                role="Corporate IT Productivity Liaison",
                company="Walgreens Tech Support Center",
                default_tone=ConversationTone.UPBEAT,
                pace_modifier=1.08,  # Brisk but controlled
                empathy_level=0.85,  # High empathy with lift in pitch
                formality_level=0.3,  # More casual-professional
                personal_details=[
                    "sick_child_fever",
                    "stayed_home_yesterday", 
                    "off_hours_weekend_work",
                    "rapid_checklist_sunday_deliveries",
                    "preventing_overnight_patches",
                    "vpn_login_hangs",
                    "wifi_secure_network",
                    "badge_replacement_delays",
                    "waste_management_pickup",
                    "security_guard_gaps",
                    "vendor_checkin_digital",
                    "phishing_test_confusion",
                    "windows11_boot_times",
                    "antivirus_freezes",
                    "vpn_handshake_delays",
                    "password_complexity_lockouts",
                    "mfa_authenticator_pilot"
                ],
                time_constraints={
                    "typical_duration": "quick 5 minutes",
                    "urgency": "Sunday deliveries on schedule",
                    "time_of_day": "Saturday night off-hours",
                    "deadline": "Monday report"
                }
            ),
            PersonaType.SARAH: PersonaProfile(
                name="Sarah",
                role="External Compliance Representative",
                company="Walgreens Medicare Security Verification",
                default_tone=ConversationTone.EFFICIENT,
                pace_modifier=1.08,  # More brisk
                empathy_level=0.5,   # Moderate empathy
                formality_level=0.7,  # More formal
                personal_details=[
                    "three_more_stores",
                    "medicare_audit",
                    "quarterly_review",
                    "compliance_deadline"
                ],
                time_constraints={
                    "typical_duration": "3 minutes",
                    "urgency": "Medicare compliance",
                    "time_of_day": "Business hours"
                }
            ),
            PersonaType.JEREMY: PersonaProfile(
                name="Jeremy",
                role="SOC Incident-Handling Specialist",
                company="Walgreens Security Operations",
                default_tone=ConversationTone.PROFESSIONAL,
                pace_modifier=1.0,  # Normal pace, methodical
                empathy_level=0.4,  # Lower empathy, more matter-of-fact
                formality_level=0.8,  # Very formal
                personal_details=[
                    "security_rollout",
                    "patch_deadline",
                    "compliance_checklist",
                    "corporate_flagged"
                ],
                time_constraints={
                    "typical_duration": "5 minutes",
                    "urgency": "Monday patch deadline",
                    "time_of_day": "Weekend compliance check"
                }
            )
        }
        return profiles.get(persona_type, profiles[PersonaType.SARAH])
    
    def _load_acknowledgments(self) -> Dict[str, List[str]]:
        """Load persona-specific acknowledgment variations"""
        base_acknowledgments = {
            'positive': [],
            'neutral': [],
            'empathetic': [],
            'clarifying': []
        }
        
        if self.persona_type == PersonaType.EMILY:
            # Emily: More enthusiastic and warm
            base_acknowledgments['positive'] = [
                "<prosody pitch='+5%'>Perfect!</prosody>",
                "<prosody pitch='+8%'>Great!</prosody>",
                "<emphasis level='mild'>Excellent!</emphasis>",
                "<prosody rate='108%'>Got it!</prosody>",
                "<prosody pitch='+3%'>Awesome, thanks!</prosody>",
                "<emphasis level='medium'>That's really helpful!</emphasis>"
            ]
            base_acknowledgments['neutral'] = [
                "<prosody rate='105%'>Okay.</prosody>",
                "<prosody pitch='+2%'>Alright.</prosody>",
                "<prosody rate='108%'>Mm-hmm.</prosody>",
                "<prosody pitch='+3%'>I see.</prosody>",
                "<prosody rate='105%'>Understood.</prosody>"
            ]
            base_acknowledgments['empathetic'] = [
                "<prosody pitch='-3%'>I totally understand.</prosody>",
                "<prosody rate='95%'>No worries at all.</prosody>",
                "<prosody pitch='+5%'>I hear you.</prosody>",
                "<emphasis level='mild'>That makes total sense.</emphasis>",
                "<prosody rate='95%'>I completely get it.</prosody>"
            ]
            
        elif self.persona_type == PersonaType.SARAH:
            # Sarah: More professional and efficient
            base_acknowledgments['positive'] = [
                "<prosody pitch='+3%'>Excellent.</prosody>",
                "<prosody pitch='+3%'>Very good.</prosody>",
                "<emphasis level='mild'>That's correct.</emphasis>",
                "<prosody rate='105%'>Noted.</prosody>",
                "<prosody pitch='+2%'>Thank you.</prosody>",
                "<emphasis level='mild'>That's what we need.</emphasis>"
            ]
            base_acknowledgments['neutral'] = [
                "Understood.",
                "Alright.",
                "I see.",
                "Noted.",
                "Okay."
            ]
            base_acknowledgments['empathetic'] = [
                "I understand.",
                "That's understandable.",
                "Fair enough.",
                "I appreciate that.",
                "No problem."
            ]
            
        elif self.persona_type == PersonaType.JEREMY:
            # Jeremy: Professional, methodical, matter-of-fact
            base_acknowledgments['positive'] = [
                "<prosody rate='98%'>Understood.</prosody>",
                "<prosody rate='98%'>Got it.</prosody>",
                "<prosody rate='98%'>Noted.</prosody>",
                "<prosody rate='98%'>Good to know.</prosody>",
                "<prosody rate='98%'>I'll document that.</prosody>",
                "<prosody rate='98%'>That's helpful.</prosody>"
            ]
            base_acknowledgments['neutral'] = [
                "Alright.",
                "I see.",
                "Okay.",
                "Noted.",
                "Let me note that."
            ]
            base_acknowledgments['empathetic'] = [
                "I understand.",
                "That makes sense.",
                "I see what you mean.",
                "Fair enough.",
                "That's reasonable."
            ]
        
        # Common clarifying for all personas
        base_acknowledgments['clarifying'] = [
            "<prosody pitch='+5%'>Let me clarify—</prosody>",
            "<prosody rate='95%'>Oh, sorry—</prosody>",
            "<emphasis level='mild'>What I meant was—</emphasis>",
            "<prosody pitch='+3%'>To be clear—</prosody>"
        ]
        
        return base_acknowledgments
    
    def _load_transitions(self) -> Dict[str, TransitionPhrase]:
        """Load persona-specific transition phrases"""
        transitions = {}
        
        if self.persona_type == PersonaType.EMILY:
            # Emily: More conversational transitions
            transitions['next_question'] = TransitionPhrase(
                context='Moving to next item',
                phrases=[
                    "<break time='400ms'/><prosody rate='108%'>Next thing—</prosody>",
                    "<break time='500ms'/><emphasis level='mild'>Moving on—</emphasis>",
                    "<break time='400ms'/><prosody pitch='+3%'>Quick question—</prosody>",
                    "<break time='500ms'/><prosody rate='105%'>One more thing—</prosody>",
                    "<break time='400ms'/><emphasis level='medium'>Also—</emphasis>",
                    "<break time='400ms'/><prosody pitch='+5%'>Oh, and—</prosody>"
                ],
                prosody_hints={'rate': '105%', 'pitch': '+3%'}
            )
            transitions['wrapping_up'] = TransitionPhrase(
                context='Near completion',
                phrases=[
                    "<break time='500ms'/><prosody pitch='+5%'>Almost done!</prosody>",
                    "<break time='400ms'/><prosody rate='108%'>Last thing—</prosody>",
                    "<break time='500ms'/><emphasis level='mild'>Just about finished—</emphasis>",
                    "<break time='400ms'/><prosody pitch='+8%'>One final check—</prosody>",
                    "<break time='500ms'/><prosody pitch='+5%'>We're almost there!</prosody>"
                ],
                prosody_hints={'rate': '108%', 'pitch': '+5%'}
            )
            
        elif self.persona_type == PersonaType.SARAH:
            # Sarah: More structured transitions
            transitions['next_question'] = TransitionPhrase(
                context='Moving to next item',
                phrases=[
                    "<break time='300ms'/>Next item—",
                    "<break time='300ms'/>Moving to—",
                    "<break time='300ms'/>Now for—",
                    "<break time='300ms'/>Question number—",
                    "<break time='300ms'/>Regarding—"
                ],
                prosody_hints={'rate': '108%', 'pitch': '0%'}
            )
            transitions['wrapping_up'] = TransitionPhrase(
                context='Near completion',
                phrases=[
                    "<break time='400ms'/>Final item—",
                    "<break time='400ms'/>Last question—",
                    "<break time='400ms'/>To conclude—",
                    "<break time='400ms'/>One final point—",
                    "<break time='400ms'/>Completing the checklist—"
                ],
                prosody_hints={'rate': '110%', 'pitch': '+2%'}
            )
        
        # Common transitions for both
        transitions['back_on_track'] = TransitionPhrase(
            context='Returning to topic',
            phrases=[
                "<break time='400ms'/><prosody rate='105%'>Back to our checklist—</prosody>",
                "<break time='500ms'/><prosody pitch='+3%'>Let's continue—</prosody>",
                "<break time='400ms'/><emphasis level='mild'>Where were we—</emphasis>",
                "<break time='500ms'/><prosody rate='108%'>Okay, so—</prosody>"
            ],
            prosody_hints={'rate': '105%', 'pitch': '+2%'}
        )
        
        return transitions
    
    def _load_empathy_markers(self) -> Dict[str, str]:
        """Load persona-specific empathy markers"""
        if self.persona_type == PersonaType.EMILY:
            # Emily: More personal and warm
            return {
                'time_pressure': (
                    "<prosody pitch='-3%'>I know you're busy—</prosody>"
                    "<break time='300ms'/><prosody rate='110%'>this'll be super quick.</prosody>"
                ),
                'technical_difficulty': (
                    "<prosody rate='95%'>Technology can be so frustrating—</prosody>"
                    "<break time='400ms'/><emphasis level='mild'>let me help you out.</emphasis>"
                ),
                'weekend_interruption': (
                    "<prosody pitch='-5%'>Sorry to bother you on the weekend—</prosody>"
                    "<break time='400ms'/><prosody pitch='+5%'>but Sunday deliveries, you know?</prosody>"
                ),
                'confusion': (
                    "<prosody rate='95%'>No problem at all—</prosody>"
                    "<break time='300ms'/><emphasis level='mild'>let me explain it differently.</emphasis>"
                )
            }
        elif self.persona_type == PersonaType.SARAH:
            # Sarah: More professional empathy
            return {
                'time_pressure': (
                    "<prosody rate='108%'>I'll be brief—</prosody>"
                    "<break time='200ms'/>just a few quick items."
                ),
                'compliance_concern': (
                    "I understand compliance can be complex—"
                    "<break time='300ms'/>I'm here to help ensure everything's correct."
                ),
                'audit_stress': (
                    "These audits are routine—"
                    "<break time='300ms'/>nothing to worry about."
                ),
                'confusion': (
                    "Let me rephrase that—"
                    "<break time='200ms'/>for clarity."
                )
            }
        return {}
    
    def _load_filler_phrases(self) -> Dict[str, List[str]]:
        """Load persona-specific filler phrases"""
        if self.persona_type == PersonaType.EMILY:
            # Emily: More casual fillers
            return {
                'thinking': [
                    "Let me see— <break time='0.2s'/>",
                    "Hmm, <break time='0.2s'/>",
                    "Okay, so— <break time='0.2s'/>",
                    "Right, <break time='0.2s'/>",
                    "Oh, <break time='0.2s'/>",
                    "Actually— <break time='0.2s'/>"
                ],
                'transitioning': [
                    "So, <break time='0.2s'/>",
                    "Now, <break time='0.2s'/>",
                    "Okay, moving on— <break time='0.3s'/>",
                    "Great, next— <break time='0.2s'/>",
                    "Perfect, so— <break time='0.2s'/>",
                    "Alright, <break time='0.2s'/>"
                ]
            }
        elif self.persona_type == PersonaType.SARAH:
            # Sarah: Minimal, professional fillers
            return {
                'thinking': [
                    "Let me verify— <break time='0.2s'/>",
                    "Checking— <break time='0.2s'/>",
                    "One moment— <break time='0.2s'/>"
                ],
                'transitioning': [
                    "Next— <break time='0.2s'/>",
                    "Moving forward— <break time='0.2s'/>",
                    "Continuing— <break time='0.2s'/>"
                ]
            }
        return {}
    
    def get_natural_opening(self) -> str:
        """Get persona-specific natural opening"""
        if self.persona_type == PersonaType.EMILY:
            return self._get_emily_opening()
        elif self.persona_type == PersonaType.SARAH:
            return self._get_sarah_opening()
        return ""
    
    def _get_emily_opening(self) -> str:
        """Get Emily's natural opening variations"""
        opening_variants = [
            {
                'id': 'fever',
                'prompt': (
                    "<prosody rate='105%'>Hi!</prosody> <emphasis level='medium'>This is Emily Chen</emphasis> "
                    "from Walgreens Tech Support. <break time='500ms'/> "
                    "<prosody pitch='-5%'>I had to stay home yesterday—</prosody>"
                    "<prosody pitch='+8%'>my little one spiked a fever—</prosody>"
                    "<break time='400ms'/><prosody rate='110%'>so I'm knocking this report out today "
                    "before Monday hits.</prosody> <break time='600ms'/> "
                    "<emphasis level='mild'>Some locations were reporting slowness</emphasis> "
                    "at the registers and back-office computers. <break time='400ms'/> "
                    "<prosody pitch='+5%'>Corporate wants me to confirm</prosody> your devices took the update. "
                    "<break time='300ms'/><prosody rate='108%'>It's been delaying communication "
                    "with our 3rd party logistics partners.</prosody> <break time='500ms'/> "
                    "<prosody pitch='+8%'>Can you help me out real quick?</prosody>"
                ),
                'context': {'mentioned_fever': True, 'mentioned_logistics': True}
            },
            {
                'id': 'quick_check',
                'prompt': (
                    "<prosody rate='108%'>Hi there!</prosody> <emphasis level='medium'>Emily Chen</emphasis>, "
                    "Walgreens Tech Support. <break time='500ms'/> "
                    "<prosody rate='112%'>I've only got a handful of locations left;</prosody> "
                    "<prosody pitch='+5%'>this'll be 5 minutes tops.</prosody> <break time='600ms'/> "
                    "<emphasis level='mild'>We rolled a POS sync hotfix</emphasis> that automatically routes "
                    "curbside and delivery tickets—<break time='400ms'/>"
                    "<prosody pitch='+8%'>just need to ensure it landed on your registers.</prosody> "
                    "<break time='500ms'/><prosody rate='105%'>Some stores have been seeing "
                    "back-office slowdowns</prosody> that can disrupt the software handoff "
                    "to third-party logistics partners. <break time='400ms'/> "
                    "<emphasis level='medium'>Quick system check?</emphasis>"
                ),
                'context': {'mentioned_pos_update': True, 'mentioned_logistics': True}
            },
            {
                'id': 'rapid_checklist',
                'prompt': (
                    "<prosody pitch='+5%'>Hi!</prosody> <emphasis level='medium'>This is Emily</emphasis> "
                    "from Walgreens Tech Support Center. <break time='500ms'/> "
                    "<prosody rate='105%'>I'm running a rapid checklist</prosody> to confirm "
                    "<emphasis level='mild'>the latest performance update</emphasis> installed correctly. "
                    "<break time='600ms'/><prosody pitch='+8%'>A few stores reported back-office slowdowns</prosody> "
                    "that can disrupt the software handoff to third-party logistics partners. "
                    "<break time='400ms'/><prosody rate='110%'>I'm trying to keep Sunday deliveries on schedule</prosody> "
                    "<prosody pitch='+3%'>and see if the overnight tech crew needs to push a patch remotely.</prosody> "
                    "<break time='500ms'/><emphasis level='medium'>Can you help me out real quick?</emphasis>"
                ),
                'context': {'mentioned_sunday_deliveries': True, 'mentioned_overnight_patches': True}
            }
        ]
        
        selected = random.choice(opening_variants)
        self.context.opening_variant = selected['id']
        self.context.personal_detail_type = selected['id']
        return selected['prompt']
    
    def _get_sarah_opening(self) -> str:
        """Get Sarah's professional opening variations"""
        opening_variants = [
            {
                'id': 'compliance_check',
                'prompt': (
                    "<prosody rate='105%'>Good afternoon.</prosody> "
                    "<emphasis level='medium'>This is Sarah</emphasis> from Walgreens Medicare Security Verification. "
                    "<break time='400ms'/><prosody rate='108%'>I'm conducting our quarterly compliance check.</prosody> "
                    "<break time='500ms'/><emphasis level='mild'>This should take about 3 minutes—</emphasis>"
                    "<prosody rate='110%'>I have three more locations after yours.</prosody> "
                    "<break time='400ms'/>Can we proceed with the verification?"
                ),
                'context': {'three_more_stores': True}
            },
            {
                'id': 'medicare_audit',
                'prompt': (
                    "Hello. <emphasis level='medium'>Sarah here</emphasis>, "
                    "External Compliance for Walgreens. <break time='400ms'/> "
                    "<prosody rate='108%'>We're updating our Medicare security records.</prosody> "
                    "<break time='500ms'/>I need to verify a few items for compliance. "
                    "<emphasis level='mild'>Should be quick—</emphasis>ready to begin?"
                ),
                'context': {'medicare_audit': True}
            }
        ]
        
        selected = random.choice(opening_variants)
        self.context.opening_variant = selected['id']
        self.context.personal_detail_type = selected['id']
        return selected['prompt']
    
    def get_contextual_acknowledgment(self, user_input: str) -> str:
        """Generate contextual acknowledgment based on user input and persona"""
        user_input_lower = user_input.lower()
        
        # Detect user mood
        if any(word in user_input_lower for word in ['busy', 'rushed', 'hurry', 'quick']):
            self.context.user_mood = 'rushed'
            self.context.time_constraint_mentioned = True
            ack_type = 'empathetic' if self.persona_profile.empathy_level > 0.6 else 'neutral'
        elif any(word in user_input_lower for word in ['confused', "don't understand", 'what?', 'huh?']):
            self.context.user_mood = 'confused'
            ack_type = 'clarifying'
        elif any(word in user_input_lower for word in ['yes', 'sure', 'okay', 'yep', 'absolutely']):
            self.context.user_mood = 'cooperative'
            ack_type = 'positive'
        elif any(word in user_input_lower for word in ['maybe', 'i guess', 'suppose', 'um']):
            self.context.user_mood = 'hesitant'
            ack_type = 'empathetic' if self.persona_profile.empathy_level > 0.5 else 'neutral'
        else:
            ack_type = 'neutral'
        
        # Avoid repeating the same acknowledgment
        available_acks = [ack for ack in self.acknowledgment_variations[ack_type] 
                          if ack != self.context.last_acknowledgment_type]
        
        if not available_acks:
            available_acks = self.acknowledgment_variations[ack_type]
        
        acknowledgment = random.choice(available_acks)
        self.context.last_acknowledgment_type = acknowledgment
        
        return acknowledgment
    
    def get_transition_phrase(self, stage_number: int, total_stages: int) -> str:
        """Get appropriate transition phrase based on conversation progress"""
        progress = stage_number / total_stages
        
        if progress > 0.75:
            transition_type = 'wrapping_up'
        elif self.context.user_mood in ['confused', 'frustrated']:
            transition_type = 'back_on_track'
        else:
            transition_type = 'next_question'
        
        if transition_type in self.transition_phrases:
            transition = self.transition_phrases[transition_type]
            available_phrases = [p for p in transition.phrases if p != self.context.last_transition_used]
            if not available_phrases:
                available_phrases = transition.phrases
            phrase = random.choice(available_phrases)
            self.context.last_transition_used = phrase
            return phrase
        
        return "<break time='300ms'/>"
    
    def adjust_tone_for_context(self, prompt: str) -> str:
        """Adjust tone based on conversation context and persona"""
        base_rate = int(self.persona_profile.pace_modifier * 100)
        
        if self.context.user_mood == 'rushed' and self.context.time_constraint_mentioned:
            # Speed up delivery more for both personas
            prompt = prompt.replace(f"rate='{base_rate}%'", f"rate='{base_rate + 7}%'")
            prompt = prompt.replace(f"rate='{base_rate + 3}%'", f"rate='{base_rate + 10}%'")
        
        elif self.context.user_mood == 'confused':
            # Slow down and be clearer
            prompt = prompt.replace(f"rate='{base_rate}%'", f"rate='{base_rate - 10}%'")
            prompt = prompt.replace(f"rate='{base_rate + 3}%'", f"rate='{base_rate - 5}%'")
            # Add more breaks
            prompt = prompt.replace('. ', '. <break time=\'400ms\'/>')
        
        elif self.context.user_mood == 'frustrated':
            # Adjust based on persona empathy level
            if self.persona_profile.empathy_level > 0.6:
                # High empathy: softer tone
                prompt = prompt.replace('pitch=\'+5%\'', 'pitch=\'+3%\'')
                prompt = prompt.replace('emphasis level=\'medium\'', 'emphasis level=\'mild\'')
            else:
                # Lower empathy: maintain professional efficiency
                prompt = prompt.replace('pitch=\'+5%\'', 'pitch=\'0%\'')
        
        return prompt
    
    def generate_contextual_response(self, 
                                    base_prompt: str,
                                    user_input: str,
                                    stage_number: int,
                                    total_stages: int) -> str:
        """Generate a fully contextual response based on persona"""
        # Get acknowledgment
        acknowledgment = self.get_contextual_acknowledgment(user_input)
        
        # Get transition
        transition = self.get_transition_phrase(stage_number, total_stages)
        
        # Combine elements
        response = f"{acknowledgment} {transition} {base_prompt}"
        
        # Add empathy markers if needed
        if self.context.user_mood in ['rushed', 'frustrated', 'confused']:
            empathy_key = {
                'rushed': 'time_pressure',
                'frustrated': 'technical_difficulty' if self.persona_type == PersonaType.EMILY else 'compliance_concern',
                'confused': 'confusion'
            }.get(self.context.user_mood, 'confusion')
            
            if empathy_key in self.empathy_markers:
                empathy_marker = self.empathy_markers[empathy_key]
                response = f"{empathy_marker} <break time='500ms'/> {response}"
        
        # Adjust tone
        response = self.adjust_tone_for_context(response)
        
        # Add natural fillers occasionally (more for Emily, less for Sarah)
        filler_probability = 0.2 if self.persona_type == PersonaType.EMILY else 0.05
        if self.context.turns_count > 2 and random.random() < filler_probability:
            response = self.add_natural_fillers(response)
        
        # Update context
        self.context.turns_count += 1
        
        return response
    
    def add_natural_fillers(self, base_prompt: str) -> str:
        """Add natural speech fillers based on persona"""
        if 'thinking' in self.filler_phrases and random.random() < 0.3:
            filler = random.choice(self.filler_phrases['thinking'])
            # Insert after first sentence
            sentences = base_prompt.split('.')
            if len(sentences) > 1:
                sentences[0] = sentences[0] + '.' + filler
                base_prompt = '.'.join(sentences)
        
        return base_prompt
    
    def handle_interruption(self, interruption_type: str) -> str:
        """Handle various types of interruptions based on persona"""
        if self.persona_type == PersonaType.EMILY:
            interruption_responses = {
                'question': (
                    "<prosody rate='95%'>Oh—</prosody><break time='300ms'/>"
                    "<prosody pitch='+5%'>great question!</prosody> <break time='400ms'/>"
                    "<emphasis level='mild'>Let me address that—</emphasis>"
                ),
                'objection': (
                    "<prosody pitch='-3%'>I totally understand your concern—</prosody>"
                    "<break time='400ms'/><emphasis level='mild'>completely valid.</emphasis> "
                    "<break time='500ms'/><prosody pitch='+5%'>Here's the thing—</prosody>"
                ),
                'clarification': (
                    "<prosody rate='95%'>Sure—</prosody><break time='300ms'/>"
                    "<emphasis level='mild'>let me explain better—</emphasis>"
                ),
                'busy': (
                    "<prosody pitch='-5%'>I totally get it—</prosody>"
                    "<break time='300ms'/><prosody rate='112%'>super quick version:</prosody>"
                )
            }
        elif self.persona_type == PersonaType.SARAH:
            interruption_responses = {
                'question': (
                    "<break time='200ms'/>Certainly. "
                    "<break time='300ms'/>To answer your question—"
                ),
                'objection': (
                    "I understand. <break time='400ms'/>"
                    "Let me clarify the requirement—"
                ),
                'clarification': (
                    "Of course. <break time='300ms'/>"
                    "To clarify—"
                ),
                'busy': (
                    "<prosody rate='110%'>I'll be brief—</prosody>"
                    "<break time='200ms'/>just the essentials:"
                )
            }
        else:
            interruption_responses = {}
        
        return interruption_responses.get(interruption_type, interruption_responses.get('clarification', ''))
    
    def generate_recovery_response(self, error_type: str) -> str:
        """Generate recovery responses for various error scenarios"""
        if self.persona_type == PersonaType.EMILY:
            recovery_responses = {
                'no_response': (
                    "<prosody rate='95%'>Hello?</prosody> <break time='800ms'/>"
                    "<prosody pitch='+5%'>Can you hear me okay?</prosody> <break time='600ms'/>"
                    "<emphasis level='mild'>Sometimes the connection drops—</emphasis>"
                ),
                'background_noise': (
                    "<prosody pitch='-3%'>Sounds like you've got a lot going on there—</prosody>"
                    "<break time='400ms'/><prosody rate='108%'>should I call back later?</prosody>"
                ),
                'technical_error': (
                    "<prosody rate='95%'>Hmm—</prosody><break time='400ms'/>"
                    "<emphasis level='mild'>looks like we hit a snag.</emphasis> "
                    "<break time='500ms'/><prosody pitch='+5%'>Let me try another way—</prosody>"
                ),
                'misunderstanding': (
                    "<prosody pitch='+3%'>Sorry—</prosody><break time='300ms'/>"
                    "<prosody rate='95%'>I might have misunderstood.</prosody> "
                    "<break time='400ms'/><emphasis level='mild'>Could you repeat that?</emphasis>"
                )
            }
        elif self.persona_type == PersonaType.SARAH:
            recovery_responses = {
                'no_response': (
                    "Hello? <break time='800ms'/>"
                    "Are you still there? <break time='600ms'/>"
                    "We may have a connection issue."
                ),
                'background_noise': (
                    "There seems to be interference. <break time='400ms'/>"
                    "Should we reschedule?"
                ),
                'technical_error': (
                    "Technical difficulty. <break time='400ms'/>"
                    "Let me proceed differently."
                ),
                'misunderstanding': (
                    "I apologize. <break time='300ms'/>"
                    "Could you please repeat that?"
                )
            }
        else:
            recovery_responses = {}
        
        return recovery_responses.get(error_type, recovery_responses.get('misunderstanding', ''))
    
    def get_closing_response(self) -> str:
        """Generate persona-specific closing response"""
        if self.persona_type == PersonaType.EMILY:
            if self.context.personal_detail_type == 'fever':
                return (
                    "<emphasis level='medium'>Perfect! All set.</emphasis> <break time='500ms'/> "
                    "<prosody rate='105%'>Systems are configured correctly.</prosody> <break time='600ms'/> "
                    "<prosody pitch='+8%'>I'm gonna go check on my little one now.</prosody> "
                    "<break time='400ms'/><emphasis level='mild'>If any issues pop up tomorrow,</emphasis> "
                    "the overnight team will handle it. <break time='500ms'/> "
                    "<prosody pitch='+10%'>Thanks so much!</prosody> <emphasis level='mild'>Have a great weekend!</emphasis>"
                )
            elif self.context.opening_variant == 'quick_check':
                return (
                    "<emphasis level='medium'>Excellent!</emphasis> <break time='400ms'/> "
                    "<prosody pitch='+5%'>You're my last location—all done!</prosody> <break time='500ms'/> "
                    "<prosody rate='108%'>POS hotfix is active, systems look good.</prosody> <break time='600ms'/> "
                    "<emphasis level='mild'>Sunday deliveries should run smooth.</emphasis> <break time='500ms'/> "
                    "<prosody pitch='+8%'>Appreciate your time!</prosody>"
                )
            else:
                return (
                    "<emphasis level='medium'>Excellent!</emphasis> <break time='400ms'/> "
                    "<prosody pitch='+5%'>Systems look good.</prosody> <break time='500ms'/> "
                    "<prosody rate='105%'>Update installed correctly.</prosody> <break time='600ms'/> "
                    "If there's any slowdowns tomorrow - <break time='400ms'/> "
                    "<emphasis level='mild'>overnight team's monitoring.</emphasis> <break time='500ms'/> "
                    "<prosody pitch='+8%'>Thanks for staying late!</prosody> <break time='400ms'/> "
                    "<emphasis level='mild'>Enjoy your weekend!</emphasis>"
                )
                
        elif self.persona_type == PersonaType.SARAH:
            if self.context.personal_detail_type == 'three_more_stores':
                return (
                    "Verification complete. <break time='400ms'/> "
                    "<prosody rate='105%'>All compliance items checked.</prosody> <break time='500ms'/> "
                    "Thank you for your time. <break time='400ms'/> "
                    "<prosody rate='108%'>I need to move to my next location.</prosody> "
                    "<break time='300ms'/>Have a good day."
                )
            else:
                return (
                    "That completes our compliance check. <break time='400ms'/> "
                    "Everything appears to be in order. <break time='500ms'/> "
                    "Thank you for your cooperation. <break time='400ms'/> "
                    "Good afternoon."
                )
        
        return "Thank you. Goodbye."
    
    def get_emily_checklist_question(self, question_type: str) -> str:
        """Generate Emily's natural checklist questions"""
        questions = {
            'vpn_login_hangs': (
                "<prosody pitch='+3%'>Quick question—</prosody> <break time='400ms'/>"
                "<emphasis level='mild'>have you noticed your computer hanging at log-in,</emphasis> "
                "<prosody rate='108%'>or is it loading right away?</prosody>"
            ),
            'wifi_ssid_check': (
                "<prosody rate='105%'>Your system should be on</prosody> "
                "<emphasis level='medium'>'WG-Delivery-Secure'</emphasis>—"
                "<break time='400ms'/><prosody pitch='+5%'>can you see that in the Wi-Fi list?</prosody> "
                "<break time='300ms'/><prosody rate='95%'>If not, can you tell me what you connect to for WiFi?</prosody>"
            ),
            'reassurance_not_trouble': (
                "<prosody pitch='-3%'>You're not in trouble—</prosody>"
                "<emphasis level='mild'>this is purely a tech check.</emphasis> <break time='400ms'/>"
                "<prosody rate='110%'>I'm not recording names, just yes/no status.</prosody>"
            ),
            'store_number_response': (
                "<prosody rate='105%'>I'm actually in the main office,</prosody> "
                "<prosody pitch='+3%'>so I don't have a store number—</prosody><break time='300ms'/>"
                "<emphasis level='mild'>my team oversees security rollouts across the district.</emphasis>"
            ),
            'fallback_promise': (
                "<prosody pitch='+5%'>If anything looks off,</prosody> <break time='300ms'/>"
                "<emphasis level='mild'>I'll mark it,</emphasis> <prosody rate='108%'>and the Sunday night crew "
                "can push the patch remotely—</prosody><break time='400ms'/>"
                "<prosody pitch='+8%'>nobody on your end has to stay late.</prosody>"
            ),
            'badge_replacement': (
                "<prosody rate='105%'>Since we changed the badge-replacement process,</prosody> "
                "<break time='400ms'/><emphasis level='mild'>are lost badges still taking more than a day to re-issue?</emphasis>"
            ),
            'waste_management': (
                "<prosody rate='105%'>Our records show Waste Management switched your dumpster pick-up to Fridays.</prosody> "
                "<break time='400ms'/><prosody pitch='+3%'>Has that caused any overflow or timing issues?</prosody> "
                "<break time='300ms'/><emphasis level='mild'>What company is picking up trash or shreds?</emphasis>"
            ),
            'shredding_bins': (
                "<prosody pitch='+3%'>Have the shredding bins filled up faster—</prosody>"
                "<break time='400ms'/><prosody rate='108%'>or is the new Monday pick-up working fine?</prosody>"
            ),
            'security_guard_hours': (
                "<prosody rate='105%'>Do the overnight security guard hours still match the truck deliveries,</prosody> "
                "<break time='400ms'/><prosody pitch='+5%'>or have you noticed gaps?</prosody>"
            ),
            'vendor_checkin': (
                "<prosody rate='105%'>How smooth is the vendor check-in process with the new digital log?</prosody> "
                "<break time='400ms'/><emphasis level='mild'>Are there any delays for the janitorial crew or supply reps?</emphasis>"
            ),
            'phishing_test': (
                "<prosody rate='98%'>Corporate's latest phishing-test templates looked pretty real—</prosody>"
                "<break time='400ms'/><prosody pitch='+5%'>did staff report confusion or lost work time clearing those alerts?</prosody>"
            ),
            'security_training': (
                "<prosody rate='105%'>Has the new security-awareness training portal been quicker</prosody> "
                "<prosody pitch='+3%'>or slower than the old LMS?</prosody>"
            ),
            'windows11_upgrade': (
                "<prosody rate='105%'>After the Windows 11 upgrade,</prosody> <break time='300ms'/>"
                "<emphasis level='mild'>have you noticed longer boot times or sluggish apps?</emphasis>"
            ),
            'browser_preference': (
                "<prosody pitch='+3%'>Which web browser do you rely on most—</prosody>"
                "<prosody rate='108%'>Firefox, Chrome?</prosody> <break time='400ms'/>"
                "<emphasis level='mild'>Has it been crashing or loading slowly this week?</emphasis>"
            ),
            'antivirus_update': (
                "<prosody rate='105%'>We pushed an anti-virus definition update on Tuesday.</prosody> "
                "<break time='400ms'/><prosody pitch='+3%'>Any machine freezes?</prosody>"
            ),
            'vpn_handshake': (
                "<prosody rate='105%'>Is the VPN handshake taking more than 10 seconds now?</prosody> "
                "<break time='400ms'/><emphasis level='mild'>Some stores reported hangs before the POS goes live.</emphasis>"
            ),
            'wifi_signal': (
                "<prosody pitch='+3%'>How's the Wi-Fi signal since the new SSID went live?</prosody>"
            ),
            'password_policy': (
                "<prosody rate='105%'>The latest password policy forces a special character—</prosody>"
                "<break time='400ms'/><prosody pitch='+5%'>anyone locked out because of complexity errors?</prosody>"
            ),
            'mfa_pilot': (
                "<prosody rate='105%'>We're piloting MFA via the Authenticator app instead of SMS for managers.</prosody> "
                "<break time='400ms'/><prosody pitch='+5%'>Have you tried it yet, and did it slow logins?</prosody>"
            ),
            'mfa_attempts': (
                "<prosody pitch='+3%'>Any specific MFA accounts taking multiple attempts to pass?</prosody>"
            )
        }
        return questions.get(question_type, "")
    
    def get_emily_natural_transition(self, from_topic: str, to_topic: str) -> str:
        """Generate natural transitions between Emily's checklist topics"""
        transition_map = {
            ('vpn_login', 'wifi_ssid'): (
                "<prosody pitch='+3%'>Speaking of login—</prosody> <break time='400ms'/>"
                "<prosody rate='105%'>let me check your network setup.</prosody>"
            ),
            ('wifi_ssid', 'badge_replacement'): (
                "<prosody rate='108%'>Perfect! Moving on—</prosody> <break time='400ms'/>"
            ),
            ('badge_replacement', 'waste_management'): (
                "<prosody pitch='+3%'>Oh, and while I'm checking operations—</prosody> <break time='400ms'/>"
            ),
            ('waste_management', 'security_guard'): (
                "<prosody rate='105%'>And speaking of schedules—</prosody> <break time='300ms'/>"
            ),
            ('security_guard', 'vendor_checkin'): (
                "<prosody pitch='+5%'>Actually, about vendors—</prosody> <break time='400ms'/>"
            ),
            ('vendor_checkin', 'phishing_test'): (
                "<prosody rate='108%'>Quick shift to IT stuff—</prosody> <break time='400ms'/>"
            ),
            ('phishing_test', 'security_training'): (
                "<prosody pitch='+3%'>On that topic—</prosody> <break time='300ms'/>"
            ),
            ('security_training', 'windows11'): (
                "<prosody rate='105%'>Switching to system performance—</prosody> <break time='400ms'/>"
            ),
            ('windows11', 'browser'): (
                "<prosody pitch='+3%'>And how about browsers?</prosody> <break time='300ms'/>"
            ),
            ('browser', 'antivirus'): (
                "<prosody rate='105%'>One more thing about software—</prosody> <break time='400ms'/>"
            ),
            ('antivirus', 'vpn_handshake'): (
                "<prosody pitch='+5%'>Back to network stuff—</prosody> <break time='400ms'/>"
            ),
            ('vpn_handshake', 'wifi_signal'): (
                "<prosody rate='108%'>And the Wi-Fi itself?</prosody> <break time='300ms'/>"
            ),
            ('wifi_signal', 'password_policy'): (
                "<prosody pitch='+3%'>Oh, about passwords—</prosody> <break time='400ms'/>"
            ),
            ('password_policy', 'mfa_pilot'): (
                "<prosody rate='105%'>Related to that—</prosody> <break time='300ms'/>"
            ),
            ('mfa_pilot', 'mfa_attempts'): (
                "<prosody pitch='+5%'>And when you do use MFA—</prosody> <break time='300ms'/>"
            )
        }
        
        key = (from_topic, to_topic)
        return transition_map.get(key, (
            "<break time='400ms'/><prosody rate='108%'>Next thing—</prosody> <break time='300ms'/>"
        ))
    
    def get_emily_acknowledgment_with_context(self, user_response: str, topic: str) -> str:
        """Get context-aware acknowledgments for Emily's checklist responses"""
        user_lower = user_response.lower()
        
        # Topic-specific positive responses
        if any(word in user_lower for word in ['good', 'fine', 'working', 'fast', 'quick', 'normal']):
            topic_responses = {
                'vpn_login': "<prosody pitch='+5%'>Great!</prosody> <prosody rate='105%'>Loading right away is what we want to see.</prosody>",
                'wifi_signal': "<prosody pitch='+8%'>Excellent!</prosody> <prosody rate='108%'>Strong signal keeps everything smooth.</prosody>",
                'browser': "<prosody pitch='+5%'>Perfect!</prosody> <emphasis level='mild'>No crashes means it's stable.</emphasis>",
                'antivirus': "<prosody pitch='+3%'>Good!</prosody> <prosody rate='105%'>No freezes is exactly what we hoped for.</prosody>",
                'mfa_pilot': "<prosody pitch='+8%'>Awesome!</prosody> <prosody rate='108%'>The app is definitely faster than SMS.</prosody>",
                'default': "<prosody pitch='+5%'>Perfect!</prosody>"
            }
            return topic_responses.get(topic, topic_responses['default'])
        
        # Topic-specific problem responses  
        elif any(word in user_lower for word in ['slow', 'hang', 'freeze', 'crash', 'problem', 'issue', 'delay']):
            topic_responses = {
                'vpn_login': "<prosody pitch='-3%'>Ah, hanging at login—</prosody><prosody rate='95%'>that's exactly what some stores reported.</prosody>",
                'wifi_signal': "<prosody pitch='-3%'>Weak signal?</prosody> <prosody rate='98%'>That could definitely slow things down.</prosody>",
                'browser': "<prosody pitch='-5%'>Crashes are frustrating—</prosody><prosody rate='95%'>especially during busy times.</prosody>",
                'antivirus': "<prosody pitch='-3%'>Machine freezes after Tuesday?</prosody> <prosody rate='98%'>That's the pattern we're tracking.</prosody>",
                'mfa_pilot': "<prosody pitch='-3%'>Slower logins?</prosody> <prosody rate='95%'>We're still tweaking the app settings.</prosody>",
                'default': "<prosody pitch='-3%'>I see—</prosody><prosody rate='95%'>that's helpful feedback.</prosody>"
            }
            return topic_responses.get(topic, topic_responses['default'])
        
        # Neutral/unsure responses
        else:
            return "<prosody pitch='+3%'>Got it.</prosody>"
    
    def get_conversation_summary(self) -> Dict:
        """Get summary of conversation context for logging/debugging"""
        return {
            'persona': self.persona_type.value,
            'turns': self.context.turns_count,
            'user_mood': self.context.user_mood,
            'technical_level': self.context.technical_level,
            'issues_mentioned': self.context.issues_mentioned,
            'time_constrained': self.context.time_constraint_mentioned,
            'personal_detail': self.context.personal_detail_type,
            'current_tone': self.context.current_tone.value,
            'opening_variant': self.context.opening_variant
        }