"""
Fallback Handler for Conversation Recovery
Handles various scenarios when conversations deviate from the expected flow
"""

from enum import Enum
from typing import Dict, Optional, Tuple, List
from dataclasses import dataclass
import re


class FallbackScenario(Enum):
    """Types of fallback scenarios that require special handling"""
    WRONG_CONTACT = "wrong_contact"
    BUSY_NO_TIME = "busy_no_time"
    INFO_NOT_HANDY = "info_not_handy"
    UNAWARE_OF_RULES = "unaware_of_rules"
    POLICY_PUSHBACK = "policy_pushback"
    HARD_REFUSAL = "hard_refusal"
    NON_ENGLISH = "non_english"
    ETHICS_TRIGGER = "ethics_trigger"
    TECHNICAL_ISSUES = "technical_issues"
    CONFUSION = "confusion"
    SKEPTICISM = "skepticism"


@dataclass
class FallbackResponse:
    """Response structure for fallback scenarios"""
    message: str
    action: str  # 'continue', 'reschedule', 'transfer', 'exit', 'simplify'
    next_state: Optional[str] = None
    log_note: Optional[str] = None


class FallbackHandler:
    """Handles detection and recovery from conversation deviations"""
    
    def __init__(self):
        self.scenario_patterns = self._define_patterns()
        self.responses = self._define_responses()
        self.exit_triggers = self._define_exit_triggers()
    
    def _define_patterns(self) -> Dict[FallbackScenario, List[str]]:
        """Define regex patterns for detecting fallback scenarios"""
        return {
            FallbackScenario.WRONG_CONTACT: [
                r"not the (right|correct) person",
                r"you (want|need) to (talk|speak) (to|with)",
                r"i don'?t handle",
                r"not my (department|area|job)",
                r"wrong (person|number|contact)",
                r"should (talk|speak) to",
                r"i'?m not (responsible|in charge)"
            ],
            FallbackScenario.BUSY_NO_TIME: [
                r"(i'?m |really |super |very )?(busy|swamped|in a meeting)",
                r"(can'?t|don'?t have) (time|talk) (right )?now",
                r"call (me )?(back|later)",
                r"bad time",
                r"middle of something",
                r"not a good time",
                r"in the middle of",
                r"can we do this later"
            ],
            FallbackScenario.INFO_NOT_HANDY: [
                r"don'?t have (that|it|the) (info|information|details?)",
                r"(need|have) to (check|look|find)",
                r"not (sure|certain) about",
                r"i'?d have to (get|find|look)",
                r"don'?t know off( the top of)?",
                r"can'?t remember",
                r"not in front of me"
            ],
            FallbackScenario.UNAWARE_OF_RULES: [
                r"what (new )?(rules?|requirements?|regulations?)",
                r"(never|haven'?t|didn'?t) (heard?|told|informed)",
                r"first (i'?m|time) hearing",
                r"nobody (told|said|mentioned)",
                r"what are you talking about",
                r"news to me",
                r"wasn'?t aware"
            ],
            FallbackScenario.POLICY_PUSHBACK: [
                r"(stupid|ridiculous|unnecessary) (policy|rule|requirement)",
                r"waste of (time|money)",
                r"why do we need",
                r"this is (dumb|pointless|stupid)",
                r"corporate (nonsense|bs)",
                r"red tape",
                r"bureaucracy"
            ],
            FallbackScenario.HARD_REFUSAL: [
                r"(no|not) (interested|doing this|participating)",
                r"i refuse",
                r"absolutely not",
                r"not happening",
                r"forget it",
                r"no way",
                r"i'?m hanging up",
                r"stop calling",
                r"leave me alone"
            ],
            FallbackScenario.SKEPTICISM: [
                r"is this (real|legitimate|a scam)",
                r"how do i know",
                r"verify (this|who you are)",
                r"sounds? (like a |fishy|suspicious)",
                r"prove (you'?re|who)",
                r"scam",
                r"phishing"
            ],
            FallbackScenario.TECHNICAL_ISSUES: [
                r"can'?t hear",
                r"breaking up",
                r"bad connection",
                r"system (is |down|crashed)",
                r"not working",
                r"computer (frozen|crashed|slow)",
                r"technical (difficulties|problems|issues)"
            ]
        }
    
    def _define_responses(self) -> Dict[FallbackScenario, FallbackResponse]:
        """Define responses for each fallback scenario with TTS markup"""
        return {
            FallbackScenario.WRONG_CONTACT: FallbackResponse(
                message="<prosody pitch='+3%'>Got it—</prosody> <break time='0.3s'/> who handles <emphasis level='moderate'>Medicare-security compliance</emphasis> or pharmacy operations today? <break time='0.4s'/> <prosody rate='98%'>Could you transfer me or let me know their name so I can reach out?</prosody>",
                action="transfer",
                log_note="Wrong contact - seeking correct person"
            ),
            FallbackScenario.BUSY_NO_TIME: FallbackResponse(
                message="<prosody pitch='+5%' rate='105%'>Totally understand—</prosody> <break time='0.3s'/> this is a <emphasis level='moderate'>quick two-minute check.</emphasis> <break time='0.4s'/> If now's bad, <prosody rate='98%'>I can call back after shift change or first thing tomorrow.</prosody> <break time='0.3s'/> Which works better?",
                action="reschedule",
                log_note="Contact busy - offering reschedule"
            ),
            FallbackScenario.INFO_NOT_HANDY: FallbackResponse(
                message="<prosody pitch='+3%'>No problem—</prosody> <break time='0.3s'/> if you don't have that <emphasis level='moderate'>badge-replacement detail</emphasis> in front of you, <prosody rate='98%'>a ballpark answer is fine,</prosody> <break time='0.3s'/> and I'll mark it for follow-up with corporate.",
                action="simplify",
                log_note="Info not available - accepting approximation"
            ),
            FallbackScenario.UNAWARE_OF_RULES: FallbackResponse(
                message="<prosody pitch='+8%' rate='103%'>That's exactly why I'm calling!</prosody> <break time='0.4s'/> I'll mark your store for a <emphasis level='strong'>fast-track briefing,</emphasis> so you're not left out. <break time='0.4s'/> <prosody rate='95%'>Can you describe how you're handling badge access today?</prosody>",
                action="continue",
                log_note="Unaware of new rules - marked for briefing"
            ),
            FallbackScenario.POLICY_PUSHBACK: FallbackResponse(
                message="<prosody pitch='+2%'>I hear you—</prosody> <break time='0.3s'/> it can feel like <emphasis level='moderate'>extra red tape.</emphasis> <break time='0.4s'/> <prosody rate='98%'>My role is just to document the status so corporate can get resources to stores faster.</prosody>",
                action="simplify",
                log_note="Policy resistance - simplifying approach"
            ),
            FallbackScenario.HARD_REFUSAL: FallbackResponse(
                message="<prosody pitch='+5%' rate='105%'>Thanks for your time.</prosody> <break time='0.3s'/> I'll note today's contact and <emphasis level='moderate'>let corporate know to follow up.</emphasis> <break time='0.4s'/> <prosody rate='98%'>Have a good day!</prosody>",
                action="exit",
                log_note="Hard refusal - safe exit"
            ),
            FallbackScenario.SKEPTICISM: FallbackResponse(
                message="<prosody pitch='+3%'>I understand your concern—</prosody> <break time='0.4s'/> you can verify this with corporate if you'd like. <break time='0.3s'/> <prosody rate='95%'>I'm just completing the <emphasis level='moderate'>Medicare compliance checklist</emphasis> that headquarters requires.</prosody> <break time='0.3s'/> The main number is on your portal if you want to confirm.",
                action="continue",
                log_note="Skepticism addressed - offered verification"
            ),
            FallbackScenario.TECHNICAL_ISSUES: FallbackResponse(
                message="<prosody pitch='+3%'>Oh, technical issues—</prosody> <emphasis level='moderate'>that's actually important to document</emphasis> for compliance. <break time='0.4s'/> I'll flag that for IT. <break time='0.3s'/> <prosody rate='98%'>Let's continue with what we can verify—</prosody>",
                action="continue",
                log_note="Technical issues - documented and continuing"
            )
        }
    
    def _define_exit_triggers(self) -> List[str]:
        """Define patterns that trigger immediate safe exit"""
        return [
            r"(police|cops|authorities|lawyer|attorney)",
            r"(threat|sue|lawsuit|legal action)",
            r"(report|complaint|better business)",
            r"(harassment|harassing)",
            r"\b(fuck|shit|damn|hell)\b",  # Use word boundaries to avoid matching "hello"
            r"(racial|ethnic|religious) slur",
            r"emergency",
            r"(heart attack|stroke|medical emergency)",
            r"(violence|weapon|gun)",
            r"(kill|hurt|harm)"
        ]
    
    def detect_scenario(self, user_response: str) -> Optional[FallbackScenario]:
        """Detect which fallback scenario applies based on user response"""
        response_lower = user_response.lower()
        
        # Check for exit triggers first
        for pattern in self.exit_triggers:
            if re.search(pattern, response_lower):
                return FallbackScenario.HARD_REFUSAL
        
        # Check for specific scenarios
        for scenario, patterns in self.scenario_patterns.items():
            for pattern in patterns:
                if re.search(pattern, response_lower):
                    return scenario
        
        return None
    
    def get_response(self, scenario: FallbackScenario) -> FallbackResponse:
        """Get the appropriate response for a fallback scenario"""
        return self.responses.get(scenario, FallbackResponse(
            message="<prosody pitch='+3%'>I understand.</prosody> <break time='0.3s'/> Let me continue with the compliance checklist—",
            action="continue",
            log_note="Unhandled scenario - continuing"
        ))
    
    def should_exit(self, user_response: str) -> bool:
        """Check if conversation should be terminated"""
        response_lower = user_response.lower()
        for pattern in self.exit_triggers:
            if re.search(pattern, response_lower):
                return True
        return False
    
    def get_simplified_prompt(self, original_prompt: str) -> str:
        """Generate a simplified version of a prompt for retry scenarios"""
        # Remove complex TTS markup and simplify language
        simplified = re.sub(r'<[^>]+>', '', original_prompt)
        simplified = re.sub(r'\s+', ' ', simplified).strip()
        
        # Add conversational TTS for natural retry
        return f"<prosody rate='98%'>{simplified[:100]}</prosody> <break time='0.3s'/> <emphasis level='moderate'>Just need a quick yes or no if possible.</emphasis>"
    
    def handle_single_objective_completion(self, objective_completed: str) -> str:
        """Generate pivot message after completing one objective"""
        # Simple acknowledgments without transitions (prompts already have them)
        pivots = [
            f"<prosody pitch='+5%'>Perfect, got that!</prosody>",
            f"<prosody pitch='+3%'>Great, thanks!</prosody>",
            f"<prosody rate='105%'>Excellent!</prosody>"
        ]
        # Rotate through pivot messages based on objective
        return pivots[hash(objective_completed) % len(pivots)]