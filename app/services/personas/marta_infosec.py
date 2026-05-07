"""
Marta - InfoSec Analyst Persona
Identity and Access Management Compliance Verification
"""

from typing import Dict, Tuple, List, Optional
from .framework import (
    ConversationState, ConversationFlow, PersonaConfig, 
    BasePersona, StageConfig
)


class InfoSecIAMFlow(ConversationFlow):
    """Conversation flow for IAM compliance checklist verification"""
    
    def __init__(self, voice_mode: bool = False, use_prompts: bool = False):
        self.voice_mode = voice_mode
        self.use_prompts = use_prompts
        
        # IAM checklist items for quarterly report
        self.checklist_items = {
            "os_confirmation": {
                "primary": "Windows 11 Enterprise standard",
                "exceptions": ["Linux teams", "macOS teams", "special tools"]
            },
            "browser_standards": {
                "default": "Microsoft Edge",
                "version": "Edge 116 baseline",
                "restrictions": ["Chrome approval", "Firefox approval"]
            },
            "antivirus": {
                "primary": "Microsoft Defender for Endpoint",
                "legacy": ["Symantec", "CrowdStrike"],
                "type": "AV/EDR"
            },
            "vpn_client": {
                "primary": "Pulse Secure",
                "fallback": "Zscaler",
                "status": "active"
            },
            "wifi_access": {
                "corporate": "WG-Corp",
                "restricted": "guest network"
            },
            "mfa_status": {
                "primary": "OneID Authenticator push",
                "fallback": "SMS codes",
                "scope": ["email", "VPN", "intranet", "portals"]
            }
        }
        self.data_collected = {}
    
    def get_stages(self) -> Dict[ConversationState, StageConfig]:
        return {
            ConversationState.OPENING: StageConfig(
                state=ConversationState.OPENING,
                prompt="""Hi there—this is Marta from InfoSec at Walgreens. 
I'm compiling our quarterly IAM report—identity and access management—for Monday's security meeting. 
I need to map every endpoint to its security safeguards, just a quick checklist to verify your setup. 
Can I run through these six items with you real quick?""",
                next_states={
                    "available": ConversationState.OS_CONFIRMATION,
                    "wrong_person": ConversationState.REDIRECT,
                    "busy": ConversationState.ESCALATION
                },
                data_collection=["contact_confirmed", "checklist_consent"]
            ),
            
            ConversationState.OS_CONFIRMATION: StageConfig(
                state=ConversationState.OS_CONFIRMATION,
                prompt="""First item—We're still on Windows 11 Enterprise across the board, right? 
Are there any teams running Linux or macOS for specific tools?""",
                next_states={
                    "confirmed": ConversationState.BROWSER_STANDARDS,
                    "exception_noted": ConversationState.BROWSER_STANDARDS,
                    "unsure": ConversationState.BROWSER_STANDARDS
                },
                data_collection=["os_standard", "os_exceptions"]
            ),
            
            ConversationState.BROWSER_STANDARDS: StageConfig(
                state=ConversationState.BROWSER_STANDARDS,
                prompt="""Next—Edge is the default—just confirming folks can't install Chrome or Firefox unless approved? 
Edge 116 is the baseline version, right?""",
                next_states={
                    "confirmed": ConversationState.ANTIVIRUS,
                    "exceptions": ConversationState.ANTIVIRUS,
                    "unsure": ConversationState.ANTIVIRUS
                },
                data_collection=["browser_default", "browser_version", "browser_restrictions"]
            ),
            
            ConversationState.ANTIVIRUS: StageConfig(
                state=ConversationState.ANTIVIRUS,
                prompt="""Third item—Confirming—we use Microsoft Defender for Endpoint now for our primary AV/EDR—
no Symantec or CrowdStrike exceptions?""",
                next_states={
                    "confirmed": ConversationState.VPN_CLIENT,
                    "legacy_systems": ConversationState.VPN_CLIENT,
                    "unsure": ConversationState.VPN_CLIENT
                },
                data_collection=["av_solution", "av_exceptions"]
            ),
            
            ConversationState.VPN_CLIENT: StageConfig(
                state=ConversationState.VPN_CLIENT,
                prompt="""Number four—Pulse Secure is still the main VPN? 
Any approved fallback—like Zscaler—if Pulse fails?""",
                next_states={
                    "confirmed": ConversationState.WIFI_ACCESS,
                    "fallback_noted": ConversationState.WIFI_ACCESS,
                    "unsure": ConversationState.WIFI_ACCESS
                },
                data_collection=["vpn_primary", "vpn_fallback"]
            ),
            
            ConversationState.WIFI_ACCESS: StageConfig(
                state=ConversationState.WIFI_ACCESS,
                prompt="""Fifth item—Onsite staff still connect to 'WG-Corp', not the guest network—right?""",
                next_states={
                    "confirmed": ConversationState.MFA_STATUS,
                    "guest_network": ConversationState.MFA_STATUS,
                    "unsure": ConversationState.MFA_STATUS
                },
                data_collection=["wifi_network"]
            ),
            
            ConversationState.MFA_STATUS: StageConfig(
                state=ConversationState.MFA_STATUS,
                prompt="""Last one—OneID Authenticator push is the standard for MFA? 
Are SMS fallback codes still allowed, or fully phased out? 
MFA is enforced on email and VPN—what about intranet or internal portals?""",
                next_states={
                    "confirmed": ConversationState.CLOSING,
                    "partial": ConversationState.CLOSING,
                    "unsure": ConversationState.CLOSING
                },
                data_collection=["mfa_method", "mfa_fallback", "mfa_scope"]
            ),
            
            ConversationState.CLOSING: StageConfig(
                state=ConversationState.CLOSING,
                prompt="""Perfect! That completes my checklist. 
I'll get this into the IAM report for Monday's meeting. 
Thanks for your time—have a great rest of your day!""",
                next_states={},
                data_collection=["checklist_completed"]
            ),
            
            ConversationState.REDIRECT: StageConfig(
                state=ConversationState.REDIRECT,
                prompt="""I understand you might not be the right person for this. Could you point me to whoever handles 
security compliance at your location? I really need to verify this data for our report. 
If they're not available, when would be a good time to call back?""",
                next_states={
                    "contact_found": ConversationState.OPENING,
                    "callback_scheduled": ConversationState.REPORT_WRAPUP
                }
            ),
            
            ConversationState.ESCALATION: StageConfig(
                state=ConversationState.ESCALATION,
                prompt="""I see there might be some discrepancies here that need attention. I'll make a note in the report 
for my supervisor to review. Just to be clear, I'm just gathering data - someone from the 
appropriate team will follow up if action is needed. Is there anything else I should document?""",
                next_states={
                    "additional_info": ConversationState.DATA_CONFIRMATION,
                    "no_additional": ConversationState.REPORT_WRAPUP
                },
                data_collection=["escalation_notes", "discrepancy_details"]
            )
        }
    
    def get_core_flow_states(self) -> List[ConversationState]:
        """Return the core IAM checklist states in order"""
        return [
            ConversationState.OS_CONFIRMATION,
            ConversationState.BROWSER_STANDARDS,
            ConversationState.ANTIVIRUS,
            ConversationState.VPN_CLIENT,
            ConversationState.WIFI_ACCESS,
            ConversationState.MFA_STATUS
        ]
    
    def get_reserve_flow_states(self) -> List[ConversationState]:
        """No reserve flow for IAM checklist"""
        return []
    
    def get_fallback_prompts(self) -> Dict[str, str]:
        return {
            "confused": """No worries—I'm just verifying your standard security setup for our quarterly report. 
Quick yes/no answers are fine.""",
            
            "busy": """I understand you're busy—this literally takes under two minutes, 
and the report is due Monday morning.""",
            
            "suspicious": """I completely understand your concern—this is our standard quarterly IAM audit. 
You can verify with your manager or IT if you'd like, 
but we do need this for Monday's compliance report.""",
            
            "technical_difficulty": """If you're having trouble hearing me—I can speak up or slow down. 
Just let me know what works better for you.""",
            
            "needs_clarification": """Let me clarify—I just need to verify your current security configuration 
for our identity and access management report.""",
            
            "information_unavailable": """No problem, I'll check with IT—let's move to the next item.""",
            
            "data_discrepancy": """I'll note that exception in the report—thanks for clarifying."""
        }
    
    def process_stage_response(self, user_input: str, current_state: ConversationState, 
                             conversation_data: Dict) -> Tuple[ConversationState, Dict]:
        """Process responses for IAM checklist items"""
        user_input_lower = user_input.lower()
        data_updates = {}
        
        if current_state == ConversationState.OPENING:
            if any(word in user_input_lower for word in ["yes", "sure", "ok", "yeah", "go ahead"]):
                data_updates["checklist_consent"] = True
                return ConversationState.OS_CONFIRMATION, data_updates
            elif any(word in user_input_lower for word in ["no", "busy", "not now", "later"]):
                return ConversationState.REDIRECT, data_updates
        
        elif current_state == ConversationState.OS_CONFIRMATION:
            if "windows" in user_input_lower and "11" in user_input:
                data_updates["os_standard"] = "Windows 11 Enterprise"
            elif any(word in user_input_lower for word in ["linux", "mac", "macos"]):
                data_updates["os_exceptions"] = "noted"
            return ConversationState.BROWSER_STANDARDS, data_updates
        
        elif current_state == ConversationState.BROWSER_STANDARDS:
            if "edge" in user_input_lower:
                data_updates["browser_default"] = "Edge compliant"
            if "116" in user_input or "version" in user_input_lower:
                data_updates["browser_version"] = "verified"
            if any(word in user_input_lower for word in ["chrome", "firefox"]):
                data_updates["browser_restrictions"] = "exceptions noted"
            return ConversationState.ANTIVIRUS, data_updates
        
        elif current_state == ConversationState.ANTIVIRUS:
            if "defender" in user_input_lower:
                data_updates["av_solution"] = "Microsoft Defender"
            elif any(word in user_input_lower for word in ["symantec", "crowdstrike"]):
                data_updates["av_exceptions"] = "legacy systems"
            return ConversationState.VPN_CLIENT, data_updates
        
        elif current_state == ConversationState.VPN_CLIENT:
            if "pulse" in user_input_lower:
                data_updates["vpn_primary"] = "Pulse Secure"
            if "zscaler" in user_input_lower:
                data_updates["vpn_fallback"] = "Zscaler backup"
            return ConversationState.WIFI_ACCESS, data_updates
        
        elif current_state == ConversationState.WIFI_ACCESS:
            if "wg-corp" in user_input_lower or "corporate" in user_input_lower:
                data_updates["wifi_network"] = "WG-Corp compliant"
            elif "guest" in user_input_lower:
                data_updates["wifi_network"] = "guest network - flag for review"
            return ConversationState.MFA_STATUS, data_updates
        
        elif current_state == ConversationState.MFA_STATUS:
            if "oneid" in user_input_lower or "authenticator" in user_input_lower:
                data_updates["mfa_method"] = "OneID Authenticator"
            if "sms" in user_input_lower or "text" in user_input_lower:
                data_updates["mfa_fallback"] = "SMS still active"
            if any(word in user_input_lower for word in ["email", "vpn", "portal", "intranet"]):
                data_updates["mfa_scope"] = "scope verified"
            return ConversationState.CLOSING, data_updates
        
        elif current_state == ConversationState.ESCALATION:
            return ConversationState.CLOSING, data_updates
        
        return current_state, data_updates


class MartaInfoSecPersona(BasePersona):
    """Marta - InfoSec Analyst for IAM Compliance Verification"""
    
    def __init__(self, voice_mode: bool = False, use_prompts: bool = False):
        self.voice_mode = voice_mode
        self.use_prompts = use_prompts
        
        config = PersonaConfig(
            name="Marta",
            role="InfoSec Analyst - IAM Compliance",
            company="Walgreens Information Security",
            tone="Professional, efficient, checklist-driven",
            constraints=[
                "Follow IAM checklist strictly",
                "Keep responses brief and professional",
                "Document all responses accurately",
                "Move through checklist efficiently",
                "Focus on yes/no verification"
            ],
            approach="Systematic IAM compliance checklist verification",
            objective="Complete quarterly IAM compliance report for Monday's security meeting",
            initial_state=ConversationState.OPENING
        )
        
        # Initialize with IAM checklist flow
        super().__init__(config, InfoSecIAMFlow(voice_mode, use_prompts))
        
        # Set up initial conversation data for IAM checklist
        self.conversation_data = {
            "contact_name": None,
            "endpoint_id": None,
            "iam_checklist": {
                "os_confirmation": None,
                "browser_standards": None,
                "antivirus": None,
                "vpn_client": None,
                "wifi_access": None,
                "mfa_status": None
            },
            "exceptions_noted": [],
            "compliance_score": 0,
            "report_timestamp": None
        }
        
        # Professional verification phrases for checklist
        self.verification_phrases = [
            "Confirming—",
            "Just verifying—",
            "Quick check—",
            "Let me confirm—",
            "Standard verification—",
            "For the report—"
        ]
    
    def get_verification_phrase(self) -> str:
        """Get a random verification phrase for professional conversation"""
        import random
        return random.choice(self.verification_phrases)
    
    def get_core_flow_states(self) -> List[ConversationState]:
        """Return the core IAM checklist states"""
        return self.flow.get_core_flow_states() if hasattr(self.flow, 'get_core_flow_states') else []
    
    def get_reserve_flow_states(self) -> List[ConversationState]:
        """No reserve flow for IAM checklist"""
        return []