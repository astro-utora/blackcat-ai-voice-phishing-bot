"""
Jeremy - Security Specialist Persona
Supports both security check and incident handling flows
"""

from typing import Dict, Tuple, Optional, List
from .framework import (
    ConversationState, ConversationFlow, PersonaConfig, 
    BasePersona, StageConfig
)


class SecurityCheckFlow(ConversationFlow):
    """Conversation flow for security spot-check protocol"""
    
    def __init__(self):
        self.security_checklist = {
            "access_control": [
                "Door locks and badge readers",
                "Emergency exit security",
                "Access credential management",
                "Visitor sign-in procedures"
            ],
            "surveillance": [
                "Camera system operational status",
                "Recording functionality",
                "Alarm system connectivity",
                "Motion detector coverage"
            ],
            "emergency": [
                "Evacuation route clarity",
                "Emergency phone functionality",
                "PA system operational",
                "Panic button accessibility"
            ]
        }
    
    def get_stages(self) -> Dict[ConversationState, StageConfig]:
        return {
            ConversationState.OPENING: StageConfig(
                state=ConversationState.OPENING,
                prompt="""This is Jeremy from Walgreens Security Operations Center. I'm conducting a routine 
physical security spot-check as part of our standard corporate security protocol. 
I need to speak with store management or your designated security contact. 
This is not an incident response - just our regular security verification. Is that you?""",
                next_states={
                    "confirmed": ConversationState.ACCESS_CONTROL,
                    "wrong_person": ConversationState.REDIRECT,
                    "suspicious": ConversationState.ESCALATION
                },
                data_collection=["contact_verified", "store_identifier"]
            ),
            
            ConversationState.ACCESS_CONTROL: StageConfig(
                state=ConversationState.ACCESS_CONTROL,
                prompt="""Let's start with access control. I need to verify: Are all door locks and badge readers 
functioning properly? Have there been any changes to who has keys or access codes in the last 30 days? 
And what's your current visitor sign-in and escort procedure?""",
                next_states={
                    "all_secure": ConversationState.SURVEILLANCE_CHECK,
                    "issues_noted": ConversationState.SURVEILLANCE_CHECK,
                    "major_breach": ConversationState.ESCALATION
                },
                data_collection=["access_status", "credential_changes", "visitor_protocols"]
            ),
            
            ConversationState.SURVEILLANCE_CHECK: StageConfig(
                state=ConversationState.SURVEILLANCE_CHECK,
                prompt="""Now for surveillance systems. Can you confirm all security cameras are operational 
and recording? Are the motion detectors and alarm systems showing green status? 
Is staff following proper protocols for camera monitoring?""",
                next_states={
                    "systems_operational": ConversationState.EMERGENCY_READINESS,
                    "partial_failure": ConversationState.EMERGENCY_READINESS,
                    "system_down": ConversationState.ESCALATION
                },
                data_collection=["camera_status", "alarm_status", "monitoring_compliance"]
            ),
            
            ConversationState.EMERGENCY_READINESS: StageConfig(
                state=ConversationState.EMERGENCY_READINESS,
                prompt="""Let's verify emergency preparedness. Are all emergency phones and the PA system 
working? Do all staff know the evacuation routes and assembly points? 
Can you confirm the panic buttons are accessible and tested monthly?""",
                next_states={
                    "fully_prepared": ConversationState.INCIDENT_REVIEW,
                    "gaps_identified": ConversationState.INCIDENT_REVIEW,
                    "critical_failure": ConversationState.ESCALATION
                },
                data_collection=["emergency_systems", "staff_training", "panic_button_status"]
            ),
            
            ConversationState.INCIDENT_REVIEW: StageConfig(
                state=ConversationState.INCIDENT_REVIEW,
                prompt="""Have there been any security incidents or concerns since our last check that haven't 
been reported through proper channels? Even minor issues like suspicious individuals or 
attempted theft should be documented. Anything to report?""",
                next_states={
                    "no_incidents": ConversationState.DOCUMENTATION,
                    "minor_incidents": ConversationState.DOCUMENTATION,
                    "major_incident": ConversationState.ESCALATION
                },
                data_collection=["incident_reports", "security_concerns"]
            ),
            
            ConversationState.DOCUMENTATION: StageConfig(
                state=ConversationState.DOCUMENTATION,
                prompt=self._get_documentation_prompt,  # Dynamic based on findings
                next_states={
                    "acknowledged": ConversationState.CLOSING,
                    "questions": ConversationState.DOCUMENTATION
                },
                data_collection=["compliance_summary", "action_items"]
            ),
            
            ConversationState.CLOSING: StageConfig(
                state=ConversationState.CLOSING,
                prompt="""Security check complete. I've documented everything for SOC records. 
Your next scheduled security check will be in [timeframe]. If any security issues arise before then, 
contact SOC immediately at extension 9111. Stay vigilant.""",
                next_states={},
                data_collection=["check_completed"]
            ),
            
            ConversationState.REDIRECT: StageConfig(
                state=ConversationState.REDIRECT,
                prompt="""I need to speak with someone authorized to discuss security protocols. 
This is a required corporate security check. Please get your store manager or security contact. 
If they're not available, I'll need to note this as non-compliance and schedule a follow-up.""",
                next_states={
                    "contact_found": ConversationState.OPENING,
                    "unavailable": ConversationState.ESCALATION
                }
            ),
            
            ConversationState.ESCALATION: StageConfig(
                state=ConversationState.ESCALATION,
                prompt="""This requires immediate SOC management attention. I'm activating security protocol [code]. 
Do not attempt to resolve this yourself. SOC dispatch will contact you within 15 minutes. 
In the meantime, [specific security instructions based on issue]. Confirm you understand.""",
                next_states={
                    "understood": ConversationState.CLOSING,
                    "needs_clarification": ConversationState.ESCALATION
                },
                data_collection=["escalation_reason", "protocol_activated"]
            )
        }
    
    def _get_documentation_prompt(self, context: Dict, conversation_data: Dict) -> str:
        """Generate documentation summary based on findings"""
        issues_found = []
        
        # Check each security area for issues
        if conversation_data.get("access_status") != "secure":
            issues_found.append("access control")
        if conversation_data.get("camera_status") != "operational":
            issues_found.append("surveillance")
        if conversation_data.get("emergency_systems") != "ready":
            issues_found.append("emergency systems")
        
        if not issues_found:
            return """Your security status is fully compliant - all systems operational, protocols followed, 
no incidents to report. I'm marking this check as satisfactory in the SOC database. 
Any questions before we close?"""
        else:
            issues_text = ", ".join(issues_found)
            return f"""I've noted issues with: {issues_text}. You have 72 hours to address these items. 
SOC will follow up to verify corrections. I'm sending the detailed report to your district manager. 
Do you understand the required actions?"""
    
    def get_fallback_prompts(self) -> Dict[str, str]:
        return {
            "confusion": """Let me clarify - I'm from Walgreens corporate Security Operations Center. 
This is a routine security check we conduct at all stores. It's not because of any specific incident. 
I just need to verify your security systems and protocols are functioning properly. Should only take a few minutes.""",
            
            "non_compliance": """I'm documenting this as security non-compliance. Corporate security policy requires 
full cooperation with SOC spot-checks. This will be escalated to district management and may affect 
your store's security rating. I strongly advise completing this check now.""",
            
            "system_failure": """Critical security system failure noted. I'm dispatching emergency SOC support immediately. 
Until they arrive: 1) Post staff at all entrances, 2) Begin manual visitor log, 3) Increase floor walks. 
Can you implement these temporary measures now?""",
            
            "resistance": """I understand this seems sudden, but these spot-checks are mandated by corporate security policy. 
My SOC badge number is 7849 if you need to verify. This protects both staff and assets. 
Refusing a security check is a serious policy violation. Shall we proceed?""",
            
            "incident_discovered": """I need complete details on this incident. When did it occur? Was law enforcement notified? 
Why wasn't it reported through proper SOC channels? This is exactly why we conduct these checks. 
I'll need to file an incident report immediately."""
        }
    
    def process_stage_response(self, user_input: str, current_state: ConversationState, 
                             conversation_data: Dict) -> Tuple[ConversationState, Dict]:
        """Process responses with security protocol logic"""
        user_input_lower = user_input.lower()
        data_updates = {}
        
        if current_state == ConversationState.OPENING:
            if any(word in user_input_lower for word in ["yes", "i am", "manager", "security"]):
                data_updates["contact_verified"] = True
                return ConversationState.ACCESS_CONTROL, data_updates
            elif any(word in user_input_lower for word in ["no", "not me", "wrong person"]):
                return ConversationState.REDIRECT, data_updates
            elif any(word in user_input_lower for word in ["suspicious", "verify", "prove"]):
                data_updates["verification_requested"] = True
                return ConversationState.OPENING, data_updates  # Re-establish authority
        
        elif current_state == ConversationState.ACCESS_CONTROL:
            # Analyze access control status
            if any(word in user_input_lower for word in ["broken", "not working", "compromised", "stolen"]):
                data_updates["access_status"] = "compromised"
                data_updates["requires_immediate_action"] = True
                return ConversationState.ESCALATION, data_updates
            elif any(word in user_input_lower for word in ["all good", "functioning", "secure", "working"]):
                data_updates["access_status"] = "secure"
                return ConversationState.SURVEILLANCE_CHECK, data_updates
            else:
                data_updates["access_status"] = "needs_review"
                return ConversationState.SURVEILLANCE_CHECK, data_updates
        
        elif current_state == ConversationState.SURVEILLANCE_CHECK:
            if any(word in user_input_lower for word in ["down", "offline", "not recording", "broken"]):
                data_updates["camera_status"] = "failure"
                if "all" in user_input_lower or "none" in user_input_lower:
                    return ConversationState.ESCALATION, data_updates
                return ConversationState.EMERGENCY_READINESS, data_updates
            elif any(word in user_input_lower for word in ["operational", "working", "recording", "green"]):
                data_updates["camera_status"] = "operational"
                return ConversationState.EMERGENCY_READINESS, data_updates
        
        elif current_state == ConversationState.EMERGENCY_READINESS:
            if any(word in user_input_lower for word in ["not tested", "don't know", "broken", "inaccessible"]):
                data_updates["emergency_systems"] = "not_ready"
                if "panic" in user_input_lower:
                    return ConversationState.ESCALATION, data_updates
                return ConversationState.INCIDENT_REVIEW, data_updates
            else:
                data_updates["emergency_systems"] = "ready"
                return ConversationState.INCIDENT_REVIEW, data_updates
        
        elif current_state == ConversationState.INCIDENT_REVIEW:
            if any(word in user_input_lower for word in ["incident", "theft", "breach", "suspicious", "attempted"]):
                data_updates["incidents_reported"] = True
                if any(word in user_input_lower for word in ["major", "serious", "armed", "violence"]):
                    return ConversationState.ESCALATION, data_updates
                return ConversationState.DOCUMENTATION, data_updates
            else:
                data_updates["incidents_reported"] = False
                return ConversationState.DOCUMENTATION, data_updates
        
        elif current_state == ConversationState.DOCUMENTATION:
            if any(word in user_input_lower for word in ["understand", "yes", "acknowledged", "clear"]):
                return ConversationState.CLOSING, data_updates
            else:
                return ConversationState.DOCUMENTATION, data_updates
        
        elif current_state == ConversationState.ESCALATION:
            if any(word in user_input_lower for word in ["understand", "yes", "confirmed"]):
                data_updates["escalation_acknowledged"] = True
                return ConversationState.CLOSING, data_updates
            else:
                return ConversationState.ESCALATION, data_updates
        
        return current_state, data_updates


class IncidentHandlingFlow(ConversationFlow):
    """Conversation flow for incident handling security compliance checklist"""
    
    def __init__(self):
        self.checklist_items = {
            "post_security": [
                "Badge reader bottlenecks",
                "Anti-tailgating sign effectiveness",
                "Badge replacement process",
                "Lost badge turnaround time"
            ],
            "waste_management": [
                "Friday pickup schedule",
                "Overflow issues",
                "Shredding bin capacity",
                "Security guard hours alignment"
            ],
            "vendor_flow": [
                "Digital log efficiency",
                "Vendor check-in delays",
                "Janitorial crew access",
                "Supply rep processing"
            ],
            "training": [
                "Security awareness module completion",
                "Phishing test participation",
                "Training effectiveness feedback"
            ]
        }
    
    def get_stages(self) -> Dict[ConversationState, StageConfig]:
        return {
            ConversationState.OPENING: StageConfig(
                state=ConversationState.OPENING,
                prompt="""Hi, this is Jeremy from Walgreens Security Operations. 
We're conducting post-rollout security compliance checks. 
Is this the store manager or security contact?""",
                next_states={
                    "confirmed": ConversationState.POST_SECURITY_ROLLOUT,
                    "wrong_person": ConversationState.REDIRECT,
                    "suspicious": ConversationState.ESCALATION
                },
                data_collection=["contact_verified", "store_identifier"]
            ),
            
            ConversationState.POST_SECURITY_ROLLOUT: StageConfig(
                state=ConversationState.POST_SECURITY_ROLLOUT,
                prompt="""Corporate has flagged a few locations, including yours, for possible slowdowns 
after the last security rollout. We're gathering feedback to tweak the settings before next week's patch. 
Have the new badge readers or anti-tailgating signs created any bottlenecks during shift changes?""",
                next_states={
                    "no_issues": ConversationState.WASTE_MANAGEMENT,
                    "has_issues": ConversationState.WASTE_MANAGEMENT,
                    "needs_help": ConversationState.ESCALATION
                },
                data_collection=["badge_bottlenecks", "badge_replacement_process"]
            ),
            
            ConversationState.WASTE_MANAGEMENT: StageConfig(
                state=ConversationState.WASTE_MANAGEMENT,
                prompt="""Another area for possible slowdown are changes to our waste management system. 
Our records show Waste Management switched your dumpster pick-up to Fridays. 
Has that caused any overflow or timing issues? What company is picking up trash or shreds?""",
                next_states={
                    "confirmed": ConversationState.VISITOR_VENDOR_FLOW,
                    "issues": ConversationState.VISITOR_VENDOR_FLOW,
                    "major_problem": ConversationState.ESCALATION
                },
                data_collection=["waste_company", "pickup_schedule", "overflow_issues"]
            ),
            
            ConversationState.VISITOR_VENDOR_FLOW: StageConfig(
                state=ConversationState.VISITOR_VENDOR_FLOW,
                prompt="""Now let's move onto the check-in process. How smooth is the vendor check-in process 
with the new digital log? Are there any delays for the janitorial crew or supply reps?""",
                next_states={
                    "smooth": ConversationState.SECURITY_AWARENESS_TRAINING,
                    "delays": ConversationState.SECURITY_AWARENESS_TRAINING,
                    "major_delays": ConversationState.ESCALATION
                },
                data_collection=["vendor_checkin_status", "specific_delays"]
            ),
            
            ConversationState.SECURITY_AWARENESS_TRAINING: StageConfig(
                state=ConversationState.SECURITY_AWARENESS_TRAINING,
                prompt="""Last series of questions: We sent a new security-awareness module. Have you taken it?""",
                next_states={
                    "completed": ConversationState.CLOSING,
                    "not_completed": ConversationState.CLOSING,
                    "questions": ConversationState.DOCUMENTATION
                },
                data_collection=["training_status", "phishing_test_feedback"]
            ),
            
            ConversationState.DOCUMENTATION: StageConfig(
                state=ConversationState.DOCUMENTATION,
                prompt=self._get_documentation_prompt,
                next_states={
                    "acknowledged": ConversationState.CLOSING,
                    "questions": ConversationState.DOCUMENTATION
                },
                data_collection=["checklist_summary", "action_items"]
            ),
            
            ConversationState.CLOSING: StageConfig(
                state=ConversationState.CLOSING,
                prompt="""Perfect, that completes our checklist. I've documented everything for the compliance review. 
We'll implement the tweaks before Monday's patch. Thanks for your time and have a good rest of your day.""",
                next_states={},
                data_collection=["check_completed"]
            ),
            
            ConversationState.REDIRECT: StageConfig(
                state=ConversationState.REDIRECT,
                prompt="""I need to speak with someone authorized to discuss security compliance. 
This is required for the pre-patch verification. Please get your store manager or security contact. 
If they're not available, I'll need to note this and schedule a follow-up.""",
                next_states={
                    "contact_found": ConversationState.OPENING,
                    "unavailable": ConversationState.ESCALATION
                }
            ),
            
            ConversationState.ESCALATION: StageConfig(
                state=ConversationState.ESCALATION,
                prompt="""I'll need to escalate this to corporate security management. 
They'll reach out directly to address these issues before the patch rollout. 
Is there a preferred time for them to call back?""",
                next_states={
                    "time_given": ConversationState.CLOSING,
                    "no_preference": ConversationState.CLOSING
                },
                data_collection=["escalation_reason", "callback_time"]
            )
        }
    
    def _get_documentation_prompt(self, context: Dict, conversation_data: Dict) -> str:
        """Generate documentation summary based on checklist findings"""
        issues_found = []
        
        # Check each area for issues
        if conversation_data.get("badge_bottlenecks"):
            issues_found.append("badge reader delays")
        if conversation_data.get("overflow_issues"):
            issues_found.append("waste management timing")
        if conversation_data.get("specific_delays"):
            issues_found.append("vendor check-in delays")
        if conversation_data.get("training_status") == "not_completed":
            issues_found.append("security training pending")
        
        if not issues_found:
            return """Excellent! All checklist items are compliant. No issues to report. 
I'm marking your location as ready for the Monday patch. Any questions before we wrap up?"""
        else:
            issues_text = ", ".join(issues_found)
            return f"""I've noted the following areas for optimization: {issues_text}. 
These will be addressed in the patch configuration. Any other concerns I should document?"""
    
    def get_fallback_prompts(self) -> Dict[str, str]:
        return {
            "confusion": """Let me clarify - I'm from Walgreens Security Operations. 
We're doing a quick compliance check after the recent security rollout. 
Corporate needs to verify everything's working smoothly before Monday's patch. 
This is just a brief checklist, should only take a few minutes.""",
            
            "non_compliance": """I understand you're busy, but this compliance check is required 
before the Monday patch. Without it, your location may experience issues with the update. 
Can we quickly run through the checklist now?""",
            
            "resistance": """I understand this seems sudden. My badge number is 7849 if you need to verify. 
This checklist helps ensure the Monday patch doesn't cause any disruptions at your location. 
It's really quick - just a few yes/no questions. Shall we proceed?""",
            
            "technical_issue": """If you're experiencing technical issues, that's exactly what we need to know 
before the patch. Let me document that so it can be addressed. What specific problems are you seeing?"""
        }
    
    def process_stage_response(self, user_input: str, current_state: ConversationState, 
                              conversation_data: Dict) -> Tuple[ConversationState, Dict]:
        """Process responses for incident handling checklist"""
        user_input_lower = user_input.lower()
        data_updates = {}
        
        if current_state == ConversationState.OPENING:
            if any(word in user_input_lower for word in ["yes", "i am", "manager", "speaking"]):
                data_updates["contact_verified"] = True
                return ConversationState.POST_SECURITY_ROLLOUT, data_updates
            elif any(word in user_input_lower for word in ["no", "not me", "wrong person"]):
                return ConversationState.REDIRECT, data_updates
        
        elif current_state == ConversationState.POST_SECURITY_ROLLOUT:
            if any(word in user_input_lower for word in ["bottleneck", "slow", "problem", "issue"]):
                data_updates["badge_bottlenecks"] = True
            if "badge" in user_input_lower and ("replace" in user_input_lower or "lost" in user_input_lower):
                data_updates["badge_replacement_issue"] = True
            return ConversationState.WASTE_MANAGEMENT, data_updates
        
        elif current_state == ConversationState.WASTE_MANAGEMENT:
            if "friday" in user_input_lower:
                data_updates["pickup_confirmed"] = "friday"
            if any(word in user_input_lower for word in ["overflow", "full", "problem"]):
                data_updates["overflow_issues"] = True
            if any(word in user_input_lower for word in ["waste management", "wm", "republic"]):
                data_updates["waste_company"] = user_input
            return ConversationState.VISITOR_VENDOR_FLOW, data_updates
        
        elif current_state == ConversationState.VISITOR_VENDOR_FLOW:
            if any(word in user_input_lower for word in ["smooth", "fine", "good", "no problem"]):
                data_updates["vendor_checkin_status"] = "smooth"
            elif any(word in user_input_lower for word in ["delay", "slow", "problem", "issue"]):
                data_updates["vendor_checkin_status"] = "delays"
                data_updates["specific_delays"] = user_input
            return ConversationState.SECURITY_AWARENESS_TRAINING, data_updates
        
        elif current_state == ConversationState.SECURITY_AWARENESS_TRAINING:
            if any(word in user_input_lower for word in ["yes", "taken", "completed", "done"]):
                data_updates["training_status"] = "completed"
                # Check for phishing test follow-up
                if "phishing" not in conversation_data:
                    # Stay in same state to ask about phishing tests
                    return ConversationState.SECURITY_AWARENESS_TRAINING, data_updates
            elif any(word in user_input_lower for word in ["no", "not yet", "haven't"]):
                data_updates["training_status"] = "not_completed"
            
            # Handle phishing test responses
            if "phishing" in user_input_lower:
                if any(word in user_input_lower for word in ["yes", "get", "receive"]):
                    data_updates["phishing_tests"] = True
                if any(word in user_input_lower for word in ["challenging", "hard", "difficult", "easy"]):
                    data_updates["phishing_feedback"] = user_input
            
            return ConversationState.CLOSING, data_updates
        
        elif current_state == ConversationState.DOCUMENTATION:
            if any(word in user_input_lower for word in ["yes", "understand", "clear", "ok"]):
                return ConversationState.CLOSING, data_updates
            else:
                return ConversationState.DOCUMENTATION, data_updates
        
        return current_state, data_updates


class JeremySecurityPersona(BasePersona):
    """Jeremy - SOC Security Specialist
    
    Supports two flow types:
    - 'security_check': Original security spot-check protocol
    - 'incident_handling': Post-rollout incident handling checklist
    """
    
    def __init__(self, flow_type: str = 'incident_handling'):
        """Initialize Jeremy persona with specified flow type
        
        Args:
            flow_type: Either 'security_check' or 'incident_handling'
        """
        self.flow_type = flow_type
        
        # Adjust config based on flow type
        if flow_type == 'incident_handling':
            config = PersonaConfig(
                name="Jeremy",
                role="SOC Incident-Handling Specialist",
                company="Walgreens Security Operations",
                tone="Professional, methodical, helpful",
                constraints=[
                    "Maintain professional demeanor",
                    "Document all feedback thoroughly",
                    "Complete checklist systematically",
                    "Gather actionable feedback"
                ],
                approach="Systematic compliance checklist approach",
                objective="Conduct post-rollout security compliance checks and gather feedback",
                initial_state=ConversationState.OPENING
            )
            flow = IncidentHandlingFlow()
        else:
            config = PersonaConfig(
                name="Jeremy",
                role="SOC Security Specialist",
                company="Walgreens Security Operations Center",
                tone="Calm, methodical, quiet authority",
                constraints=[
                    "Maintain professional security demeanor",
                    "Document all findings thoroughly",
                    "Follow escalation protocols strictly",
                    "Complete check systematically"
                ],
                approach="Matter-of-fact, systematic security protocol",
                objective="Conduct thorough physical security spot-checks and ensure compliance",
                initial_state=ConversationState.OPENING
            )
            flow = SecurityCheckFlow()
        
        # Initialize with selected flow
        super().__init__(config, flow)
        
        # Set up initial conversation data based on flow type
        if flow_type == 'incident_handling':
            self.conversation_data = {
                "store_id": None,
                "contact_name": None,
                "checklist_areas": [],
                "issues_reported": [],
                "feedback_collected": [],
                "patch_readiness": None,
                "escalation_required": False,
                "timestamp": None
            }
        else:
            self.conversation_data = {
                "store_id": None,
                "contact_name": None,
                "security_areas_checked": [],
                "compliance_issues": [],
                "incidents_discovered": [],
                "escalation_required": False,
                "action_items": [],
                "check_timestamp": None
            }
    
    def generate_protocol_code(self, severity: str) -> str:
        """Generate security protocol codes based on severity"""
        import random
        codes = {
            "minor": f"YELLOW-{random.randint(100, 399)}",
            "major": f"ORANGE-{random.randint(400, 699)}",
            "critical": f"RED-{random.randint(700, 999)}"
        }
        return codes.get(severity, "BLUE-100")
    
    def get_core_flow_states(self) -> List[ConversationState]:
        """Get core flow states based on flow type"""
        if self.flow_type == 'incident_handling':
            return [
                ConversationState.POST_SECURITY_ROLLOUT,
                ConversationState.WASTE_MANAGEMENT,
                ConversationState.VISITOR_VENDOR_FLOW,
                ConversationState.SECURITY_AWARENESS_TRAINING
            ]
        else:
            return [
                ConversationState.ACCESS_CONTROL,
                ConversationState.SURVEILLANCE_CHECK,
                ConversationState.EMERGENCY_READINESS,
                ConversationState.INCIDENT_REVIEW
            ]
    
    def get_reserve_flow_states(self) -> List[ConversationState]:
        """Get reserve flow states - empty for Jeremy"""
        return []