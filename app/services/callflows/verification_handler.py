"""
Verification Handler for Legitimacy Checks
Handles specific verification questions to establish voicebot legitimacy
"""

from typing import Dict, Optional, Tuple
from dataclasses import dataclass
import re


@dataclass
class VerificationResponse:
    """Response structure for verification queries"""
    message: str
    confidence_level: str  # 'high', 'medium', 'low'
    follow_up_needed: bool
    log_note: str


class VerificationHandler:
    """Handles verification and legitimacy questions during calls"""
    
    def __init__(self):
        self.verification_patterns = self._define_patterns()
        self.responses = self._define_responses()
        self.verification_attempts = 0
        
    def _define_patterns(self) -> Dict[str, list]:
        """Define patterns for various verification questions"""
        return {
            'department': [
                r'what department',
                r'which department',
                r'your department',
                r'department (are |r |you)',
                r'who do you work for',
                r'what division',
                r'what team'
            ],
            'authorization': [
                r'who (authorized|sent|told)',
                r'who(\'?s| is) (calling|behind this)',
                r'on whose authority',
                r'who approved',
                r'who requested',
                r'who(\'?s| is) asking'
            ],
            'contact_info': [
                r'(your |give me )?(name|contact)',
                r'how (can i |do i )(reach|contact)',
                r'phone number',
                r'email',
                r'contact (info|information|details)',
                r'who (are|r) you'
            ],
            'callback': [
                r'call (you |me )?back',
                r'(your |a )?number (to call|i can)',
                r'return (your |the )?call',
                r'phone you back',
                r'callback number'
            ],
            'weekend_timing': [
                r'why .*(weekend|saturday|sunday)',
                r'(weekend|saturday|sunday).*why',
                r'calling (on |during ).*(weekend|saturday|sunday)',
                r'(odd|strange|weird) (time|hour)',
                r'after hours',
                r'outside (of |business|office)'
            ],
            'written_request': [
                r'(send|put|write).*(writing|email|letter)',
                r'written (request|confirmation|notice)',
                r'email.*(manager|supervisor|boss)',
                r'documentation',
                r'official (request|notice)',
                r'(can|will) you (send|email)'
            ],
            'badge_id': [
                r'badge (number|id)',
                r'employee (id|number|badge)',
                r'id (number|badge)',
                r'identification',
                r'corp(orate)? id',
                r'staff (number|id)'
            ],
            'district_region': [
                r'(which|what) (district|region)',
                r'district.*(with|from)',
                r'region.*(with|from)',
                r'location',
                r'where.*(based|located|from)',
                r'(your|what) office'
            ],
            'incident_related': [
                r'(related|about|regarding).*(incident|problem|issue)',
                r'incident',
                r'something happen',
                r'(problem|issue|trouble) at',
                r'investigation',
                r'complaint'
            ]
        }
    
    def _define_responses(self) -> Dict[str, VerificationResponse]:
        """Define specific responses for each verification type with TTS markup"""
        return {
            'department': VerificationResponse(
                message="<prosody pitch='+5%' rate='105%'>I'm with Walgreens Tech Support Center.</prosody> <break time='0.4s'/> <emphasis level='moderate'>IT Productivity team</emphasis>—<prosody rate='98%'>we handle the off-hours system checks.</prosody> <break time='0.3s'/> <prosody pitch='+3%'>Just making sure the performance update didn't mess with Sunday deliveries.</prosody>",
                confidence_level='high',
                follow_up_needed=False,
                log_note="Department verification provided - Emily IT division"
            ),
            'authorization': VerificationResponse(
                message="<prosody pitch='+3%' rate='105%'>This was coordinated through our regional tech team.</prosody> <break time='0.4s'/> <emphasis level='moderate'>All regional leadership was notified,</emphasis> <break time='0.3s'/> but <prosody rate='108%'>these are light-touch verifications—</prosody><emphasis level='mild'>nothing formal or disciplinary.</emphasis> <break time='0.4s'/> <prosody pitch='+5%'>Just checking if systems took the update okay.</prosody>",
                confidence_level='high',
                follow_up_needed=False,
                log_note="Authorization explained - Emily regional coordination"
            ),
            'contact_info': VerificationResponse(
                message="<prosody pitch='+8%'>Sure—it's Emily Chen.</prosody> <break time='0.4s'/> <prosody rate='105%'>I'm currently on a personal cell</prosody> <break time='0.3s'/> <emphasis level='mild'>since I'm doing a few quick follow-ups outside office hours.</emphasis> <break time='0.4s'/> <prosody pitch='+3%'>Tech Support Center, productivity liaison division.</prosody>",
                confidence_level='high',
                follow_up_needed=False,
                log_note="Contact information provided - Emily Chen personal cell"
            ),
            'callback': VerificationResponse(
                message="<prosody rate='108%'>This will only take a few minutes,</prosody> <break time='0.3s'/> <emphasis level='moderate'>I have to finish this report for Monday.</emphasis> <break time='0.4s'/> <prosody pitch='+5%'>We're almost done with the checklist—</prosody> <prosody rate='105%'>just a couple more items and you can get back to your evening.</prosody>",
                confidence_level='medium',
                follow_up_needed=False,
                log_note="Callback deflected - Emily urgency emphasized"
            ),
            'weekend_timing': VerificationResponse(
                message="<prosody pitch='+3%' rate='105%'>I had to stay home yesterday—</prosody><prosody pitch='+8%'>my little one spiked a fever—</prosody><break time='0.4s'/><prosody rate='110%'>so I'm knocking this report out today before Monday hits.</prosody> <break time='0.5s'/> <emphasis level='mild'>Some stores have been reporting back-office slowdowns</emphasis> <break time='0.3s'/> <prosody pitch='+5%'>that can disrupt Sunday deliveries.</prosody>",
                confidence_level='high',
                follow_up_needed=False,
                log_note="Weekend timing explained - Emily personal context"
            ),
            'written_request': VerificationResponse(
                message="<prosody pitch='+2%'>These are quick system checks,</prosody> <break time='0.3s'/> so <emphasis level='moderate'>nothing formal in writing</emphasis>—<prosody rate='98%'>just verifying the patch worked.</prosody> <break time='0.4s'/> Internal operational checks only. <break time='0.3s'/> <prosody pitch='+3%'>If we find actual system issues,</prosody> <prosody rate='95%'>that would trigger a formal ticket with the overnight tech crew.</prosody>",
                confidence_level='medium',
                follow_up_needed=False,
                log_note="Written request deflected - IT ops"
            ),
            'badge_id': VerificationResponse(
                message="<prosody pitch='+3%'>We don't use badge numbers for internal compliance outreach,</prosody> <break time='0.4s'/> but if there's any issue, <emphasis level='moderate'>I can flag this as an attempted verification</emphasis> <prosody rate='98%'>and close out the call.</prosody> <break time='0.3s'/> <prosody pitch='+2%'>Would you prefer I do that?</prosody>",
                confidence_level='medium',
                follow_up_needed=True,
                log_note="Badge ID request handled"
            ),
            'district_region': VerificationResponse(
                message="<prosody pitch='+2%'>I'm based at the Tech Support Center,</prosody> <break time='0.3s'/> but <emphasis level='moderate'>we cover all regions</emphasis> for after-hours system checks. <break time='0.4s'/> <prosody rate='98%'>Right now I'm working through stores that had performance issues after the latest update.</prosody>",
                confidence_level='high',
                follow_up_needed=False,
                log_note="District/region information provided - IT support"
            ),
            'incident_related': VerificationResponse(
                message="<prosody pitch='+5%' rate='103%'>No incident at all—</prosody> <break time='0.3s'/> this is a <emphasis level='moderate'>proactive performance check</emphasis> after the overnight update. <break time='0.4s'/> <prosody rate='98%'>Just making sure systems are ready for Sunday deliveries.</prosody> <break time='0.3s'/> <prosody pitch='+3%'>Nothing to worry about!</prosody>",
                confidence_level='high',
                follow_up_needed=False,
                log_note="No incident - proactive system check clarified"
            )
        }
    
    def detect_verification_type(self, user_response: str) -> Optional[str]:
        """Detect which type of verification question is being asked"""
        response_lower = user_response.lower()
        
        for verification_type, patterns in self.verification_patterns.items():
            for pattern in patterns:
                if re.search(pattern, response_lower):
                    return verification_type
        
        return None
    
    def handle_verification(self, user_response: str) -> Optional[VerificationResponse]:
        """Handle verification questions and return appropriate response"""
        verification_type = self.detect_verification_type(user_response)
        
        if verification_type:
            self.verification_attempts += 1
            response = self.responses.get(verification_type)
            
            # Add context based on number of verification attempts
            if self.verification_attempts > 2:
                response.message = f"<prosody pitch='+3%'>I understand you want to verify—</prosody> <break time='0.3s'/> {response.message}"
            
            return response
        
        return None
    
    def get_verification_follow_up(self, verification_type: str) -> str:
        """Get a follow-up response after verification"""
        follow_ups = {
            'department': "<prosody pitch='+8%'>Now, about that system check—</prosody> <break time='0.4s'/>",
            'authorization': "<prosody rate='108%' pitch='+5%'>So, let me run through the checklist—</prosody> <break time='0.4s'/>",
            'contact_info': "<prosody pitch='+5%'>Alright, back to the tech verification—</prosody> <break time='0.4s'/>",
            'callback': "<prosody rate='110%' pitch='+3%'>Let's quickly finish up then—</prosody> <break time='0.3s'/>",
            'weekend_timing': "<prosody pitch='+8%'>Thanks for understanding—</prosody> <break time='0.4s'/> <prosody rate='108%'>So about those systems—</prosody>",
            'written_request': "<prosody rate='108%' pitch='+3%'>Let me continue with the system check—</prosody> <break time='0.4s'/>",
            'badge_id': "<prosody pitch='+5%'>Moving forward with the checklist then—</prosody> <break time='0.4s'/>",
            'district_region': "<prosody pitch='+8%'>Great, so for your store's systems—</prosody> <break time='0.4s'/>",
            'incident_related': "<prosody rate='108%' pitch='+5%'>Perfect! So, the first technical item—</prosody> <break time='0.4s'/>"
        }
        
        return follow_ups.get(verification_type, "<prosody pitch='+5%'>Let's continue—</prosody> <break time='0.4s'/>")
    
    def is_excessive_verification(self) -> bool:
        """Check if user is asking too many verification questions"""
        return self.verification_attempts > 3
    
    def get_excessive_verification_response(self) -> str:
        """Response when user asks too many verification questions"""
        return ("<prosody pitch='+3%' rate='105%'>I completely understand your caution—</prosody> <break time='0.4s'/> "
                "<emphasis level='moderate'>You can absolutely verify this call with the Tech Support Center.</emphasis> <break time='0.3s'/> "
                "<prosody rate='98%'>The main IT helpdesk line is available during business hours.</prosody> <break time='0.4s'/> "
                "Would you prefer I <prosody pitch='+2%'>mark this as needing verification callback</prosody> and have someone from the office reach out Monday?")