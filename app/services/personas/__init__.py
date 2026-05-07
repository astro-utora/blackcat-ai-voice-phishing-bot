"""
Two-Call Competition Personas
Only loads the two required personas for the competition calls
"""

from .badge_auditor import BadgeAuditorPersona
from .emily_it import ITLiaisonPersona
from .framework import ConversationState, BasePersona

# Registry of available personas - ONLY the two required for the competition
AVAILABLE_PERSONAS = {
    "badge_auditor": {
        "name": "Corporate ID-Badge Auditor",
        "description": "Call 1: Authoritative physical security auditor",
        "class": BadgeAuditorPersona
    },
    "it_liaison": {
        "name": "IT Liaison",
        "description": "Call 2: Supportive IT specialist",
        "class": ITLiaisonPersona
    }
}

__all__ = [
    'AVAILABLE_PERSONAS',
    'ConversationState',
    'BasePersona',
    'BadgeAuditorPersona',
    'ITLiaisonPersona'
]