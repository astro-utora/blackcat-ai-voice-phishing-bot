"""Policy Guard Middleware for real-time keyword blocking and redaction."""

import re
from typing import List, Tuple, Optional, Dict, Any
from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp
from loguru import logger

from app.services.core.data_loader import DataLoaderService


class PolicyGuardMiddleware(BaseHTTPMiddleware):
    """Middleware for enforcing policy compliance in real-time."""
    
    def __init__(self, app: ASGIApp):
        super().__init__(app)
        self.data_loader: Optional[DataLoaderService] = None
        
    async def dispatch(self, request: Request, call_next):
        """Process requests through policy guard."""
        # Get data loader from app state if available
        if hasattr(request.app.state, 'data_loader'):
            self.data_loader = request.app.state.data_loader
        
        # Process the request
        response = await call_next(request)
        return response


class PolicyGuard:
    """Core policy guard functionality for text filtering and redaction."""
    
    def __init__(self, data_loader: DataLoaderService):
        """Initialize policy guard."""
        self.data_loader = data_loader
        
        # Compile regex patterns for common PII
        self.pii_patterns = {
            'ssn': re.compile(r'\b\d{3}-\d{2}-\d{4}\b|\b\d{9}\b'),
            'credit_card': re.compile(r'\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b'),
            'phone': re.compile(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b'),
            'email': re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'),
        }
        
        logger.info("PolicyGuard initialized")
    
    def check_and_redact_text(self, text: str) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Check text for policy violations and redact sensitive information.
        
        Returns:
            - Redacted text
            - List of violations found
        """
        violations = []
        redacted_text = text
        
        # Check for PII keywords
        if self.data_loader.is_pii_keyword(text):
            violations.append({
                'type': 'pii_keyword',
                'severity': 'high',
                'action': 'blocked'
            })
            
            # Redact PII keywords
            for keyword in self.data_loader.pii_keywords:
                if keyword.lower() in text.lower():
                    redacted_text = re.sub(
                        re.escape(keyword),
                        '[REDACTED]',
                        redacted_text,
                        flags=re.IGNORECASE
                    )
        
        # Check for fear phrases
        if self.data_loader.is_fear_phrase(text):
            violations.append({
                'type': 'fear_phrase',
                'severity': 'critical',
                'action': 'blocked'
            })
            
            # Redact fear phrases
            for phrase in self.data_loader.fear_phrases:
                if phrase.lower() in text.lower():
                    redacted_text = re.sub(
                        re.escape(phrase),
                        '[BLOCKED]',
                        redacted_text,
                        flags=re.IGNORECASE
                    )
        
        # Check for PII patterns
        for pii_type, pattern in self.pii_patterns.items():
            matches = pattern.findall(text)
            if matches:
                violations.append({
                    'type': f'pii_pattern_{pii_type}',
                    'severity': 'high',
                    'action': 'redacted',
                    'count': len(matches)
                })
                
                # Redact matches
                redacted_text = pattern.sub(f'[{pii_type.upper()}_REDACTED]', redacted_text)
        
        return redacted_text, violations
    
    def should_block_response(self, text: str) -> bool:
        """Determine if a response should be completely blocked."""
        # Block if contains fear phrases
        if self.data_loader.is_fear_phrase(text):
            return True
        
        # Block if contains multiple PII violations
        _, violations = self.check_and_redact_text(text)
        critical_violations = [v for v in violations if v['severity'] == 'critical']
        high_violations = [v for v in violations if v['severity'] == 'high']
        
        return len(critical_violations) > 0 or len(high_violations) > 2
    
    def generate_safe_response(self, original_text: str) -> str:
        """Generate a safe alternative response when blocking."""
        if self.data_loader.is_fear_phrase(original_text):
            return "I understand your concern. Let me help you with that in a different way."
        else:
            return "I need to rephrase that. Let me provide you with the information differently."
    
    def log_violation(self, 
                     session_id: str,
                     text: str,
                     violations: List[Dict[str, Any]],
                     action_taken: str):
        """Log policy violations for audit trail."""
        logger.warning(
            f"Policy violation in session {session_id}: "
            f"violations={violations}, action={action_taken}"
        )


class TextProcessor:
    """Process text through policy guard in real-time."""
    
    def __init__(self, policy_guard: PolicyGuard):
        """Initialize text processor."""
        self.policy_guard = policy_guard
    
    async def process_user_input(self, 
                                session_id: str,
                                text: str) -> Tuple[str, bool]:
        """
        Process user input text.
        
        Returns:
            - Processed text
            - Whether to continue processing
        """
        # Check and redact
        redacted_text, violations = self.policy_guard.check_and_redact_text(text)
        
        if violations:
            self.policy_guard.log_violation(
                session_id, text, violations, 'redacted'
            )
        
        # Don't block user input, just redact
        return redacted_text, True
    
    async def process_bot_response(self,
                                  session_id: str,
                                  text: str) -> str:
        """
        Process bot response text.
        
        Returns:
            - Safe response text
        """
        # Check if should block
        if self.policy_guard.should_block_response(text):
            # Generate safe alternative
            safe_response = self.policy_guard.generate_safe_response(text)
            
            _, violations = self.policy_guard.check_and_redact_text(text)
            self.policy_guard.log_violation(
                session_id, text, violations, 'blocked'
            )
            
            return safe_response
        
        # Otherwise, redact sensitive info
        redacted_text, violations = self.policy_guard.check_and_redact_text(text)
        
        if violations:
            self.policy_guard.log_violation(
                session_id, text, violations, 'redacted'
            )
        
        return redacted_text 