"""Unit tests for Policy Guard middleware."""

import pytest
from app.middleware.policy_guard import PolicyGuard, TextProcessor
from app.services.core.data_loader import DataLoaderService
from pathlib import Path


@pytest.fixture
def data_loader():
    """Create a mock data loader."""
    loader = DataLoaderService(Path("data"))
    # Mock data for testing
    loader.pii_keywords = ["password", "credit card", "ssn"]
    loader.fear_phrases = ["urgent action", "arrest warrant", "limited time"]
    return loader


@pytest.fixture
def policy_guard(data_loader):
    """Create a policy guard instance."""
    return PolicyGuard(data_loader)


@pytest.fixture
def text_processor(policy_guard):
    """Create a text processor instance."""
    return TextProcessor(policy_guard)


class TestPolicyGuard:
    """Test Policy Guard functionality."""
    
    def test_pii_detection(self, policy_guard):
        """Test PII keyword detection."""
        text = "Please provide your password and credit card number"
        redacted, violations = policy_guard.check_and_redact_text(text)
        
        assert "[REDACTED]" in redacted
        assert len(violations) > 0
        assert any(v['type'] == 'pii_keyword' for v in violations)
    
    def test_ssn_pattern_detection(self, policy_guard):
        """Test SSN pattern detection."""
        text = "My SSN is 123-45-6789"
        redacted, violations = policy_guard.check_and_redact_text(text)
        
        assert "[SSN_REDACTED]" in redacted
        assert "123-45-6789" not in redacted
        assert any('ssn' in v['type'] for v in violations)
    
    def test_credit_card_pattern_detection(self, policy_guard):
        """Test credit card pattern detection."""
        text = "Card number: 4111 1111 1111 1111"
        redacted, violations = policy_guard.check_and_redact_text(text)
        
        assert "[CREDIT_CARD_REDACTED]" in redacted
        assert "4111" not in redacted
    
    def test_fear_phrase_detection(self, policy_guard):
        """Test fear phrase detection."""
        text = "This is urgent action required immediately!"
        redacted, violations = policy_guard.check_and_redact_text(text)
        
        assert "[BLOCKED]" in redacted
        assert any(v['type'] == 'fear_phrase' for v in violations)
        assert any(v['severity'] == 'critical' for v in violations)
    
    def test_should_block_response(self, policy_guard):
        """Test response blocking logic."""
        # Fear phrase should trigger block
        assert policy_guard.should_block_response("Take urgent action now!")
        
        # Multiple PII violations should trigger block
        text = "SSN 123-45-6789, password hunter2, card 4111111111111111"
        assert policy_guard.should_block_response(text)
        
        # Single PII should not block
        assert not policy_guard.should_block_response("My email is test@example.com")
    
    def test_safe_response_generation(self, policy_guard):
        """Test safe response generation."""
        fear_text = "Urgent action required!"
        safe_response = policy_guard.generate_safe_response(fear_text)
        assert "concern" in safe_response.lower()
        
        pii_text = "Your SSN is 123-45-6789"
        safe_response = policy_guard.generate_safe_response(pii_text)
        assert "rephrase" in safe_response.lower()


class TestTextProcessor:
    """Test Text Processor functionality."""
    
    @pytest.mark.asyncio
    async def test_process_user_input(self, text_processor):
        """Test user input processing."""
        text = "My password is secret123"
        processed, should_continue = await text_processor.process_user_input(
            "session_123", text
        )
        
        assert "[REDACTED]" in processed
        assert should_continue  # User input is never blocked
        assert "secret123" not in processed
    
    @pytest.mark.asyncio
    async def test_process_bot_response(self, text_processor):
        """Test bot response processing."""
        # Safe response should pass through
        safe_text = "How can I help you today?"
        result = await text_processor.process_bot_response("session_123", safe_text)
        assert result == safe_text
        
        # Fear phrase should be replaced
        fear_text = "This requires urgent action immediately!"
        result = await text_processor.process_bot_response("session_123", fear_text)
        assert result != fear_text
        assert "concern" in result.lower()
        
        # PII should be redacted
        pii_text = "Your email test@example.com is on file"
        result = await text_processor.process_bot_response("session_123", pii_text)
        assert "[EMAIL_REDACTED]" in result
        assert "test@example.com" not in result


def test_email_pattern():
    """Test email regex pattern."""
    import re
    pattern = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')
    
    # Valid emails
    assert pattern.search("test@example.com")
    assert pattern.search("user.name+tag@example.co.uk")
    
    # Invalid emails
    assert not pattern.search("not.an.email")
    assert not pattern.search("@example.com")


def test_phone_pattern():
    """Test phone number regex pattern."""
    import re
    pattern = re.compile(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b')
    
    # Valid phone numbers
    assert pattern.search("123-456-7890")
    assert pattern.search("123.456.7890") 
    assert pattern.search("1234567890")
    
    # Invalid phone numbers
    assert not pattern.search("12-456-7890")
    assert not pattern.search("123-45-7890") 