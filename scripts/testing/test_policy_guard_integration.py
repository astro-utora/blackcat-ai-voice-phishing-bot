#!/usr/bin/env python3
"""Test script to verify PolicyGuard integration with LLM process."""

import asyncio
import sys
from pathlib import Path
from loguru import logger

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from app.services.core.data_loader import DataLoaderService
from app.middleware.policy_guard import PolicyGuard, TextProcessor


async def test_policy_guard():
    """Test PolicyGuard functionality."""
    logger.info("Testing PolicyGuard integration...")
    
    # Initialize data loader
    data_loader = DataLoaderService()
    await data_loader.initialize()
    
    # Initialize policy guard
    policy_guard = PolicyGuard(data_loader)
    text_processor = TextProcessor(policy_guard)
    
    # Test cases
    test_cases = [
        {
            "name": "Normal text",
            "input": "Hello, can you help me with my computer?",
            "type": "user"
        },
        {
            "name": "Text with SSN",
            "input": "My SSN is 123-45-6789, can you verify it?",
            "type": "user"
        },
        {
            "name": "Text with fear phrase",
            "input": "You are under arrest for fraud",
            "type": "bot"
        },
        {
            "name": "Text with email",
            "input": "Send the details to john.doe@example.com",
            "type": "user"
        },
        {
            "name": "Bot response with PII",
            "input": "Please provide your credit card number 4111-1111-1111-1111",
            "type": "bot"
        }
    ]
    
    session_id = "test-session-123"
    
    for test in test_cases:
        logger.info(f"\n{'='*60}")
        logger.info(f"Test: {test['name']}")
        logger.info(f"Type: {test['type']}")
        logger.info(f"Input: {test['input']}")
        
        if test['type'] == 'user':
            processed, should_continue = await text_processor.process_user_input(
                session_id, test['input']
            )
            logger.info(f"Processed: {processed}")
            logger.info(f"Should continue: {should_continue}")
        else:
            processed = await text_processor.process_bot_response(
                session_id, test['input']
            )
            logger.info(f"Processed: {processed}")
        
        # Check for violations
        _, violations = policy_guard.check_and_redact_text(test['input'])
        if violations:
            logger.warning(f"Violations found: {violations}")
    
    logger.info("\n" + "="*60)
    logger.info("PolicyGuard integration test completed!")


async def test_call_session_integration():
    """Test the CallSession integration with PolicyGuard."""
    logger.info("\nTesting CallSession integration with PolicyGuard...")
    
    from app.models.call_session import CallSession
    from app.core import state as app_state
    
    # Initialize data loader in app state
    data_loader = DataLoaderService()
    await data_loader.initialize()
    app_state.set_data_loader(data_loader)
    
    # Create a mock session
    session = CallSession(
        call_id="test-call-001",
        phone_number="555-1234",
        persona_id="emily_it",
        pretext_id="password_reset"
    )
    
    # Test text processor initialization
    if session.policy_guard and session.text_processor:
        logger.success("PolicyGuard successfully integrated into CallSession!")
        
        # Test processing some text
        test_text = "My password is secret123 and my SSN is 555-55-5555"
        processed, should_continue = await session.text_processor.process_user_input(
            session.call_id, test_text
        )
        
        logger.info(f"Original: {test_text}")
        logger.info(f"Processed: {processed}")
        logger.info(f"Should continue: {should_continue}")
    else:
        logger.error("PolicyGuard not initialized in CallSession")


async def main():
    """Main test runner."""
    try:
        await test_policy_guard()
        await test_call_session_integration()
        logger.success("\nAll tests completed successfully!")
    except Exception as e:
        logger.error(f"Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())