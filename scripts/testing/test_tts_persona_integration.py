#!/usr/bin/env python3
"""Test script for TTS persona integration."""

import asyncio
import sys
import os

# Add parent directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from app.core.config import settings
from app.services.core.data_loader import DataLoaderService
from app.services.providers.tts import ElevenLabsTTSService
from app.core import state as app_state
from loguru import logger


async def test_tts_persona_integration():
    """Test TTS persona integration."""
    logger.info("Testing TTS persona integration...")
    
    # Initialize data loader
    data_loader = DataLoaderService(settings.data_dir)
    await data_loader.start()
    
    # Set data loader in state
    app_state.set_data_loader(data_loader)
    
    # Initialize TTS service
    tts_service = ElevenLabsTTSService()
    await tts_service.initialize()
    
    # Get service status
    status = tts_service.get_status()
    logger.info(f"TTS Service Status: {status}")
    
    # Test persona preprocessing
    if tts_service.persona_service:
        logger.info("Testing persona preprocessing...")
        
        # Test different personas
        test_texts = {
            'sarah_compliance': "Hi, this is Sarah with Compliance. I need to verify your Medicare compliance status.",
            'emily_it_support': "I had to stay home yesterday. The system is experiencing slowness.",
            'jeremy_soc': "This is Jeremy from SOC. Can you describe your badge?",
            'marta_endpoint': "Just double-checking - are you still on Windows 11?"
        }
        
        for persona_id, text in test_texts.items():
            logger.info(f"\nTesting persona: {persona_id}")
            logger.info(f"Original text: {text}")
            
            processed_text = tts_service.persona_service.preprocess_text_for_persona(text, persona_id)
            logger.info(f"Processed text: {processed_text}")
            
            # Get voice settings
            base_settings = {
                'stability': 0.5,
                'similarity_boost': 0.75,
                'style': 0.0,
                'use_speaker_boost': True
            }
            
            settings, voice_id = tts_service.persona_service.apply_persona_voice_settings(
                persona_id, base_settings
            )
            logger.info(f"Voice settings: {settings}")
            logger.info(f"Voice ID: {voice_id}")
    
    # Test acronym processing
    if tts_service.persona_service:
        logger.info("\nTesting acronym processing...")
        
        test_acronyms = [
            "Please check your SOC compliance.",
            "The FDA and DEA require new procedures.",
            "Update your HIPAA training by Monday.",
            "Contact HR about your PTO request."
        ]
        
        for text in test_acronyms:
            processed = tts_service.persona_service._process_acronyms(text)
            logger.info(f"Original: {text}")
            logger.info(f"Processed: {processed}")
    
    # Test pretext scripts
    if tts_service.persona_service:
        logger.info("\nTesting pretext script generation...")
        
        pretexts = data_loader.pretexts.keys()
        for pretext_id in list(pretexts)[:2]:  # Test first 2 pretexts
            try:
                script_data = tts_service.persona_service.generate_pretext_script(pretext_id)
                logger.info(f"\nPretext: {pretext_id}")
                logger.info(f"Persona: {script_data['persona_name']}")
                logger.info(f"Objective: {script_data['pretext_objective']}")
                logger.info(f"Script: {script_data['script'][:200]}...")
            except Exception as e:
                logger.error(f"Error generating script for {pretext_id}: {e}")
    
    # Clean up
    await tts_service.shutdown()
    await data_loader.stop()
    
    logger.info("\nTTS persona integration test complete!")


if __name__ == "__main__":
    asyncio.run(test_tts_persona_integration())