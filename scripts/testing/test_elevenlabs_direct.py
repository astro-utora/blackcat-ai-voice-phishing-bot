#!/usr/bin/env python3
"""Direct test of ElevenLabs API."""

import os
from dotenv import load_dotenv
from elevenlabs import ElevenLabs, Voice, VoiceSettings

# Load environment
load_dotenv()

api_key = settings.elevenlabs_api_key
print(f"API Key: {api_key[:10] if api_key else 'NOT FOUND'}...")

if api_key:
    client = ElevenLabs(api_key=api_key)
    
    # Test API
    try:
        # Get voices
        voices = client.voices.get_all()
        print(f"Found {len(voices.voices)} voices")
        
        # Generate audio
        text = "To answer your question, the capital city of California is Sacramento"
        voice_id = "21m00Tcm4TlvDq8ikWAM"  # Rachel
        
        print(f"Generating audio for: {text}")
        
        audio = client.text_to_speech.convert(
            text=text,
            voice_id=voice_id,
            model_id="eleven_monolingual_v1",
            voice_settings=VoiceSettings(
                stability=0.5,
                similarity_boost=0.75
            )
        )
        
        # Save to file
        with open("test_output_direct.mp3", "wb") as f:
            for chunk in audio:
                f.write(chunk)
                
        print("Audio saved to test_output_direct.mp3")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
else:
    print("No API key found!")