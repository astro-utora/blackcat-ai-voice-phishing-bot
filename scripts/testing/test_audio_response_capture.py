#!/usr/bin/env python3
"""
Test script to debug audio response capture after AI speaks.
This helps identify why user responses are not being captured properly.
"""

import asyncio
import sys
import os
from pathlib import Path
import time
import numpy as np

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent.parent))

# Import the test module
from test_pipeline_e2e import OptimizedPipelineE2ETest

async def test_response_capture():
    """Test if user responses are captured properly after AI speaks."""
    
    print("\n" + "="*60)
    print("AUDIO RESPONSE CAPTURE TEST")
    print("="*60)
    print("\nThis test will:")
    print("1. AI will speak a greeting")
    print("2. System will immediately start listening for your response")
    print("3. You have 8 seconds to respond")
    print("\n⚠️  IMPORTANT: Start speaking IMMEDIATELY after the AI finishes!")
    print("="*60)
    
    # Create test instance with debugging enabled
    test = OptimizedPipelineE2ETest(
        enable_incremental_stt=True,
        skip_precaching=True,
        optimize_chunking=True,
        enable_vad=True,
        enable_parallel_processing=True
    )
    
    try:
        # Initialize services
        print("\n📦 Initializing services...")
        await test.initialize()
        
        # Test with sarah_compliance persona (AI speaks first)
        print("\n🎭 Starting test with AI greeting...")
        print("⏳ Please wait for AI to speak, then respond immediately!")
        
        await test.test_pipeline(
            persona_id="sarah_compliance",
            use_microphone=True,
            record_duration=8.0,  # Longer recording time
            with_cues=False,  # No audio cues for faster response
            audio_device=None  # Use default device
        )
        
        print("\n✅ Test complete!")
        
        # Ask if the response was captured
        response = input("\nDid the system capture and respond to your speech? (y/n): ")
        if response.lower() == 'n':
            print("\n🔍 Debugging tips:")
            print("1. Check your microphone volume and permissions")
            print("2. Try speaking louder or closer to the microphone")
            print("3. Ensure no background noise is interfering")
            print("4. Try with --audio-device flag to select a specific microphone")
            
    finally:
        await test.shutdown()

async def test_simple_recording():
    """Test basic microphone recording without AI greeting."""
    
    print("\n" + "="*60)
    print("SIMPLE RECORDING TEST")
    print("="*60)
    print("\nThis test will record for 5 seconds without AI greeting.")
    print("Start speaking when you see the message.")
    print("="*60)
    
    test = OptimizedPipelineE2ETest(
        enable_vad=False,  # Disable VAD for this test
        enable_parallel_processing=False
    )
    
    try:
        await test.initialize()
        
        input("\nPress Enter when ready to record...")
        
        await test.test_pipeline(
            persona_id="test_mode",
            use_microphone=True,
            record_duration=5.0,
            with_cues=True,
            audio_device=None
        )
        
    finally:
        await test.shutdown()

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Test audio response capture")
    parser.add_argument("--simple", action="store_true", help="Run simple recording test")
    parser.add_argument("--list-devices", action="store_true", help="List audio devices")
    
    args = parser.parse_args()
    
    if args.list_devices:
        import sounddevice as sd
        print("\nAvailable audio devices:")
        print(sd.query_devices())
    elif args.simple:
        asyncio.run(test_simple_recording())
    else:
        asyncio.run(test_response_capture())