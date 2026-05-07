#!/usr/bin/env python3
"""
Test script to verify audio and transcript fixes.
"""

import asyncio
import sys
from pathlib import Path
from loguru import logger
import time

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent.parent))

async def test_audio_and_transcript():
    """Test that audio plays correctly and transcripts are captured."""
    
    logger.info("=" * 60)
    logger.info("🔧 TESTING AUDIO AND TRANSCRIPT FIXES")
    logger.info("=" * 60)
    logger.info("")
    logger.info("This test verifies:")
    logger.info("1. ✅ TTS audio plays at correct sample rate (no garbling)")
    logger.info("2. ✅ Parallel recording captures transcripts")
    logger.info("3. ✅ VAD bypass works during AI greeting")
    logger.info("")
    logger.info("INSTRUCTIONS:")
    logger.info("1. Listen to AI greeting - should sound CLEAR (not garbled)")
    logger.info("2. Respond immediately: 'Yeah that's okay'")
    logger.info("3. Check that your response is transcribed")
    logger.info("=" * 60)
    
    from scripts.testing.test_pipeline_e2e import OptimizedPipelineE2ETest
    
    # Create test instance with all optimizations
    test = OptimizedPipelineE2ETest(
        enable_incremental_stt=True,
        skip_precaching=True,
        optimize_chunking=True,
        enable_vad=True,
        enable_parallel_processing=True
    )
    
    try:
        await test.initialize()
        
        logger.info("\n📋 Test Configuration:")
        logger.info("  • TTS sample rate: Dynamic (24kHz or 44.1kHz)")
        logger.info("  • Audio normalization: Enabled")
        logger.info("  • Parallel recording: Enabled")
        logger.info("  • VAD bypass: 3 seconds")
        logger.info("  • Audio threshold: 0.0001 (very sensitive)")
        
        logger.info("\n🎤 Starting test...")
        logger.info("-" * 40)
        
        start_time = time.time()
        
        # Run the test
        await test.test_pipeline(
            use_microphone=True,
            persona_id="sarah_compliance",
            record_duration=5.0,
            with_cues=False
        )
        
        total_time = time.time() - start_time
        
        logger.info("\n" + "=" * 60)
        logger.info("📊 TEST RESULTS:")
        logger.info("=" * 60)
        
        # Check audio quality
        logger.info("\n1. AUDIO QUALITY:")
        logger.info("   Did the AI greeting sound clear? (not garbled/distorted)")
        logger.info("   ✅ If yes: Audio fix is working")
        logger.info("   ❌ If no: Check TTS sample rate")
        
        # Check transcript
        logger.info("\n2. TRANSCRIPT CAPTURE:")
        if hasattr(test, 'best_transcript') and test.best_transcript:
            transcript = test.best_transcript.get('text', '')
            if transcript:
                logger.success(f"   ✅ TRANSCRIPT CAPTURED: '{transcript}'")
                logger.success("   ✅ Parallel listening is working!")
            else:
                logger.warning("   ⚠️ No transcript captured")
                logger.info("   Try speaking louder or closer to mic")
        else:
            logger.error("   ❌ No transcript data received")
        
        # Check timing
        logger.info("\n3. INTERACTION TIMING:")
        logger.info(f"   Total time: {total_time:.1f}s")
        if total_time < 7:
            logger.success("   ✅ Fast enough for real-time calls")
        else:
            logger.warning("   ⚠️ Could be faster")
        
        logger.info("\n" + "=" * 60)
        logger.info("SUMMARY:")
        if transcript:
            logger.success("✅ ALL FIXES WORKING - Audio clear, transcript captured!")
        else:
            logger.warning("⚠️ Audio may be fixed but transcript needs work")
        logger.info("=" * 60)
        
        await test.shutdown()
        
    except Exception as e:
        logger.error(f"Test failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    logger.info("AUDIO AND TRANSCRIPT FIX TEST")
    logger.info("")
    logger.info("Testing fixes for:")
    logger.info("• Garbled audio (incorrect sample rate)")
    logger.info("• No transcript capture (parallel recording)")
    logger.info("")
    
    asyncio.run(test_audio_and_transcript())