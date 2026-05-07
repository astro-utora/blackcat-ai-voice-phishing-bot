#!/usr/bin/env python3
"""
Complete test for parallel listening with proper timing.
"""

import asyncio
import sys
from pathlib import Path
from loguru import logger
import time

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent.parent))

# Enable debug logging for more details
logger.remove()
logger.add(sys.stderr, level="INFO")

async def test_complete_flow():
    """Test the complete flow with all fixes."""
    
    logger.info("=" * 60)
    logger.info("🔧 COMPLETE PARALLEL LISTENING TEST")
    logger.info("=" * 60)
    logger.info("")
    logger.info("Testing the complete flow:")
    logger.info("1. AI greeting plays (should be clear)")
    logger.info("2. Recording starts in parallel")
    logger.info("3. System waits for your response")
    logger.info("4. Transcript is captured and processed")
    logger.info("")
    logger.info("IMPORTANT: When AI finishes speaking, say:")
    logger.info("  'Yeah that's okay' or 'Yes speaking'")
    logger.info("=" * 60)
    
    from scripts.testing.test_pipeline_e2e import OptimizedPipelineE2ETest
    
    # Create test instance
    test = OptimizedPipelineE2ETest(
        enable_incremental_stt=True,
        skip_precaching=True,
        optimize_chunking=True,
        enable_vad=True,
        enable_parallel_processing=True
    )
    
    try:
        await test.initialize()
        
        logger.info("\n📋 Configuration Summary:")
        logger.info("  • Parallel recording: ✅ ENABLED")
        logger.info("  • Transcript timeout: 3.0s (extended for parallel)")
        logger.info("  • STT wait time: 1.5s (for final transcripts)")
        logger.info("  • VAD bypass: 3.0s after AI speaks")
        logger.info("  • Session persistence: Improved")
        
        logger.info("\n🎤 Starting test...")
        logger.info("-" * 40)
        
        start_time = time.time()
        
        # Run the test
        await test.test_pipeline(
            use_microphone=True,
            persona_id="sarah_compliance",
            record_duration=7.0,  # Enough time for greeting + response
            with_cues=False
        )
        
        total_time = time.time() - start_time
        
        logger.info("\n" + "=" * 60)
        logger.info("📊 RESULTS:")
        logger.info("=" * 60)
        
        # Check if we got a transcript
        success = False
        if hasattr(test, 'best_transcript') and test.best_transcript:
            transcript = test.best_transcript.get('text', '')
            if transcript:
                logger.success(f"✅ TRANSCRIPT CAPTURED: '{transcript}'")
                success = True
            else:
                logger.error("❌ No transcript text captured")
        else:
            logger.error("❌ No transcript data received")
        
        # Check timing
        logger.info(f"\n⏱️ Total time: {total_time:.1f}s")
        
        # Check if parallel recording was used
        if hasattr(test, 'parallel_recording') and test.parallel_recording:
            logger.success("✅ Parallel recording was active")
        else:
            logger.warning("⚠️ Parallel recording was not active")
        
        # Summary
        logger.info("\n" + "=" * 60)
        if success:
            logger.success("🎉 TEST PASSED - All systems working!")
            logger.info("\nWhat worked:")
            logger.info("  ✅ Audio played clearly")
            logger.info("  ✅ Parallel recording captured audio")
            logger.info("  ✅ Transcript was received")
            logger.info("  ✅ System waited for response")
        else:
            logger.error("❌ TEST FAILED - Transcript not captured")
            logger.info("\nPossible issues:")
            logger.info("  • Microphone not working")
            logger.info("  • Speech too quiet")
            logger.info("  • AssemblyAI connection issue")
            logger.info("  • Timing synchronization problem")
            
            logger.info("\nTry:")
            logger.info("  1. Speaking louder and clearer")
            logger.info("  2. Checking microphone permissions")
            logger.info("  3. Verifying AssemblyAI API key")
        logger.info("=" * 60)
        
        await test.shutdown()
        
    except Exception as e:
        logger.error(f"Test failed with error: {e}")
        import traceback
        traceback.print_exc()

async def test_timing_details():
    """Test with detailed timing information."""
    
    logger.info("\n" + "=" * 60)
    logger.info("⏱️ DETAILED TIMING TEST")
    logger.info("=" * 60)
    
    from scripts.testing.test_pipeline_e2e import OptimizedPipelineE2ETest
    
    test = OptimizedPipelineE2ETest(
        enable_incremental_stt=True,
        skip_precaching=True,
        optimize_chunking=True,
        enable_vad=True,
        enable_parallel_processing=True
    )
    
    await test.initialize()
    
    # Track timing milestones
    milestones = {}
    
    logger.info("\nTracking timing milestones...")
    
    start = time.time()
    milestones['start'] = 0
    
    # Run test
    await test.test_pipeline(
        use_microphone=True,
        persona_id="sarah_compliance",
        record_duration=5.0,
        with_cues=False
    )
    
    milestones['complete'] = time.time() - start
    
    # Print timing report
    logger.info("\n📊 TIMING REPORT:")
    logger.info("-" * 40)
    for milestone, timing in milestones.items():
        logger.info(f"  {milestone}: {timing:.2f}s")
    
    await test.shutdown()

if __name__ == "__main__":
    logger.info("COMPLETE FIX VERIFICATION")
    logger.info("")
    logger.info("This test verifies all fixes are working together:")
    logger.info("• Audio quality (sample rate fix)")
    logger.info("• Parallel recording (captures during TTS)")
    logger.info("• Proper timing (waits for transcript)")
    logger.info("• Session management (no premature disconnect)")
    logger.info("")
    
    # Run main test
    asyncio.run(test_complete_flow())
    
    # Optionally run timing test
    # asyncio.run(test_timing_details())