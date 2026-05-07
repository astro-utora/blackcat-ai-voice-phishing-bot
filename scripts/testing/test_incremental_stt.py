#!/usr/bin/env python3
"""Test script for incremental STT processing with early response capability."""

import asyncio
import numpy as np
import time
from pathlib import Path
import sys
from loguru import logger

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from app.services.providers.stt.assemblyai_stt import AssemblyAISTTService
from app.services.text_processing.incremental_stt import IncrementalSTTProcessor
from app.services.text_processing.sentence_detection import SentenceBoundaryDetector


class IncrementalSTTTester:
    """Test harness for incremental STT processing."""
    
    def __init__(self):
        """Initialize test harness."""
        self.stt_service = None
        self.test_results = {
            'early_responses': [],
            'boundaries_detected': [],
            'transcripts': [],
            'corrections': []
        }
        
        logger.info("IncrementalSTTTester initialized")
    
    async def setup(self):
        """Setup STT service with enhanced features."""
        logger.info("Setting up enhanced STT service...")
        
        # Initialize STT service with enhanced features
        self.stt_service = AssemblyAISTTService(
            enable_incremental=True,
            enable_boundary_detection=True
        )
        
        # Add callbacks
        self.stt_service.add_transcript_callback(self.on_transcript)
        self.stt_service.add_early_response_callback(self.on_early_response)
        self.stt_service.add_boundary_callback(self.on_boundary_detected)
        
        # Initialize service
        await self.stt_service.initialize()
        
        logger.info("Enhanced STT service ready")
    
    async def on_transcript(self, transcript_data: dict):
        """Handle transcript callback."""
        logger.info(f"Transcript: {transcript_data.get('text', '')[:50]}... "
                   f"[{transcript_data.get('status')}] "
                   f"confidence={transcript_data.get('confidence', 0):.2f}")
        
        self.test_results['transcripts'].append(transcript_data)
        
        # Check for processing metadata
        if 'processing' in transcript_data:
            processing = transcript_data['processing']
            action = processing.get('action')
            confidence_level = processing.get('confidence_level')
            
            logger.info(f"  Processing: action={action}, confidence_level={confidence_level}")
            
            # Check for corrections
            if 'correction' in processing:
                correction = processing['correction']
                logger.warning(f"  Correction applied: {correction.text}")
                self.test_results['corrections'].append(correction)
    
    async def on_early_response(self, response_data: dict):
        """Handle early response trigger."""
        logger.success(f"🚀 Early response triggered! "
                      f"confidence={response_data.get('confidence')}, "
                      f"time={response_data.get('response_time', 0):.2f}s")
        
        self.test_results['early_responses'].append(response_data)
        
        # Log hypotheses
        for hypothesis in response_data.get('hypotheses', []):
            logger.info(f"  Hypothesis {hypothesis.id}: "
                       f"intent={hypothesis.intent}, "
                       f"confidence={hypothesis.overall_confidence:.2f}")
    
    async def on_boundary_detected(self, session_id: str, boundaries: list):
        """Handle sentence boundary detection."""
        for boundary in boundaries:
            logger.info(f"📍 Boundary detected at position {boundary.position}: "
                       f"type={boundary.boundary_type.value}, "
                       f"confidence={boundary.confidence:.2f}, "
                       f"reason={boundary.reason}")
        
        self.test_results['boundaries_detected'].extend(boundaries)
    
    def generate_test_audio(self, duration_ms: int = 100) -> np.ndarray:
        """Generate test audio data."""
        sample_rate = 16000
        samples = int(sample_rate * duration_ms / 1000)
        
        # Generate some noise to simulate speech
        audio = np.random.randn(samples) * 0.1
        
        # Add some periodic components to simulate voice
        t = np.linspace(0, duration_ms/1000, samples)
        audio += np.sin(2 * np.pi * 200 * t) * 0.05  # Fundamental frequency
        audio += np.sin(2 * np.pi * 400 * t) * 0.03  # Harmonic
        
        # Convert to int16
        audio = np.clip(audio * 32767, -32768, 32767).astype(np.int16)
        
        return audio
    
    async def test_incremental_processing(self):
        """Test incremental STT processing with simulated audio."""
        logger.info("\n" + "="*60)
        logger.info("Testing Incremental STT Processing")
        logger.info("="*60)
        
        session_id = "test_session_001"
        
        # Simulate streaming audio chunks
        chunk_duration_ms = 100
        num_chunks = 30  # 3 seconds total
        
        logger.info(f"Streaming {num_chunks} chunks of {chunk_duration_ms}ms audio...")
        
        for i in range(num_chunks):
            # Generate audio chunk
            audio_chunk = self.generate_test_audio(chunk_duration_ms)
            
            # Send to STT service
            await self.stt_service.add_audio({
                'type': 'speech_frame',
                'audio': audio_chunk,
                'session_id': session_id,
                'timestamp': time.time()
            })
            
            # Simulate real-time streaming
            await asyncio.sleep(chunk_duration_ms / 1000)
            
            # Add pauses to simulate sentence boundaries
            if i in [10, 20]:  # Add longer pauses
                logger.info(f"  Adding pause at chunk {i}...")
                await asyncio.sleep(0.3)
        
        # Signal end of speech
        logger.info("Signaling end of speech...")
        await self.stt_service.add_audio({
            'type': 'speech_segment',
            'session_id': session_id,
            'timestamp': time.time()
        })
        
        # Wait for final processing
        await asyncio.sleep(1)
        
        # Get final processing state
        if self.stt_service.incremental_processor:
            final_state = self.stt_service.get_session_processing_state(session_id)
            if final_state:
                logger.info(f"\nFinal Processing State:")
                logger.info(f"  Current text: {final_state.get('current_text', '')}")
                logger.info(f"  Active hypotheses: {final_state.get('active_hypotheses', 0)}")
                logger.info(f"  Segments processed: {final_state.get('segments_processed', 0)}")
                logger.info(f"  Corrections made: {final_state.get('corrections_made', 0)}")
    
    async def test_confidence_thresholds(self):
        """Test different confidence threshold behaviors."""
        logger.info("\n" + "="*60)
        logger.info("Testing Confidence Thresholds")
        logger.info("="*60)
        
        # Create standalone processor for testing
        processor = IncrementalSTTProcessor()
        
        # Test different confidence levels
        test_cases = [
            {'text': 'Hello there', 'confidence': 0.5, 'expected': 'low'},
            {'text': 'How are you today', 'confidence': 0.7, 'expected': 'medium'},
            {'text': 'I need help with something', 'confidence': 0.85, 'expected': 'high'},
            {'text': 'What is your name?', 'confidence': 0.96, 'expected': 'very_high'}
        ]
        
        for i, test in enumerate(test_cases):
            logger.info(f"\nTest {i+1}: confidence={test['confidence']}")
            
            result = await processor.process_transcript({
                'session_id': f'test_{i}',
                'text': test['text'],
                'status': 'partial',
                'confidence': test['confidence'],
                'timestamp': time.time()
            })
            
            logger.info(f"  Text: '{test['text']}'")
            logger.info(f"  Confidence level: {result.get('confidence_level')}")
            logger.info(f"  Action: {result.get('action')}")
            logger.info(f"  Expected: {test['expected']}")
            
            assert result.get('confidence_level') == test['expected'], \
                f"Expected {test['expected']}, got {result.get('confidence_level')}"
        
        logger.success("✓ All confidence threshold tests passed")
    
    async def test_boundary_detection(self):
        """Test sentence boundary detection."""
        logger.info("\n" + "="*60)
        logger.info("Testing Sentence Boundary Detection")
        logger.info("="*60)
        
        # Create standalone detector for testing
        detector = SentenceBoundaryDetector()
        
        # Test cases with different boundary types
        test_texts = [
            "Hello there. How are you today?",
            "What's your name",  # No punctuation
            "I need help with, you know, something important",
            "Can you help me?",
            "This is a statement.",
            "Well, I was thinking... maybe we could try"
        ]
        
        for text in test_texts:
            logger.info(f"\nTesting: '{text}'")
            
            boundaries = detector.detect_boundaries(text)
            
            if boundaries:
                for boundary in boundaries:
                    logger.info(f"  Boundary at position {boundary.position}: "
                               f"{boundary.boundary_type.value} "
                               f"(confidence={boundary.confidence:.2f})")
            else:
                logger.info("  No boundaries detected")
        
        logger.success("✓ Boundary detection tests completed")
    
    async def test_correction_mechanism(self):
        """Test correction mechanism for misinterpretations."""
        logger.info("\n" + "="*60)
        logger.info("Testing Correction Mechanism")
        logger.info("="*60)
        
        processor = IncrementalSTTProcessor()
        session_id = "correction_test"
        
        # Simulate transcripts with confidence drop (indicating possible error)
        transcripts = [
            {'text': 'I want to', 'confidence': 0.9},
            {'text': 'I want to bye', 'confidence': 0.6},  # Low confidence, likely error
            {'text': 'I want to buy', 'confidence': 0.95}   # Correction
        ]
        
        for i, transcript in enumerate(transcripts):
            logger.info(f"\nProcessing transcript {i+1}: '{transcript['text']}' "
                       f"(confidence={transcript['confidence']})")
            
            result = await processor.process_transcript({
                'session_id': session_id,
                'text': transcript['text'],
                'status': 'partial',
                'confidence': transcript['confidence'],
                'timestamp': time.time() + i
            })
            
            if 'correction' in result:
                logger.warning(f"  Correction applied: {result['correction'].text}")
                self.test_results['corrections'].append(result['correction'])
            
            logger.info(f"  Action: {result.get('action')}")
        
        # Check if correction was made
        if self.test_results['corrections']:
            logger.success(f"✓ {len(self.test_results['corrections'])} corrections applied")
        else:
            logger.info("No corrections needed")
    
    async def print_summary(self):
        """Print test summary."""
        logger.info("\n" + "="*60)
        logger.info("Test Summary")
        logger.info("="*60)
        
        # Get service metrics
        if self.stt_service:
            status = self.stt_service.get_status()
            metrics = status.get('metrics', {})
            
            logger.info(f"Service Metrics:")
            logger.info(f"  Total transcripts: {metrics.get('total_transcripts', 0)}")
            logger.info(f"  Early responses: {metrics.get('early_responses', 0)}")
            logger.info(f"  Boundaries detected: {metrics.get('boundaries_detected', 0)}")
            logger.info(f"  Corrections applied: {metrics.get('corrections_applied', 0)}")
            logger.info(f"  Avg response time: {metrics.get('avg_response_time', 0):.2f}s")
        
        logger.info(f"\nTest Results:")
        logger.info(f"  Transcripts received: {len(self.test_results['transcripts'])}")
        logger.info(f"  Early responses triggered: {len(self.test_results['early_responses'])}")
        logger.info(f"  Boundaries detected: {len(self.test_results['boundaries_detected'])}")
        logger.info(f"  Corrections made: {len(self.test_results['corrections'])}")
        
        # Show early response details
        if self.test_results['early_responses']:
            logger.info(f"\nEarly Response Details:")
            for resp in self.test_results['early_responses']:
                logger.info(f"  - Triggered at {resp.get('response_time', 0):.2f}s "
                           f"with {resp.get('confidence')} confidence")
    
    async def cleanup(self):
        """Cleanup resources."""
        if self.stt_service:
            await self.stt_service.shutdown()
        logger.info("Cleanup complete")
    
    async def run(self):
        """Run all tests."""
        try:
            await self.setup()
            
            # Run individual tests
            await self.test_confidence_thresholds()
            await self.test_boundary_detection()
            await self.test_correction_mechanism()
            
            # Note: Incremental processing test requires real AssemblyAI API
            # Uncomment to test with real API
            # await self.test_incremental_processing()
            
            await self.print_summary()
            
        except Exception as e:
            logger.error(f"Test failed: {e}", exc_info=True)
        finally:
            await self.cleanup()


async def main():
    """Main entry point."""
    logger.info("Starting Incremental STT Test Suite")
    logger.info("="*60)
    
    tester = IncrementalSTTTester()
    await tester.run()
    
    logger.success("\n✅ All tests completed!")


if __name__ == "__main__":
    asyncio.run(main())