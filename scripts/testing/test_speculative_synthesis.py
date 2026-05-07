#!/usr/bin/env python3
"""Test script for speculative synthesis TTS/STT pipeline improvements."""

import asyncio
import time
import sys
import os
from pathlib import Path
from dotenv import load_dotenv

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

# Load environment variables from .env file
env_path = project_root / '.env'
if env_path.exists():
    load_dotenv(env_path)
    print(f"Loaded environment from {env_path}")

import numpy as np
from loguru import logger
from typing import Dict, Any, List

# Import our enhanced components
from app.services.conversation.speculative_synthesis import (
    SpeculativeSynthesisEngine,
    ResponseCategory
)
from app.services.providers.tts.enhanced_elevenlabs_tts import EnhancedElevenLabsTTSService
from app.services.conversation.pipeline import ConversationPipeline
try:
    from app.services.providers.tts.ultra_low_latency_tts import UltraLowLatencyTTS, LatencyOptimization
    ULTRA_LOW_LATENCY_AVAILABLE = True
except ImportError:
    ULTRA_LOW_LATENCY_AVAILABLE = False
    logger.warning("Ultra-low latency TTS not available")

try:
    from app.services.providers.tts.turbo_tts import TurboTTS
    TURBO_TTS_AVAILABLE = True
except ImportError:
    TURBO_TTS_AVAILABLE = False
    logger.warning("Turbo TTS not available")


class LatencyBenchmark:
    """Benchmark latency improvements with speculative synthesis."""
    
    def __init__(self):
        self.results = {
            'baseline': [],
            'speculative': [],
            'cache_hits': 0,
            'total_requests': 0
        }
    
    async def measure_baseline_latency(self, tts_service, test_phrases: List[str]):
        """Measure baseline TTS latency without speculative synthesis."""
        logger.info("Measuring baseline latency...")
        
        for phrase in test_phrases:
            start_time = time.time()
            
            result = await tts_service.synthesize_text(
                text=phrase,
                session_id="baseline_test",
                streaming=False
            )
            
            latency = time.time() - start_time
            self.results['baseline'].append(latency)
            logger.debug(f"Baseline: '{phrase[:30]}...' - {latency*1000:.1f}ms")
        
        avg_baseline = np.mean(self.results['baseline']) * 1000
        logger.info(f"Average baseline latency: {avg_baseline:.1f}ms")
        return avg_baseline
    
    async def measure_speculative_latency(self, tts_service, test_conversations: List[Dict]):
        """Measure latency with speculative synthesis."""
        logger.info("Measuring speculative synthesis latency...")
        
        for conv in test_conversations:
            # Update context with user input
            if tts_service.speculative_engine:
                await tts_service.speculative_engine.update_context(conv['user'])
            
            # Allow time for speculative synthesis
            await asyncio.sleep(0.1)
            
            # Measure response synthesis time
            start_time = time.time()
            
            result = await tts_service.synthesize_text(
                text=conv['bot'],
                session_id="speculative_test",
                streaming=True
            )
            
            latency = time.time() - start_time
            self.results['speculative'].append(latency)
            
            if result.get('cached'):
                self.results['cache_hits'] += 1
            
            self.results['total_requests'] += 1
            
            logger.debug(f"Speculative: '{conv['bot'][:30]}...' - {latency*1000:.1f}ms "
                        f"(cached={result.get('cached', False)})")
        
        avg_speculative = np.mean(self.results['speculative']) * 1000
        cache_hit_rate = self.results['cache_hits'] / max(1, self.results['total_requests'])
        
        logger.info(f"Average speculative latency: {avg_speculative:.1f}ms")
        logger.info(f"Cache hit rate: {cache_hit_rate:.1%}")
        
        return avg_speculative, cache_hit_rate
    
    def print_summary(self):
        """Print benchmark summary."""
        if not self.results['baseline'] or not self.results['speculative']:
            logger.warning("Incomplete benchmark data")
            return
        
        baseline_avg = np.mean(self.results['baseline']) * 1000
        speculative_avg = np.mean(self.results['speculative']) * 1000
        improvement = (baseline_avg - speculative_avg) / baseline_avg * 100
        
        print("\n" + "="*60)
        print("SPECULATIVE SYNTHESIS BENCHMARK RESULTS")
        print("="*60)
        print(f"Baseline Average Latency:     {baseline_avg:.1f}ms")
        print(f"Speculative Average Latency:  {speculative_avg:.1f}ms")
        print(f"Latency Improvement:          {improvement:.1f}%")
        print(f"Cache Hit Rate:               {self.results['cache_hits']}/{self.results['total_requests']} "
              f"({self.results['cache_hits']/max(1, self.results['total_requests']):.1%})")
        print("="*60)


async def test_speculative_engine():
    """Test the speculative synthesis engine."""
    logger.info("Testing Speculative Synthesis Engine...")
    
    engine = SpeculativeSynthesisEngine(
        cache_size=100,
        confidence_threshold=0.7
    )
    
    # Test context updates and predictions
    test_inputs = [
        "Hello, how are you?",
        "What's the weather like?",
        "Can you help me with something?",
        "Thank you for your help",
        "Goodbye"
    ]
    
    for input_text in test_inputs:
        await engine.update_context(input_text)
        stats = engine.get_statistics()
        logger.info(f"After '{input_text}': Phase={stats['conversation_phase']}, "
                   f"Intent={stats['current_intent']}")
    
    # Check predictions
    stats = engine.get_statistics()
    logger.info(f"Engine stats: {stats}")


async def test_enhanced_tts():
    """Test the enhanced TTS service with speculative synthesis."""
    logger.info("Testing Enhanced TTS Service...")
    
    # Create service (Note: requires API key in environment)
    tts_service = EnhancedElevenLabsTTSService(
        enable_speculative=True,
        cache_size=200
    )
    
    try:
        # Initialize service
        await tts_service.initialize()
        
        # Wait for cache warming
        await asyncio.sleep(2)
        
        # Create benchmark
        benchmark = LatencyBenchmark()
        
        # Test phrases for baseline
        test_phrases = [
            "Hello, how can I help you today?",
            "I understand what you're saying.",
            "Let me think about that for a moment.",
            "That's a great question.",
            "Could you please repeat that?",
            "Thank you for your patience.",
            "Is there anything else I can help you with?",
            "Have a great day!"
        ]
        
        # Test conversations for speculative
        test_conversations = [
            {"user": "Hello", "bot": "Hi there!"},
            {"user": "How are you?", "bot": "I'm doing well, thank you for asking!"},
            {"user": "What's your name?", "bot": "I understand"},
            {"user": "Can you help me?", "bot": "Of course"},
            {"user": "I need assistance", "bot": "Let me see"},
            {"user": "Thank you", "bot": "You're welcome!"},
            {"user": "One more thing", "bot": "Sure"},
            {"user": "Goodbye", "bot": "Goodbye!"}
        ]
        
        # Run benchmarks
        await benchmark.measure_baseline_latency(tts_service, test_phrases)
        await benchmark.measure_speculative_latency(tts_service, test_conversations)
        
        # Print results
        benchmark.print_summary()
        
        # Get service status
        status = tts_service.get_status()
        logger.info(f"TTS Service Status: {status}")
        
    finally:
        await tts_service.shutdown()


async def test_ultra_low_latency():
    """Test ultra-low latency TTS optimizations."""
    if not ULTRA_LOW_LATENCY_AVAILABLE:
        logger.warning("Skipping ultra-low latency test - module not available")
        return
    
    logger.info("Testing Ultra-Low Latency TTS...")
    
    # Create service with all optimizations
    opts = LatencyOptimization(
        use_streaming=True,
        use_websocket=False,  # Start with HTTP
        chunk_size_ms=20,
        prefetch_depth=3,
        parallel_synthesis=3,
        compression=True
    )
    
    tts = UltraLowLatencyTTS(
        api_key=os.getenv("ELEVENLABS_API_KEY"),
        optimizations=opts
    )
    
    try:
        await tts.initialize()
        
        # Test phrases - mix of cached and uncached
        test_phrases = [
            "Hello",
            "I understand",
            "Got it",
            "Yes",
            "No",
            "Thank you",
            "Let me see",
            "Could you repeat that?",
            "One moment please",
            "I'm not sure"
        ]
        
        # Warm cache with common phrases
        logger.info("Warming ultra-low latency cache...")
        for phrase in test_phrases[:6]:
            result = await tts.synthesize_ultra_fast(phrase)
            logger.debug(f"Cached: '{phrase}' - {result.get('total_latency_ms', 0):.1f}ms")
        
        # Test with mix of cached and uncached
        logger.info("\n" + "="*60)
        logger.info("ULTRA-LOW LATENCY BENCHMARK")
        logger.info("="*60)
        
        all_latencies = []
        cache_latencies = []
        uncached_latencies = []
        
        # Test each phrase twice to measure cache effectiveness
        for round_num in range(2):
            logger.info(f"\nRound {round_num + 1}:")
            for phrase in test_phrases:
                result = await tts.synthesize_ultra_fast(phrase)
                
                latency = result.get('total_latency_ms', 0)
                cache_level = result.get('cache_level', 'None')
                
                all_latencies.append(latency)
                if cache_level:
                    cache_latencies.append(latency)
                    logger.info(f"  '{phrase[:20]:20s}': {latency:6.1f}ms [{cache_level}]")
                else:
                    uncached_latencies.append(latency)
                    logger.info(f"  '{phrase[:20]:20s}': {latency:6.1f}ms [SYNTHESIS]")
        
        # Calculate statistics
        metrics = tts.get_metrics()
        
        logger.info("\n" + "="*60)
        logger.info("ULTRA-LOW LATENCY RESULTS")
        logger.info("="*60)
        logger.info(f"Average Latency (all): {np.mean(all_latencies):.1f}ms")
        if cache_latencies:
            logger.info(f"Average Latency (cached): {np.mean(cache_latencies):.1f}ms")
        if uncached_latencies:
            logger.info(f"Average Latency (uncached): {np.mean(uncached_latencies):.1f}ms")
        
        logger.info(f"\nCache Statistics:")
        logger.info(f"  L1 Cache: {metrics['l1_cache_size']} items")
        logger.info(f"  L2 Cache: {metrics['l2_cache_size']} items")
        logger.info(f"  L3 Cache: {metrics['l3_cache_size']} items")
        logger.info(f"  Total Cached: {metrics['total_cached']} items")
        logger.info(f"  Cache Hit Rate: {len(cache_latencies)}/{len(all_latencies)} ({len(cache_latencies)/len(all_latencies)*100:.1f}%)")
        
        logger.info(f"\nFirst Byte Latency: {metrics.get('avg_first_byte_ms', 0):.1f}ms")
        logger.info("="*60)
        
    finally:
        await tts.shutdown()


async def test_turbo_tts():
    """Test Turbo TTS with aggressive optimizations."""
    if not TURBO_TTS_AVAILABLE:
        logger.warning("Skipping Turbo TTS test - module not available")
        return
    
    logger.info("Testing Turbo TTS...")
    
    tts = TurboTTS(api_key=os.getenv("ELEVENLABS_API_KEY"))
    
    try:
        await tts.initialize()
        logger.info(f"TurboTTS initialized with {len(tts.cache)} pre-cached responses")
        
        # Test phrases
        test_phrases = [
            "Hello",
            "Yes",
            "No", 
            "Thank you",
            "I understand",
            "Could you repeat that?",
            "One moment please",
            "Goodbye"
        ]
        
        logger.info("\n" + "="*60)
        logger.info("TURBO TTS BENCHMARK")
        logger.info("="*60)
        
        all_latencies = []
        cached_count = 0
        
        # Test each phrase 3 times
        for round_num in range(3):
            logger.info(f"\nRound {round_num + 1}:")
            for phrase in test_phrases:
                result = await tts.synthesize(phrase)
                
                latency = result['latency_ms']
                cached = result.get('cached', False)
                cache_type = result.get('cache_type', 'none')
                
                all_latencies.append(latency)
                if cached:
                    cached_count += 1
                
                status = f"[{cache_type:6s}]" if cached else "[NEW]"
                logger.info(f"  '{phrase[:20]:20s}': {latency:6.1f}ms {status}")
        
        # Results
        metrics = tts.get_metrics()
        
        logger.info("\n" + "="*60)
        logger.info("TURBO TTS RESULTS")
        logger.info("="*60)
        logger.info(f"Average Latency: {np.mean(all_latencies):.1f}ms")
        logger.info(f"Min Latency: {np.min(all_latencies):.1f}ms")
        logger.info(f"Max Latency: {np.max(all_latencies):.1f}ms")
        logger.info(f"P95 Latency: {np.percentile(all_latencies, 95):.1f}ms")
        logger.info(f"Cache Hit Rate: {metrics['cache_hit_rate']:.1%}")
        logger.info(f"Cache Size: {metrics['cache_size']}")
        logger.info(f"Fuzzy Matches: {metrics['fuzzy_matches']}")
        logger.info("="*60)
        
        # Performance assessment
        avg_latency = np.mean(all_latencies)
        if avg_latency < 50:
            logger.info("✓ EXCELLENT: Average latency < 50ms")
        elif avg_latency < 100:
            logger.info("✓ GOOD: Average latency < 100ms")
        else:
            logger.info("⚠ NEEDS IMPROVEMENT: Average latency > 100ms")
        
    finally:
        await tts.shutdown()


async def test_conversation_pipeline():
    """Test the complete conversation pipeline."""
    logger.info("Testing Conversation Pipeline...")
    
    # Mock services for testing
    class MockSTTService:
        def __init__(self):
            self.is_initialized = True
            self.callbacks = []
        
        async def initialize(self):
            pass
        
        async def add_audio(self, audio_data):
            # Simulate STT processing
            await asyncio.sleep(0.1)
            for callback in self.callbacks:
                await callback({'text': 'Hello, how are you?'})
        
        def add_transcript_callback(self, callback):
            self.callbacks.append(callback)
    
    class MockNLPService:
        async def generate_response(self, text, session_id):
            # Simulate NLP processing
            await asyncio.sleep(0.05)
            return "I'm doing great, thank you for asking!"
    
    # Create services
    stt_service = MockSTTService()
    tts_service = EnhancedElevenLabsTTSService(enable_speculative=True)
    nlp_service = MockNLPService()
    
    # Create pipeline
    pipeline = ConversationPipeline(
        stt_service=stt_service,
        tts_service=tts_service,
        nlp_service=nlp_service,
        enable_speculative=True
    )
    
    try:
        # Start pipeline
        await pipeline.start("test_session")
        
        # Simulate conversation
        logger.info("Simulating conversation...")
        
        # Add some audio input (mock)
        mock_audio = np.random.randn(24000)  # 1 second of audio
        pipeline.add_audio_input(mock_audio)
        
        # Let it process
        await asyncio.sleep(3)
        
        # Get metrics
        metrics = pipeline.get_metrics()
        logger.info(f"Pipeline Metrics: {metrics}")
        
        # Get history
        history = pipeline.get_conversation_history()
        for turn in history:
            logger.info(f"Turn: User='{turn.user_input}', Bot='{turn.bot_response}', "
                       f"Latency={turn.latency*1000:.1f}ms, Cached={turn.was_cached}")
        
    finally:
        await pipeline.stop()
        if tts_service.is_initialized:
            await tts_service.shutdown()


async def compare_all_strategies():
    """Compare all TTS optimization strategies."""
    api_key = os.getenv("ELEVENLABS_API_KEY")
    if not api_key:
        logger.warning("Cannot run comparison - API key not set")
        return
    
    logger.info("\n" + "="*60)
    logger.info("COMPARING ALL TTS STRATEGIES")
    logger.info("="*60)
    
    # Test phrases
    test_phrases = [
        "Hello",
        "I understand",
        "Yes",
        "Thank you",
        "Could you repeat that?",
        "This is a longer sentence that won't be cached initially"
    ]
    
    results = {}
    
    # Strategy 1: Enhanced TTS with speculative
    logger.info("\n1. Testing Enhanced TTS with Speculative...")
    enhanced_tts = EnhancedElevenLabsTTSService(
        api_key=api_key,
        enable_speculative=True,
        cache_size=200
    )
    
    try:
        await enhanced_tts.initialize()
        await asyncio.sleep(2)  # Let cache warm
        
        latencies = []
        for phrase in test_phrases * 2:  # Test twice for cache
            start = time.time()
            result = await enhanced_tts.synthesize_text(phrase, "test_session")
            latencies.append((time.time() - start) * 1000)
        
        results['Enhanced+Speculative'] = {
            'avg': np.mean(latencies),
            'min': np.min(latencies),
            'max': np.max(latencies),
            'p95': np.percentile(latencies, 95)
        }
    finally:
        await enhanced_tts.shutdown()
    
    # Strategy 2: Ultra-Low Latency (if available)
    if ULTRA_LOW_LATENCY_AVAILABLE:
        logger.info("\n2. Testing Ultra-Low Latency TTS...")
        ultra_tts = UltraLowLatencyTTS(
            api_key=api_key,
            optimizations=LatencyOptimization(
                use_streaming=True,
                chunk_size_ms=20,
                parallel_synthesis=3
            )
        )
        
        try:
            await ultra_tts.initialize()
            
            latencies = []
            for phrase in test_phrases * 2:
                result = await ultra_tts.synthesize_ultra_fast(phrase)
                latencies.append(result.get('total_latency_ms', 0))
            
            results['Ultra-Low-Latency'] = {
                'avg': np.mean(latencies),
                'min': np.min(latencies),
                'max': np.max(latencies),
                'p95': np.percentile(latencies, 95)
            }
        finally:
            await ultra_tts.shutdown()
    
    # Strategy 3: Turbo TTS (if available)
    if TURBO_TTS_AVAILABLE:
        logger.info("\n3. Testing Turbo TTS...")
        turbo_tts = TurboTTS(api_key=api_key)
        
        try:
            await turbo_tts.initialize()
            
            latencies = []
            for phrase in test_phrases * 2:
                result = await turbo_tts.synthesize(phrase)
                latencies.append(result.get('latency_ms', 0))
            
            results['Turbo-TTS'] = {
                'avg': np.mean(latencies),
                'min': np.min(latencies),
                'max': np.max(latencies),
                'p95': np.percentile(latencies, 95)
            }
        finally:
            await turbo_tts.shutdown()
    
    # Print comparison table
    logger.info("\n" + "="*60)
    logger.info("STRATEGY COMPARISON RESULTS")
    logger.info("="*60)
    logger.info(f"{'Strategy':<25} {'Avg':>8} {'Min':>8} {'Max':>8} {'P95':>8}")
    logger.info("-" * 60)
    
    for strategy, metrics in results.items():
        logger.info(f"{strategy:<25} {metrics['avg']:>7.1f}ms {metrics['min']:>7.1f}ms "
                   f"{metrics['max']:>7.1f}ms {metrics['p95']:>7.1f}ms")
    
    # Calculate improvements
    if len(results) > 1:
        strategies = list(results.keys())
        base_avg = results[strategies[0]]['avg']
        
        logger.info("\nImprovements:")
        for strategy in strategies[1:]:
            improvement = (base_avg - results[strategy]['avg']) / base_avg * 100
            logger.info(f"  {strategy}: {improvement:.1f}% faster")
    
    logger.info("="*60)


async def main():
    """Main test function."""
    logger.info("Starting Speculative Synthesis Tests")
    logger.info("="*60)
    
    # Test 1: Speculative Engine
    await test_speculative_engine()
    print("\n")
    
    # Test 2: Enhanced TTS (requires API key)
    api_key = os.getenv("ELEVENLABS_API_KEY")
    if api_key:
        logger.info(f"API key found (length: {len(api_key)} chars)")
        
        # Test enhanced TTS
        await test_enhanced_tts()
        print("\n")
        
        # Test ultra-low latency if available
        if ULTRA_LOW_LATENCY_AVAILABLE:
            await test_ultra_low_latency()
            print("\n")
        
        # Test turbo TTS if available
        if TURBO_TTS_AVAILABLE:
            await test_turbo_tts()
            print("\n")
        
        # Compare all strategies
        await compare_all_strategies()
    else:
        logger.warning("Skipping TTS tests - ELEVENLABS_API_KEY not set")
        logger.info("To enable TTS tests, ensure .env file contains ELEVENLABS_API_KEY")
    print("\n")
    
    # Test 3: Conversation Pipeline
    await test_conversation_pipeline()
    
    logger.info("="*60)
    logger.info("All tests completed!")


if __name__ == "__main__":
    # Configure logging
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    
    # Run tests
    asyncio.run(main())