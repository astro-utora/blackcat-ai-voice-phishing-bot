#!/usr/bin/env python3
"""Test script for telephony audio streaming optimizations."""

import asyncio
import time
import numpy as np
from loguru import logger
import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from app.services.audio.telephony_stream import (
    TelephonyAudioStreamManager, 
    ChunkSizeMode,
    TelephonyAudioBuffer,
    AdaptiveJitterBuffer
)
from app.services.telephony.integration import (
    TelephonyIntegration,
    TelephonyConfig,
    CodecType,
    RTPPacket
)


class TelephonySimulator:
    """Simulate telephony network conditions for testing."""
    
    def __init__(self):
        self.base_latency_ms = 20
        self.jitter_range_ms = 10
        self.packet_loss_rate = 0.01
        self.out_of_order_rate = 0.05
        
    def simulate_network_delay(self) -> float:
        """Simulate variable network delay."""
        jitter = np.random.uniform(-self.jitter_range_ms, self.jitter_range_ms)
        return (self.base_latency_ms + jitter) / 1000
    
    def should_drop_packet(self) -> bool:
        """Simulate packet loss."""
        return np.random.random() < self.packet_loss_rate
    
    def should_reorder_packet(self) -> bool:
        """Simulate packet reordering."""
        return np.random.random() < self.out_of_order_rate


async def test_adaptive_jitter_buffer():
    """Test adaptive jitter buffer functionality."""
    logger.info("=" * 50)
    logger.info("Testing Adaptive Jitter Buffer")
    logger.info("=" * 50)
    
    # Create jitter buffer
    jitter_buffer = AdaptiveJitterBuffer(
        sample_rate=16000,
        min_buffer_ms=40,
        max_buffer_ms=200,
        target_buffer_ms=60
    )
    
    # Simulate packet arrival with jitter
    simulator = TelephonySimulator()
    packets_sent = 0
    packets_received = 0
    
    for seq_num in range(100):
        # Create audio packet
        audio = np.random.randn(320).astype(np.float32) * 0.1  # 20ms @ 16kHz
        
        buffer = TelephonyAudioBuffer(
            audio_data=audio,
            sample_rate=16000,
            chunk_id=f"test_{seq_num}",
            timestamp=time.time(),
            duration_ms=20,
            sequence_number=seq_num,
            is_complete=True
        )
        
        # Simulate network conditions
        if not simulator.should_drop_packet():
            # Add network delay
            await asyncio.sleep(simulator.simulate_network_delay())
            
            # Simulate out-of-order delivery
            if simulator.should_reorder_packet() and seq_num > 0:
                # Swap with next packet
                logger.debug(f"Reordering packet {seq_num}")
                await asyncio.sleep(0.01)
            
            # Add to jitter buffer
            accepted = jitter_buffer.add_packet(buffer)
            if accepted:
                packets_received += 1
        else:
            logger.debug(f"Dropped packet {seq_num}")
        
        packets_sent += 1
        
        # Periodically get packets for playout
        if seq_num % 5 == 0:
            playout_packet = jitter_buffer.get_packet()
            if playout_packet:
                logger.debug(f"Playing out packet {playout_packet.sequence_number}")
            
            # Adapt buffer size
            jitter_buffer.adapt_buffer_size()
    
    # Get final metrics
    metrics = jitter_buffer.get_metrics()
    
    logger.info("\nJitter Buffer Metrics:")
    logger.info(f"  Packets sent: {packets_sent}")
    logger.info(f"  Packets received: {packets_received}")
    logger.info(f"  Packet loss: {metrics['packet_loss_count']}")
    logger.info(f"  Out-of-order: {metrics['out_of_order_count']}")
    logger.info(f"  Late packets: {metrics['late_packet_count']}")
    logger.info(f"  Average jitter: {metrics['jitter_ms']:.2f}ms")
    logger.info(f"  Playout delay: {metrics['playout_delay_ms']:.2f}ms")
    logger.info(f"  Buffer depth: {metrics['buffer_depth']}")


async def test_telephony_audio_manager():
    """Test telephony-optimized audio stream manager."""
    logger.info("=" * 50)
    logger.info("Testing Telephony Audio Stream Manager")
    logger.info("=" * 50)
    
    # Create manager with telephony optimizations
    manager = TelephonyAudioStreamManager(
        sample_rate=16000,
        initial_chunk_ms=30,
        overlap_percent=0.1,
        enable_jitter_buffer=True
    )
    
    # Start streaming
    await manager.start()
    
    # Track performance
    start_time = time.time()
    chunks_processed = 0
    
    # Simulate audio streaming
    for i in range(50):
        # Generate audio chunk
        chunk_ms = manager.current_chunk_ms
        samples = int(16000 * chunk_ms / 1000)
        audio = np.sin(2 * np.pi * 440 * np.arange(samples) / 16000) * 0.3
        audio = audio.astype(np.float32)
        
        # Queue audio chunk
        chunk_id = await manager.queue_audio_chunk(audio, priority=5)
        chunks_processed += 1
        
        # Simulate network delay
        await asyncio.sleep(0.02)  # 20ms
        
        # Get audio from stream
        audio_out, metrics = await manager.get_audio_stream(samples)
        
        # Log performance every 10 chunks
        if i % 10 == 0:
            perf = manager.get_performance_metrics()
            logger.info(f"\nChunk {i}:")
            logger.info(f"  Current chunk size: {perf['current_chunk_ms']}ms")
            logger.info(f"  Processing latency: {perf['processing_latency_ms']:.2f}ms")
            logger.info(f"  Buffer underrun rate: {perf['buffer_underrun_rate']:.4f}")
            logger.info(f"  CPU overhead: {perf['cpu_overhead_percent']:.1f}%")
            logger.info(f"  Network jitter: {perf['network_jitter_ms']:.2f}ms")
            
            if perf.get('jitter_buffer'):
                jb = perf['jitter_buffer']
                logger.info(f"  Jitter buffer depth: {jb['buffer_depth']}")
                logger.info(f"  Playout delay: {jb['playout_delay_ms']:.2f}ms")
    
    # Stop streaming
    await manager.stop()
    
    # Final statistics
    elapsed = time.time() - start_time
    logger.info("\nFinal Statistics:")
    logger.info(f"  Total chunks: {chunks_processed}")
    logger.info(f"  Total time: {elapsed:.2f}s")
    logger.info(f"  Average rate: {chunks_processed/elapsed:.1f} chunks/s")


async def test_codec_processing():
    """Test telephony codec processing."""
    logger.info("=" * 50)
    logger.info("Testing Telephony Codec Processing")
    logger.info("=" * 50)
    
    # Test different codecs
    codecs = [CodecType.PCMU, CodecType.PCMA, CodecType.G722, CodecType.OPUS]
    
    for codec_type in codecs:
        logger.info(f"\nTesting {codec_type.value}:")
        
        # Create telephony config
        config = TelephonyConfig(
            codec=codec_type,
            sample_rate=16000 if codec_type in [CodecType.G722, CodecType.OPUS] else 8000,
            packet_time_ms=20
        )
        
        # Create audio manager
        manager = TelephonyAudioStreamManager(
            sample_rate=config.sample_rate,
            initial_chunk_ms=config.packet_time_ms
        )
        
        # Create telephony integration
        telephony = TelephonyIntegration(config, manager)
        
        # Test audio encoding/decoding
        samples = int(config.sample_rate * config.packet_time_ms / 1000)
        original_audio = np.sin(2 * np.pi * 440 * np.arange(samples) / config.sample_rate)
        original_audio = original_audio.astype(np.float32) * 0.5
        
        # Create RTP packet
        rtp_packet = telephony.create_outgoing_rtp(original_audio)
        
        if rtp_packet:
            logger.info(f"  RTP packet size: {len(rtp_packet)} bytes")
            
            # Process incoming RTP
            decoded_audio = await telephony.process_incoming_rtp(rtp_packet)
            
            if decoded_audio is not None:
                # Calculate SNR
                noise = original_audio[:len(decoded_audio)] - decoded_audio
                signal_power = np.mean(original_audio[:len(decoded_audio)]**2)
                noise_power = np.mean(noise**2)
                
                if noise_power > 0:
                    snr = 10 * np.log10(signal_power / noise_power)
                    logger.info(f"  SNR: {snr:.1f} dB")
                else:
                    logger.info(f"  SNR: Perfect (no noise)")
        
        # Get statistics
        stats = telephony.get_statistics()
        logger.info(f"  Packets sent: {stats['packets_sent']}")
        logger.info(f"  Packets received: {stats['packets_received']}")


async def test_dynamic_chunk_sizing():
    """Test dynamic chunk size adaptation."""
    logger.info("=" * 50)
    logger.info("Testing Dynamic Chunk Size Adaptation")
    logger.info("=" * 50)
    
    manager = TelephonyAudioStreamManager(
        sample_rate=16000,
        initial_chunk_ms=30
    )
    
    await manager.start()
    
    # Test different network conditions
    conditions = [
        ("Good Network", 10, 5),    # Low CPU, low jitter
        ("High CPU Load", 80, 10),  # High CPU, moderate jitter
        ("High Jitter", 30, 60),    # Moderate CPU, high jitter
        ("Poor Network", 70, 80),   # High CPU, high jitter
    ]
    
    for condition_name, cpu_load, jitter_ms in conditions:
        logger.info(f"\n{condition_name}:")
        logger.info(f"  Simulated CPU: {cpu_load}%")
        logger.info(f"  Simulated jitter: {jitter_ms}ms")
        
        # Simulate conditions
        manager.cpu_monitor.samples.clear()
        for _ in range(10):
            manager.cpu_monitor.samples.append(cpu_load)
        
        manager.network_monitor.jitter_samples.clear()
        for _ in range(10):
            manager.network_monitor.jitter_samples.append(jitter_ms)
        
        # Let adaptation run
        await asyncio.sleep(0.6)  # Wait for adaptation interval
        
        # Check adapted chunk size
        metrics = manager.get_performance_metrics()
        logger.info(f"  Adapted chunk size: {metrics['current_chunk_ms']}ms")
        logger.info(f"  Mode: {metrics['mode']}")
    
    await manager.stop()


async def test_performance_comparison():
    """Compare performance with and without telephony optimizations."""
    logger.info("=" * 50)
    logger.info("Performance Comparison")
    logger.info("=" * 50)
    
    # Test without optimizations
    logger.info("\nWithout Telephony Optimizations:")
    manager_basic = TelephonyAudioStreamManager(
        sample_rate=16000,
        initial_chunk_ms=100,  # Standard chunk size
        enable_jitter_buffer=False
    )
    manager_basic.chunk_size_mode = ChunkSizeMode.STANDARD
    
    await manager_basic.start()
    
    start_time = time.time()
    for i in range(100):
        audio = np.random.randn(1600).astype(np.float32) * 0.1
        await manager_basic.queue_audio_chunk(audio)
        await asyncio.sleep(0.01)
    
    basic_time = time.time() - start_time
    basic_metrics = manager_basic.get_performance_metrics()
    
    await manager_basic.stop()
    
    logger.info(f"  Processing time: {basic_time:.2f}s")
    logger.info(f"  Latency: {basic_metrics['processing_latency_ms']:.2f}ms")
    logger.info(f"  CPU usage: {basic_metrics['cpu_overhead_percent']:.1f}%")
    
    # Test with optimizations
    logger.info("\nWith Telephony Optimizations:")
    manager_optimized = TelephonyAudioStreamManager(
        sample_rate=16000,
        initial_chunk_ms=20,  # Telephony chunk size
        enable_jitter_buffer=True
    )
    
    await manager_optimized.start()
    
    start_time = time.time()
    for i in range(100):
        audio = np.random.randn(320).astype(np.float32) * 0.1
        await manager_optimized.queue_audio_chunk(audio)
        await asyncio.sleep(0.01)
    
    optimized_time = time.time() - start_time
    optimized_metrics = manager_optimized.get_performance_metrics()
    
    await manager_optimized.stop()
    
    logger.info(f"  Processing time: {optimized_time:.2f}s")
    logger.info(f"  Latency: {optimized_metrics['processing_latency_ms']:.2f}ms")
    logger.info(f"  CPU usage: {optimized_metrics['cpu_overhead_percent']:.1f}%")
    
    # Calculate improvement
    latency_improvement = (basic_metrics['processing_latency_ms'] - 
                          optimized_metrics['processing_latency_ms'])
    logger.info(f"\nImprovement:")
    logger.info(f"  Latency reduction: {latency_improvement:.2f}ms")
    logger.info(f"  Processing speedup: {basic_time/optimized_time:.2f}x")


async def main():
    """Run all telephony optimization tests."""
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    
    tests = [
        test_adaptive_jitter_buffer,
        test_telephony_audio_manager,
        test_codec_processing,
        test_dynamic_chunk_sizing,
        test_performance_comparison
    ]
    
    for test in tests:
        try:
            await test()
            logger.info(f"\n✓ {test.__name__} completed successfully\n")
        except Exception as e:
            logger.error(f"\n✗ {test.__name__} failed: {e}\n")
            import traceback
            traceback.print_exc()
    
    logger.info("=" * 50)
    logger.info("All Telephony Optimization Tests Complete")
    logger.info("=" * 50)


if __name__ == "__main__":
    asyncio.run(main())