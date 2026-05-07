#!/usr/bin/env python3
"""Test packet loss concealment functionality for telephony audio streaming."""

import asyncio
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple
import random
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from app.audio.packet_loss_concealment import (
    PacketLossConcealer,
    PacketInfo,
    PLCQualityEstimator
)
from app.services.audio.telephony_stream import (
    TelephonyAudioStreamManager,
    TelephonyAudioBuffer
)
from loguru import logger


def generate_test_audio(duration_ms: int, sample_rate: int = 16000, 
                        frequency: float = 440.0) -> np.ndarray:
    """Generate test audio signal (sine wave with some harmonics)."""
    duration_sec = duration_ms / 1000.0
    t = np.linspace(0, duration_sec, int(sample_rate * duration_sec))
    
    # Generate complex signal with harmonics (simulating speech)
    signal = np.sin(2 * np.pi * frequency * t)  # Fundamental
    signal += 0.3 * np.sin(2 * np.pi * frequency * 2 * t)  # 2nd harmonic
    signal += 0.2 * np.sin(2 * np.pi * frequency * 3 * t)  # 3rd harmonic
    
    # Add some amplitude modulation (simulating speech envelope)
    envelope = 1 + 0.3 * np.sin(2 * np.pi * 5 * t)
    signal *= envelope
    
    # Normalize
    signal = signal / np.max(np.abs(signal)) * 0.5
    
    return signal.astype(np.float32)


def simulate_packet_loss(packets: List[np.ndarray], 
                        loss_rate: float = 0.1,
                        burst_probability: float = 0.3) -> List[Tuple[int, np.ndarray]]:
    """
    Simulate packet loss with both random and burst losses.
    
    Returns list of (sequence_number, audio_data) tuples with some packets missing.
    """
    received_packets = []
    in_burst = False
    
    for seq_num, packet in enumerate(packets):
        if in_burst:
            # During burst, higher probability of loss
            if random.random() < 0.7:  # 70% loss during burst
                logger.debug(f"Packet {seq_num} lost (burst)")
                continue
            else:
                in_burst = False  # End burst
        else:
            # Random loss
            if random.random() < loss_rate:
                logger.debug(f"Packet {seq_num} lost (random)")
                
                # Check if this starts a burst
                if random.random() < burst_probability:
                    in_burst = True
                continue
        
        received_packets.append((seq_num, packet))
    
    return received_packets


async def test_plc_standalone():
    """Test packet loss concealment as standalone component."""
    logger.info("Testing standalone packet loss concealment...")
    
    # Parameters
    sample_rate = 16000
    packet_duration_ms = 20
    packet_samples = int(sample_rate * packet_duration_ms / 1000)
    
    # Create concealer
    plc = PacketLossConcealer(
        sample_rate=sample_rate,
        packet_duration_ms=packet_duration_ms,
        max_concealment_ms=80
    )
    
    # Generate test audio (1 second)
    test_audio = generate_test_audio(1000, sample_rate)
    
    # Split into packets
    num_packets = len(test_audio) // packet_samples
    packets = []
    for i in range(num_packets):
        start = i * packet_samples
        end = start + packet_samples
        packets.append(test_audio[start:end])
    
    # Simulate packet loss
    loss_rate = 0.15  # 15% packet loss
    received_packets = simulate_packet_loss(packets, loss_rate, burst_probability=0.4)
    
    # Process packets through PLC
    output_audio = []
    
    for seq_num, audio_data in received_packets:
        # Process received packet
        packet_info = PacketInfo(
            sequence_number=seq_num,
            timestamp=seq_num * packet_duration_ms / 1000.0,
            audio_data=audio_data,
            duration_ms=packet_duration_ms
        )
        processed_audio, was_concealed = plc.process_packet(packet_info)
        
        if was_concealed:
            logger.info(f"Packet {seq_num} was concealed due to prior loss")
        
        output_audio.append(processed_audio)
    
    # Concatenate output
    output_signal = np.concatenate(output_audio)
    
    # Get metrics
    metrics = plc.get_metrics()
    logger.info(f"PLC Metrics:")
    logger.info(f"  Total packets: {metrics['total_packets']}")
    logger.info(f"  Lost packets: {metrics['lost_packets']}")
    logger.info(f"  Packet loss rate: {metrics['packet_loss_rate']:.2f}%")
    logger.info(f"  Concealment rate: {metrics['concealment_rate']:.2f}%")
    logger.info(f"  Short-term concealments: {metrics['short_term_concealments']}")
    logger.info(f"  Medium-term concealments: {metrics['medium_term_concealments']}")
    logger.info(f"  Long-term concealments: {metrics['long_term_concealments']}")
    logger.info(f"  Average burst length: {metrics['avg_burst_length']:.2f}")
    logger.info(f"  Max burst length: {metrics['max_burst_length']}")
    
    # Estimate quality
    quality_estimator = PLCQualityEstimator()
    pesq_degradation = quality_estimator.estimate_pesq_degradation(
        metrics['packet_loss_rate'] / 100,
        metrics['avg_burst_length']
    )
    estimated_pesq = 4.5 - pesq_degradation
    estimated_mos = quality_estimator.estimate_mos(estimated_pesq)
    
    logger.info(f"Quality Estimation:")
    logger.info(f"  Estimated PESQ: {estimated_pesq:.2f}")
    logger.info(f"  Estimated MOS: {estimated_mos:.2f}")
    logger.info(f"  PESQ degradation: {pesq_degradation:.2f}")
    
    # Plot comparison
    plt.figure(figsize=(12, 8))
    
    # Original signal
    plt.subplot(3, 1, 1)
    plt.plot(test_audio[:len(output_signal)])
    plt.title('Original Audio')
    plt.ylabel('Amplitude')
    plt.grid(True)
    
    # Signal with losses (gaps shown as zeros)
    lost_signal = np.zeros_like(test_audio[:len(output_signal)])
    for seq_num, audio_data in received_packets:
        start = seq_num * packet_samples
        end = min(start + packet_samples, len(lost_signal))
        if end > start:
            lost_signal[start:end] = audio_data[:end-start]
    
    plt.subplot(3, 1, 2)
    plt.plot(lost_signal)
    plt.title(f'Audio with {loss_rate*100:.1f}% Packet Loss (gaps as silence)')
    plt.ylabel('Amplitude')
    plt.grid(True)
    
    # Concealed signal
    plt.subplot(3, 1, 3)
    plt.plot(output_signal)
    plt.title(f'Audio with PLC (PESQ: {estimated_pesq:.2f}, MOS: {estimated_mos:.2f})')
    plt.ylabel('Amplitude')
    plt.xlabel('Sample')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('packet_loss_concealment_results.png', dpi=150)
    logger.info("Saved comparison plot to packet_loss_concealment_results.png")
    
    return metrics


async def test_plc_with_stream_manager():
    """Test packet loss concealment integrated with stream manager."""
    logger.info("\nTesting PLC with TelephonyAudioStreamManager...")
    
    # Create stream manager with PLC enabled
    stream_manager = TelephonyAudioStreamManager(
        sample_rate=16000,
        initial_chunk_ms=20,
        enable_packet_loss_concealment=True,
        enable_jitter_buffer=True,
        enable_echo_cancellation=False  # Disable for this test
    )
    
    await stream_manager.start()
    
    # Generate and queue test audio packets
    test_duration_ms = 500
    packet_duration_ms = 20
    num_packets = test_duration_ms // packet_duration_ms
    
    # Generate continuous audio
    test_audio = generate_test_audio(test_duration_ms, 16000)
    packet_samples = int(16000 * packet_duration_ms / 1000)
    
    # Simulate streaming with packet loss
    loss_rate = 0.1
    sequence_number = 0
    
    for i in range(num_packets):
        start = i * packet_samples
        end = start + packet_samples
        audio_chunk = test_audio[start:end]
        
        # Simulate packet loss
        if random.random() > loss_rate:
            # Packet received
            chunk_id = await stream_manager.queue_audio_chunk(audio_chunk, priority=5)
            logger.debug(f"Queued packet {sequence_number}: {chunk_id}")
        else:
            # Packet lost
            logger.debug(f"Simulated loss of packet {sequence_number}")
        
        sequence_number += 1
        
        # Small delay to simulate network timing
        await asyncio.sleep(0.015)  # 15ms
    
    # Wait for processing
    await asyncio.sleep(0.5)
    
    # Get performance metrics
    metrics = stream_manager.get_performance_metrics()
    
    logger.info("\nStream Manager Performance Metrics:")
    logger.info(f"  Current chunk size: {metrics['current_chunk_ms']}ms")
    logger.info(f"  Processing latency: {metrics['processing_latency_ms']:.2f}ms")
    logger.info(f"  Buffer underrun rate: {metrics['buffer_underrun_rate']:.4f}")
    logger.info(f"  Network jitter: {metrics['network_jitter_ms']:.2f}ms")
    
    if 'packet_loss_concealment' in metrics:
        plc_metrics = metrics['packet_loss_concealment']
        logger.info("\nPacket Loss Concealment Metrics:")
        logger.info(f"  Packet loss rate: {plc_metrics['packet_loss_rate']:.2f}%")
        logger.info(f"  Concealment rate: {plc_metrics['concealment_rate']:.2f}%")
        logger.info(f"  Consecutive losses: {plc_metrics['consecutive_losses']}")
        
        if 'quality_estimation' in metrics:
            quality = metrics['quality_estimation']
            logger.info("\nQuality Estimation:")
            logger.info(f"  Estimated PESQ: {quality['estimated_pesq']:.2f}")
            logger.info(f"  Estimated MOS: {quality['estimated_mos']:.2f}")
    
    await stream_manager.stop()
    
    return metrics


async def test_various_loss_patterns():
    """Test PLC with various packet loss patterns."""
    logger.info("\nTesting various packet loss patterns...")
    
    patterns = [
        ("Random 5%", 0.05, 0.1),
        ("Random 10%", 0.10, 0.1),
        ("Random 15%", 0.15, 0.1),
        ("Bursty 10%", 0.10, 0.6),
        ("Bursty 15%", 0.15, 0.8),
    ]
    
    results = []
    
    for pattern_name, loss_rate, burst_prob in patterns:
        logger.info(f"\nTesting pattern: {pattern_name}")
        
        # Create new concealer for each test
        plc = PacketLossConcealer(sample_rate=16000, packet_duration_ms=20)
        
        # Generate test audio
        test_audio = generate_test_audio(1000, 16000)
        packet_samples = 320  # 20ms at 16kHz
        packets = [test_audio[i:i+packet_samples] 
                  for i in range(0, len(test_audio)-packet_samples, packet_samples)]
        
        # Simulate loss pattern
        received = simulate_packet_loss(packets, loss_rate, burst_prob)
        
        # Process through PLC
        for seq_num, audio_data in received:
            packet_info = PacketInfo(
                sequence_number=seq_num,
                timestamp=seq_num * 0.02,
                audio_data=audio_data,
                duration_ms=20
            )
            plc.process_packet(packet_info)
        
        # Get metrics
        metrics = plc.get_metrics()
        
        # Estimate quality
        quality_estimator = PLCQualityEstimator()
        pesq_degradation = quality_estimator.estimate_pesq_degradation(
            metrics['packet_loss_rate'] / 100,
            metrics['avg_burst_length']
        )
        estimated_pesq = 4.5 - pesq_degradation
        estimated_mos = quality_estimator.estimate_mos(estimated_pesq)
        
        results.append({
            'pattern': pattern_name,
            'loss_rate': metrics['packet_loss_rate'],
            'avg_burst': metrics['avg_burst_length'],
            'pesq': estimated_pesq,
            'mos': estimated_mos
        })
        
        logger.info(f"  Loss rate: {metrics['packet_loss_rate']:.2f}%")
        logger.info(f"  Avg burst: {metrics['avg_burst_length']:.2f}")
        logger.info(f"  PESQ: {estimated_pesq:.2f}, MOS: {estimated_mos:.2f}")
    
    # Summary table
    logger.info("\n" + "="*60)
    logger.info("Summary of Packet Loss Patterns:")
    logger.info("-"*60)
    logger.info(f"{'Pattern':<15} {'Loss%':<10} {'Burst':<10} {'PESQ':<10} {'MOS':<10}")
    logger.info("-"*60)
    for r in results:
        logger.info(f"{r['pattern']:<15} {r['loss_rate']:<10.2f} "
                   f"{r['avg_burst']:<10.2f} {r['pesq']:<10.2f} {r['mos']:<10.2f}")
    logger.info("="*60)
    
    return results


async def main():
    """Run all packet loss concealment tests."""
    logger.info("Starting Packet Loss Concealment Tests")
    logger.info("="*60)
    
    # Test 1: Standalone PLC
    await test_plc_standalone()
    
    # Test 2: PLC with stream manager
    await test_plc_with_stream_manager()
    
    # Test 3: Various loss patterns
    await test_various_loss_patterns()
    
    logger.info("\nAll tests completed successfully!")


if __name__ == "__main__":
    asyncio.run(main())