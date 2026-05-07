#!/usr/bin/env python3
"""
Jitter Buffer Performance Demonstration

This script demonstrates the jitter buffer's effectiveness in handling
network jitter and providing smooth audio playback. It simulates various
network conditions and compares performance with and without jitter buffering.
"""

import asyncio
import time
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple
import argparse
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.audio.jitter_buffer import JitterBuffer, AsyncJitterBuffer
from app.core.config import settings


class NetworkSimulator:
    """Simulates various network conditions."""
    
    def __init__(self, base_interval_ms: float = 20.0):
        self.base_interval_ms = base_interval_ms
        self.base_interval_s = base_interval_ms / 1000.0
    
    def generate_intervals(self, count: int, condition: str) -> List[float]:
        """Generate packet arrival intervals for different network conditions."""
        intervals = []
        
        if condition == "perfect":
            # Perfect network - consistent timing
            intervals = [self.base_interval_s] * count
            
        elif condition == "low_jitter":
            # Low jitter - ±2ms variation
            for _ in range(count):
                jitter = np.random.uniform(-0.002, 0.002)
                intervals.append(self.base_interval_s + jitter)
                
        elif condition == "medium_jitter":
            # Medium jitter - ±5ms variation
            for _ in range(count):
                jitter = np.random.uniform(-0.005, 0.005)
                intervals.append(self.base_interval_s + jitter)
                
        elif condition == "high_jitter":
            # High jitter - ±10ms variation
            for _ in range(count):
                jitter = np.random.uniform(-0.010, 0.010)
                intervals.append(self.base_interval_s + jitter)
                
        elif condition == "bursty":
            # Bursty network - packets come in bursts
            i = 0
            while i < count:
                # Burst of 3-5 packets with minimal delay
                burst_size = min(np.random.randint(3, 6), count - i)
                for _ in range(burst_size):
                    intervals.append(0.001)  # 1ms between burst packets
                    i += 1
                if i < count:
                    # Gap between bursts
                    gap = np.random.uniform(0.050, 0.100)  # 50-100ms gap
                    intervals.append(gap)
                    i += 1
                    
        elif condition == "packet_loss":
            # Simulate packet loss by having some very long intervals
            for _ in range(count):
                if np.random.random() < 0.05:  # 5% packet loss
                    intervals.append(self.base_interval_s * 3)  # Lost packet (3x delay)
                else:
                    jitter = np.random.uniform(-0.002, 0.002)
                    intervals.append(self.base_interval_s + jitter)
        
        return intervals


class AudioGenerator:
    """Generates test audio data."""
    
    def __init__(self, sample_rate: int = 16000, frame_duration_ms: int = 20):
        self.sample_rate = sample_rate
        self.frame_duration_ms = frame_duration_ms
        self.frame_size = int(sample_rate * frame_duration_ms / 1000) * 2  # 16-bit samples
        self.frequency = 440  # A4 note
        self.phase = 0
    
    def generate_frame(self) -> bytes:
        """Generate a single audio frame."""
        duration = self.frame_duration_ms / 1000.0
        samples = int(self.sample_rate * duration)
        
        t = np.linspace(self.phase, self.phase + duration, samples, False)
        audio_data = np.sin(2 * np.pi * self.frequency * t) * 0.3  # 30% amplitude
        audio_int16 = (audio_data * 32767).astype(np.int16)
        
        self.phase += duration
        return audio_int16.tobytes()


class PerformanceAnalyzer:
    """Analyzes jitter buffer performance."""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset performance metrics."""
        self.packet_times = []
        self.playback_times = []
        self.gaps = []
        self.underruns = 0
        self.late_packets = 0
        self.start_time = None
    
    def record_packet_arrival(self, timestamp: float):
        """Record packet arrival time."""
        if self.start_time is None:
            self.start_time = timestamp
        self.packet_times.append(timestamp - self.start_time)
    
    def record_playback_event(self, timestamp: float, had_data: bool):
        """Record playback event."""
        if self.start_time is None:
            self.start_time = timestamp
        
        relative_time = timestamp - self.start_time
        self.playback_times.append(relative_time)
        
        if not had_data:
            self.underruns += 1
    
    def calculate_metrics(self) -> dict:
        """Calculate performance metrics."""
        if len(self.playback_times) < 2:
            return {}
        
        # Calculate playback gaps
        expected_interval = 0.020  # 20ms
        actual_intervals = np.diff(self.playback_times)
        gaps = actual_intervals - expected_interval
        
        return {
            'total_packets': len(self.packet_times),
            'total_playbacks': len(self.playback_times),
            'underruns': self.underruns,
            'underrun_rate': self.underruns / len(self.playback_times) if self.playback_times else 0,
            'avg_gap': np.mean(gaps) if len(gaps) > 0 else 0,
            'gap_std': np.std(gaps) if len(gaps) > 0 else 0,
            'max_gap': np.max(gaps) if len(gaps) > 0 else 0,
            'min_gap': np.min(gaps) if len(gaps) > 0 else 0,
            'gap_range': np.max(gaps) - np.min(gaps) if len(gaps) > 0 else 0
        }


async def test_condition(condition: str, use_jitter_buffer: bool, duration_seconds: float = 10.0) -> dict:
    """Test audio playback under specific network conditions."""
    
    # Initialize components
    network_sim = NetworkSimulator()
    audio_gen = AudioGenerator()
    analyzer = PerformanceAnalyzer()
    
    # Calculate number of packets needed
    frame_interval = 0.020  # 20ms
    packet_count = int(duration_seconds / frame_interval)
    
    # Generate network timing
    intervals = network_sim.generate_intervals(packet_count, condition)
    
    # Set up jitter buffer or simple queue
    if use_jitter_buffer:
        buffer = JitterBuffer(
            sample_rate=16000,
            frame_duration_ms=20,
            min_buffer_ms=60,
            max_buffer_ms=200,
            target_buffer_ms=100
        )
        buffer_name = "Jitter Buffer"
    else:
        # Simple queue simulation (no buffering)
        from queue import Queue
        simple_queue = Queue()
        buffer_name = "Simple Queue"
    
    print(f"\nTesting {condition} network with {buffer_name}...")
    
    # Simulate packet arrival and playback
    start_time = time.time()
    current_time = start_time
    
    # Simulate incoming packets
    packet_task = asyncio.create_task(
        simulate_packet_arrival(
            intervals, audio_gen, buffer if use_jitter_buffer else simple_queue,
            analyzer, current_time, use_jitter_buffer
        )
    )
    
    # Simulate playback
    playback_task = asyncio.create_task(
        simulate_playback(
            buffer if use_jitter_buffer else simple_queue,
            analyzer, start_time, duration_seconds, use_jitter_buffer
        )
    )
    
    # Wait for completion
    await asyncio.gather(packet_task, playback_task)
    
    # Get final statistics
    metrics = analyzer.calculate_metrics()
    
    if use_jitter_buffer:
        jitter_stats = buffer.get_stats()
        metrics.update({
            'buffer_underruns': jitter_stats['buffer_underruns'],
            'buffer_overruns': jitter_stats['buffer_overruns'],
            'packets_dropped': jitter_stats['packets_dropped'],
            'average_jitter_ms': jitter_stats['average_jitter_ms'],
            'adaptation_count': jitter_stats['adaptation_count']
        })
    
    return metrics


async def simulate_packet_arrival(intervals, audio_gen, buffer, analyzer, start_time, use_jitter_buffer):
    """Simulate packet arrival with network timing."""
    current_time = start_time
    
    for interval in intervals:
        await asyncio.sleep(interval)
        current_time = time.time()
        
        # Generate audio packet
        audio_data = audio_gen.generate_frame()
        analyzer.record_packet_arrival(current_time)
        
        # Add to buffer
        if use_jitter_buffer:
            buffer.put_packet(audio_data, current_time)
        else:
            buffer.put_nowait(audio_data)


async def simulate_playback(buffer, analyzer, start_time, duration_seconds, use_jitter_buffer):
    """Simulate audio playback at regular intervals."""
    playback_interval = 0.020  # 20ms
    end_time = start_time + duration_seconds
    
    while time.time() < end_time:
        current_time = time.time()
        
        # Try to get audio data
        if use_jitter_buffer:
            audio_data = buffer.get_packet(timeout=0.001)
        else:
            try:
                audio_data = buffer.get_nowait()
            except:
                audio_data = None
        
        had_data = audio_data is not None
        analyzer.record_playback_event(current_time, had_data)
        
        # Wait for next playback interval
        await asyncio.sleep(playback_interval)


def print_comparison_results(results: dict):
    """Print comparison results in a formatted table."""
    conditions = list(results.keys())
    
    print("\n" + "="*80)
    print("JITTER BUFFER PERFORMANCE COMPARISON")
    print("="*80)
    
    # Header
    print(f"{'Condition':<15} {'Buffer Type':<15} {'Underruns':<10} {'Rate %':<8} {'Avg Gap':<10} {'Jitter':<8}")
    print("-" * 80)
    
    for condition in conditions:
        for buffer_type in ['Simple Queue', 'Jitter Buffer']:
            if buffer_type in results[condition]:
                metrics = results[condition][buffer_type]
                
                underruns = metrics.get('underruns', 0)
                rate = metrics.get('underrun_rate', 0) * 100
                avg_gap = metrics.get('avg_gap', 0) * 1000  # Convert to ms
                jitter = metrics.get('gap_std', 0) * 1000  # Convert to ms
                
                print(f"{condition:<15} {buffer_type:<15} {underruns:<10} {rate:<7.1f}% {avg_gap:<9.1f}ms {jitter:<7.1f}ms")
    
    print("\n" + "="*80)
    print("KEY METRICS:")
    print("- Underruns: Number of times no audio was available for playback")
    print("- Rate %: Percentage of playback events that resulted in underruns")
    print("- Avg Gap: Average deviation from expected 20ms playback interval")
    print("- Jitter: Standard deviation of playback timing (lower is better)")
    print("="*80)


def plot_results(results: dict):
    """Create visualizations of the results."""
    try:
        conditions = list(results.keys())
        
        # Metrics to plot
        metrics = ['underrun_rate', 'gap_std']
        metric_names = ['Underrun Rate (%)', 'Timing Jitter (ms)']
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        for i, (metric, name) in enumerate(zip(metrics, metric_names)):
            ax = axes[i]
            
            simple_values = []
            jitter_values = []
            
            for condition in conditions:
                simple_val = results[condition].get('Simple Queue', {}).get(metric, 0)
                jitter_val = results[condition].get('Jitter Buffer', {}).get(metric, 0)
                
                if metric == 'underrun_rate':
                    simple_val *= 100  # Convert to percentage
                    jitter_val *= 100
                elif metric == 'gap_std':
                    simple_val *= 1000  # Convert to ms
                    jitter_val *= 1000
                
                simple_values.append(simple_val)
                jitter_values.append(jitter_val)
            
            x = np.arange(len(conditions))
            width = 0.35
            
            ax.bar(x - width/2, simple_values, width, label='Simple Queue', color='red', alpha=0.7)
            ax.bar(x + width/2, jitter_values, width, label='Jitter Buffer', color='green', alpha=0.7)
            
            ax.set_xlabel('Network Conditions')
            ax.set_ylabel(name)
            ax.set_title(f'{name} Comparison')
            ax.set_xticks(x)
            ax.set_xticklabels(conditions, rotation=45)
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('jitter_buffer_performance.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"\nPerformance chart saved as 'jitter_buffer_performance.png'")
        
    except ImportError:
        print("\nNote: matplotlib not available for plotting. Install with 'pip install matplotlib' to see charts.")


async def main():
    """Main demonstration function."""
    parser = argparse.ArgumentParser(description='Jitter Buffer Performance Demo')
    parser.add_argument('--duration', type=float, default=5.0, 
                       help='Test duration in seconds (default: 5.0)')
    parser.add_argument('--conditions', nargs='+', 
                       choices=['perfect', 'low_jitter', 'medium_jitter', 'high_jitter', 'bursty', 'packet_loss'],
                       default=['perfect', 'low_jitter', 'medium_jitter', 'high_jitter'],
                       help='Network conditions to test')
    parser.add_argument('--plot', action='store_true', 
                       help='Generate performance plots')
    
    args = parser.parse_args()
    
    print("Jitter Buffer Performance Demonstration")
    print("="*50)
    print(f"Test duration: {args.duration} seconds")
    print(f"Testing conditions: {', '.join(args.conditions)}")
    
    results = {}
    
    for condition in args.conditions:
        results[condition] = {}
        
        # Test with simple queue (no jitter buffering)
        metrics_simple = await test_condition(condition, use_jitter_buffer=False, duration_seconds=args.duration)
        results[condition]['Simple Queue'] = metrics_simple
        
        # Test with jitter buffer
        metrics_jitter = await test_condition(condition, use_jitter_buffer=True, duration_seconds=args.duration)
        results[condition]['Jitter Buffer'] = metrics_jitter
    
    # Print results
    print_comparison_results(results)
    
    # Generate plots if requested
    if args.plot:
        plot_results(results)
    
    # Summary
    print("\nSUMMARY:")
    print("The jitter buffer should show significant improvements in:")
    print("- Reduced underrun rates (fewer audio dropouts)")
    print("- More consistent playback timing (lower jitter)")
    print("- Better overall audio quality under poor network conditions")
    
    print(f"\nDemo completed. Jitter buffer is {'enabled' if settings.enable_jitter_buffer else 'disabled'} in your configuration.")


if __name__ == "__main__":
    asyncio.run(main())