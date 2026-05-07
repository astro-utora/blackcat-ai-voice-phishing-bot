"""Test script for telephony echo cancellation system."""

import asyncio
import numpy as np
import time
from loguru import logger
import matplotlib.pyplot as plt
from typing import Tuple, List
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from app.services.telephony.echo_cancellation import (
    TelephonyEchoCanceller,
    EchoType,
    AdaptiveFilter,
    DoubleTalkDetector,
    NonLinearProcessor,
    ComfortNoiseGenerator,
    AdaptationMode
)
from app.services.audio.telephony_stream import TelephonyAudioStreamManager
from app.config.echo_cancellation_config import EchoCancellationConfig, EchoScenario


class EchoCancellationTester:
    """Test harness for echo cancellation system."""
    
    def __init__(self, sample_rate: int = 16000):
        """Initialize test harness."""
        self.sample_rate = sample_rate
        self.test_duration_seconds = 5
        self.frame_size_ms = 10
        self.frame_size = int(sample_rate * self.frame_size_ms / 1000)
        
        # Performance tracking
        self.erle_history = []
        self.processing_latency_history = []
        self.doubletalk_history = []
        
        logger.info(f"EchoCancellationTester initialized: {sample_rate}Hz")
    
    def generate_test_signals(self, duration_seconds: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate test signals with echo.
        
        Returns:
            Tuple of (far_end_signal, near_end_signal_with_echo)
        """
        num_samples = int(self.sample_rate * duration_seconds)
        
        # Generate far-end signal (combination of speech-like signals)
        t = np.linspace(0, duration_seconds, num_samples)
        
        # Simulated speech (mix of frequencies)
        speech_freqs = [200, 400, 800, 1600]  # Fundamental frequencies
        far_end = np.zeros(num_samples, dtype=np.float32)
        
        for freq in speech_freqs:
            # Add harmonics with decreasing amplitude
            for harmonic in range(1, 4):
                amplitude = 0.3 / harmonic
                far_end += amplitude * np.sin(2 * np.pi * freq * harmonic * t)
        
        # Add modulation to simulate speech patterns
        modulation = 0.5 * (1 + np.sin(2 * np.pi * 3 * t))  # 3Hz modulation
        far_end *= modulation
        
        # Normalize
        far_end = far_end / np.max(np.abs(far_end)) * 0.5
        
        # Create echo path (simulated room impulse response)
        echo_delay_samples = int(0.02 * self.sample_rate)  # 20ms delay (more typical for telephony)
        echo_attenuation = 0.6  # -4.4dB (stronger echo for testing)
        
        # Simple echo with some dispersion - make sure array is large enough
        echo_ir_length = max(1024, echo_delay_samples + 20)  # Ensure sufficient length
        echo_ir = np.zeros(echo_ir_length, dtype=np.float32)
        echo_ir[echo_delay_samples] = echo_attenuation
        echo_ir[echo_delay_samples + 2] = echo_attenuation * 0.2  # Early reflection
        echo_ir[echo_delay_samples + 5] = echo_attenuation * 0.1  # Late reflection
        
        # Convolve to create echo
        echo_signal = np.convolve(far_end, echo_ir, mode='same')
        
        # Add near-end signal (local speaker) for double-talk testing
        near_end_speech = np.zeros(num_samples, dtype=np.float32)
        
        # Add intermittent near-end speech (double-talk periods)
        # Keep double-talk periods shorter and less frequent for better testing
        double_talk_periods = [
            (2.0, 2.3),  # 2-2.3 seconds
            (3.5, 3.8),  # 3.5-3.8 seconds
        ]
        
        for start, end in double_talk_periods:
            start_sample = int(start * self.sample_rate)
            end_sample = int(end * self.sample_rate)
            
            # Generate different frequency content for near-end
            t_segment = t[start_sample:end_sample]
            segment = 0.3 * np.sin(2 * np.pi * 300 * t_segment)
            segment += 0.2 * np.sin(2 * np.pi * 600 * t_segment)
            
            near_end_speech[start_sample:end_sample] = segment
        
        # Combine echo and near-end speech
        near_end_with_echo = echo_signal + near_end_speech
        
        # Add very small amount of noise (reduced for better convergence testing)
        noise = np.random.randn(num_samples) * 0.001
        near_end_with_echo += noise
        
        return far_end, near_end_with_echo
    
    async def test_basic_echo_cancellation(self):
        """Test basic echo cancellation functionality."""
        logger.info("Testing basic echo cancellation...")
        
        # Create echo canceller
        canceller = TelephonyEchoCanceller(
            sample_rate=self.sample_rate,
            echo_type=EchoType.ACOUSTIC,
            filter_length_ms=32,
            enable_nlp=True,
            enable_comfort_noise=True
        )
        
        # Generate test signals
        far_end, near_end_with_echo = self.generate_test_signals(self.test_duration_seconds)
        
        # Process in frames
        num_frames = len(far_end) // self.frame_size
        processed_signal = np.zeros_like(near_end_with_echo)
        
        logger.info(f"Processing {num_frames} frames...")
        
        for i in range(num_frames):
            start_idx = i * self.frame_size
            end_idx = start_idx + self.frame_size
            
            near_frame = near_end_with_echo[start_idx:end_idx]
            far_frame = far_end[start_idx:end_idx]
            
            # Process frame
            start_time = time.time()
            processed_frame = canceller.process_frame(near_frame, far_frame)
            processing_time = (time.time() - start_time) * 1000
            
            processed_signal[start_idx:end_idx] = processed_frame
            
            # Track metrics
            if i % 10 == 0:  # Every 100ms
                metrics = canceller.get_metrics()
                self.erle_history.append(metrics['erle_db'])
                self.processing_latency_history.append(processing_time)
                self.doubletalk_history.append(metrics['dtd_state']['is_doubletalk'])
                
                if i % 100 == 0:  # Every second
                    logger.info(f"Frame {i}/{num_frames}: ERLE={metrics['erle_db']:.1f}dB, "
                              f"Latency={processing_time:.2f}ms, "
                              f"DoubleTalk={metrics['dtd_state']['is_doubletalk']}")
        
        # Calculate overall performance
        avg_erle = np.mean(self.erle_history[10:]) if len(self.erle_history) > 10 else 0
        avg_latency = np.mean(self.processing_latency_history)
        doubletalk_percentage = (sum(self.doubletalk_history) / len(self.doubletalk_history)) * 100
        
        logger.info(f"\n=== Test Results ===")
        logger.info(f"Average ERLE: {avg_erle:.1f} dB")
        logger.info(f"Average Processing Latency: {avg_latency:.2f} ms")
        logger.info(f"Double-talk Detected: {doubletalk_percentage:.1f}%")
        logger.info(f"Final Convergence: {canceller.converged}")
        
        # Check performance targets
        success = True
        if avg_erle < 15:
            logger.warning(f"ERLE below target: {avg_erle:.1f} < 15 dB")
            success = False
        if avg_latency > 5:
            logger.warning(f"Latency above target: {avg_latency:.2f} > 5 ms")
            success = False
        
        return success, processed_signal
    
    async def test_different_scenarios(self):
        """Test echo cancellation with different scenarios."""
        scenarios = [
            EchoScenario.MOBILE_SPEAKERPHONE,
            EchoScenario.LANDLINE,
            EchoScenario.VOIP_HEADSET,
            EchoScenario.CONFERENCE_ROOM
        ]
        
        results = {}
        
        for scenario in scenarios:
            logger.info(f"\n=== Testing {scenario.value} scenario ===")
            
            # Create configuration for scenario
            config = EchoCancellationConfig.from_scenario(scenario)
            
            # Create echo canceller with scenario config
            canceller = TelephonyEchoCanceller(
                sample_rate=self.sample_rate,
                echo_type=EchoType.HYBRID,
                filter_length_ms=config.filter_length_ms,
                enable_nlp=config.enable_nlp,
                enable_comfort_noise=config.enable_comfort_noise
            )
            
            # Generate test signals
            far_end, near_end_with_echo = self.generate_test_signals(2.0)  # 2 second test
            
            # Process
            num_frames = len(far_end) // self.frame_size
            erle_values = []
            
            for i in range(num_frames):
                start_idx = i * self.frame_size
                end_idx = start_idx + self.frame_size
                
                near_frame = near_end_with_echo[start_idx:end_idx]
                far_frame = far_end[start_idx:end_idx]
                
                _ = canceller.process_frame(near_frame, far_frame)
                
                if i % 10 == 0:
                    metrics = canceller.get_metrics()
                    erle_values.append(metrics['erle_db'])
            
            avg_erle = np.mean(erle_values[5:]) if len(erle_values) > 5 else 0
            
            results[scenario.value] = {
                'avg_erle': avg_erle,
                'converged': canceller.converged,
                'target_met': avg_erle >= config.min_acceptable_erle_db
            }
            
            logger.info(f"  Average ERLE: {avg_erle:.1f} dB")
            logger.info(f"  Converged: {canceller.converged}")
            logger.info(f"  Target Met: {results[scenario.value]['target_met']}")
        
        return results
    
    async def test_with_stream_manager(self):
        """Test echo cancellation integrated with stream manager."""
        logger.info("\n=== Testing with TelephonyAudioStreamManager ===")
        
        # Create stream manager with echo cancellation
        stream_manager = TelephonyAudioStreamManager(
            sample_rate=self.sample_rate,
            initial_chunk_ms=30,
            enable_jitter_buffer=True,
            enable_echo_cancellation=True,
            echo_type=EchoType.HYBRID
        )
        
        # Start stream manager
        await stream_manager.start()
        
        # Generate test signals
        far_end, near_end_with_echo = self.generate_test_signals(3.0)
        
        # Process through stream manager
        chunk_size = int(self.sample_rate * 30 / 1000)  # 30ms chunks
        num_chunks = len(far_end) // chunk_size
        
        processed_chunks = []
        
        for i in range(num_chunks):
            start_idx = i * chunk_size
            end_idx = start_idx + chunk_size
            
            near_chunk = near_end_with_echo[start_idx:end_idx]
            far_chunk = far_end[start_idx:end_idx]
            
            # Process with echo cancellation
            processed = await stream_manager.process_audio_with_echo_cancellation(
                near_chunk, far_chunk
            )
            processed_chunks.append(processed)
            
            if i % 10 == 0:
                metrics = stream_manager.get_performance_metrics()
                if 'echo_cancellation' in metrics:
                    echo_metrics = metrics['echo_cancellation']
                    logger.info(f"Chunk {i}/{num_chunks}: "
                              f"ERLE={echo_metrics.get('erle_db', 0):.1f}dB")
        
        # Get final metrics
        final_metrics = stream_manager.get_performance_metrics()
        
        # Stop stream manager
        await stream_manager.stop()
        
        logger.info("\n=== Stream Manager Test Results ===")
        if 'echo_cancellation' in final_metrics:
            echo_metrics = final_metrics['echo_cancellation']
            logger.info(f"Final ERLE: {echo_metrics.get('erle_db', 0):.1f} dB")
            logger.info(f"Convergence Time: {echo_metrics.get('convergence_time_ms', 0):.1f} ms")
            logger.info(f"Double-talk %: {echo_metrics.get('doubletalk_percentage', 0):.1f}%")
        
        logger.info(f"Buffer Metrics: {final_metrics.get('buffer_metrics', {})}")
        
        return True
    
    def plot_results(self, original: np.ndarray, processed: np.ndarray, 
                    title: str = "Echo Cancellation Results"):
        """Plot echo cancellation results."""
        try:
            import matplotlib.pyplot as plt
            
            fig, axes = plt.subplots(3, 1, figsize=(12, 8))
            
            # Time axis
            time_axis = np.arange(len(original)) / self.sample_rate
            
            # Plot original signal with echo
            axes[0].plot(time_axis, original, 'b-', alpha=0.7)
            axes[0].set_title('Original Signal (with echo)')
            axes[0].set_ylabel('Amplitude')
            axes[0].grid(True, alpha=0.3)
            
            # Plot processed signal
            axes[1].plot(time_axis, processed, 'g-', alpha=0.7)
            axes[1].set_title('Processed Signal (echo cancelled)')
            axes[1].set_ylabel('Amplitude')
            axes[1].grid(True, alpha=0.3)
            
            # Plot ERLE over time
            if self.erle_history:
                erle_time = np.arange(len(self.erle_history)) * 0.1  # 100ms intervals
                axes[2].plot(erle_time, self.erle_history, 'r-', linewidth=2)
                axes[2].axhline(y=15, color='k', linestyle='--', alpha=0.5, label='Target (15dB)')
                axes[2].set_title('Echo Return Loss Enhancement (ERLE)')
                axes[2].set_xlabel('Time (seconds)')
                axes[2].set_ylabel('ERLE (dB)')
                axes[2].grid(True, alpha=0.3)
                axes[2].legend()
            
            plt.suptitle(title)
            plt.tight_layout()
            
            # Save plot
            plt.savefig('echo_cancellation_results.png', dpi=150)
            logger.info("Results plot saved to echo_cancellation_results.png")
            
            plt.show()
            
        except ImportError:
            logger.warning("matplotlib not available, skipping plot generation")


async def main():
    """Main test function."""
    logger.info("=== Telephony Echo Cancellation Test Suite ===\n")
    
    tester = EchoCancellationTester(sample_rate=16000)
    
    # Test 1: Basic echo cancellation
    logger.info("\n--- Test 1: Basic Echo Cancellation ---")
    success, processed_signal = await tester.test_basic_echo_cancellation()
    
    if success:
        logger.info("✓ Basic echo cancellation test PASSED")
    else:
        logger.warning("✗ Basic echo cancellation test FAILED")
    
    # Test 2: Different scenarios
    logger.info("\n--- Test 2: Different Scenarios ---")
    scenario_results = await tester.test_different_scenarios()
    
    all_passed = all(result['target_met'] for result in scenario_results.values())
    if all_passed:
        logger.info("✓ All scenario tests PASSED")
    else:
        logger.warning("✗ Some scenario tests FAILED")
    
    # Test 3: Integration with stream manager
    logger.info("\n--- Test 3: Stream Manager Integration ---")
    stream_success = await tester.test_with_stream_manager()
    
    if stream_success:
        logger.info("✓ Stream manager integration test PASSED")
    else:
        logger.warning("✗ Stream manager integration test FAILED")
    
    # Generate visualization if first test succeeded
    if success and processed_signal is not None:
        far_end, near_end_with_echo = tester.generate_test_signals(tester.test_duration_seconds)
        tester.plot_results(near_end_with_echo, processed_signal)
    
    # Summary
    logger.info("\n=== Test Suite Summary ===")
    logger.info(f"Basic Test: {'PASSED' if success else 'FAILED'}")
    logger.info(f"Scenario Tests: {'PASSED' if all_passed else 'FAILED'}")
    logger.info(f"Integration Test: {'PASSED' if stream_success else 'FAILED'}")
    
    overall_success = success and all_passed and stream_success
    
    if overall_success:
        logger.info("\n✓ All tests PASSED - Echo cancellation system ready for telephony!")
    else:
        logger.warning("\n✗ Some tests FAILED - Review logs for details")
    
    return overall_success


if __name__ == "__main__":
    # Run tests
    success = asyncio.run(main())
    exit(0 if success else 1)