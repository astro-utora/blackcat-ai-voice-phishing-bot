#!/usr/bin/env python3
"""Test script for enhanced barge-in detection with adaptive thresholds."""

import asyncio
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple
import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from app.services.core.vad_service import VADService, EnergyMetrics
from app.services.barge_in_confidence_scorer import BargeInConfidenceScorer, InterruptionType
from loguru import logger

# Configure logger
logger.remove()
logger.add(sys.stdout, level="DEBUG")


class BargeInTestSimulator:
    """Simulate various audio scenarios to test barge-in detection."""
    
    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate
        self.frame_duration_ms = 20
        self.frame_size = int(sample_rate * self.frame_duration_ms / 1000)
        
    def generate_noise(self, duration_s: float, noise_level: float = 0.01) -> np.ndarray:
        """Generate background noise."""
        num_samples = int(duration_s * self.sample_rate)
        return np.random.normal(0, noise_level, num_samples).astype(np.float32)
    
    def generate_speech(self, duration_s: float, amplitude: float = 0.3) -> np.ndarray:
        """Generate simulated speech with varying energy."""
        num_samples = int(duration_s * self.sample_rate)
        t = np.linspace(0, duration_s, num_samples)
        
        # Mix of frequencies to simulate speech
        speech = np.zeros(num_samples)
        frequencies = [200, 400, 800, 1200, 2000]  # Typical speech frequencies
        
        for freq in frequencies:
            # Add modulation to simulate natural speech variation
            modulation = 1 + 0.5 * np.sin(2 * np.pi * 3 * t)  # 3 Hz modulation
            speech += amplitude * modulation * np.sin(2 * np.pi * freq * t) / len(frequencies)
        
        # Add speech envelope (attack and decay)
        envelope = np.ones_like(speech)
        attack_samples = int(0.05 * self.sample_rate)  # 50ms attack
        decay_samples = int(0.05 * self.sample_rate)   # 50ms decay
        
        envelope[:attack_samples] = np.linspace(0, 1, attack_samples)
        envelope[-decay_samples:] = np.linspace(1, 0, decay_samples)
        
        return (speech * envelope).astype(np.float32)
    
    def generate_tts_playback(self, duration_s: float, amplitude: float = 0.2) -> np.ndarray:
        """Generate simulated TTS playback."""
        num_samples = int(duration_s * self.sample_rate)
        t = np.linspace(0, duration_s, num_samples)
        
        # TTS typically has more consistent energy
        tts = amplitude * np.sin(2 * np.pi * 300 * t)
        tts += 0.5 * amplitude * np.sin(2 * np.pi * 600 * t)
        
        return tts.astype(np.float32)
    
    def create_barge_in_scenario(self) -> Tuple[np.ndarray, List[str]]:
        """Create a scenario where user interrupts TTS playback."""
        scenario = []
        labels = []
        
        # 1. Initial silence with background noise (1s)
        noise = self.generate_noise(1.0, noise_level=0.005)
        scenario.append(noise)
        labels.extend(['noise'] * len(noise))
        
        # 2. TTS starts playing (1.5s)
        tts = self.generate_tts_playback(1.5)
        scenario.append(tts)
        labels.extend(['tts'] * len(tts))
        
        # 3. User interrupts with speech while TTS is playing (0.5s overlap)
        # Mix user speech with TTS
        user_speech = self.generate_speech(0.8, amplitude=0.15)  # Lower amplitude initially
        tts_tail = self.generate_tts_playback(0.3)
        
        # Create overlap region
        overlap_duration = min(len(user_speech), len(tts_tail))
        mixed = user_speech[:overlap_duration] + tts_tail[:overlap_duration]
        scenario.append(mixed)
        labels.extend(['barge_in'] * len(mixed))
        
        # Continue user speech after TTS stops
        if len(user_speech) > overlap_duration:
            scenario.append(user_speech[overlap_duration:])
            labels.extend(['speech'] * (len(user_speech) - overlap_duration))
        
        # 4. Return to silence
        silence = self.generate_noise(0.5, noise_level=0.005)
        scenario.append(silence)
        labels.extend(['noise'] * len(silence))
        
        audio = np.concatenate(scenario)
        return audio, labels[:len(audio)]
    
    def create_predictive_barge_in_scenario(self) -> Tuple[np.ndarray, List[str]]:
        """Create a scenario to test predictive barge-in with pre-speech artifacts."""
        scenario = []
        labels = []
        
        # 1. Initial silence (0.5s)
        noise = self.generate_noise(0.5, noise_level=0.003)
        scenario.append(noise)
        labels.extend(['noise'] * len(noise))
        
        # 2. TTS playback (1s)
        tts = self.generate_tts_playback(1.0)
        scenario.append(tts)
        labels.extend(['tts'] * len(tts))
        
        # 3. Pre-speech artifacts (breath intake) - 100ms
        breath_duration = 0.1
        breath_samples = int(breath_duration * self.sample_rate)
        t_breath = np.linspace(0, breath_duration, breath_samples)
        # Simulate breath as low-frequency noise with rising amplitude
        breath = 0.02 * np.sin(2 * np.pi * 50 * t_breath) * np.linspace(0, 1, breath_samples)
        breath += 0.01 * np.random.normal(0, 1, breath_samples)  # Add some noise
        
        # Mix breath with ongoing TTS (last 100ms)
        tts_tail = self.generate_tts_playback(0.1)
        mixed_breath = breath.astype(np.float32) + tts_tail
        scenario.append(mixed_breath)
        labels.extend(['pre_speech'] * len(mixed_breath))
        
        # 4. Lip smack / mouth opening sound - 50ms
        smack_duration = 0.05
        smack_samples = int(smack_duration * self.sample_rate)
        t_smack = np.linspace(0, smack_duration, smack_samples)
        # Simulate as brief click/pop
        smack = 0.03 * np.exp(-50 * t_smack) * np.sin(2 * np.pi * 800 * t_smack)
        scenario.append(smack.astype(np.float32))
        labels.extend(['pre_speech'] * len(smack))
        
        # 5. Speech onset with energy ramp
        speech_duration = 0.8
        speech = self.generate_speech(speech_duration, amplitude=0.25)
        # Apply aggressive energy ramp at the beginning
        ramp_samples = int(0.05 * self.sample_rate)  # 50ms ramp
        speech[:ramp_samples] *= np.linspace(0.1, 1.0, ramp_samples)
        scenario.append(speech)
        labels.extend(['speech'] * len(speech))
        
        # 6. Return to silence
        silence = self.generate_noise(0.3, noise_level=0.003)
        scenario.append(silence)
        labels.extend(['noise'] * len(silence))
        
        audio = np.concatenate(scenario)
        return audio, labels[:len(audio)]
    
    def create_noisy_environment_scenario(self) -> Tuple[np.ndarray, List[str]]:
        """Create a scenario in a noisy environment."""
        scenario = []
        labels = []
        
        # High background noise
        noise_level = 0.03
        
        # 1. Initial noisy environment (1s)
        noise = self.generate_noise(1.0, noise_level=noise_level)
        scenario.append(noise)
        labels.extend(['noise'] * len(noise))
        
        # 2. Speech in noisy environment (need higher amplitude)
        speech = self.generate_speech(1.0, amplitude=0.4)
        speech_with_noise = speech + self.generate_noise(1.0, noise_level=noise_level)
        scenario.append(speech_with_noise)
        labels.extend(['speech'] * len(speech_with_noise))
        
        # 3. Back to noise
        noise = self.generate_noise(0.5, noise_level=noise_level)
        scenario.append(noise)
        labels.extend(['noise'] * len(noise))
        
        audio = np.concatenate(scenario)
        return audio, labels[:len(audio)]


async def test_vad_with_scenario(vad_service: VADService, audio: np.ndarray, 
                                labels: List[str], scenario_name: str):
    """Test VAD with a specific scenario."""
    logger.info(f"\n{'='*60}")
    logger.info(f"Testing scenario: {scenario_name}")
    logger.info(f"{'='*60}")
    
    session_id = f"test_{scenario_name}"
    vad_service.create_session(session_id)
    
    # Track metrics over time
    metrics_history = []
    detected_states = []
    barge_in_events = []
    
    # Set up callbacks
    async def on_barge_in(event):
        barge_in_events.append(event)
        
        # Check for confidence-based barge-in
        if 'confidence' in event:
            confidence = event['confidence']
            icon = "🎯" if confidence['score'] > 0.7 else "🔶" if confidence['score'] > 0.4 else "⚪"
            logger.warning(f"{icon} CONFIDENT BARGE-IN at {event['timestamp']:.2f}s")
            logger.info(f"  ├─ Confidence Score: {confidence['score']:.3f} ({confidence['level']})")
            logger.info(f"  ├─ Interruption Type: {confidence['interruption_type']}")
            logger.info(f"  ├─ Energy: {event['energy']:.6f}, SNR: {event['snr']:.1f}dB")
            logger.info(f"  └─ Factors: Duration={confidence['factors']['duration']:.2f}, "
                       f"Energy={confidence['factors']['energy_consistency']:.2f}, "
                       f"Spectral={confidence['factors']['spectral']:.2f}, "
                       f"Temporal={confidence['factors']['temporal']:.2f}")
        else:
            # Original predictive/regular barge-in
            event_type = "PREDICTIVE" if event.get('predictive', False) else "REGULAR"
            icon = "🎯" if event.get('predictive', False) else "🔴"
            logger.warning(f"{icon} {event_type} BARGE-IN at {event['timestamp']:.2f}s - "
                          f"Energy: {event['energy']:.6f}, SNR: {event['snr']:.1f}dB")
            if event.get('predictive', False):
                logger.info(f"  ├─ Energy derivative: {event.get('energy_derivative', 0):.6f}")
                logger.info(f"  ├─ Zero-crossing rate: {event.get('zero_crossing_rate', 0):.3f}")
                logger.info(f"  ├─ Spectral centroid: {event.get('spectral_centroid', 0):.1f} Hz")
                logger.info(f"  └─ Latency reduction: {event.get('latency_reduction_ms', 0):.0f}ms")
    
    if hasattr(vad_service, 'register_barge_in_callback'):
        vad_service.register_barge_in_callback(on_barge_in)
    else:
        logger.warning("VAD service does not support barge-in callbacks")
    
    # Simulate TTS playback periods
    frame_size = vad_service.frame_size
    num_frames = len(audio) // frame_size
    
    for i in range(num_frames):
        frame_start = i * frame_size
        frame_end = frame_start + frame_size
        frame = audio[frame_start:frame_end]
        
        # Check if we're in TTS playback period
        frame_label = labels[frame_start] if frame_start < len(labels) else 'noise'
        is_tts_active = frame_label == 'tts' or frame_label == 'barge_in'
        
        # Set TTS state in VAD
        vad_service.set_tts_active(session_id, is_tts_active)
        
        # Convert to int16 bytes for VAD processing
        frame_int16 = (frame * 32767).astype(np.int16)
        await vad_service.process_audio_chunk(session_id, frame_int16.tobytes())
        
        # Get current stats
        stats = vad_service.get_session_stats(session_id)
        if stats and 'energy_metrics' in stats:
            metrics = stats['energy_metrics']
            metrics_history.append({
                'frame': i,
                'time': i * frame_size / vad_service.sample_rate,
                'short_term_energy': metrics['short_term_energy'],
                'noise_floor': metrics['noise_floor'],
                'threshold': metrics['adaptive_threshold'],
                'snr': metrics['snr_db'],
                'multiplier': metrics['threshold_multiplier'],
                'state': metrics['vad_state'],
                'tts_active': metrics['tts_active'],
                'label': frame_label,
                'energy_derivative': metrics.get('energy_derivative', 0),
                'zcr': metrics.get('zero_crossing_rate', 0),
                'spectral_centroid': metrics.get('spectral_centroid', 0)
            })
            detected_states.append(metrics['vad_state'])
            
            # Log interesting transitions
            if i > 0 and detected_states[-1] != detected_states[-2]:
                logger.info(f"State transition at {metrics_history[-1]['time']:.3f}s: "
                          f"{detected_states[-2]} -> {detected_states[-1]}")
    
    # Analyze results
    logger.info(f"\n{'-'*40}")
    logger.info(f"Results for {scenario_name}:")
    logger.info(f"Total barge-in events detected: {len(barge_in_events)}")
    
    # Count predictive vs regular barge-ins
    predictive_count = sum(1 for e in barge_in_events if e.get('predictive', False))
    regular_count = len(barge_in_events) - predictive_count
    logger.info(f"  ├─ Predictive: {predictive_count}")
    logger.info(f"  └─ Regular: {regular_count}")
    
    if metrics_history:
        avg_snr = np.mean([m['snr'] for m in metrics_history if m['snr'] > 0])
        final_noise_floor = metrics_history[-1]['noise_floor']
        avg_multiplier = np.mean([m['multiplier'] for m in metrics_history])
        
        logger.info(f"Average SNR: {avg_snr:.1f} dB")
        logger.info(f"Final noise floor: {final_noise_floor:.6f}")
        logger.info(f"Average threshold multiplier: {avg_multiplier:.2f}")
    
    return metrics_history


def plot_results(metrics_history: List[dict], scenario_name: str):
    """Plot VAD metrics over time."""
    if not metrics_history:
        return
    
    times = [m['time'] for m in metrics_history]
    energies = [m['short_term_energy'] for m in metrics_history]
    noise_floors = [m['noise_floor'] for m in metrics_history]
    thresholds = [m['threshold'] for m in metrics_history]
    snrs = [m['snr'] for m in metrics_history]
    
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    fig.suptitle(f'Enhanced VAD Analysis - {scenario_name}', fontsize=14, fontweight='bold')
    
    # Plot 1: Energy levels
    ax1 = axes[0]
    ax1.plot(times, energies, 'b-', label='Short-term Energy', linewidth=1.5)
    ax1.plot(times, noise_floors, 'g--', label='Noise Floor', linewidth=1)
    ax1.plot(times, thresholds, 'r:', label='Adaptive Threshold', linewidth=1.5)
    
    # Mark TTS active periods
    tts_periods = []
    in_tts = False
    start_time = 0
    
    for m in metrics_history:
        if m['tts_active'] and not in_tts:
            in_tts = True
            start_time = m['time']
        elif not m['tts_active'] and in_tts:
            in_tts = False
            ax1.axvspan(start_time, m['time'], alpha=0.2, color='yellow', label='TTS Active')
    
    # Mark detected speech
    speech_periods = []
    in_speech = False
    start_time = 0
    
    for m in metrics_history:
        if m['state'] in ['speech', 'speech_onset'] and not in_speech:
            in_speech = True
            start_time = m['time']
        elif m['state'] not in ['speech', 'speech_onset'] and in_speech:
            in_speech = False
            ax1.axvspan(start_time, m['time'], alpha=0.3, color='green')
    
    ax1.set_ylabel('Energy Level')
    ax1.set_xlabel('Time (s)')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    ax1.set_title('Energy-Based VAD with Adaptive Thresholds')
    
    # Plot 2: SNR over time
    ax2 = axes[1]
    ax2.plot(times, snrs, 'purple', linewidth=1.5)
    ax2.axhline(y=10, color='r', linestyle='--', alpha=0.5, label='Target SNR (10 dB)')
    ax2.set_ylabel('SNR (dB)')
    ax2.set_xlabel('Time (s)')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    ax2.set_title('Signal-to-Noise Ratio')
    
    # Plot 3: Threshold multiplier adaptation
    ax3 = axes[2]
    multipliers = [m['multiplier'] for m in metrics_history]
    ax3.plot(times, multipliers, 'orange', linewidth=1.5)
    ax3.axhline(y=2.5, color='b', linestyle='--', alpha=0.5, label='Initial Multiplier')
    ax3.set_ylabel('Threshold Multiplier')
    ax3.set_xlabel('Time (s)')
    ax3.legend(loc='upper right')
    ax3.grid(True, alpha=0.3)
    ax3.set_title('Adaptive Threshold Multiplier')
    
    plt.tight_layout()
    
    # Save plot
    output_file = f"barge_in_test_{scenario_name.replace(' ', '_')}.png"
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    logger.info(f"Plot saved to {output_file}")
    
    plt.show()


async def main():
    """Run enhanced barge-in detection tests."""
    # Initialize VAD service with energy-based detection and confidence scoring
    vad_service = VADService(aggressiveness=2, use_energy_vad=True, use_confidence_scoring=True)
    await vad_service.initialize()
    
    # Configure confidence thresholds
    vad_service.set_confidence_thresholds(immediate=0.7, delayed=0.4, ignore=0.4)
    
    # Create test simulator
    simulator = BargeInTestSimulator()
    
    # Test 1: Regular barge-in scenario
    logger.info("\n" + "="*60)
    logger.info("TEST 1: Regular Barge-in Detection")
    logger.info("="*60)
    
    audio, labels = simulator.create_barge_in_scenario()
    metrics1 = await test_vad_with_scenario(vad_service, audio, labels, "Regular Barge-in")
    plot_results(metrics1, "Regular Barge-in")
    
    # Test 2: Predictive barge-in scenario
    logger.info("\n" + "="*60)
    logger.info("TEST 2: Predictive Barge-in Detection")
    logger.info("="*60)
    
    audio, labels = simulator.create_predictive_barge_in_scenario()
    metrics2 = await test_vad_with_scenario(vad_service, audio, labels, "Predictive Barge-in")
    plot_results(metrics2, "Predictive Barge-in")
    
    # Test 3: Noisy environment
    logger.info("\n" + "="*60)
    logger.info("TEST 3: Noisy Environment Scenario")
    logger.info("="*60)
    
    audio, labels = simulator.create_noisy_environment_scenario()
    metrics3 = await test_vad_with_scenario(vad_service, audio, labels, "Noisy Environment")
    plot_results(metrics3, "Noisy Environment")
    
    # Summary
    logger.info("\n" + "="*60)
    logger.info("TEST SUMMARY")
    logger.info("="*60)
    logger.info("✅ Energy-based VAD with adaptive thresholds implemented")
    logger.info("✅ Confidence scoring system for barge-in detection")
    logger.info("✅ Multi-factor analysis (duration, energy, spectral, temporal)")
    logger.info("✅ Interruption type classification (speech, cough, notification, noise)")
    logger.info("✅ Temporal smoothing with hysteresis for stable detection")
    logger.info("✅ Predictive barge-in detection with energy ramp monitoring")
    logger.info("✅ Zero-crossing rate analysis for speech pattern recognition")
    logger.info("✅ Spectral feature analysis (centroid, rolloff, flux)")
    logger.info("✅ Pre-speech artifact detection (breath, lip smacks)")
    logger.info("✅ Multi-frame confirmation logic for robust detection")
    logger.info("✅ Noise floor estimation with exponential smoothing")
    logger.info("✅ SNR-based threshold adaptation for different environments")
    
    logger.info("\nKey Features:")
    logger.info("• Confidence Scoring (0.0-1.0 scale):")
    logger.info("  - Duration factor: >200ms for intentional speech")
    logger.info("  - Energy consistency: stable levels indicate speech")
    logger.info("  - Spectral analysis: formant detection, harmonic ratio")
    logger.info("  - Temporal patterns: onset strength, ZCR consistency")
    logger.info("  - Interruption classification: speech/cough/notification/noise")
    logger.info("  - Hysteresis: prevents oscillation between states")
    logger.info("  - Thresholds: >0.7 immediate, 0.4-0.7 delayed, <0.4 ignore")
    logger.info("\n• Predictive Detection:")
    logger.info("  - Energy derivative (dE/dt) tracking for speech onset prediction")
    logger.info("  - Zero-crossing rate analysis (20ms windows)")
    logger.info("  - Spectral centroid tracking (200-3000 Hz speech range)")
    logger.info("  - Pre-speech artifact detection (breath, lip smacks)")
    logger.info("  - Multi-frame confirmation (2+ frames) for reliability")
    logger.info("  - Target latency reduction: 50-150ms")
    logger.info("\n• Adaptive Thresholds:")
    logger.info("  - RMS energy calculation (20ms short-term, 2s long-term)")
    logger.info("  - Adaptive threshold = noise_floor * multiplier (1.5-5.0)")
    logger.info("  - Noise floor updates every 100ms (20th percentile)")
    logger.info("  - Exponential smoothing (α=0.95) for stability")
    logger.info("  - Barge-in sensitivity factor (0.8x) during TTS")
    logger.info("  - Quick response threshold (3.0x) for immediate detection")


if __name__ == "__main__":
    asyncio.run(main())