"""Packet Loss Concealment (PLC) for telephony audio streaming.

Implements sophisticated packet loss detection and concealment using:
- Short-term loss: Interpolation and pitch-based repetition
- Medium-term loss: LPC-based prediction and spectral shape preservation
- Long-term loss: Comfort noise generation
- Recovery blending for smooth transitions
"""

import numpy as np
from typing import Optional, Dict, Any, Tuple, List
from dataclasses import dataclass, field
from collections import deque
import time
from enum import Enum
from loguru import logger
import threading
from scipy import signal, interpolate


class ConcealmentMode(Enum):
    """Concealment algorithm modes based on loss duration."""
    NONE = "none"
    SHORT_TERM = "short_term"  # <40ms
    MEDIUM_TERM = "medium_term"  # 40-80ms
    LONG_TERM = "long_term"  # >80ms
    MUTING = "muting"  # Complete silence


@dataclass
class PacketInfo:
    """Information about an audio packet."""
    sequence_number: int
    timestamp: float
    audio_data: np.ndarray
    duration_ms: float
    received_time: float = field(default_factory=time.time)
    is_concealed: bool = False


@dataclass
class PLCMetrics:
    """Metrics for packet loss concealment performance."""
    total_packets: int = 0
    lost_packets: int = 0
    concealed_packets: int = 0
    short_term_concealments: int = 0
    medium_term_concealments: int = 0
    long_term_concealments: int = 0
    packet_loss_rate: float = 0.0
    concealment_rate: float = 0.0
    avg_loss_burst_length: float = 0.0
    max_loss_burst_length: int = 0
    pesq_degradation: float = 0.0
    last_update: float = field(default_factory=time.time)


class LPCAnalyzer:
    """Linear Predictive Coding analyzer for spectral prediction."""
    
    def __init__(self, order: int = 10, frame_size: int = 160):
        """
        Initialize LPC analyzer.
        
        Args:
            order: LPC filter order (typically 10-12 for speech)
            frame_size: Frame size in samples
        """
        self.order = order
        self.frame_size = frame_size
        self.history_buffer = deque(maxlen=frame_size * 4)
        
    def analyze(self, audio: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Perform LPC analysis on audio frame.
        
        Returns:
            Tuple of (lpc_coefficients, prediction_gain)
        """
        if len(audio) < self.frame_size:
            audio = np.pad(audio, (0, self.frame_size - len(audio)), mode='constant')
        
        # Apply Hamming window
        windowed = audio * np.hamming(len(audio))
        
        # Compute autocorrelation
        autocorr = np.correlate(windowed, windowed, mode='full')
        autocorr = autocorr[len(autocorr)//2:]
        
        # Levinson-Durbin recursion for LPC coefficients
        lpc_coeffs = self._levinson_durbin(autocorr, self.order)
        
        # Calculate prediction gain
        prediction_error = np.sum(windowed ** 2)
        if len(lpc_coeffs) > 1:
            residual = signal.lfilter([1] + list(-lpc_coeffs[1:]), 1, windowed)
            residual_energy = np.sum(residual ** 2)
            gain = np.sqrt(max(prediction_error / max(residual_energy, 1e-10), 0))
        else:
            gain = 1.0
        
        return lpc_coeffs, gain
    
    def _levinson_durbin(self, autocorr: np.ndarray, order: int) -> np.ndarray:
        """Levinson-Durbin recursion for LPC coefficient calculation."""
        if autocorr[0] == 0:
            return np.zeros(order + 1)
        
        lpc = np.zeros(order + 1)
        lpc[0] = 1.0
        
        error = autocorr[0]
        
        for i in range(1, min(order + 1, len(autocorr))):
            reflection_coeff = -np.sum(lpc[:i] * autocorr[i:0:-1]) / error
            
            lpc[i] = reflection_coeff
            for j in range(1, i):
                lpc[j] += reflection_coeff * lpc[i - j]
            
            error *= (1 - reflection_coeff ** 2)
            if error <= 0:
                break
        
        return lpc
    
    def synthesize(self, lpc_coeffs: np.ndarray, gain: float, 
                  num_samples: int, excitation: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Synthesize audio using LPC coefficients.
        
        Args:
            lpc_coeffs: LPC coefficients
            gain: Prediction gain
            num_samples: Number of samples to synthesize
            excitation: Optional excitation signal (white noise if None)
        
        Returns:
            Synthesized audio
        """
        if excitation is None:
            # Use white noise excitation for unvoiced
            excitation = np.random.normal(0, 0.1, num_samples)
        
        # Apply gain
        excitation *= gain
        
        # Synthesis filter (inverse of analysis filter)
        if len(lpc_coeffs) > 1:
            synthesized = signal.lfilter([1], np.concatenate(([1], -lpc_coeffs[1:])), excitation)
        else:
            synthesized = excitation
        
        return synthesized.astype(np.float32)


class PitchEstimator:
    """Estimate pitch period for pitch-based repetition."""
    
    def __init__(self, sample_rate: int = 16000):
        """
        Initialize pitch estimator.
        
        Args:
            sample_rate: Audio sample rate
        """
        self.sample_rate = sample_rate
        self.min_pitch_hz = 50
        self.max_pitch_hz = 400
        self.min_period = int(sample_rate / self.max_pitch_hz)
        self.max_period = int(sample_rate / self.min_pitch_hz)
        
    def estimate_pitch_period(self, audio: np.ndarray) -> Optional[int]:
        """
        Estimate pitch period using autocorrelation.
        
        Returns:
            Pitch period in samples or None if unvoiced
        """
        if len(audio) < self.max_period * 2:
            return None
        
        # Normalize audio
        audio = audio - np.mean(audio)
        energy = np.sum(audio ** 2)
        
        if energy < 1e-10:
            return None
        
        audio = audio / np.sqrt(energy)
        
        # Compute autocorrelation
        autocorr = np.correlate(audio, audio, mode='full')
        autocorr = autocorr[len(autocorr)//2:]
        
        # Find peak in valid pitch range
        valid_range = autocorr[self.min_period:self.max_period+1]
        
        if len(valid_range) == 0:
            return None
        
        # Find maximum
        max_idx = np.argmax(valid_range)
        max_val = valid_range[max_idx]
        
        # Check if peak is significant (voiced threshold)
        if max_val < 0.3:  # Unvoiced if correlation is low
            return None
        
        pitch_period = self.min_period + max_idx
        return pitch_period
    
    def is_voiced(self, audio: np.ndarray) -> bool:
        """Check if audio segment is voiced."""
        return self.estimate_pitch_period(audio) is not None


class PacketLossConcealer:
    """
    Advanced packet loss concealment for telephony audio.
    Implements multiple concealment strategies based on loss duration.
    """
    
    def __init__(self,
                 sample_rate: int = 16000,
                 packet_duration_ms: int = 20,
                 max_concealment_ms: int = 80):
        """
        Initialize packet loss concealer.
        
        Args:
            sample_rate: Audio sample rate
            packet_duration_ms: Expected packet duration in milliseconds
            max_concealment_ms: Maximum concealment duration before muting
        """
        self.sample_rate = sample_rate
        self.packet_duration_ms = packet_duration_ms
        self.max_concealment_ms = max_concealment_ms
        
        # Calculate sample counts
        self.packet_samples = int(sample_rate * packet_duration_ms / 1000)
        self.max_concealment_samples = int(sample_rate * max_concealment_ms / 1000)
        
        # Packet tracking
        self.last_packet: Optional[PacketInfo] = None
        self.packet_history = deque(maxlen=10)
        self.expected_sequence = 0
        self.consecutive_losses = 0
        self.loss_burst_lengths: List[int] = []
        self.current_burst_length = 0
        
        # Concealment state
        self.concealment_mode = ConcealmentMode.NONE
        self.concealed_samples = 0
        self.energy_decay_factor = 0.95
        self.recovery_blend_samples = int(sample_rate * 5 / 1000)  # 5ms blend
        
        # Analysis components
        self.lpc_analyzer = LPCAnalyzer(order=10, frame_size=self.packet_samples)
        self.pitch_estimator = PitchEstimator(sample_rate=sample_rate)
        
        # Concealment buffers
        self.concealment_buffer = np.zeros(self.max_concealment_samples * 2, dtype=np.float32)
        self.pitch_buffer = np.zeros(self.packet_samples * 2, dtype=np.float32)
        
        # LPC state for medium-term concealment
        self.last_lpc_coeffs: Optional[np.ndarray] = None
        self.last_lpc_gain: float = 1.0
        
        # Metrics
        self.metrics = PLCMetrics()
        self.lock = threading.Lock()
        
        logger.info(f"PacketLossConcealer initialized: {packet_duration_ms}ms packets, "
                   f"max concealment {max_concealment_ms}ms")
    
    def process_packet(self, packet: PacketInfo) -> Tuple[np.ndarray, bool]:
        """
        Process incoming packet with loss detection and concealment.
        
        Returns:
            Tuple of (audio_data, was_concealed)
        """
        with self.lock:
            self.metrics.total_packets += 1
            
            # Check for packet loss
            if self._detect_packet_loss(packet):
                # Generate concealment for missing packets
                concealed_audio = self._generate_concealment()
                self.metrics.concealed_packets += 1
                
                # Update burst tracking
                self.current_burst_length += 1
                
                return concealed_audio, True
            else:
                # Normal packet received
                if self.current_burst_length > 0:
                    self.loss_burst_lengths.append(self.current_burst_length)
                    self.current_burst_length = 0
                
                # Apply recovery blending if coming out of concealment
                audio = packet.audio_data
                if self.concealment_mode != ConcealmentMode.NONE:
                    audio = self._apply_recovery_blending(audio)
                    self.concealment_mode = ConcealmentMode.NONE
                    self.concealed_samples = 0
                
                # Update history and analysis
                self._update_packet_history(packet)
                self._update_lpc_analysis(audio)
                
                # Update expected sequence
                self.expected_sequence = packet.sequence_number + 1
                self.consecutive_losses = 0
                
                return audio, False
    
    def _detect_packet_loss(self, packet: PacketInfo) -> bool:
        """Detect packet loss using sequence numbers and timestamps."""
        if self.last_packet is None:
            # First packet
            self.expected_sequence = packet.sequence_number
            return False
        
        # Check sequence number gap
        seq_gap = packet.sequence_number - self.expected_sequence
        
        if seq_gap == 0:
            # Expected packet arrived
            return False
        elif seq_gap < 0:
            # Out-of-order or duplicate packet
            logger.debug(f"Out-of-order packet: expected {self.expected_sequence}, got {packet.sequence_number}")
            return False
        else:
            # Packet loss detected
            self.metrics.lost_packets += seq_gap
            logger.debug(f"Packet loss detected: {seq_gap} packets missing")
            
            # Update consecutive loss counter
            self.consecutive_losses += seq_gap
            
            return True
    
    def _generate_concealment(self) -> np.ndarray:
        """Generate concealment audio based on loss duration."""
        # Determine concealment mode
        concealment_duration_ms = self.consecutive_losses * self.packet_duration_ms
        
        if concealment_duration_ms < 40:
            self.concealment_mode = ConcealmentMode.SHORT_TERM
            self.metrics.short_term_concealments += 1
            return self._short_term_concealment()
        elif concealment_duration_ms < 80:
            self.concealment_mode = ConcealmentMode.MEDIUM_TERM
            self.metrics.medium_term_concealments += 1
            return self._medium_term_concealment()
        elif concealment_duration_ms < self.max_concealment_ms:
            self.concealment_mode = ConcealmentMode.LONG_TERM
            self.metrics.long_term_concealments += 1
            return self._long_term_concealment()
        else:
            self.concealment_mode = ConcealmentMode.MUTING
            return self._generate_silence()
    
    def _short_term_concealment(self) -> np.ndarray:
        """
        Short-term concealment (<40ms) using interpolation and pitch repetition.
        """
        if not self.packet_history:
            return self._generate_comfort_noise()
        
        last_audio = self.packet_history[-1].audio_data
        
        # Check if voiced or unvoiced
        if self.pitch_estimator.is_voiced(last_audio):
            # Voiced: use pitch-based repetition
            pitch_period = self.pitch_estimator.estimate_pitch_period(last_audio)
            
            if pitch_period and pitch_period < len(last_audio):
                # Repeat last pitch period
                num_periods = self.packet_samples // pitch_period
                remainder = self.packet_samples % pitch_period
                
                concealed = np.tile(last_audio[-pitch_period:], num_periods)
                if remainder > 0:
                    concealed = np.concatenate([concealed, last_audio[-pitch_period:remainder]])
                
                concealed = concealed[:self.packet_samples]
            else:
                # Fallback to simple repetition
                concealed = last_audio[-self.packet_samples:]
        else:
            # Unvoiced: use noise filling with spectral matching
            concealed = self._generate_shaped_noise(last_audio)
        
        # Apply energy decay
        decay = self.energy_decay_factor ** self.consecutive_losses
        concealed *= decay
        
        # Apply smoothing window at boundaries
        concealed = self._apply_boundary_smoothing(concealed)
        
        return concealed.astype(np.float32)
    
    def _medium_term_concealment(self) -> np.ndarray:
        """
        Medium-term concealment (40-80ms) using LPC prediction.
        """
        if self.last_lpc_coeffs is None or not self.packet_history:
            return self._short_term_concealment()
        
        # Generate excitation signal
        last_audio = self.packet_history[-1].audio_data
        
        if self.pitch_estimator.is_voiced(last_audio):
            # Voiced: use pitch-synchronized excitation
            pitch_period = self.pitch_estimator.estimate_pitch_period(last_audio)
            if pitch_period:
                excitation = self._generate_pitch_excitation(pitch_period, self.packet_samples)
            else:
                excitation = np.random.normal(0, 0.1, self.packet_samples)
        else:
            # Unvoiced: use white noise
            excitation = np.random.normal(0, 0.1, self.packet_samples)
        
        # LPC synthesis with decaying gain
        decay = self.energy_decay_factor ** (self.consecutive_losses * 0.5)
        gain = self.last_lpc_gain * decay
        
        concealed = self.lpc_analyzer.synthesize(
            self.last_lpc_coeffs, gain, self.packet_samples, excitation
        )
        
        # Preserve formant structure while decaying energy
        concealed = self._preserve_formants(concealed, last_audio)
        
        return concealed.astype(np.float32)
    
    def _long_term_concealment(self) -> np.ndarray:
        """
        Long-term concealment (>80ms) with comfort noise generation.
        """
        # Generate comfort noise matching spectral characteristics
        if self.packet_history:
            reference = np.concatenate([p.audio_data for p in list(self.packet_history)[-3:]])
            comfort_noise = self._generate_shaped_noise(reference)
        else:
            comfort_noise = self._generate_comfort_noise()
        
        # Apply gradual muting
        mute_factor = max(0, 1 - (self.consecutive_losses - 4) * 0.2)
        comfort_noise *= mute_factor
        
        return comfort_noise.astype(np.float32)
    
    def _generate_silence(self) -> np.ndarray:
        """Generate silence for complete muting."""
        return np.zeros(self.packet_samples, dtype=np.float32)
    
    def _generate_comfort_noise(self) -> np.ndarray:
        """Generate basic comfort noise."""
        # Low-level white noise
        noise = np.random.normal(0, 0.001, self.packet_samples)
        
        # Apply highpass filter to remove DC
        b, a = signal.butter(4, 50 / (self.sample_rate / 2), btype='high')
        noise = signal.filtfilt(b, a, noise)
        
        return noise.astype(np.float32)
    
    def _generate_shaped_noise(self, reference: np.ndarray) -> np.ndarray:
        """Generate noise matching spectral shape of reference."""
        # Compute spectral envelope of reference
        fft = np.fft.rfft(reference * np.hamming(len(reference)))
        magnitude = np.abs(fft)
        
        # Generate white noise
        noise = np.random.normal(0, 0.1, self.packet_samples)
        
        # Shape noise spectrum
        noise_fft = np.fft.rfft(noise * np.hamming(len(noise)))
        
        # Interpolate magnitude to match noise FFT length
        if len(magnitude) != len(noise_fft):
            x_old = np.linspace(0, 1, len(magnitude))
            x_new = np.linspace(0, 1, len(noise_fft))
            magnitude = np.interp(x_new, x_old, magnitude)
        
        # Apply spectral shaping
        shaped_fft = noise_fft * (magnitude / (np.abs(noise_fft) + 1e-10))
        shaped_noise = np.fft.irfft(shaped_fft)
        
        # Normalize energy
        shaped_noise = shaped_noise[:self.packet_samples]
        ref_energy = np.sqrt(np.mean(reference ** 2))
        noise_energy = np.sqrt(np.mean(shaped_noise ** 2))
        
        if noise_energy > 0:
            shaped_noise *= (ref_energy / noise_energy) * 0.5  # Reduce level
        
        return shaped_noise.astype(np.float32)
    
    def _generate_pitch_excitation(self, pitch_period: int, num_samples: int) -> np.ndarray:
        """Generate pitch-synchronized excitation for voiced synthesis."""
        excitation = np.zeros(num_samples)
        
        # Place impulses at pitch period intervals
        for i in range(0, num_samples, pitch_period):
            excitation[i] = 1.0
        
        # Add some jitter for naturalness
        jitter = np.random.normal(0, 0.01, num_samples)
        excitation += jitter
        
        return excitation
    
    def _preserve_formants(self, audio: np.ndarray, reference: np.ndarray) -> np.ndarray:
        """Preserve formant structure from reference in synthesized audio."""
        # Simple formant preservation using spectral envelope
        ref_fft = np.fft.rfft(reference * np.hamming(len(reference)))
        audio_fft = np.fft.rfft(audio * np.hamming(len(audio)))
        
        # Extract spectral envelope (smoothed magnitude)
        ref_envelope = np.abs(ref_fft)
        
        # Smooth envelope
        from scipy.ndimage import gaussian_filter1d
        ref_envelope = gaussian_filter1d(ref_envelope, sigma=3)
        
        # Apply envelope to synthesized audio
        if len(ref_envelope) != len(audio_fft):
            x_old = np.linspace(0, 1, len(ref_envelope))
            x_new = np.linspace(0, 1, len(audio_fft))
            ref_envelope = np.interp(x_new, x_old, ref_envelope)
        
        shaped_fft = audio_fft * (ref_envelope / (np.abs(audio_fft) + 1e-10))
        shaped_audio = np.fft.irfft(shaped_fft)
        
        return shaped_audio[:len(audio)]
    
    def _apply_recovery_blending(self, audio: np.ndarray) -> np.ndarray:
        """Apply blending when recovering from packet loss."""
        if self.last_packet is None:
            return audio
        
        blend_samples = min(self.recovery_blend_samples, len(audio))
        
        # Create blend window
        fade_in = np.linspace(0, 1, blend_samples)
        fade_out = np.linspace(1, 0, blend_samples)
        
        # Get last concealed audio
        if len(self.concealment_buffer) >= blend_samples:
            last_concealed = self.concealment_buffer[-blend_samples:]
            
            # Blend
            audio[:blend_samples] = (last_concealed * fade_out + 
                                    audio[:blend_samples] * fade_in)
        
        return audio
    
    def _apply_boundary_smoothing(self, audio: np.ndarray) -> np.ndarray:
        """Apply smoothing at packet boundaries."""
        window_size = min(10, len(audio) // 4)
        
        if window_size > 0:
            # Apply fade in/out
            audio[:window_size] *= np.linspace(0.8, 1, window_size)
            audio[-window_size:] *= np.linspace(1, 0.8, window_size)
        
        return audio
    
    def _update_packet_history(self, packet: PacketInfo):
        """Update packet history for analysis."""
        self.packet_history.append(packet)
        self.last_packet = packet
        
        # Update concealment buffer
        self.concealment_buffer = np.roll(self.concealment_buffer, -len(packet.audio_data))
        self.concealment_buffer[-len(packet.audio_data):] = packet.audio_data
    
    def _update_lpc_analysis(self, audio: np.ndarray):
        """Update LPC coefficients for prediction."""
        if len(audio) >= self.lpc_analyzer.frame_size:
            self.last_lpc_coeffs, self.last_lpc_gain = self.lpc_analyzer.analyze(audio)
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get concealment metrics and statistics."""
        with self.lock:
            # Calculate rates
            if self.metrics.total_packets > 0:
                self.metrics.packet_loss_rate = (self.metrics.lost_packets / 
                                                self.metrics.total_packets)
                self.metrics.concealment_rate = (self.metrics.concealed_packets / 
                                                self.metrics.total_packets)
            
            # Calculate burst statistics
            if self.loss_burst_lengths:
                self.metrics.avg_loss_burst_length = np.mean(self.loss_burst_lengths)
                self.metrics.max_loss_burst_length = max(self.loss_burst_lengths)
            
            return {
                'total_packets': self.metrics.total_packets,
                'lost_packets': self.metrics.lost_packets,
                'concealed_packets': self.metrics.concealed_packets,
                'packet_loss_rate': self.metrics.packet_loss_rate * 100,  # Percentage
                'concealment_rate': self.metrics.concealment_rate * 100,
                'short_term_concealments': self.metrics.short_term_concealments,
                'medium_term_concealments': self.metrics.medium_term_concealments,
                'long_term_concealments': self.metrics.long_term_concealments,
                'avg_burst_length': self.metrics.avg_loss_burst_length,
                'max_burst_length': self.metrics.max_loss_burst_length,
                'current_mode': self.concealment_mode.value,
                'consecutive_losses': self.consecutive_losses
            }
    
    def reset_metrics(self):
        """Reset metrics for new session."""
        with self.lock:
            self.metrics = PLCMetrics()
            self.loss_burst_lengths = []
            self.current_burst_length = 0
            logger.info("PLC metrics reset")


class PLCQualityEstimator:
    """Estimate perceptual quality degradation due to packet loss."""
    
    def __init__(self):
        """Initialize quality estimator."""
        self.baseline_pesq = 4.5  # Maximum PESQ score
        
    def estimate_pesq_degradation(self, loss_rate: float, burst_length: float) -> float:
        """
        Estimate PESQ score degradation based on loss characteristics.
        
        Args:
            loss_rate: Packet loss rate (0-1)
            burst_length: Average burst length
            
        Returns:
            Estimated PESQ degradation
        """
        # Empirical model based on ITU-T recommendations
        random_loss_impact = loss_rate * 0.3  # Random losses
        burst_loss_impact = min(burst_length * 0.1, 0.5)  # Burst losses
        
        # Combined impact with non-linear scaling
        total_impact = random_loss_impact + burst_loss_impact
        
        # Apply concealment effectiveness factor (0.6 = 40% recovery)
        concealment_effectiveness = 0.6
        degradation = total_impact * (1 - concealment_effectiveness)
        
        return min(degradation * self.baseline_pesq, self.baseline_pesq)
    
    def estimate_mos(self, pesq_score: float) -> float:
        """Convert PESQ score to MOS (Mean Opinion Score)."""
        # ITU-T P.862.1 mapping
        if pesq_score >= 4.5:
            return 4.5
        elif pesq_score >= 4.0:
            return 4.0 + (pesq_score - 4.0)
        elif pesq_score >= 3.0:
            return 3.0 + (pesq_score - 3.0) * 0.9
        elif pesq_score >= 2.0:
            return 2.0 + (pesq_score - 2.0) * 0.8
        else:
            return 1.0 + pesq_score * 0.5