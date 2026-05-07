"""Advanced Echo Cancellation for Telephony Systems.

Implements Acoustic Echo Cancellation (AEC) and Network Echo Cancellation
with adaptive filtering, double-talk detection, and residual echo suppression.
Optimized for real-time telephony applications.
"""

import numpy as np
import threading
import time
from typing import Optional, Dict, Any, Tuple, Callable
from dataclasses import dataclass, field
from collections import deque
from enum import Enum
from loguru import logger
import scipy.signal as signal


class EchoType(Enum):
    """Types of echo in telephony systems."""
    ACOUSTIC = "acoustic"  # Speaker-microphone coupling
    NETWORK = "network"    # Network delay echo
    HYBRID = "hybrid"      # Both acoustic and network


class AdaptationMode(Enum):
    """Adaptation algorithm modes."""
    NLMS = "nlms"          # Normalized Least Mean Squares
    RLS = "rls"            # Recursive Least Squares
    FAST_NLMS = "fast_nlms"  # Fast NLMS with variable step size
    DISABLED = "disabled"   # No adaptation (frozen filter)


@dataclass
class EchoPathModel:
    """Models the echo path characteristics."""
    filter_length: int
    filter_coefficients: np.ndarray
    echo_delay_ms: float
    echo_attenuation_db: float
    last_update: float = field(default_factory=time.time)
    convergence_factor: float = 0.0
    stability_index: float = 1.0


@dataclass
class DoubleTalkState:
    """State information for double-talk detection."""
    is_doubletalk: bool = False
    near_end_active: bool = False
    far_end_active: bool = False
    confidence: float = 0.0
    detection_time: float = 0.0
    recovery_time_ms: float = 500.0


@dataclass
class EchoCancellationMetrics:
    """Performance metrics for echo cancellation."""
    echo_return_loss_enhancement_db: float = 0.0  # ERLE
    echo_return_loss_db: float = 0.0  # ERL
    residual_echo_level_db: float = -60.0
    convergence_time_ms: float = 0.0
    filter_misalignment: float = 0.0
    cpu_usage_percent: float = 0.0
    processing_latency_ms: float = 0.0
    adaptation_rate: float = 0.0
    doubletalk_percentage: float = 0.0


class AdaptiveFilter:
    """
    Adaptive FIR filter for echo path modeling.
    Implements NLMS and RLS algorithms with optimizations for telephony.
    """
    
    def __init__(self,
                 filter_length: int = 512,
                 sample_rate: int = 16000,
                 adaptation_mode: AdaptationMode = AdaptationMode.FAST_NLMS):
        """
        Initialize adaptive filter.
        
        Args:
            filter_length: Number of filter taps (128-512 typical for telephony)
            sample_rate: Audio sample rate
            adaptation_mode: Algorithm for filter adaptation
        """
        self.filter_length = filter_length
        self.sample_rate = sample_rate
        self.adaptation_mode = adaptation_mode
        
        # Filter coefficients
        self.weights = np.zeros(filter_length, dtype=np.float32)
        
        # Reference signal buffer (far-end speech)
        self.reference_buffer = np.zeros(filter_length, dtype=np.float32)
        
        # NLMS parameters
        self.nlms_step_size = 0.5  # μ parameter (0-2)
        self.nlms_regularization = 1e-8  # Prevent division by zero
        self.variable_step_size = True
        
        # RLS parameters
        self.rls_forgetting_factor = 0.999  # λ parameter
        self.rls_delta = 1.0  # Initial P matrix value
        self.rls_P = np.eye(filter_length) * self.rls_delta  # Inverse correlation matrix
        
        # Fast NLMS parameters
        self.power_estimate = 0.0
        self.power_alpha = 0.99  # Exponential averaging factor
        
        # Performance tracking
        self.adaptation_count = 0
        self.total_error_power = 0.0
        
        logger.info(f"AdaptiveFilter initialized: {filter_length} taps, mode={adaptation_mode.value}")
    
    def process(self, far_end: float, near_end: float, adapt: bool = True) -> Tuple[float, float]:
        """
        Process a single sample through the adaptive filter.
        
        Args:
            far_end: Far-end (reference) signal sample
            near_end: Near-end (microphone) signal sample with echo
            adapt: Whether to adapt filter coefficients
            
        Returns:
            Tuple of (echo_estimate, error_signal)
        """
        # Shift reference buffer and add new sample
        self.reference_buffer[1:] = self.reference_buffer[:-1]
        self.reference_buffer[0] = far_end
        
        # Estimate echo using current filter
        echo_estimate = np.dot(self.weights, self.reference_buffer)
        
        # Calculate error (residual echo)
        error = near_end - echo_estimate
        
        # Adapt filter if enabled and not in double-talk
        if adapt and self.adaptation_mode != AdaptationMode.DISABLED:
            if self.adaptation_mode == AdaptationMode.NLMS:
                self._adapt_nlms(error)
            elif self.adaptation_mode == AdaptationMode.RLS:
                self._adapt_rls(error)
            elif self.adaptation_mode == AdaptationMode.FAST_NLMS:
                self._adapt_fast_nlms(error)
            
            self.adaptation_count += 1
        
        # Track error power
        self.total_error_power += error ** 2
        
        return echo_estimate, error
    
    def _adapt_nlms(self, error: float):
        """NLMS adaptation algorithm."""
        # Calculate normalization factor
        power = np.dot(self.reference_buffer, self.reference_buffer) + self.nlms_regularization
        
        # Variable step size based on error magnitude
        if self.variable_step_size:
            step_size = self.nlms_step_size * np.tanh(abs(error))
        else:
            step_size = self.nlms_step_size
        
        # Update weights
        self.weights += (step_size * error / power) * self.reference_buffer
    
    def _adapt_fast_nlms(self, error: float):
        """Fast NLMS with power estimation."""
        # Update power estimate (exponential averaging)
        instant_power = self.reference_buffer[0] ** 2
        self.power_estimate = self.power_alpha * self.power_estimate + (1 - self.power_alpha) * instant_power
        
        # Calculate total power
        total_power = self.power_estimate * self.filter_length + self.nlms_regularization
        
        # Adaptive step size
        step_size = self.nlms_step_size * (1 - np.exp(-abs(error)))
        
        # Update weights
        self.weights += (step_size * error / total_power) * self.reference_buffer
    
    def _adapt_rls(self, error: float):
        """RLS adaptation algorithm (more complex but faster convergence)."""
        # Kalman gain calculation
        Px = np.dot(self.rls_P, self.reference_buffer)
        gain_denominator = self.rls_forgetting_factor + np.dot(self.reference_buffer, Px)
        kalman_gain = Px / gain_denominator
        
        # Update weights
        self.weights += kalman_gain * error
        
        # Update P matrix (inverse correlation matrix)
        self.rls_P = (self.rls_P - np.outer(kalman_gain, Px)) / self.rls_forgetting_factor
    
    def get_convergence_metric(self) -> float:
        """Calculate filter convergence metric."""
        if self.adaptation_count == 0:
            return 0.0
        
        avg_error_power = self.total_error_power / self.adaptation_count
        convergence = 1.0 / (1.0 + avg_error_power)
        return convergence
    
    def reset(self):
        """Reset filter coefficients and buffers."""
        self.weights.fill(0)
        self.reference_buffer.fill(0)
        self.adaptation_count = 0
        self.total_error_power = 0.0
        if self.adaptation_mode == AdaptationMode.RLS:
            self.rls_P = np.eye(self.filter_length) * self.rls_delta


class DoubleTalkDetector:
    """
    Double-talk detection to prevent filter divergence.
    Uses cross-correlation and energy-based methods.
    """
    
    def __init__(self,
                 sample_rate: int = 16000,
                 frame_size_ms: int = 10,
                 correlation_threshold: float = 0.5):
        """
        Initialize double-talk detector.
        
        Args:
            sample_rate: Audio sample rate
            frame_size_ms: Frame size for analysis
            correlation_threshold: Threshold for correlation-based detection
        """
        self.sample_rate = sample_rate
        self.frame_size = int(sample_rate * frame_size_ms / 1000)
        self.correlation_threshold = correlation_threshold
        
        # Signal buffers
        self.near_buffer = np.zeros(self.frame_size * 4, dtype=np.float32)
        self.far_buffer = np.zeros(self.frame_size * 4, dtype=np.float32)
        self.echo_buffer = np.zeros(self.frame_size * 4, dtype=np.float32)
        
        # Energy tracking
        self.near_energy_history = deque(maxlen=10)
        self.far_energy_history = deque(maxlen=10)
        self.echo_energy_history = deque(maxlen=10)
        
        # State
        self.state = DoubleTalkState()
        self.frame_count = 0
        
        # Decision statistics
        self.correlation_history = deque(maxlen=5)
        self.geigel_history = deque(maxlen=5)
        
        logger.info(f"DoubleTalkDetector initialized: {frame_size_ms}ms frames")
    
    def detect(self, near_end: np.ndarray, far_end: np.ndarray, 
               echo_estimate: np.ndarray) -> bool:
        """
        Detect double-talk condition.
        
        Args:
            near_end: Near-end (microphone) signal frame
            far_end: Far-end (reference) signal frame
            echo_estimate: Estimated echo signal frame
            
        Returns:
            True if double-talk detected
        """
        frame_size = len(near_end)
        
        # Update buffers
        self.near_buffer[:-frame_size] = self.near_buffer[frame_size:]
        self.near_buffer[-frame_size:] = near_end
        
        self.far_buffer[:-frame_size] = self.far_buffer[frame_size:]
        self.far_buffer[-frame_size:] = far_end
        
        self.echo_buffer[:-frame_size] = self.echo_buffer[frame_size:]
        self.echo_buffer[-frame_size:] = echo_estimate
        
        # Calculate energies
        near_energy = np.sum(near_end ** 2)
        far_energy = np.sum(far_end ** 2)
        echo_energy = np.sum(echo_estimate ** 2)
        
        self.near_energy_history.append(near_energy)
        self.far_energy_history.append(far_energy)
        self.echo_energy_history.append(echo_energy)
        
        # Method 1: Geigel algorithm (energy-based)
        geigel_detected = self._geigel_detection()
        
        # Method 2: Cross-correlation method
        correlation_detected = self._correlation_detection()
        
        # Method 3: Residual echo analysis
        residual_detected = self._residual_echo_detection(near_end, echo_estimate)
        
        # Combine detection methods with voting
        detection_score = (
            0.4 * geigel_detected +
            0.4 * correlation_detected +
            0.2 * residual_detected
        )
        
        # Update state - require higher confidence for double-talk detection
        previous_state = self.state.is_doubletalk
        self.state.is_doubletalk = detection_score > 0.7  # Increased threshold
        self.state.confidence = detection_score
        
        if self.state.is_doubletalk and not previous_state:
            self.state.detection_time = time.time()
            logger.debug(f"Double-talk detected (confidence: {detection_score:.2f})")
        elif not self.state.is_doubletalk and previous_state:
            recovery_time = (time.time() - self.state.detection_time) * 1000
            logger.debug(f"Double-talk ended (recovery: {recovery_time:.1f}ms)")
        
        # Check voice activity
        self.state.near_end_active = near_energy > np.mean(self.near_energy_history) * 0.5
        self.state.far_end_active = far_energy > np.mean(self.far_energy_history) * 0.5
        
        self.frame_count += 1
        
        return self.state.is_doubletalk
    
    def _geigel_detection(self) -> float:
        """Geigel algorithm for double-talk detection."""
        if len(self.near_energy_history) < 2 or len(self.far_energy_history) < 2:
            return 0.0
        
        # Calculate max far-end energy in recent history
        max_far_energy = max(self.far_energy_history)
        current_near_energy = self.near_energy_history[-1]
        
        if max_far_energy < 1e-10:
            return 0.0
        
        # Geigel ratio
        ratio = current_near_energy / max_far_energy
        
        # Threshold typically 2.0 for telephony
        geigel_threshold = 2.0
        
        if ratio > geigel_threshold:
            self.geigel_history.append(1.0)
        else:
            self.geigel_history.append(0.0)
        
        # Use majority voting over history
        if len(self.geigel_history) > 0:
            return np.mean(self.geigel_history)
        return 0.0
    
    def _correlation_detection(self) -> float:
        """Cross-correlation based double-talk detection."""
        # Calculate normalized cross-correlation
        near_norm = np.linalg.norm(self.near_buffer)
        echo_norm = np.linalg.norm(self.echo_buffer)
        
        if near_norm < 1e-10 or echo_norm < 1e-10:
            return 0.0
        
        correlation = np.dot(self.near_buffer, self.echo_buffer) / (near_norm * echo_norm)
        
        self.correlation_history.append(abs(correlation))
        
        if len(self.correlation_history) > 0:
            avg_correlation = np.mean(self.correlation_history)
            # Low correlation indicates double-talk
            if avg_correlation < self.correlation_threshold:
                return 1.0
        
        return 0.0
    
    def _residual_echo_detection(self, near_end: np.ndarray, 
                                 echo_estimate: np.ndarray) -> float:
        """Detect double-talk based on residual echo characteristics."""
        residual = near_end - echo_estimate
        residual_energy = np.sum(residual ** 2)
        echo_energy = np.sum(echo_estimate ** 2)
        
        if echo_energy < 1e-10:
            return 0.0
        
        # High residual energy relative to echo indicates double-talk
        residual_ratio = residual_energy / echo_energy
        
        if residual_ratio > 4.0:  # Threshold for telephony
            return 1.0
        elif residual_ratio > 2.0:
            return 0.5
        
        return 0.0
    
    def get_state(self) -> DoubleTalkState:
        """Get current double-talk state."""
        return self.state


class NonLinearProcessor:
    """
    Non-linear processing for residual echo suppression.
    Applies spectral subtraction and adaptive suppression.
    """
    
    def __init__(self,
                 sample_rate: int = 16000,
                 frame_size_ms: int = 10,
                 suppression_factor: float = 0.5):
        """
        Initialize non-linear processor.
        
        Args:
            sample_rate: Audio sample rate
            frame_size_ms: Frame size for processing
            suppression_factor: Aggressiveness of suppression (0-1)
        """
        self.sample_rate = sample_rate
        self.frame_size = int(sample_rate * frame_size_ms / 1000)
        self.suppression_factor = suppression_factor
        
        # FFT parameters
        self.nfft = 256  # FFT size
        self.overlap = 0.5
        self.window = np.hanning(self.frame_size)
        
        # Noise estimation
        self.noise_spectrum = np.zeros(self.nfft // 2 + 1, dtype=np.float32)
        self.noise_alpha = 0.98  # Smoothing factor
        
        # Residual echo spectrum estimation
        self.residual_echo_spectrum = np.zeros(self.nfft // 2 + 1, dtype=np.float32)
        
        # Center clipping threshold
        self.center_clip_threshold = 0.0
        self.threshold_adaptation_rate = 0.01
        
        logger.info(f"NonLinearProcessor initialized: {frame_size_ms}ms frames, "
                   f"suppression={suppression_factor}")
    
    def process(self, signal: np.ndarray, echo_estimate: np.ndarray,
                is_doubletalk: bool = False) -> np.ndarray:
        """
        Apply non-linear processing to suppress residual echo.
        
        Args:
            signal: Input signal with residual echo
            echo_estimate: Estimated echo from adaptive filter
            is_doubletalk: Whether double-talk is detected
            
        Returns:
            Processed signal with reduced residual echo
        """
        if is_doubletalk:
            # Reduce suppression during double-talk
            suppression = self.suppression_factor * 0.3
        else:
            suppression = self.suppression_factor
        
        # Method 1: Center clipping (time domain)
        processed = self._center_clipping(signal, echo_estimate)
        
        # Method 2: Spectral subtraction (frequency domain)
        if suppression > 0.3:
            processed = self._spectral_subtraction(processed, echo_estimate, suppression)
        
        # Method 3: Adaptive suppression based on echo estimate
        processed = self._adaptive_suppression(processed, echo_estimate, suppression)
        
        return processed
    
    def _center_clipping(self, signal: np.ndarray, echo_estimate: np.ndarray) -> np.ndarray:
        """Apply center clipping to remove small residual echoes."""
        # Adapt threshold based on echo estimate
        echo_level = np.max(np.abs(echo_estimate))
        self.center_clip_threshold = (
            self.center_clip_threshold * (1 - self.threshold_adaptation_rate) +
            echo_level * 0.1 * self.threshold_adaptation_rate
        )
        
        # Apply center clipping
        clipped = np.copy(signal)
        mask = np.abs(signal) < self.center_clip_threshold
        clipped[mask] = 0
        
        # Smooth transitions
        if np.any(mask):
            # Apply soft knee around threshold
            near_threshold = np.abs(signal) < (self.center_clip_threshold * 1.5)
            clipped[near_threshold] *= np.abs(signal[near_threshold]) / (self.center_clip_threshold * 1.5)
        
        return clipped
    
    def _spectral_subtraction(self, signal: np.ndarray, echo_estimate: np.ndarray,
                              suppression: float) -> np.ndarray:
        """Apply spectral subtraction to reduce residual echo."""
        # Compute spectrum
        signal_fft = np.fft.rfft(signal * self.window, self.nfft)
        signal_magnitude = np.abs(signal_fft)
        signal_phase = np.angle(signal_fft)
        
        echo_fft = np.fft.rfft(echo_estimate * self.window, self.nfft)
        echo_magnitude = np.abs(echo_fft)
        
        # Update residual echo spectrum estimate
        self.residual_echo_spectrum = (
            self.noise_alpha * self.residual_echo_spectrum +
            (1 - self.noise_alpha) * echo_magnitude
        )
        
        # Spectral subtraction
        suppressed_magnitude = signal_magnitude - suppression * self.residual_echo_spectrum
        
        # Ensure non-negative (with spectral floor)
        spectral_floor = 0.1 * signal_magnitude
        suppressed_magnitude = np.maximum(suppressed_magnitude, spectral_floor)
        
        # Reconstruct signal
        suppressed_fft = suppressed_magnitude * np.exp(1j * signal_phase)
        suppressed = np.fft.irfft(suppressed_fft, self.nfft)[:len(signal)]
        
        return suppressed
    
    def _adaptive_suppression(self, signal: np.ndarray, echo_estimate: np.ndarray,
                             suppression: float) -> np.ndarray:
        """Apply adaptive suppression based on echo characteristics."""
        # Calculate instantaneous suppression gain
        signal_power = np.mean(signal ** 2)
        echo_power = np.mean(echo_estimate ** 2)
        
        if signal_power < 1e-10:
            return signal
        
        # Wiener filter-like gain
        snr = (signal_power - echo_power) / signal_power
        snr = max(0, min(1, snr))
        
        # Adaptive gain
        gain = 1 - suppression * (1 - snr)
        gain = max(0.1, min(1, gain))  # Limit gain range
        
        return signal * gain


class ComfortNoiseGenerator:
    """
    Generate comfort noise to mask echo suppression artifacts.
    Matches far-end ambient noise characteristics.
    """
    
    def __init__(self,
                 sample_rate: int = 16000,
                 noise_level_db: float = -40.0):
        """
        Initialize comfort noise generator.
        
        Args:
            sample_rate: Audio sample rate
            noise_level_db: Target noise level in dB
        """
        self.sample_rate = sample_rate
        self.noise_level_db = noise_level_db
        self.noise_level = 10 ** (noise_level_db / 20)
        
        # Noise spectrum shaping
        self.noise_spectrum = np.ones(129, dtype=np.float32)  # White noise initially
        self.spectrum_alpha = 0.95
        
        # Pink noise filter coefficients
        self.pink_b = np.array([0.049922035, -0.095993537, 0.050612699, -0.004408786])
        self.pink_a = np.array([1, -2.494956002, 2.017265875, -0.522189400])
        self.pink_state = signal.lfilter_zi(self.pink_b, self.pink_a)
        
        logger.info(f"ComfortNoiseGenerator initialized: {noise_level_db}dB")
    
    def generate(self, num_samples: int, match_spectrum: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Generate comfort noise.
        
        Args:
            num_samples: Number of samples to generate
            match_spectrum: Optional spectrum to match
            
        Returns:
            Comfort noise signal
        """
        # Generate base noise
        white_noise = np.random.randn(num_samples) * self.noise_level
        
        # Apply pink noise filtering for more natural sound
        pink_noise, self.pink_state = signal.lfilter(
            self.pink_b, self.pink_a, white_noise, zi=self.pink_state
        )
        
        # Shape spectrum if target provided
        if match_spectrum is not None:
            pink_noise = self._shape_spectrum(pink_noise, match_spectrum)
        
        # Apply gentle envelope to avoid clicks
        envelope = np.ones(num_samples)
        fade_len = min(64, num_samples // 4)
        envelope[:fade_len] = np.linspace(0, 1, fade_len)
        envelope[-fade_len:] = np.linspace(1, 0, fade_len)
        
        return pink_noise * envelope
    
    def _shape_spectrum(self, noise: np.ndarray, target_spectrum: np.ndarray) -> np.ndarray:
        """Shape noise spectrum to match target."""
        # FFT of noise
        noise_fft = np.fft.rfft(noise)
        noise_magnitude = np.abs(noise_fft)
        noise_phase = np.angle(noise_fft)
        
        # Interpolate target spectrum to match FFT size
        if len(target_spectrum) != len(noise_magnitude):
            x_old = np.linspace(0, 1, len(target_spectrum))
            x_new = np.linspace(0, 1, len(noise_magnitude))
            target_spectrum = np.interp(x_new, x_old, target_spectrum)
        
        # Update noise spectrum estimate
        self.noise_spectrum = (
            self.spectrum_alpha * self.noise_spectrum +
            (1 - self.spectrum_alpha) * target_spectrum
        )
        
        # Apply spectrum shaping
        shaped_magnitude = noise_magnitude * self.noise_spectrum
        
        # Reconstruct
        shaped_fft = shaped_magnitude * np.exp(1j * noise_phase)
        shaped_noise = np.fft.irfft(shaped_fft, len(noise))
        
        return shaped_noise


class TelephonyEchoCanceller:
    """
    Complete echo cancellation system for telephony.
    Integrates adaptive filtering, double-talk detection, and post-processing.
    """
    
    def __init__(self,
                 sample_rate: int = 16000,
                 echo_type: EchoType = EchoType.HYBRID,
                 filter_length_ms: int = 32,  # 32ms = 512 taps @ 16kHz
                 enable_nlp: bool = True,
                 enable_comfort_noise: bool = True):
        """
        Initialize telephony echo canceller.
        
        Args:
            sample_rate: Audio sample rate (8000, 16000, or 48000 Hz)
            echo_type: Type of echo to cancel
            filter_length_ms: Adaptive filter length in milliseconds
            enable_nlp: Enable non-linear processing
            enable_comfort_noise: Enable comfort noise generation
        """
        self.sample_rate = sample_rate
        self.echo_type = echo_type
        self.enable_nlp = enable_nlp
        self.enable_comfort_noise = enable_comfort_noise
        
        # Calculate filter parameters
        filter_length = int(sample_rate * filter_length_ms / 1000)
        
        # Adaptive filters for different echo types
        if echo_type in [EchoType.ACOUSTIC, EchoType.HYBRID]:
            self.acoustic_filter = AdaptiveFilter(
                filter_length=filter_length,
                sample_rate=sample_rate,
                adaptation_mode=AdaptationMode.FAST_NLMS
            )
        else:
            self.acoustic_filter = None
        
        if echo_type in [EchoType.NETWORK, EchoType.HYBRID]:
            # Network echo typically needs longer filter
            network_filter_length = filter_length * 2
            self.network_filter = AdaptiveFilter(
                filter_length=network_filter_length,
                sample_rate=sample_rate,
                adaptation_mode=AdaptationMode.NLMS
            )
        else:
            self.network_filter = None
        
        # Double-talk detector
        self.dtd = DoubleTalkDetector(
            sample_rate=sample_rate,
            frame_size_ms=10,
            correlation_threshold=0.5
        )
        
        # Non-linear processor
        if enable_nlp:
            self.nlp = NonLinearProcessor(
                sample_rate=sample_rate,
                frame_size_ms=10,
                suppression_factor=0.5
            )
        else:
            self.nlp = None
        
        # Comfort noise generator
        if enable_comfort_noise:
            self.cng = ComfortNoiseGenerator(
                sample_rate=sample_rate,
                noise_level_db=-45.0
            )
        else:
            self.cng = None
        
        # Processing buffers
        self.frame_size = int(sample_rate * 10 / 1000)  # 10ms frames
        self.near_buffer = np.zeros(self.frame_size, dtype=np.float32)
        self.far_buffer = np.zeros(self.frame_size, dtype=np.float32)
        self.echo_buffer = np.zeros(self.frame_size, dtype=np.float32)
        
        # Echo path model
        self.echo_path = EchoPathModel(
            filter_length=filter_length,
            filter_coefficients=np.zeros(filter_length),
            echo_delay_ms=0.0,
            echo_attenuation_db=-20.0
        )
        
        # Performance metrics
        self.metrics = EchoCancellationMetrics()
        self.frame_count = 0
        self.doubletalk_frames = 0
        self.convergence_start_time = time.time()
        self.converged = False
        
        # Thread safety
        self.lock = threading.RLock()
        
        logger.info(f"TelephonyEchoCanceller initialized: {echo_type.value} echo, "
                   f"{filter_length_ms}ms filter, sample_rate={sample_rate}Hz")
    
    def process_frame(self, near_end: np.ndarray, far_end: np.ndarray) -> np.ndarray:
        """
        Process a frame of audio for echo cancellation.
        
        Args:
            near_end: Near-end (microphone) signal frame
            far_end: Far-end (speaker) signal frame
            
        Returns:
            Processed signal with echo removed
        """
        with self.lock:
            start_time = time.time()
            
            # Ensure correct frame size
            if len(near_end) != self.frame_size or len(far_end) != self.frame_size:
                logger.warning(f"Frame size mismatch: expected {self.frame_size}, "
                              f"got near={len(near_end)}, far={len(far_end)}")
                return near_end
            
            # Process sample by sample through adaptive filter
            echo_estimate = np.zeros_like(near_end)
            error_signal = np.zeros_like(near_end)
            
            for i in range(len(near_end)):
                # Acoustic echo cancellation
                if self.acoustic_filter:
                    echo_est, error = self.acoustic_filter.process(
                        far_end[i], near_end[i], adapt=True
                    )
                    echo_estimate[i] = echo_est
                    error_signal[i] = error
                else:
                    error_signal[i] = near_end[i]
                    echo_estimate[i] = 0
            
            # Network echo cancellation (cascaded if hybrid)
            if self.network_filter:
                for i in range(len(error_signal)):
                    net_echo_est, net_error = self.network_filter.process(
                        far_end[i], error_signal[i], adapt=True
                    )
                    echo_estimate[i] += net_echo_est
                    error_signal[i] = net_error
            
            # Double-talk detection
            is_doubletalk = self.dtd.detect(near_end, far_end, echo_estimate)
            
            if is_doubletalk:
                self.doubletalk_frames += 1
                # Freeze adaptation during double-talk
                if self.acoustic_filter:
                    self.acoustic_filter.adaptation_mode = AdaptationMode.DISABLED
                if self.network_filter:
                    self.network_filter.adaptation_mode = AdaptationMode.DISABLED
            else:
                # Re-enable adaptation
                if self.acoustic_filter and self.acoustic_filter.adaptation_mode == AdaptationMode.DISABLED:
                    self.acoustic_filter.adaptation_mode = AdaptationMode.FAST_NLMS
                if self.network_filter and self.network_filter.adaptation_mode == AdaptationMode.DISABLED:
                    self.network_filter.adaptation_mode = AdaptationMode.NLMS
            
            # Non-linear processing
            if self.nlp and not is_doubletalk:
                processed = self.nlp.process(error_signal, echo_estimate, is_doubletalk)
            else:
                processed = error_signal
            
            # Comfort noise injection
            if self.enable_comfort_noise and not is_doubletalk:
                # Check if signal is mostly suppressed
                if np.max(np.abs(processed)) < 0.01:
                    comfort_noise = self.cng.generate(len(processed))
                    processed = processed + comfort_noise * 0.5
            
            # Update metrics
            self._update_metrics(near_end, far_end, echo_estimate, processed)
            
            # Track processing latency
            self.metrics.processing_latency_ms = (time.time() - start_time) * 1000
            
            self.frame_count += 1
            
            return processed
    
    def _update_metrics(self, near_end: np.ndarray, far_end: np.ndarray,
                       echo_estimate: np.ndarray, processed: np.ndarray):
        """Update performance metrics."""
        # Calculate ERLE (Echo Return Loss Enhancement)
        echo_power = np.mean(near_end ** 2)
        residual_power = np.mean(processed ** 2)
        
        if echo_power > 1e-10 and residual_power > 1e-10:
            self.metrics.echo_return_loss_enhancement_db = 10 * np.log10(echo_power / residual_power)
        
        # Calculate ERL (Echo Return Loss)
        far_power = np.mean(far_end ** 2)
        if far_power > 1e-10 and echo_power > 1e-10:
            self.metrics.echo_return_loss_db = 10 * np.log10(far_power / echo_power)
        
        # Residual echo level
        if residual_power > 1e-10:
            self.metrics.residual_echo_level_db = 10 * np.log10(residual_power)
        
        # Convergence detection
        if not self.converged and self.acoustic_filter:
            convergence = self.acoustic_filter.get_convergence_metric()
            if convergence > 0.8:
                self.converged = True
                self.metrics.convergence_time_ms = (time.time() - self.convergence_start_time) * 1000
                logger.info(f"Filter converged in {self.metrics.convergence_time_ms:.1f}ms")
        
        # Double-talk percentage
        if self.frame_count > 0:
            self.metrics.doubletalk_percentage = (self.doubletalk_frames / self.frame_count) * 100
        
        # Filter misalignment (simplified metric)
        if self.acoustic_filter:
            self.metrics.filter_misalignment = 1 - self.acoustic_filter.get_convergence_metric()
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get comprehensive echo cancellation metrics."""
        with self.lock:
            return {
                'erle_db': self.metrics.echo_return_loss_enhancement_db,
                'erl_db': self.metrics.echo_return_loss_db,
                'residual_echo_db': self.metrics.residual_echo_level_db,
                'convergence_time_ms': self.metrics.convergence_time_ms,
                'converged': self.converged,
                'filter_misalignment': self.metrics.filter_misalignment,
                'processing_latency_ms': self.metrics.processing_latency_ms,
                'doubletalk_percentage': self.metrics.doubletalk_percentage,
                'frame_count': self.frame_count,
                'dtd_state': {
                    'is_doubletalk': self.dtd.state.is_doubletalk,
                    'confidence': self.dtd.state.confidence,
                    'near_end_active': self.dtd.state.near_end_active,
                    'far_end_active': self.dtd.state.far_end_active
                }
            }
    
    def reset(self):
        """Reset echo canceller state."""
        with self.lock:
            if self.acoustic_filter:
                self.acoustic_filter.reset()
            if self.network_filter:
                self.network_filter.reset()
            
            self.frame_count = 0
            self.doubletalk_frames = 0
            self.converged = False
            self.convergence_start_time = time.time()
            
            logger.info("Echo canceller reset")
    
    def set_echo_path_delay(self, delay_ms: float):
        """Set estimated echo path delay for optimization."""
        self.echo_path.echo_delay_ms = delay_ms
        logger.info(f"Echo path delay set to {delay_ms}ms")
    
    def enable_adaptation(self, enable: bool):
        """Enable or disable filter adaptation."""
        with self.lock:
            if enable:
                if self.acoustic_filter:
                    self.acoustic_filter.adaptation_mode = AdaptationMode.FAST_NLMS
                if self.network_filter:
                    self.network_filter.adaptation_mode = AdaptationMode.NLMS
                logger.info("Filter adaptation enabled")
            else:
                if self.acoustic_filter:
                    self.acoustic_filter.adaptation_mode = AdaptationMode.DISABLED
                if self.network_filter:
                    self.network_filter.adaptation_mode = AdaptationMode.DISABLED
                logger.info("Filter adaptation disabled")