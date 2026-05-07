"""Comfort Noise Generation and Smooth Audio Transition Service."""

import asyncio
import numpy as np
import logging
from typing import Optional, Tuple, Dict, Any
from dataclasses import dataclass
from enum import Enum
from scipy import signal as scipy_signal
from scipy.fft import rfft, irfft, rfftfreq
from collections import deque
import time

logger = logging.getLogger(__name__)


class FadeType(Enum):
    """Types of fade curves."""
    LINEAR = "linear"
    EXPONENTIAL = "exponential"
    LOGARITHMIC = "logarithmic"
    COSINE = "cosine"
    HANN = "hann"
    HAMMING = "hamming"


class NoiseType(Enum):
    """Types of comfort noise."""
    WHITE = "white"
    PINK = "pink"
    BROWN = "brown"
    AMBIENT_MATCHED = "ambient_matched"


@dataclass
class AmbientProfile:
    """Ambient noise profile characteristics."""
    noise_floor: float = -60.0  # dB
    spectral_envelope: Optional[np.ndarray] = None
    spectral_centroid: float = 500.0  # Hz
    spectral_rolloff: float = 2000.0  # Hz
    noise_type: NoiseType = NoiseType.WHITE
    energy_level: float = 0.0
    frequency_bins: Optional[np.ndarray] = None
    update_time: float = 0.0


@dataclass
class FadeConfig:
    """Configuration for audio fade transitions."""
    fade_type: FadeType = FadeType.EXPONENTIAL
    fade_duration_ms: int = 150  # Default fade duration
    urgent_fade_duration_ms: int = 100  # Urgent interruption fade
    overlap_ratio: float = 0.5  # Overlap ratio for cross-fade
    preserve_energy: bool = True  # Maintain perceived loudness
    
    
class ComfortNoiseService:
    """Service for generating comfort noise and smooth audio transitions."""
    
    def __init__(self, sample_rate: int = 16000):
        """
        Initialize comfort noise service.
        
        Args:
            sample_rate: Audio sample rate in Hz
        """
        self.sample_rate = sample_rate
        self.nyquist_freq = sample_rate // 2
        
        # Ambient analysis parameters
        self.ambient_window_size = int(sample_rate * 0.5)  # 500ms window
        self.ambient_hop_size = int(sample_rate * 0.1)  # 100ms hop
        self.spectral_smoothing_alpha = 0.8  # Exponential smoothing
        
        # Noise generation parameters
        self.noise_buffer_size = int(sample_rate * 0.1)  # 100ms buffer
        self.pink_noise_filter = None
        self.brown_noise_filter = None
        self._init_noise_filters()
        
        # Session ambient profiles
        self.session_profiles: Dict[str, AmbientProfile] = {}
        
        # Analysis buffers per session
        self.analysis_buffers: Dict[str, deque] = {}
        
        # Fade state tracking
        self.active_fades: Dict[str, Dict[str, Any]] = {}
        
    def _init_noise_filters(self):
        """Initialize filters for colored noise generation."""
        # Pink noise filter (1/f spectrum)
        # Using Voss-McCartney algorithm approximation
        freqs = rfftfreq(self.noise_buffer_size, 1/self.sample_rate)
        pink_filter = np.where(freqs > 0, 1/np.sqrt(freqs), 1)
        self.pink_noise_filter = pink_filter / np.max(pink_filter)
        
        # Brown noise filter (1/f^2 spectrum)
        brown_filter = np.where(freqs > 0, 1/freqs, 1)
        self.brown_noise_filter = brown_filter / np.max(brown_filter)
    
    async def analyze_ambient_noise(self, session_id: str, audio_chunk: bytes) -> AmbientProfile:
        """
        Analyze ambient noise characteristics from audio chunk.
        
        Args:
            session_id: Session identifier
            audio_chunk: Raw audio bytes
            
        Returns:
            Updated ambient noise profile
        """
        # Convert bytes to numpy array
        audio_data = np.frombuffer(audio_chunk, dtype=np.int16).astype(np.float32)
        audio_data = audio_data / 32768.0  # Normalize to [-1, 1]
        
        # Initialize session if needed
        if session_id not in self.session_profiles:
            self.session_profiles[session_id] = AmbientProfile()
            self.analysis_buffers[session_id] = deque(maxlen=int(self.sample_rate * 2))  # 2 second buffer
        
        # Add to analysis buffer
        self.analysis_buffers[session_id].extend(audio_data)
        
        # Only analyze if we have enough data
        if len(self.analysis_buffers[session_id]) < self.ambient_window_size:
            return self.session_profiles[session_id]
        
        # Get analysis window
        window_data = np.array(list(self.analysis_buffers[session_id])[-self.ambient_window_size:])
        
        # Apply window function to reduce spectral leakage
        window_func = scipy_signal.windows.hann(len(window_data))
        windowed_data = window_data * window_func
        
        # Compute FFT
        fft_data = rfft(windowed_data)
        magnitude = np.abs(fft_data)
        power = magnitude ** 2
        freqs = rfftfreq(len(windowed_data), 1/self.sample_rate)
        
        # Calculate spectral features
        profile = self.session_profiles[session_id]
        
        # Update noise floor (use percentile for robustness)
        energy_db = 20 * np.log10(np.percentile(magnitude, 20) + 1e-10)
        if profile.noise_floor == -60.0:  # Initial value
            profile.noise_floor = energy_db
        else:
            profile.noise_floor = (self.spectral_smoothing_alpha * profile.noise_floor + 
                                  (1 - self.spectral_smoothing_alpha) * energy_db)
        
        # Update spectral envelope
        if profile.spectral_envelope is None:
            profile.spectral_envelope = magnitude
        else:
            # Ensure arrays have same shape
            if len(profile.spectral_envelope) == len(magnitude):
                profile.spectral_envelope = (self.spectral_smoothing_alpha * profile.spectral_envelope + 
                                            (1 - self.spectral_smoothing_alpha) * magnitude)
            else:
                profile.spectral_envelope = magnitude
        
        # Calculate spectral centroid
        if np.sum(magnitude) > 0:
            profile.spectral_centroid = np.sum(freqs * magnitude) / np.sum(magnitude)
        
        # Calculate spectral rolloff (95th percentile)
        cumsum = np.cumsum(magnitude)
        rolloff_threshold = 0.95 * cumsum[-1]
        rolloff_idx = np.where(cumsum >= rolloff_threshold)[0]
        if len(rolloff_idx) > 0:
            profile.spectral_rolloff = freqs[rolloff_idx[0]]
        
        # Determine dominant noise type
        if profile.spectral_centroid < 200:
            profile.noise_type = NoiseType.BROWN
        elif profile.spectral_centroid < 800:
            profile.noise_type = NoiseType.PINK
        else:
            profile.noise_type = NoiseType.WHITE
        
        # Update energy level
        profile.energy_level = np.sqrt(np.mean(window_data ** 2))
        
        # Store frequency bins for reconstruction
        profile.frequency_bins = freqs
        profile.update_time = time.time()
        
        return profile
    
    def generate_comfort_noise(self, 
                              session_id: str,
                              duration_ms: int,
                              noise_type: Optional[NoiseType] = None) -> np.ndarray:
        """
        Generate comfort noise matching ambient characteristics.
        
        Args:
            session_id: Session identifier
            duration_ms: Duration of noise in milliseconds
            noise_type: Optional noise type override
            
        Returns:
            Generated comfort noise samples
        """
        num_samples = int(self.sample_rate * duration_ms / 1000)
        
        # Get session profile or use defaults
        profile = self.session_profiles.get(session_id, AmbientProfile())
        
        # Use specified noise type or profile's detected type
        noise_type = noise_type or profile.noise_type
        
        # Generate base noise
        if noise_type == NoiseType.WHITE:
            noise = np.random.randn(num_samples)
        elif noise_type == NoiseType.PINK:
            # Generate white noise and filter to pink
            white = np.random.randn(num_samples)
            # Apply pink noise filtering in frequency domain
            fft_white = rfft(white)
            freqs = rfftfreq(len(white), 1/self.sample_rate)
            pink_filter = np.where(freqs > 0, 1/np.sqrt(freqs + 1), 1)
            fft_pink = fft_white * pink_filter
            noise = irfft(fft_pink, n=num_samples)
        elif noise_type == NoiseType.BROWN:
            # Generate white noise and filter to brown
            white = np.random.randn(num_samples)
            # Integrate white noise to get brown noise
            noise = np.cumsum(white) / np.sqrt(self.sample_rate)
            # Remove DC component
            noise = noise - np.mean(noise)
        elif noise_type == NoiseType.AMBIENT_MATCHED:
            # Generate noise matching the analyzed ambient spectrum
            if profile.spectral_envelope is not None:
                # Generate white noise
                white = np.random.randn(num_samples)
                
                # Apply spectral shaping
                fft_white = rfft(white)
                
                # Resample spectral envelope to match FFT size
                envelope_interp = np.interp(
                    np.linspace(0, len(profile.spectral_envelope)-1, len(fft_white)),
                    np.arange(len(profile.spectral_envelope)),
                    profile.spectral_envelope
                )
                
                # Apply envelope
                fft_shaped = fft_white * envelope_interp
                noise = irfft(fft_shaped, n=num_samples)
            else:
                # Fallback to white noise
                noise = np.random.randn(num_samples)
        else:
            noise = np.random.randn(num_samples)
        
        # Match energy level
        if profile.energy_level > 0:
            current_energy = np.sqrt(np.mean(noise ** 2))
            if current_energy > 0:
                noise = noise * (profile.energy_level / current_energy) * 0.3  # Scale down for comfort
        
        # Apply soft limiting to prevent clipping
        noise = np.tanh(noise * 0.5) * 0.8
        
        return noise
    
    def create_fade_curve(self, 
                         num_samples: int,
                         fade_type: FadeType = FadeType.EXPONENTIAL,
                         fade_in: bool = False) -> np.ndarray:
        """
        Create a fade curve for smooth transitions.
        
        Args:
            num_samples: Number of samples in the fade
            fade_type: Type of fade curve
            fade_in: True for fade-in, False for fade-out
            
        Returns:
            Fade curve array
        """
        t = np.linspace(0, 1, num_samples)
        
        if fade_type == FadeType.LINEAR:
            curve = t
        elif fade_type == FadeType.EXPONENTIAL:
            # Exponential curve for natural perception
            curve = np.exp(4 * (t - 1))  # exp(-4) to exp(0)
        elif fade_type == FadeType.LOGARITHMIC:
            # Logarithmic curve
            curve = np.log10(9 * t + 1)
        elif fade_type == FadeType.COSINE:
            # Cosine curve (S-curve)
            curve = 0.5 * (1 - np.cos(np.pi * t))
        elif fade_type == FadeType.HANN:
            # Hann window
            curve = 0.5 * (1 - np.cos(2 * np.pi * t))
        elif fade_type == FadeType.HAMMING:
            # Hamming window
            curve = 0.54 - 0.46 * np.cos(2 * np.pi * t)
        else:
            curve = t
        
        # Invert for fade-in
        if fade_in:
            curve = curve
        else:
            curve = 1 - curve
        
        return curve
    
    async def apply_smooth_fadeout(self,
                                  session_id: str,
                                  tts_audio: np.ndarray,
                                  fade_config: Optional[FadeConfig] = None,
                                  urgent: bool = False) -> np.ndarray:
        """
        Apply smooth fade-out with comfort noise cross-fade.
        
        Args:
            session_id: Session identifier
            tts_audio: TTS audio to fade out
            fade_config: Fade configuration
            urgent: Use urgent fade duration
            
        Returns:
            Audio with smooth fade-out and comfort noise
        """
        if fade_config is None:
            fade_config = FadeConfig()
        
        # Determine fade duration
        fade_duration_ms = (fade_config.urgent_fade_duration_ms if urgent 
                           else fade_config.fade_duration_ms)
        fade_samples = int(self.sample_rate * fade_duration_ms / 1000)
        
        # Ensure we don't exceed audio length
        fade_samples = min(fade_samples, len(tts_audio))
        
        # Generate comfort noise for cross-fade
        comfort_noise = self.generate_comfort_noise(session_id, fade_duration_ms)
        
        # Ensure comfort noise matches fade length
        if len(comfort_noise) != fade_samples:
            comfort_noise = comfort_noise[:fade_samples]
        
        # Create fade curves
        fade_out_curve = self.create_fade_curve(fade_samples, fade_config.fade_type, fade_in=False)
        fade_in_curve = 1 - fade_out_curve  # Inverse for comfort noise fade-in
        
        # Apply cross-fade
        result = np.copy(tts_audio)
        
        # Apply fade-out to TTS
        result[-fade_samples:] *= fade_out_curve
        
        # Add comfort noise with fade-in
        result[-fade_samples:] += comfort_noise * fade_in_curve * 0.3  # Scale comfort noise
        
        # Energy preservation (optional)
        if fade_config.preserve_energy:
            # Calculate RMS before and after
            original_rms = np.sqrt(np.mean(tts_audio[-fade_samples:] ** 2))
            faded_rms = np.sqrt(np.mean(result[-fade_samples:] ** 2))
            
            # Apply gentle compensation
            if faded_rms > 0 and original_rms > 0:
                compensation = min(original_rms / faded_rms, 1.2)  # Limit compensation
                result[-fade_samples:] *= compensation
        
        # Soft limiting to prevent clipping
        result = np.tanh(result * 0.9) / 0.9
        
        # Track active fade for this session
        self.active_fades[session_id] = {
            'start_time': time.time(),
            'duration_ms': fade_duration_ms,
            'fade_type': fade_config.fade_type,
            'urgent': urgent
        }
        
        return result
    
    def apply_cross_fade(self,
                        audio1: np.ndarray,
                        audio2: np.ndarray,
                        overlap_samples: int,
                        window_type: str = 'hann') -> np.ndarray:
        """
        Apply cross-fade between two audio segments.
        
        Args:
            audio1: First audio segment (will fade out)
            audio2: Second audio segment (will fade in)
            overlap_samples: Number of samples to overlap
            window_type: Window function type
            
        Returns:
            Cross-faded audio
        """
        # Ensure overlap doesn't exceed audio lengths
        overlap_samples = min(overlap_samples, len(audio1), len(audio2))
        
        # Create window functions
        if window_type == 'hann':
            window = scipy_signal.windows.hann(overlap_samples * 2)
        elif window_type == 'hamming':
            window = scipy_signal.windows.hamming(overlap_samples * 2)
        elif window_type == 'tukey':
            window = scipy_signal.windows.tukey(overlap_samples * 2, alpha=0.5)
        else:
            window = np.ones(overlap_samples * 2)
        
        # Split window for fade-out and fade-in
        fade_out = window[overlap_samples:]
        fade_in = window[:overlap_samples]
        
        # Apply windows
        audio1_fade = np.copy(audio1)
        audio2_fade = np.copy(audio2)
        
        audio1_fade[-overlap_samples:] *= fade_out
        audio2_fade[:overlap_samples] *= fade_in
        
        # Combine
        result_length = len(audio1) + len(audio2) - overlap_samples
        result = np.zeros(result_length)
        
        # Copy non-overlapping parts
        result[:len(audio1)-overlap_samples] = audio1[:-overlap_samples]
        result[len(audio1):] = audio2[overlap_samples:]
        
        # Add overlapping part
        result[len(audio1)-overlap_samples:len(audio1)] = (
            audio1_fade[-overlap_samples:] + audio2_fade[:overlap_samples]
        )
        
        return result
    
    def get_session_profile(self, session_id: str) -> Optional[AmbientProfile]:
        """Get ambient profile for a session."""
        return self.session_profiles.get(session_id)
    
    def clear_session(self, session_id: str):
        """Clear session data."""
        if session_id in self.session_profiles:
            del self.session_profiles[session_id]
        if session_id in self.analysis_buffers:
            del self.analysis_buffers[session_id]
        if session_id in self.active_fades:
            del self.active_fades[session_id]