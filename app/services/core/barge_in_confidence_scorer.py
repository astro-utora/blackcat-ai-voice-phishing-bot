"""Enhanced Barge-in Confidence Scoring System.

This module provides sophisticated confidence scoring for distinguishing intentional
interruptions from accidental sounds like coughs, background noise, or notifications.
"""

import asyncio
import time
import logging
import numpy as np
from typing import Dict, Any, Optional, List, Tuple, Deque
from dataclasses import dataclass, field
from enum import Enum
from collections import deque
from scipy import signal
from scipy.fft import rfft, rfftfreq

logger = logging.getLogger(__name__)


class InterruptionType(Enum):
    """Types of detected interruptions."""
    INTENTIONAL_SPEECH = "intentional_speech"
    COUGH_SNEEZE = "cough_sneeze"
    BACKGROUND_NOISE = "background_noise"
    PHONE_NOTIFICATION = "phone_notification"
    TRANSIENT_SOUND = "transient_sound"
    UNCERTAIN = "uncertain"


@dataclass
class AudioFeatures:
    """Audio features for confidence scoring."""
    energy: float = 0.0
    energy_variance: float = 0.0
    zero_crossing_rate: float = 0.0
    spectral_centroid: float = 0.0
    spectral_rolloff: float = 0.0
    spectral_flux: float = 0.0
    mfcc_delta: Optional[np.ndarray] = None
    pitch_estimate: float = 0.0
    formant_frequencies: List[float] = field(default_factory=list)
    harmonic_ratio: float = 0.0
    spectral_entropy: float = 0.0
    onset_strength: float = 0.0
    duration_ms: float = 0.0


@dataclass
class ConfidenceScore:
    """Confidence score with detailed breakdown."""
    overall_score: float = 0.0  # 0.0 to 1.0
    duration_factor: float = 0.0
    energy_consistency_factor: float = 0.0
    spectral_factor: float = 0.0
    temporal_factor: float = 0.0
    interruption_type: InterruptionType = InterruptionType.UNCERTAIN
    confidence_level: str = "low"  # low, medium, high
    should_interrupt: bool = False
    latency_ms: float = 0.0


class BargeInConfidenceScorer:
    """Advanced confidence scoring for barge-in detection."""
    
    def __init__(self, sample_rate: int = 16000):
        """
        Initialize the confidence scorer.
        
        Args:
            sample_rate: Audio sample rate in Hz
        """
        self.sample_rate = sample_rate
        
        # Confidence thresholds
        self.immediate_threshold = 0.7  # High confidence - immediate interruption
        self.delayed_threshold = 0.4   # Medium confidence - wait for confirmation
        self.ignore_threshold = 0.4    # Low confidence - ignore
        
        # Duration thresholds (in ms)
        self.min_speech_duration = 200  # Minimum duration for intentional speech
        self.transient_duration = 50    # Sounds shorter than this are transient
        self.sustained_duration = 500   # Sustained speech duration
        
        # Energy thresholds
        self.energy_variance_threshold = 0.3  # Variance for consistent speech
        self.cough_energy_spike = 2.0  # Energy spike factor for cough detection
        
        # Spectral thresholds
        self.speech_centroid_min = 200   # Hz - minimum for speech
        self.speech_centroid_max = 3500  # Hz - maximum for speech
        self.formant_tolerance = 200     # Hz - tolerance for formant detection
        self.notification_freq_min = 1000 # Hz - typical notification frequency
        self.notification_freq_max = 4000 # Hz - typical notification frequency
        
        # Temporal smoothing
        self.smoothing_window_ms = 100   # Sliding window for smoothing
        self.smoothing_window_frames = int(self.smoothing_window_ms * sample_rate / 1000)
        
        # Hysteresis parameters
        self.hysteresis_high = 0.65     # High threshold for state transition
        self.hysteresis_low = 0.45      # Low threshold for state transition
        self.hysteresis_frames = 3      # Frames to maintain state
        
        # Session tracking
        self.sessions: Dict[str, Dict[str, Any]] = {}
        
    def create_session(self, session_id: str):
        """Create a new scoring session."""
        self.sessions[session_id] = {
            'history': deque(maxlen=50),  # Store recent scores
            'features_history': deque(maxlen=20),  # Store recent features
            'state': 'idle',  # idle, detecting, confirmed
            'state_counter': 0,
            'cumulative_duration': 0,
            'onset_time': None,
            'last_score': ConfidenceScore(),
            'smoothed_scores': deque(maxlen=10),
            'interruption_history': deque(maxlen=5)
        }
        logger.info(f"Created confidence scoring session: {session_id}")
    
    def remove_session(self, session_id: str):
        """Remove a scoring session."""
        if session_id in self.sessions:
            del self.sessions[session_id]
            logger.info(f"Removed confidence scoring session: {session_id}")
    
    async def compute_confidence(
        self, 
        session_id: str, 
        audio_chunk: bytes,
        energy_metrics: Optional[Dict[str, float]] = None
    ) -> ConfidenceScore:
        """
        Compute confidence score for barge-in detection.
        
        Args:
            session_id: Session identifier
            audio_chunk: Audio data chunk
            energy_metrics: Pre-computed energy metrics from VAD
            
        Returns:
            ConfidenceScore with detailed breakdown
        """
        if session_id not in self.sessions:
            self.create_session(session_id)
        
        session = self.sessions[session_id]
        
        # Extract features from audio
        features = await self._extract_features(audio_chunk, energy_metrics)
        session['features_history'].append(features)
        
        # Update duration tracking
        if session['onset_time'] is None:
            session['onset_time'] = time.time()
        
        features.duration_ms = (time.time() - session['onset_time']) * 1000
        session['cumulative_duration'] = features.duration_ms
        
        # Compute individual confidence factors
        duration_factor = self._compute_duration_factor(features.duration_ms)
        energy_factor = self._compute_energy_consistency_factor(session)
        spectral_factor = self._compute_spectral_factor(features)
        temporal_factor = self._compute_temporal_factor(session)
        
        # Detect interruption type
        interruption_type = self._classify_interruption(features, session)
        
        # Weight factors based on interruption type
        weights = self._get_factor_weights(interruption_type)
        
        # Compute overall confidence score
        overall_score = (
            weights['duration'] * duration_factor +
            weights['energy'] * energy_factor +
            weights['spectral'] * spectral_factor +
            weights['temporal'] * temporal_factor
        )
        
        # Apply temporal smoothing
        smoothed_score = await self._apply_temporal_smoothing(session, overall_score)
        
        # Apply hysteresis for state transitions
        final_score, should_interrupt = self._apply_hysteresis(session, smoothed_score)
        
        # Determine confidence level
        if final_score >= self.immediate_threshold:
            confidence_level = "high"
        elif final_score >= self.delayed_threshold:
            confidence_level = "medium"
        else:
            confidence_level = "low"
        
        # Create confidence score object
        score = ConfidenceScore(
            overall_score=final_score,
            duration_factor=duration_factor,
            energy_consistency_factor=energy_factor,
            spectral_factor=spectral_factor,
            temporal_factor=temporal_factor,
            interruption_type=interruption_type,
            confidence_level=confidence_level,
            should_interrupt=should_interrupt,
            latency_ms=time.time() * 1000 - session['onset_time'] * 1000 if session['onset_time'] else 0
        )
        
        # Update session
        session['last_score'] = score
        session['history'].append(score)
        session['smoothed_scores'].append(final_score)
        
        # Log high confidence detections
        if score.confidence_level == "high":
            logger.info(
                f"High confidence barge-in: score={score.overall_score:.2f}, "
                f"type={score.interruption_type.value}, duration={features.duration_ms:.0f}ms"
            )
        
        return score
    
    async def _extract_features(
        self, 
        audio_chunk: bytes,
        energy_metrics: Optional[Dict[str, float]] = None
    ) -> AudioFeatures:
        """Extract audio features for confidence scoring."""
        # Convert bytes to numpy array
        audio_array = np.frombuffer(audio_chunk, dtype=np.int16).astype(np.float32) / 32768.0
        
        features = AudioFeatures()
        
        # Energy features
        features.energy = np.sqrt(np.mean(audio_array ** 2))
        features.energy_variance = np.var(audio_array ** 2)
        
        # Zero-crossing rate
        features.zero_crossing_rate = np.mean(np.abs(np.diff(np.sign(audio_array)))) / 2
        
        # Spectral features
        fft = np.abs(rfft(audio_array))
        freqs = rfftfreq(len(audio_array), 1/self.sample_rate)
        
        # Spectral centroid
        if np.sum(fft) > 0:
            features.spectral_centroid = np.sum(freqs * fft) / np.sum(fft)
        
        # Spectral rolloff (85th percentile)
        cumsum = np.cumsum(fft)
        if cumsum[-1] > 0:
            rolloff_idx = np.where(cumsum >= 0.85 * cumsum[-1])[0][0]
            features.spectral_rolloff = freqs[rolloff_idx]
        
        # Spectral flux (requires previous spectrum)
        # This would be computed using history in a real implementation
        
        # Spectral entropy
        if np.sum(fft) > 0:
            normalized_fft = fft / np.sum(fft)
            features.spectral_entropy = -np.sum(normalized_fft * np.log2(normalized_fft + 1e-10))
        
        # Estimate pitch using autocorrelation
        features.pitch_estimate = self._estimate_pitch(audio_array)
        
        # Detect formants (simplified)
        features.formant_frequencies = self._detect_formants(fft, freqs)
        
        # Harmonic ratio
        features.harmonic_ratio = self._compute_harmonic_ratio(audio_array)
        
        # Onset strength
        features.onset_strength = self._compute_onset_strength(audio_array)
        
        # Use provided energy metrics if available
        if energy_metrics:
            features.energy = energy_metrics.get('short_term_energy', features.energy)
        
        return features
    
    def _compute_duration_factor(self, duration_ms: float) -> float:
        """Compute confidence factor based on sound duration."""
        if duration_ms < self.transient_duration:
            return 0.0  # Too short - likely transient noise
        elif duration_ms < self.min_speech_duration:
            # Linear increase from 0 to 0.5
            return 0.5 * (duration_ms - self.transient_duration) / (self.min_speech_duration - self.transient_duration)
        elif duration_ms < self.sustained_duration:
            # Linear increase from 0.5 to 1.0
            return 0.5 + 0.5 * (duration_ms - self.min_speech_duration) / (self.sustained_duration - self.min_speech_duration)
        else:
            return 1.0  # Sustained speech
    
    def _compute_energy_consistency_factor(self, session: Dict) -> float:
        """Compute confidence based on energy consistency."""
        if len(session['features_history']) < 3:
            return 0.5  # Not enough history
        
        recent_features = list(session['features_history'])[-10:]
        energies = [f.energy for f in recent_features]
        
        # Check for consistency
        energy_variance = np.var(energies)
        mean_energy = np.mean(energies)
        
        if mean_energy > 0:
            normalized_variance = energy_variance / (mean_energy ** 2)
            
            # Check for cough/sneeze pattern (sudden spike)
            max_energy = np.max(energies)
            if max_energy > self.cough_energy_spike * mean_energy:
                return 0.2  # Likely cough or sneeze
            
            # Lower variance indicates more consistent speech
            if normalized_variance < 0.1:
                return 1.0
            elif normalized_variance < 0.3:
                return 0.8
            elif normalized_variance < 0.5:
                return 0.6
            else:
                return 0.4
        
        return 0.5
    
    def _compute_spectral_factor(self, features: AudioFeatures) -> float:
        """Compute confidence based on spectral characteristics."""
        score = 0.0
        
        # Check if spectral centroid is in speech range
        if self.speech_centroid_min <= features.spectral_centroid <= self.speech_centroid_max:
            score += 0.3
        
        # Check for formants (speech characteristic)
        if len(features.formant_frequencies) >= 2:
            score += 0.3
        
        # Check harmonic ratio (voiced speech)
        if features.harmonic_ratio > 0.5:
            score += 0.2
        
        # Check spectral entropy (speech vs noise)
        if 4.0 <= features.spectral_entropy <= 7.0:  # Typical range for speech
            score += 0.2
        
        # Penalize if it looks like a notification
        if (self.notification_freq_min <= features.spectral_centroid <= self.notification_freq_max and
            features.spectral_entropy < 3.0):  # Pure tones have low entropy
            score *= 0.3
        
        return min(score, 1.0)
    
    def _compute_temporal_factor(self, session: Dict) -> float:
        """Compute confidence based on temporal patterns."""
        if len(session['features_history']) < 5:
            return 0.5
        
        recent_features = list(session['features_history'])[-10:]
        
        # Check for consistent onset strength (speech pattern)
        onset_strengths = [f.onset_strength for f in recent_features]
        onset_consistency = 1.0 - np.std(onset_strengths) / (np.mean(onset_strengths) + 1e-6)
        
        # Check for regular zero-crossing pattern (speech rhythm)
        zcrs = [f.zero_crossing_rate for f in recent_features]
        zcr_consistency = 1.0 - np.std(zcrs) / (np.mean(zcrs) + 1e-6)
        
        return (onset_consistency + zcr_consistency) / 2
    
    def _classify_interruption(self, features: AudioFeatures, session: Dict) -> InterruptionType:
        """Classify the type of interruption based on features."""
        # Check for cough/sneeze pattern
        if (features.energy_variance > self.energy_variance_threshold * 2 and
            features.duration_ms < 500 and
            features.spectral_centroid > 2000):
            return InterruptionType.COUGH_SNEEZE
        
        # Check for phone notification
        if (features.spectral_entropy < 3.0 and
            self.notification_freq_min <= features.spectral_centroid <= self.notification_freq_max and
            features.duration_ms < 1000):
            return InterruptionType.PHONE_NOTIFICATION
        
        # Check for transient sound
        if features.duration_ms < self.transient_duration:
            return InterruptionType.TRANSIENT_SOUND
        
        # Check for intentional speech
        if (features.duration_ms > self.min_speech_duration and
            self.speech_centroid_min <= features.spectral_centroid <= self.speech_centroid_max and
            len(features.formant_frequencies) >= 2):
            return InterruptionType.INTENTIONAL_SPEECH
        
        # Check for background noise
        if features.spectral_entropy > 7.5:  # High entropy indicates noise
            return InterruptionType.BACKGROUND_NOISE
        
        return InterruptionType.UNCERTAIN
    
    def _get_factor_weights(self, interruption_type: InterruptionType) -> Dict[str, float]:
        """Get weighting factors based on interruption type."""
        if interruption_type == InterruptionType.INTENTIONAL_SPEECH:
            return {'duration': 0.2, 'energy': 0.2, 'spectral': 0.4, 'temporal': 0.2}
        elif interruption_type == InterruptionType.COUGH_SNEEZE:
            return {'duration': 0.1, 'energy': 0.5, 'spectral': 0.2, 'temporal': 0.2}
        elif interruption_type == InterruptionType.PHONE_NOTIFICATION:
            return {'duration': 0.1, 'energy': 0.1, 'spectral': 0.7, 'temporal': 0.1}
        elif interruption_type == InterruptionType.TRANSIENT_SOUND:
            return {'duration': 0.5, 'energy': 0.2, 'spectral': 0.2, 'temporal': 0.1}
        elif interruption_type == InterruptionType.BACKGROUND_NOISE:
            return {'duration': 0.1, 'energy': 0.2, 'spectral': 0.5, 'temporal': 0.2}
        else:
            return {'duration': 0.25, 'energy': 0.25, 'spectral': 0.25, 'temporal': 0.25}
    
    async def _apply_temporal_smoothing(self, session: Dict, score: float) -> float:
        """Apply temporal smoothing using sliding window average."""
        window = session['smoothed_scores']
        window.append(score)
        
        if len(window) < 3:
            return score
        
        # Weighted average with more weight on recent scores
        weights = np.array([0.2, 0.3, 0.5])[-len(window):]
        scores = np.array(list(window)[-len(weights):])
        
        return np.sum(weights * scores) / np.sum(weights)
    
    def _apply_hysteresis(self, session: Dict, score: float) -> Tuple[float, bool]:
        """Apply hysteresis to prevent oscillation between states."""
        current_state = session['state']
        should_interrupt = False
        
        if current_state == 'idle':
            if score >= self.hysteresis_high:
                session['state'] = 'detecting'
                session['state_counter'] = 1
            else:
                session['state_counter'] = 0
                
        elif current_state == 'detecting':
            if score >= self.hysteresis_low:
                session['state_counter'] += 1
                if session['state_counter'] >= self.hysteresis_frames:
                    session['state'] = 'confirmed'
                    should_interrupt = True
            else:
                session['state'] = 'idle'
                session['state_counter'] = 0
                
        elif current_state == 'confirmed':
            if score < self.hysteresis_low:
                session['state_counter'] -= 1
                if session['state_counter'] <= 0:
                    session['state'] = 'idle'
                    session['state_counter'] = 0
            else:
                session['state_counter'] = self.hysteresis_frames
                should_interrupt = True
        
        # Apply slight boost if in confirmed state (momentum)
        if session['state'] == 'confirmed':
            score = min(score * 1.1, 1.0)
        
        return score, should_interrupt
    
    def _estimate_pitch(self, audio_array: np.ndarray) -> float:
        """Estimate pitch using autocorrelation."""
        # Simplified pitch estimation
        correlations = np.correlate(audio_array, audio_array, mode='full')
        correlations = correlations[len(correlations)//2:]
        
        # Find first peak after the zero lag
        min_period = int(self.sample_rate / 400)  # 400 Hz max
        max_period = int(self.sample_rate / 50)   # 50 Hz min
        
        if len(correlations) > max_period:
            search_region = correlations[min_period:max_period]
            if len(search_region) > 0:
                peak_idx = np.argmax(search_region) + min_period
                if correlations[peak_idx] > 0.3 * correlations[0]:  # Significant peak
                    return self.sample_rate / peak_idx
        
        return 0.0
    
    def _detect_formants(self, fft: np.ndarray, freqs: np.ndarray) -> List[float]:
        """Detect formant frequencies (simplified)."""
        formants = []
        
        # Find peaks in spectrum
        peaks, _ = signal.find_peaks(fft, height=np.max(fft) * 0.1, distance=50)
        
        for peak in peaks[:4]:  # Look for up to 4 formants
            if peak < len(freqs):
                freq = freqs[peak]
                if 200 <= freq <= 4000:  # Typical formant range
                    formants.append(freq)
        
        return formants
    
    def _compute_harmonic_ratio(self, audio_array: np.ndarray) -> float:
        """Compute harmonic-to-noise ratio."""
        # Simplified HNR calculation
        correlations = np.correlate(audio_array, audio_array, mode='full')
        correlations = correlations[len(correlations)//2:]
        
        if len(correlations) > 1:
            return correlations[1] / (correlations[0] + 1e-10)
        
        return 0.0
    
    def _compute_onset_strength(self, audio_array: np.ndarray) -> float:
        """Compute onset strength for detecting speech starts."""
        # Simple onset detection using energy difference
        energy = audio_array ** 2
        smoothed = signal.savgol_filter(energy, 11, 3) if len(energy) > 11 else energy
        
        if len(smoothed) > 1:
            diff = np.diff(smoothed)
            return np.max(np.abs(diff))
        
        return 0.0
    
    def get_session_stats(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Get statistics for a scoring session."""
        if session_id not in self.sessions:
            return None
        
        session = self.sessions[session_id]
        recent_scores = list(session['history'])[-10:] if session['history'] else []
        
        stats = {
            'session_id': session_id,
            'current_state': session['state'],
            'last_score': session['last_score'].overall_score if session['last_score'] else 0.0,
            'last_interruption_type': session['last_score'].interruption_type.value if session['last_score'] else None,
            'average_score': np.mean([s.overall_score for s in recent_scores]) if recent_scores else 0.0,
            'max_score': np.max([s.overall_score for s in recent_scores]) if recent_scores else 0.0,
            'cumulative_duration_ms': session['cumulative_duration'],
            'confidence_level': session['last_score'].confidence_level if session['last_score'] else 'low'
        }
        
        return stats
    
    def reset_session(self, session_id: str):
        """Reset a session's state while keeping it active."""
        if session_id in self.sessions:
            session = self.sessions[session_id]
            session['state'] = 'idle'
            session['state_counter'] = 0
            session['cumulative_duration'] = 0
            session['onset_time'] = None
            session['history'].clear()
            session['features_history'].clear()
            session['smoothed_scores'].clear()