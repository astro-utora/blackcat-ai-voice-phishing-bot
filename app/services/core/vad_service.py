"""Enhanced Voice Activity Detection (VAD) service with adaptive energy-based thresholds."""

import asyncio
import time
import logging
from typing import Dict, Any, Callable, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import numpy as np
import webrtcvad
from collections import deque
from scipy import signal
from scipy.fft import rfft, rfftfreq

from app.core.config import settings
from app.services.core.barge_in_confidence_scorer import BargeInConfidenceScorer, ConfidenceScore, InterruptionType

logger = logging.getLogger(__name__)


class VADState(Enum):
    """VAD state enumeration."""
    SILENCE = "silence"
    SPEECH_ONSET = "speech_onset"
    SPEECH = "speech"
    SPEECH_OFFSET = "speech_offset"


@dataclass
class EnergyMetrics:
    """Energy-based metrics for VAD."""
    short_term_energy: float = 0.0
    long_term_energy: float = 0.0
    noise_floor: float = 0.0
    adaptive_threshold: float = 0.0
    signal_to_noise_ratio: float = 0.0
    energy_derivative: float = 0.0  # dE/dt for predictive detection
    zero_crossing_rate: float = 0.0
    spectral_centroid: float = 0.0
    spectral_rolloff: float = 0.0
    energy_ramp_rate: float = 0.0  # Rate of energy increase


class VADService:
    """Enhanced Voice Activity Detection service with adaptive energy-based thresholds."""
    
    def __init__(self, aggressiveness: int = 2, use_energy_vad: bool = True, use_confidence_scoring: bool = True):
        """
        Initialize VAD service.
        
        Args:
            aggressiveness: VAD aggressiveness level (0-3, higher = more aggressive)
            use_energy_vad: Use energy-based VAD with adaptive thresholds
            use_confidence_scoring: Use advanced confidence scoring for barge-in
        """
        self.aggressiveness = aggressiveness
        self.vad = None
        self.use_energy_vad = use_energy_vad
        self.use_confidence_scoring = use_confidence_scoring
        self.sample_rate = settings.sample_rate
        self.frame_duration_ms = 20  # Use 20ms for energy-based VAD
        self.frame_size = int(self.sample_rate * self.frame_duration_ms / 1000)
        
        # Initialize confidence scorer if enabled
        self.confidence_scorer = BargeInConfidenceScorer(self.sample_rate) if use_confidence_scoring else None
        
        # Speech detection parameters
        self.speech_buffer_duration = 10.0  # Max seconds to buffer speech
        self.speech_timeout_ms = 500  # Silence duration to end speech segment
        self.min_speech_duration_ms = 200  # Minimum speech duration to consider
        
        # Energy-based VAD parameters
        self.short_term_window_ms = 20  # Short-term energy window (10-30ms)
        self.long_term_window_ms = 2000  # Long-term energy window (1-3 seconds)
        
        # Adaptive threshold parameters
        self.min_threshold_multiplier = 1.5  # Minimum multiplier for quiet environments
        self.max_threshold_multiplier = 5.0  # Maximum multiplier for noisy environments
        self.initial_threshold_multiplier = 2.5  # Starting multiplier
        
        # Noise floor estimation
        self.noise_floor_alpha = 0.95  # Exponential smoothing factor (0.9-0.99)
        self.noise_floor_update_interval_ms = 100  # How often to update noise floor
        self.noise_floor_percentile = 0.2  # Use 20th percentile for noise estimation
        
        # Barge-in specific parameters
        self.barge_in_sensitivity = 0.8  # Lower threshold multiplier during TTS playback
        self.quick_response_threshold = 3.0  # Higher energy ratio for immediate detection
        
        # Predictive barge-in parameters
        self.energy_ramp_threshold = 0.002  # Energy derivative threshold for predictive detection
        self.zcr_window_ms = 20  # Window for zero-crossing rate analysis
        self.spectral_centroid_threshold = 800  # Hz - typical speech centroid range
        self.pre_speech_artifact_threshold = 0.0005  # Energy threshold for breath/lip smacks
        self.multi_frame_confirmation = 2  # Frames needed to confirm speech onset
        self.predictive_latency_reduction_ms = 100  # Target latency reduction
        
        # Speech detection parameters for energy VAD
        self.speech_onset_frames = 3  # Frames above threshold to trigger speech
        self.speech_offset_frames = 10  # Frames below threshold to end speech
        
        # State tracking per session
        self.session_states: Dict[str, Dict] = {}
        
        # Callbacks for speech events and barge-in
        self.speech_callbacks: List[Callable] = []
        self.barge_in_callbacks: List[Callable] = []
        
        # Confidence scoring thresholds (can be configured)
        self.confidence_immediate_threshold = 0.7  # Immediate barge-in
        self.confidence_delayed_threshold = 0.4    # Delayed confirmation needed
        self.confidence_ignore_threshold = 0.4     # Ignore sound
        
        self._initialized = False
        
    async def initialize(self):
        """Initialize the VAD service."""
        try:
            self.vad = webrtcvad.Vad(self.aggressiveness)
            self._initialized = True
            logger.info(f"VAD service initialized with aggressiveness={self.aggressiveness}")
            logger.info(f"Frame size: {self.frame_size} samples ({self.frame_duration_ms}ms)")
        except Exception as e:
            logger.error(f"Failed to initialize VAD service: {e}")
            raise
    
    def create_session(self, session_id: str):
        """Create a new VAD session for tracking speech state."""
        short_term_buffer_size = int(self.sample_rate * self.short_term_window_ms / 1000 / self.frame_size)
        long_term_buffer_size = int(self.sample_rate * self.long_term_window_ms / 1000 / self.frame_size)
        
        self.session_states[session_id] = {
            'speech_buffer': deque(),
            'speech_frame': deque(),
            'is_speech_active': False,
            'speech_start_time': None,
            'last_speech_time': None,
            'silence_duration': 0,
            'total_frames': 0,
            'speech_frames': 0,
            # Energy-based VAD state
            'vad_state': VADState.SILENCE,
            'onset_counter': 0,
            'offset_counter': 0,
            'short_term_buffer': deque(maxlen=short_term_buffer_size),
            'long_term_buffer': deque(maxlen=long_term_buffer_size),
            'noise_floor': 0.0,
            'noise_samples': deque(maxlen=100),
            'last_noise_update': time.time(),
            'threshold_multiplier': self.initial_threshold_multiplier,
            'current_threshold': 0.0,
            'metrics': EnergyMetrics(),
            'tts_active': False,
            'current_speech_energy': [],
            # Predictive detection buffers
            'energy_history': deque(maxlen=5),  # For energy derivative calculation
            'zcr_history': deque(maxlen=5),  # Zero-crossing rate history
            'spectral_history': deque(maxlen=5),  # Spectral feature history
            'predictive_onset_counter': 0,  # Counter for multi-frame confirmation
            'last_energy': 0.0,  # Previous frame energy for derivative
            'pre_speech_detected': False,  # Flag for pre-speech artifact detection
            # Confidence scoring state
            'confidence_score': None,
            'barge_in_confidence_history': deque(maxlen=10),
            'pending_barge_in': False,  # Waiting for confirmation
            'pending_barge_in_time': None
        }
        
        # Create confidence scorer session if enabled
        if self.confidence_scorer:
            self.confidence_scorer.create_session(session_id)
        logger.info(f"Created VAD session: {session_id}")
    
    def remove_session(self, session_id: str):
        """Remove a VAD session."""
        if session_id in self.session_states:
            del self.session_states[session_id]
            logger.info(f"Removed VAD session: {session_id}")
        
        # Remove confidence scorer session if enabled
        if self.confidence_scorer:
            self.confidence_scorer.remove_session(session_id)
    
    def set_tts_active(self, session_id: str, active: bool):
        """Set TTS playback state for barge-in sensitivity adjustment."""
        if session_id in self.session_states:
            self.session_states[session_id]['tts_active'] = active
            if active:
                logger.debug(f"TTS active for session {session_id} - increasing barge-in sensitivity")
    
    def add_barge_in_callback(self, callback: Callable):
        """Add callback for barge-in detection."""
        self.barge_in_callbacks.append(callback)
    
    async def process_audio_chunk(self, session_id: str, audio_data: bytes) -> Optional[Dict[str, Any]]:
        """
        Process audio chunk through VAD.
        
        Args:
            session_id: Session identifier
            audio_data: Raw audio bytes (16-bit PCM, 16kHz)
            
        Returns:
            Dict with speech event if speech segment completed, None otherwise
        """
        if not self._initialized:
            raise RuntimeError("VAD service not initialized")
        
        if session_id not in self.session_states:
            self.create_session(session_id)
        
        state = self.session_states[session_id]
        current_time = time.time()
        
        # Convert bytes to numpy array
        audio_array = np.frombuffer(audio_data, dtype=np.int16)
        
        for i in range(0, len(audio_array), self.frame_size):
            frame = audio_array[i:i + self.frame_size]
            
            # Pad frame if too short
            if len(frame) < self.frame_size:
                frame = np.pad(frame, (0, self.frame_size - len(frame)))
            
            # Convert to bytes for VAD
            frame_bytes = frame.astype(np.int16).tobytes()
            
            # Check if frame contains speech
            if self.use_energy_vad:
                # Use energy-based VAD
                is_speech, metrics = await self._process_frame_energy(
                    session_id, frame, current_time
                )
                state['metrics'] = metrics
            else:
                # Use WebRTC VAD
                try:
                    is_speech = self.vad.is_speech(frame_bytes, self.sample_rate)
                except Exception as e:
                    logger.warning(f"VAD error for frame: {e}")
                    is_speech = False
            
            state['total_frames'] += 1
            if is_speech:
                state['speech_frames'] += 1
            
            # Handle speech detection state machine
            await self._process_speech_frame(
                session_id, frame, is_speech, current_time
            )
    
    async def _process_speech_frame(self, session_id: str, frame: np.ndarray, 
                                   is_speech: bool, current_time: float) -> Optional[Dict[str, Any]]:
        """Process a single audio frame through the speech detection state machine."""
        state = self.session_states[session_id]

        if (len(state['speech_frame']) > 6):
            frames = list(state['speech_frame'])
            frames_audio = np.concatenate(frames)

            frames_audio = frames_audio.astype(np.float32) / 32768

            # Create speech frame event
            speech_frame_event = {
                'type': 'speech_frame',
                'session_id': session_id,
                'audio': frames_audio,
                'timestamp': current_time
            }
            
            # Notify callbacks
            await self._notify_callbacks(speech_frame_event)

            state['speech_frame'].clear()
        
        elif is_speech:
            # Speech detected
            if not state['is_speech_active']:
                # Start of new speech segment
                state['is_speech_active'] = True
                state['speech_start_time'] = current_time
                state['speech_buffer'].clear()
                logger.debug(f"Speech started for session {session_id}")
            
            # Add frame to buffer
            state['speech_buffer'].append(frame)
            state['last_speech_time'] = current_time
            state['silence_duration'] = 0

            state['speech_frame'].append(frame)
            
            # Check buffer size limit
            max_frames = int(self.speech_buffer_duration * self.sample_rate / self.frame_size)
            if len(state['speech_buffer']) > max_frames:
                # Remove oldest frames
                while len(state['speech_buffer']) > max_frames:
                    state['speech_buffer'].popleft()
                
        else:
            # No speech detected
            if state['is_speech_active']:
                # We're in a speech segment but got silence
                state['silence_duration'] = current_time - state['last_speech_time']
                
                # Check if silence duration exceeds timeout
                if state['silence_duration'] * 1000 >= self.speech_timeout_ms:
                    # End of speech segment
                    await self._finalize_speech_segment(session_id, current_time)
                else:
                    # Add silence frame to buffer (to maintain timing)
                    state['speech_buffer'].append(frame)

                    state['speech_frame'].append(frame)
    
    async def _finalize_speech_segment(self, session_id: str, current_time: float) -> Optional[Dict[str, Any]]:
        """Finalize and return completed speech segment."""
        state = self.session_states[session_id]
        
        if not state['speech_buffer'] or not state['is_speech_active']:
            return
        
        # Check minimum duration
        speech_duration = current_time - state['speech_start_time']
        if speech_duration * 1000 < self.min_speech_duration_ms:
            logger.debug(f"Speech segment too short ({speech_duration*1000:.0f}ms), ignoring")
            state['is_speech_active'] = False
            state['speech_buffer'].clear()
            return
        
        # Concatenate all frames
        # speech_frames = list(state['speech_buffer'])
        # speech_audio = np.concatenate(speech_frames)
        
        # Convert to float32 for Whisper
        # speech_audio = speech_audio.astype(np.float32) / 32768
        
        # Calculate statistics
        speech_ratio = state['speech_frames'] / max(state['total_frames'], 1)
        
        logger.info(f"Speech segment completed for session {session_id}: "
                   f"{speech_duration:.2f}s"
                   f"speech_ratio={speech_ratio:.2f}")
        
        # Reset state
        state['is_speech_active'] = False
        state['speech_buffer'].clear()
        state['speech_start_time'] = None
        state['last_speech_time'] = None
        state['silence_duration'] = 0
        
        # Create speech event
        speech_event = {
            'type': 'speech_segment',
            'session_id': session_id,
            'audio': '',
            'duration_seconds': speech_duration,
            'speech_ratio': speech_ratio,
            'timestamp': current_time
        }
        
        # Notify callbacks
        await self._notify_callbacks(speech_event)
    
    def add_speech_callback(self, callback: Callable):
        """Add callback for speech events."""
        self.speech_callbacks.append(callback)
    
    def register_barge_in_callback(self, callback: Callable):
        """Register a callback for barge-in events."""
        self.barge_in_callbacks.append(callback)
    
    async def _notify_callbacks(self, speech_event: Dict[str, Any]):
        """Notify all callbacks about speech event."""
        for callback in self.speech_callbacks:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(speech_event)
                else:
                    callback(speech_event)
            except Exception as e:
                logger.error(f"Error in VAD callback: {e}")
    
    async def _process_frame_energy(self, session_id: str, frame: np.ndarray, 
                                   current_time: float) -> Tuple[bool, EnergyMetrics]:
        """Process frame using energy-based VAD with adaptive thresholds and predictive detection."""
        state = self.session_states[session_id]
        
        # Store original frame for confidence scoring
        original_frame = frame.copy()
        
        # Ensure float32 for calculations
        if frame.dtype != np.float32:
            frame = frame.astype(np.float32) / 32768.0
        
        # Calculate frame energy (RMS)
        frame_energy = np.sqrt(np.mean(frame ** 2))
        
        # Update energy buffers
        state['short_term_buffer'].append(frame_energy)
        state['long_term_buffer'].append(frame_energy)
        
        # Calculate energy metrics
        metrics = state['metrics']
        metrics.short_term_energy = np.mean(state['short_term_buffer']) if state['short_term_buffer'] else 0
        metrics.long_term_energy = np.mean(state['long_term_buffer']) if state['long_term_buffer'] else 0
        
        # Calculate predictive features
        await self._calculate_predictive_features(session_id, frame, frame_energy, metrics)
        
        # Update noise floor during silence
        if state['vad_state'] == VADState.SILENCE:
            await self._update_noise_floor(session_id, frame_energy, current_time)
        
        # Calculate adaptive threshold
        state['current_threshold'] = await self._calculate_adaptive_threshold(session_id)
        metrics.adaptive_threshold = state['current_threshold']
        
        # Calculate SNR
        if metrics.noise_floor > 0:
            metrics.signal_to_noise_ratio = 10 * np.log10(
                metrics.short_term_energy / metrics.noise_floor + 1e-10
            )
        
        # Check for predictive barge-in during TTS playback
        if state['tts_active']:
            # Use confidence scoring if enabled
            if self.use_confidence_scoring and self.confidence_scorer:
                # Convert frame to bytes for confidence scorer
                if original_frame.dtype == np.float32:
                    frame_bytes = (original_frame * 32768).astype(np.int16).tobytes()
                else:
                    frame_bytes = original_frame.astype(np.int16).tobytes()
                await self._handle_barge_in_with_confidence(session_id, frame_bytes, metrics, current_time)
                is_speech = state['is_speech_active']
            else:
                # Original predictive detection
                predictive_detected = await self._detect_predictive_barge_in(session_id, metrics, current_time)
                if predictive_detected:
                    # Trigger early barge-in detection
                    await self._handle_barge_in(session_id, current_time, predictive=True)
                    is_speech = True
                else:
                    # Regular speech detection
                    is_speech = await self._detect_speech_state(session_id, frame_energy, current_time)
                    if is_speech:
                        await self._handle_barge_in(session_id, current_time, predictive=False)
        else:
            # Regular speech detection when TTS not active
            is_speech = await self._detect_speech_state(session_id, frame_energy, current_time)
        
        return is_speech, metrics
    
    async def _update_noise_floor(self, session_id: str, frame_energy: float, current_time: float):
        """Update noise floor estimation using exponential smoothing."""
        state = self.session_states[session_id]
        
        # Add to noise samples
        state['noise_samples'].append(frame_energy)
        
        # Update noise floor at specified interval
        if (current_time - state['last_noise_update']) * 1000 >= self.noise_floor_update_interval_ms:
            if len(state['noise_samples']) > 0:
                # Use percentile for robust noise estimation
                noise_estimate = np.percentile(
                    list(state['noise_samples']), 
                    self.noise_floor_percentile * 100
                )
                
                # Apply exponential smoothing
                if state['noise_floor'] == 0:
                    state['noise_floor'] = noise_estimate
                else:
                    alpha = self.noise_floor_alpha
                    state['noise_floor'] = alpha * state['noise_floor'] + (1 - alpha) * noise_estimate
                
                state['metrics'].noise_floor = state['noise_floor']
                state['last_noise_update'] = current_time
                
                logger.debug(f"Noise floor updated for {session_id}: {state['noise_floor']:.6f}")
    
    async def _calculate_adaptive_threshold(self, session_id: str) -> float:
        """Calculate adaptive threshold based on noise floor and environment."""
        state = self.session_states[session_id]
        metrics = state['metrics']
        
        if state['noise_floor'] == 0:
            # Use initial threshold if noise floor not established
            return metrics.short_term_energy * self.initial_threshold_multiplier
        
        # Adjust multiplier based on SNR
        if metrics.signal_to_noise_ratio > 0:
            # Higher SNR -> lower multiplier (cleaner environment)
            # Lower SNR -> higher multiplier (noisier environment)
            snr_target = 10.0  # Target SNR in dB
            snr_factor = np.clip(
                metrics.signal_to_noise_ratio / snr_target,
                0.5, 2.0
            )
            
            # Smooth adaptation
            target_multiplier = self.initial_threshold_multiplier / snr_factor
            target_multiplier = np.clip(
                target_multiplier,
                self.min_threshold_multiplier,
                self.max_threshold_multiplier
            )
            
            # Gradually adjust current multiplier
            adaptation_rate = 0.1
            state['threshold_multiplier'] += (
                (target_multiplier - state['threshold_multiplier']) * adaptation_rate
            )
        
        # Apply barge-in sensitivity if TTS is active
        effective_multiplier = state['threshold_multiplier']
        if state['tts_active']:
            effective_multiplier *= self.barge_in_sensitivity
        
        return state['noise_floor'] * effective_multiplier
    
    async def _detect_speech_state(self, session_id: str, frame_energy: float, current_time: float) -> bool:
        """Detect speech using state machine with hysteresis."""
        state = self.session_states[session_id]
        metrics = state['metrics']
        
        is_above_threshold = metrics.short_term_energy > state['current_threshold']
        
        # Quick response for high energy (likely barge-in)
        if state['tts_active']:
            energy_ratio = metrics.short_term_energy / (state['noise_floor'] + 1e-10)
            if energy_ratio > self.quick_response_threshold:
                is_above_threshold = True
                logger.debug(f"Quick response triggered for {session_id}: energy_ratio={energy_ratio:.2f}")
        
        # State machine transitions
        if state['vad_state'] == VADState.SILENCE:
            if is_above_threshold:
                state['onset_counter'] += 1
                if state['onset_counter'] >= self.speech_onset_frames:
                    state['vad_state'] = VADState.SPEECH_ONSET
                    state['speech_start_time'] = current_time
                    state['current_speech_energy'] = []
                    logger.debug(f"Speech onset detected for {session_id}")
            else:
                state['onset_counter'] = 0
                
        elif state['vad_state'] == VADState.SPEECH_ONSET:
            state['vad_state'] = VADState.SPEECH
            state['is_speech_active'] = True
            
        elif state['vad_state'] == VADState.SPEECH:
            # Track energy for this speech segment
            state['current_speech_energy'].append(metrics.short_term_energy)
            
            if not is_above_threshold:
                state['offset_counter'] += 1
                if state['offset_counter'] >= self.speech_offset_frames:
                    state['vad_state'] = VADState.SPEECH_OFFSET
                    logger.debug(f"Speech offset detected for {session_id}")
            else:
                state['offset_counter'] = 0
                
        elif state['vad_state'] == VADState.SPEECH_OFFSET:
            # Check if speech segment was valid
            if state['speech_start_time']:
                duration_ms = (current_time - state['speech_start_time']) * 1000
                if duration_ms >= self.min_speech_duration_ms:
                    # Valid speech segment
                    pass
                else:
                    logger.debug(f"Speech segment too short for {session_id}: {duration_ms:.0f}ms")
            
            state['vad_state'] = VADState.SILENCE
            state['is_speech_active'] = False
            state['onset_counter'] = 0
            state['offset_counter'] = 0
            state['current_speech_energy'] = []
        
        return state['vad_state'] in [VADState.SPEECH, VADState.SPEECH_ONSET]
    
    async def _calculate_predictive_features(self, session_id: str, frame: np.ndarray, 
                                            frame_energy: float, metrics: EnergyMetrics):
        """Calculate predictive features for early speech detection."""
        state = self.session_states[session_id]
        
        # 1. Energy Derivative (dE/dt) - Rate of energy increase
        state['energy_history'].append(frame_energy)
        if len(state['energy_history']) >= 2:
            # Calculate energy derivative (change per frame)
            energy_diff = state['energy_history'][-1] - state['energy_history'][-2]
            frame_duration_s = self.frame_duration_ms / 1000.0
            metrics.energy_derivative = energy_diff / frame_duration_s
            
            # Calculate energy ramp rate over multiple frames
            if len(state['energy_history']) >= 3:
                recent_energies = list(state['energy_history'])[-3:]
                energy_slope = np.diff(recent_energies).mean() / frame_duration_s
                metrics.energy_ramp_rate = max(0, energy_slope)  # Only positive ramps
        
        # 2. Zero-Crossing Rate (ZCR) - Indicator of speech vs noise
        zcr = self._calculate_zero_crossing_rate(frame)
        metrics.zero_crossing_rate = zcr
        state['zcr_history'].append(zcr)
        
        # 3. Spectral Features - Frequency domain analysis
        spectral_features = self._calculate_spectral_features(frame)
        metrics.spectral_centroid = spectral_features['centroid']
        metrics.spectral_rolloff = spectral_features['rolloff']
        state['spectral_history'].append(spectral_features)
        
        # Update last energy for next iteration
        state['last_energy'] = frame_energy
    
    def _calculate_zero_crossing_rate(self, frame: np.ndarray) -> float:
        """Calculate zero-crossing rate of the audio frame."""
        # Remove DC offset
        frame_centered = frame - np.mean(frame)
        
        # Count zero crossings
        signs = np.sign(frame_centered)
        signs[signs == 0] = 1  # Treat zeros as positive
        zero_crossings = np.sum(np.abs(np.diff(signs))) / 2
        
        # Normalize by frame length (per sample)
        zcr = zero_crossings / len(frame)
        return zcr
    
    def _calculate_spectral_features(self, frame: np.ndarray) -> Dict[str, float]:
        """Calculate spectral features for speech detection."""
        # Apply window to reduce spectral leakage
        windowed = frame * signal.windows.hamming(len(frame))
        
        # Compute FFT
        fft_vals = rfft(windowed)
        fft_magnitude = np.abs(fft_vals)
        frequencies = rfftfreq(len(frame), 1/self.sample_rate)
        
        # Avoid division by zero
        if np.sum(fft_magnitude) == 0:
            return {'centroid': 0, 'rolloff': 0, 'flux': 0}
        
        # Spectral Centroid - "center of mass" of spectrum
        spectral_centroid = np.sum(frequencies * fft_magnitude) / np.sum(fft_magnitude)
        
        # Spectral Rolloff - frequency below which 85% of energy is contained
        cumsum = np.cumsum(fft_magnitude)
        rolloff_threshold = 0.85 * cumsum[-1]
        rolloff_idx = np.where(cumsum >= rolloff_threshold)[0]
        spectral_rolloff = frequencies[rolloff_idx[0]] if len(rolloff_idx) > 0 else 0
        
        # Spectral Flux - measure of spectral change
        spectral_flux = 0
        if state := self.session_states.get(getattr(self, '_current_session_id', '')):
            if state.get('spectral_history') and len(state['spectral_history']) > 0:
                last_spectrum = state['spectral_history'][-1].get('spectrum', fft_magnitude)
                # Ensure same length
                min_len = min(len(fft_magnitude), len(last_spectrum))
                flux = np.sum((fft_magnitude[:min_len] - last_spectrum[:min_len]) ** 2)
                spectral_flux = np.sqrt(flux)
        
        return {
            'centroid': spectral_centroid,
            'rolloff': spectral_rolloff,
            'flux': spectral_flux,
            'spectrum': fft_magnitude  # Store for next flux calculation
        }
    
    async def _detect_predictive_barge_in(self, session_id: str, metrics: EnergyMetrics, 
                                         current_time: float) -> bool:
        """Detect predictive barge-in using multiple indicators."""
        state = self.session_states[session_id]
        
        # Store session_id for spectral feature calculation
        self._current_session_id = session_id
        
        predictive_indicators = 0
        max_indicators = 5
        
        # 1. Energy Ramp Detection (dE/dt)
        if metrics.energy_derivative > self.energy_ramp_threshold:
            predictive_indicators += 1
            logger.debug(f"Energy ramp detected: {metrics.energy_derivative:.6f}")
        
        # 2. Sustained Energy Increase (multi-frame)
        if metrics.energy_ramp_rate > self.energy_ramp_threshold * 0.5:
            predictive_indicators += 1
            logger.debug(f"Sustained energy increase: {metrics.energy_ramp_rate:.6f}")
        
        # 3. Zero-Crossing Rate Change
        if len(state['zcr_history']) >= 3:
            zcr_mean = np.mean(list(state['zcr_history'])[-3:])
            # Speech typically has ZCR between 0.02-0.15
            if 0.02 < zcr_mean < 0.15:
                predictive_indicators += 1
                logger.debug(f"ZCR in speech range: {zcr_mean:.3f}")
        
        # 4. Spectral Centroid in Speech Range
        if 200 < metrics.spectral_centroid < 3000:  # Typical speech frequency range
            predictive_indicators += 1
            logger.debug(f"Spectral centroid in speech range: {metrics.spectral_centroid:.1f} Hz")
        
        # 5. Pre-speech Artifact Detection (breath, lip smacks)
        if metrics.short_term_energy > self.pre_speech_artifact_threshold:
            if metrics.zero_crossing_rate < 0.05:  # Low ZCR typical of pre-speech
                state['pre_speech_detected'] = True
                predictive_indicators += 1
                logger.debug("Pre-speech artifact detected")
        
        # Multi-frame confirmation logic
        confidence_threshold = 2  # Need at least 2 indicators
        if predictive_indicators >= confidence_threshold:
            state['predictive_onset_counter'] += 1
            
            # Require confirmation over multiple frames
            if state['predictive_onset_counter'] >= self.multi_frame_confirmation:
                logger.info(f"🎯 Predictive barge-in triggered with {predictive_indicators}/{max_indicators} indicators")
                state['predictive_onset_counter'] = 0  # Reset counter
                return True
        else:
            state['predictive_onset_counter'] = max(0, state['predictive_onset_counter'] - 1)
        
        return False
    
    async def _handle_barge_in_with_confidence(self, session_id: str, audio_data: bytes, 
                                              metrics: EnergyMetrics, current_time: float):
        """Handle barge-in detection with confidence scoring."""
        state = self.session_states[session_id]
        
        # Compute confidence score
        energy_metrics = {
            'short_term_energy': metrics.short_term_energy,
            'noise_floor': metrics.noise_floor,
            'snr': metrics.signal_to_noise_ratio
        }
        
        confidence_score = await self.confidence_scorer.compute_confidence(
            session_id, audio_data, energy_metrics
        )
        
        # Store confidence score in state
        state['confidence_score'] = confidence_score
        state['barge_in_confidence_history'].append(confidence_score)
        
        # Log confidence details for high scores
        if confidence_score.overall_score > 0.5:
            logger.debug(
                f"Barge-in confidence for {session_id}: score={confidence_score.overall_score:.2f}, "
                f"type={confidence_score.interruption_type.value}, level={confidence_score.confidence_level}, "
                f"duration={confidence_score.latency_ms:.0f}ms"
            )
        
        # Handle based on confidence level
        if confidence_score.should_interrupt and confidence_score.overall_score >= self.confidence_immediate_threshold:
            # High confidence - immediate barge-in
            await self._trigger_confident_barge_in(session_id, confidence_score, current_time)
            
        elif confidence_score.overall_score >= self.confidence_delayed_threshold:
            # Medium confidence - mark as pending and wait for confirmation
            if not state['pending_barge_in']:
                state['pending_barge_in'] = True
                state['pending_barge_in_time'] = current_time
                logger.info(f"Pending barge-in for {session_id}: awaiting confirmation (score={confidence_score.overall_score:.2f})")
            elif current_time - state['pending_barge_in_time'] > 0.3:  # 300ms confirmation window
                # Confirmed after delay
                await self._trigger_confident_barge_in(session_id, confidence_score, current_time)
        else:
            # Low confidence - ignore or reset pending
            if state['pending_barge_in']:
                logger.debug(f"Canceling pending barge-in for {session_id}: confidence too low ({confidence_score.overall_score:.2f})")
                state['pending_barge_in'] = False
                state['pending_barge_in_time'] = None
    
    async def _trigger_confident_barge_in(self, session_id: str, confidence_score: ConfidenceScore, current_time: float):
        """Trigger barge-in with confidence information."""
        state = self.session_states[session_id]
        metrics = state['metrics']
        
        # Create detailed event with confidence information
        event = {
            'type': 'confident_barge_in',
            'session_id': session_id,
            'timestamp': current_time,
            'energy': metrics.short_term_energy,
            'threshold': state['current_threshold'],
            'snr': metrics.signal_to_noise_ratio,
            'confidence': {
                'score': confidence_score.overall_score,
                'level': confidence_score.confidence_level,
                'interruption_type': confidence_score.interruption_type.value,
                'duration_ms': confidence_score.latency_ms,
                'factors': {
                    'duration': confidence_score.duration_factor,
                    'energy_consistency': confidence_score.energy_consistency_factor,
                    'spectral': confidence_score.spectral_factor,
                    'temporal': confidence_score.temporal_factor
                }
            }
        }
        
        logger.info(
            f"Confident barge-in triggered for {session_id}: "
            f"score={confidence_score.overall_score:.2f}, "
            f"type={confidence_score.interruption_type.value}, "
            f"duration={confidence_score.latency_ms:.0f}ms"
        )
        
        # Reset pending state
        state['pending_barge_in'] = False
        state['pending_barge_in_time'] = None
        
        # Notify barge-in callbacks
        for callback in self.barge_in_callbacks:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(event)
                else:
                    callback(event)
            except Exception as e:
                logger.error(f"Error in barge-in callback: {e}")
    
    async def _handle_barge_in(self, session_id: str, current_time: float, predictive: bool = False):
        """Handle barge-in detection during TTS playback (original method for backward compatibility)."""
        state = self.session_states[session_id]
        metrics = state['metrics']
        
        event = {
            'type': 'predictive_barge_in' if predictive else 'barge_in',
            'session_id': session_id,
            'timestamp': current_time,
            'energy': metrics.short_term_energy,
            'threshold': state['current_threshold'],
            'snr': metrics.signal_to_noise_ratio,
            'predictive': predictive
        }
        
        if predictive:
            event.update({
                'energy_derivative': metrics.energy_derivative,
                'zero_crossing_rate': metrics.zero_crossing_rate,
                'spectral_centroid': metrics.spectral_centroid,
                'latency_reduction_ms': self.predictive_latency_reduction_ms
            })
        
        logger.info(f"Barge-in detected for {session_id}: energy={metrics.short_term_energy:.6f}, "
                   f"threshold={state['current_threshold']:.6f}")
        
        # Notify barge-in callbacks
        for callback in self.barge_in_callbacks:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(event)
                else:
                    callback(event)
            except Exception as e:
                logger.error(f"Error in barge-in callback: {e}")
    
    def set_confidence_thresholds(self, immediate: float = 0.7, delayed: float = 0.4, ignore: float = 0.4):
        """Configure confidence scoring thresholds.
        
        Args:
            immediate: Threshold for immediate barge-in (default 0.7)
            delayed: Threshold for delayed confirmation (default 0.4)
            ignore: Threshold below which to ignore (default 0.4)
        """
        self.confidence_immediate_threshold = immediate
        self.confidence_delayed_threshold = delayed
        self.confidence_ignore_threshold = ignore
        
        # Update confidence scorer thresholds if available
        if self.confidence_scorer:
            self.confidence_scorer.immediate_threshold = immediate
            self.confidence_scorer.delayed_threshold = delayed
            self.confidence_scorer.ignore_threshold = ignore
        
        logger.info(f"Updated confidence thresholds: immediate={immediate}, delayed={delayed}, ignore={ignore}")
    
    def get_confidence_stats(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Get confidence scoring statistics for a session."""
        if not self.confidence_scorer or session_id not in self.session_states:
            return None
        
        state = self.session_states[session_id]
        scorer_stats = self.confidence_scorer.get_session_stats(session_id)
        
        if scorer_stats:
            # Add recent confidence history
            recent_scores = list(state['barge_in_confidence_history'])[-5:] if state['barge_in_confidence_history'] else []
            scorer_stats['recent_confidence_scores'] = [
                {
                    'score': score.overall_score,
                    'type': score.interruption_type.value,
                    'level': score.confidence_level
                }
                for score in recent_scores
            ]
            scorer_stats['pending_barge_in'] = state.get('pending_barge_in', False)
        
        return scorer_stats
    
    def get_session_stats(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Get statistics for a VAD session."""
        if session_id not in self.session_states:
            return None
        
        state = self.session_states[session_id]
        stats = {
            'session_id': session_id,
            'is_speech_active': state['is_speech_active'],
            'total_frames': state['total_frames'],
            'speech_frames': state['speech_frames'],
            'speech_ratio': state['speech_frames'] / max(state['total_frames'], 1),
            'buffer_size': len(state['speech_buffer']),
            'silence_duration': state['silence_duration']
        }
        
        # Add energy metrics if using energy VAD
        if self.use_energy_vad:
            metrics = state['metrics']
            stats['energy_metrics'] = {
                'short_term_energy': metrics.short_term_energy,
                'long_term_energy': metrics.long_term_energy,
                'noise_floor': metrics.noise_floor,
                'adaptive_threshold': metrics.adaptive_threshold,
                'snr_db': metrics.signal_to_noise_ratio,
                'threshold_multiplier': state['threshold_multiplier'],
                'vad_state': state['vad_state'].value,
                'tts_active': state['tts_active'],
                # Predictive metrics
                'energy_derivative': metrics.energy_derivative,
                'energy_ramp_rate': metrics.energy_ramp_rate,
                'zero_crossing_rate': metrics.zero_crossing_rate,
                'spectral_centroid': metrics.spectral_centroid,
                'spectral_rolloff': metrics.spectral_rolloff,
                'predictive_onset_counter': state.get('predictive_onset_counter', 0),
                'pre_speech_detected': state.get('pre_speech_detected', False)
            }
        
        # Add confidence scoring info if enabled
        if self.use_confidence_scoring and state.get('confidence_score'):
            stats['confidence'] = {
                'score': state['confidence_score'].overall_score,
                'level': state['confidence_score'].confidence_level,
                'interruption_type': state['confidence_score'].interruption_type.value,
                'should_interrupt': state['confidence_score'].should_interrupt
            }
        
        return stats 