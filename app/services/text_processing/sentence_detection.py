"""Advanced sentence boundary detection for real-time STT."""

import re
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
from enum import Enum
import librosa
from loguru import logger


class BoundaryType(Enum):
    """Types of sentence boundaries."""
    PROSODIC = "prosodic"         # Based on audio features
    LINGUISTIC = "linguistic"      # Based on grammar/punctuation
    PAUSE = "pause"               # Based on silence duration
    INTONATION = "intonation"     # Based on pitch patterns
    COMBINED = "combined"         # Multiple indicators


@dataclass
class ProsodicFeatures:
    """Prosodic features for boundary detection."""
    pitch_mean: float
    pitch_slope: float  # Rising/falling intonation
    energy_mean: float
    energy_slope: float
    duration_ms: float
    pause_before_ms: float
    pause_after_ms: float
    spectral_tilt: float  # Voice quality indicator


@dataclass
class BoundaryCandidate:
    """Candidate position for sentence boundary."""
    position: int  # Character position in text
    word_index: int  # Word index
    confidence: float
    boundary_type: BoundaryType
    features: Optional[ProsodicFeatures] = None
    reason: str = ""


class SentenceBoundaryDetector:
    """
    Advanced sentence boundary detection using multiple signals:
    - Prosodic features (pitch, energy, timing)
    - Linguistic patterns (grammar, punctuation)
    - Pause analysis
    - Intonation patterns
    """
    
    # Linguistic patterns
    SENTENCE_TERMINALS = re.compile(r'[.!?]+[\s"]?$')
    CLAUSE_BOUNDARIES = re.compile(r'[,;:]|\s(?:and|or|but|however|therefore|although|while|if|when|because)\s', re.IGNORECASE)
    QUESTION_STARTERS = re.compile(r'^(what|where|when|why|how|who|which|whose|whom|can|could|would|should|do|does|did|is|are|was|were|will|shall|may|might)\s', re.IGNORECASE)
    
    # Prosodic thresholds
    PAUSE_THRESHOLDS = {
        'sentence': 300,  # ms
        'clause': 150,     # ms
        'word': 50        # ms
    }
    
    PITCH_PATTERNS = {
        'question_rise': 1.2,   # Pitch ratio for question
        'statement_fall': 0.8,  # Pitch ratio for statement
        'continuation': 1.0     # Neutral pitch
    }
    
    def __init__(self,
                 sample_rate: int = 16000,
                 frame_length_ms: int = 25,
                 frame_shift_ms: int = 10):
        """
        Initialize boundary detector.
        
        Args:
            sample_rate: Audio sample rate
            frame_length_ms: Frame length for analysis
            frame_shift_ms: Frame shift for analysis
        """
        self.sample_rate = sample_rate
        self.frame_length = int(sample_rate * frame_length_ms / 1000)
        self.frame_shift = int(sample_rate * frame_shift_ms / 1000)
        
        # Detection thresholds
        self.min_confidence = 0.5
        self.high_confidence = 0.8
        
        # Feature extraction parameters
        self.n_fft = 512
        self.hop_length = self.frame_shift
        
        logger.info(f"SentenceBoundaryDetector initialized with sample_rate={sample_rate}")
    
    def detect_boundaries(self,
                         text: str,
                         audio: Optional[np.ndarray] = None,
                         word_timings: Optional[List[Dict]] = None) -> List[BoundaryCandidate]:
        """
        Detect sentence boundaries using all available signals.
        
        Args:
            text: Transcript text
            audio: Optional audio signal
            word_timings: Optional word-level timing information
            
        Returns:
            List of boundary candidates with confidence scores
        """
        candidates = []
        
        # Linguistic boundary detection
        linguistic_boundaries = self._detect_linguistic_boundaries(text)
        candidates.extend(linguistic_boundaries)
        
        # If audio is available, add prosodic analysis
        if audio is not None:
            prosodic_boundaries = self._detect_prosodic_boundaries(audio, text, word_timings)
            candidates.extend(prosodic_boundaries)
        
        # If word timings available, add pause-based detection
        if word_timings:
            pause_boundaries = self._detect_pause_boundaries(word_timings, text)
            candidates.extend(pause_boundaries)
        
        # Combine and rank candidates
        final_boundaries = self._combine_candidates(candidates, text)
        
        return final_boundaries
    
    def _detect_linguistic_boundaries(self, text: str) -> List[BoundaryCandidate]:
        """Detect boundaries based on linguistic patterns."""
        candidates = []
        words = text.split()
        
        # Check for sentence-ending punctuation
        for match in self.SENTENCE_TERMINALS.finditer(text):
            position = match.start()
            word_index = len(text[:position].split()) - 1
            
            candidate = BoundaryCandidate(
                position=position,
                word_index=word_index,
                confidence=0.95,
                boundary_type=BoundaryType.LINGUISTIC,
                reason="Sentence-ending punctuation"
            )
            candidates.append(candidate)
        
        # Check for clause boundaries
        for match in self.CLAUSE_BOUNDARIES.finditer(text):
            position = match.start()
            word_index = len(text[:position].split()) - 1
            
            # Lower confidence for clause boundaries
            candidate = BoundaryCandidate(
                position=position,
                word_index=word_index,
                confidence=0.6,
                boundary_type=BoundaryType.LINGUISTIC,
                reason="Clause boundary marker"
            )
            candidates.append(candidate)
        
        # Check for question patterns
        if self.QUESTION_STARTERS.match(text):
            # Questions often end with rising intonation
            # Mark end of text as potential boundary if no punctuation
            if not self.SENTENCE_TERMINALS.search(text):
                candidate = BoundaryCandidate(
                    position=len(text),
                    word_index=len(words) - 1,
                    confidence=0.7,
                    boundary_type=BoundaryType.LINGUISTIC,
                    reason="Question pattern without punctuation"
                )
                candidates.append(candidate)
        
        return candidates
    
    def _detect_prosodic_boundaries(self,
                                   audio: np.ndarray,
                                   text: str,
                                   word_timings: Optional[List[Dict]] = None) -> List[BoundaryCandidate]:
        """Detect boundaries based on prosodic features."""
        candidates = []
        
        # Extract prosodic features
        features = self._extract_prosodic_features(audio)
        
        if not features:
            return candidates
        
        # Analyze pitch patterns
        pitch_boundaries = self._analyze_pitch_patterns(features['pitch'], text)
        candidates.extend(pitch_boundaries)
        
        # Analyze energy patterns
        energy_boundaries = self._analyze_energy_patterns(features['energy'], text)
        candidates.extend(energy_boundaries)
        
        # If word timings available, align with prosodic features
        if word_timings:
            aligned_boundaries = self._align_prosodic_with_words(
                features, word_timings, text
            )
            candidates.extend(aligned_boundaries)
        
        return candidates
    
    def _extract_prosodic_features(self, audio: np.ndarray) -> Dict[str, np.ndarray]:
        """Extract prosodic features from audio."""
        try:
            # Ensure audio is float32
            if audio.dtype != np.float32:
                audio = audio.astype(np.float32) / 32768.0
            
            # Extract pitch (F0) using librosa
            f0, voiced_flag, voiced_probs = librosa.pyin(
                audio,
                fmin=50,
                fmax=400,
                sr=self.sample_rate,
                frame_length=self.frame_length,
                hop_length=self.hop_length
            )
            
            # Extract energy
            energy = librosa.feature.rms(
                y=audio,
                frame_length=self.frame_length,
                hop_length=self.hop_length
            )[0]
            
            # Extract spectral features
            spectral_centroid = librosa.feature.spectral_centroid(
                y=audio,
                sr=self.sample_rate,
                hop_length=self.hop_length
            )[0]
            
            # Extract zero crossing rate (for voice quality)
            zcr = librosa.feature.zero_crossing_rate(
                audio,
                frame_length=self.frame_length,
                hop_length=self.hop_length
            )[0]
            
            return {
                'pitch': f0,
                'voiced': voiced_flag,
                'energy': energy,
                'spectral_centroid': spectral_centroid,
                'zcr': zcr
            }
            
        except Exception as e:
            logger.error(f"Error extracting prosodic features: {e}")
            return {}
    
    def _analyze_pitch_patterns(self, 
                               pitch: np.ndarray, 
                               text: str) -> List[BoundaryCandidate]:
        """Analyze pitch patterns for boundary detection."""
        candidates = []
        
        if pitch is None or len(pitch) == 0:
            return candidates
        
        # Remove NaN values
        valid_pitch = pitch[~np.isnan(pitch)]
        if len(valid_pitch) == 0:
            return candidates
        
        # Calculate pitch slope over windows
        window_size = 10  # frames
        for i in range(window_size, len(valid_pitch)):
            window = valid_pitch[i-window_size:i]
            if len(window) > 1:
                # Calculate slope
                slope = np.polyfit(range(len(window)), window, 1)[0]
                
                # Detect significant pitch falls (statement endings)
                if slope < -5:  # Threshold for falling pitch
                    time_position = i * self.hop_length / self.sample_rate
                    position = self._time_to_text_position(time_position, text)
                    
                    candidate = BoundaryCandidate(
                        position=position,
                        word_index=-1,  # Will be calculated later
                        confidence=0.7,
                        boundary_type=BoundaryType.INTONATION,
                        reason="Falling pitch pattern (statement)"
                    )
                    candidates.append(candidate)
                
                # Detect significant pitch rises (question endings)
                elif slope > 5:  # Threshold for rising pitch
                    time_position = i * self.hop_length / self.sample_rate
                    position = self._time_to_text_position(time_position, text)
                    
                    candidate = BoundaryCandidate(
                        position=position,
                        word_index=-1,
                        confidence=0.7,
                        boundary_type=BoundaryType.INTONATION,
                        reason="Rising pitch pattern (question)"
                    )
                    candidates.append(candidate)
        
        return candidates
    
    def _analyze_energy_patterns(self, 
                                energy: np.ndarray, 
                                text: str) -> List[BoundaryCandidate]:
        """Analyze energy patterns for boundary detection."""
        candidates = []
        
        if energy is None or len(energy) == 0:
            return candidates
        
        # Find significant energy drops
        threshold = np.mean(energy) * 0.3  # 30% of mean energy
        
        # Detect silence regions
        silence_regions = []
        in_silence = False
        silence_start = 0
        
        for i, e in enumerate(energy):
            if e < threshold:
                if not in_silence:
                    in_silence = True
                    silence_start = i
            else:
                if in_silence:
                    in_silence = False
                    silence_duration = (i - silence_start) * self.hop_length / self.sample_rate * 1000
                    
                    # Check if silence is long enough for boundary
                    if silence_duration >= self.PAUSE_THRESHOLDS['clause']:
                        confidence = min(0.9, silence_duration / 1000)
                        time_position = silence_start * self.hop_length / self.sample_rate
                        position = self._time_to_text_position(time_position, text)
                        
                        boundary_type = (BoundaryType.PAUSE if silence_duration >= self.PAUSE_THRESHOLDS['sentence']
                                       else BoundaryType.PROSODIC)
                        
                        candidate = BoundaryCandidate(
                            position=position,
                            word_index=-1,
                            confidence=confidence,
                            boundary_type=boundary_type,
                            reason=f"Energy drop (silence {silence_duration:.0f}ms)"
                        )
                        candidates.append(candidate)
        
        return candidates
    
    def _detect_pause_boundaries(self, 
                                word_timings: List[Dict], 
                                text: str) -> List[BoundaryCandidate]:
        """Detect boundaries based on pause durations between words."""
        candidates = []
        
        if len(word_timings) < 2:
            return candidates
        
        for i in range(1, len(word_timings)):
            prev_word = word_timings[i-1]
            curr_word = word_timings[i]
            
            # Handle both dict and object types for word timings
            if hasattr(curr_word, 'start'):
                # Word is an object with attributes
                curr_start = getattr(curr_word, 'start', 0)
                prev_end = getattr(prev_word, 'end', 0)
            else:
                # Word is a dictionary
                curr_start = curr_word.get('start', 0)
                prev_end = prev_word.get('end', 0)
            
            # Calculate pause duration
            pause_duration = (curr_start - prev_end) * 1000
            
            # Check against thresholds
            if pause_duration >= self.PAUSE_THRESHOLDS['sentence']:
                # Strong boundary indicator
                position = self._word_timing_to_position(i-1, text, word_timings)
                
                candidate = BoundaryCandidate(
                    position=position,
                    word_index=i-1,
                    confidence=min(0.95, pause_duration / 1000),
                    boundary_type=BoundaryType.PAUSE,
                    reason=f"Long pause ({pause_duration:.0f}ms)"
                )
                candidates.append(candidate)
                
            elif pause_duration >= self.PAUSE_THRESHOLDS['clause']:
                # Potential clause boundary
                position = self._word_timing_to_position(i-1, text, word_timings)
                
                candidate = BoundaryCandidate(
                    position=position,
                    word_index=i-1,
                    confidence=min(0.7, pause_duration / 500),
                    boundary_type=BoundaryType.PAUSE,
                    reason=f"Medium pause ({pause_duration:.0f}ms)"
                )
                candidates.append(candidate)
        
        return candidates
    
    def _align_prosodic_with_words(self,
                                  features: Dict[str, np.ndarray],
                                  word_timings: List[Dict],
                                  text: str) -> List[BoundaryCandidate]:
        """Align prosodic features with word boundaries."""
        candidates = []
        
        for i, word_timing in enumerate(word_timings):
            # Handle both dict and object types for word timings
            if hasattr(word_timing, 'end'):
                # Word is an object with attributes
                word_end_time = getattr(word_timing, 'end', None)
                if word_end_time is None:
                    continue
            else:
                # Word is a dictionary
                if 'end' not in word_timing:
                    continue
                word_end_time = word_timing['end']
            
            # Get prosodic features at word boundary
            frame_index = int(word_end_time * self.sample_rate / self.hop_length)
            
            if frame_index < len(features.get('pitch', [])):
                # Extract local prosodic features
                prosodic_features = self._extract_local_features(
                    features, frame_index
                )
                
                # Evaluate boundary likelihood
                boundary_score = self._evaluate_prosodic_boundary(prosodic_features)
                
                if boundary_score > self.min_confidence:
                    position = self._word_timing_to_position(i, text, word_timings)
                    
                    candidate = BoundaryCandidate(
                        position=position,
                        word_index=i,
                        confidence=boundary_score,
                        boundary_type=BoundaryType.PROSODIC,
                        features=prosodic_features,
                        reason="Combined prosodic indicators"
                    )
                    candidates.append(candidate)
        
        return candidates
    
    def _extract_local_features(self,
                               features: Dict[str, np.ndarray],
                               frame_index: int,
                               window: int = 5) -> ProsodicFeatures:
        """Extract local prosodic features around a frame."""
        start_idx = max(0, frame_index - window)
        end_idx = min(len(features.get('pitch', [])), frame_index + window)
        
        # Get local pitch
        pitch_window = features.get('pitch', np.array([]))[start_idx:end_idx]
        valid_pitch = pitch_window[~np.isnan(pitch_window)]
        
        pitch_mean = np.mean(valid_pitch) if len(valid_pitch) > 0 else 0
        pitch_slope = 0
        if len(valid_pitch) > 1:
            pitch_slope = np.polyfit(range(len(valid_pitch)), valid_pitch, 1)[0]
        
        # Get local energy
        energy_window = features.get('energy', np.array([]))[start_idx:end_idx]
        energy_mean = np.mean(energy_window) if len(energy_window) > 0 else 0
        energy_slope = 0
        if len(energy_window) > 1:
            energy_slope = np.polyfit(range(len(energy_window)), energy_window, 1)[0]
        
        # Duration in ms
        duration_ms = window * 2 * self.hop_length / self.sample_rate * 1000
        
        return ProsodicFeatures(
            pitch_mean=pitch_mean,
            pitch_slope=pitch_slope,
            energy_mean=energy_mean,
            energy_slope=energy_slope,
            duration_ms=duration_ms,
            pause_before_ms=0,  # Would need additional calculation
            pause_after_ms=0,   # Would need additional calculation
            spectral_tilt=0     # Would need additional calculation
        )
    
    def _evaluate_prosodic_boundary(self, features: ProsodicFeatures) -> float:
        """Evaluate likelihood of boundary based on prosodic features."""
        score = 0.0
        weights = {
            'pitch_fall': 0.3,
            'pitch_rise': 0.3,
            'energy_drop': 0.2,
            'duration': 0.2
        }
        
        # Check for pitch fall (statement ending)
        if features.pitch_slope < -2:
            score += weights['pitch_fall'] * min(1.0, abs(features.pitch_slope) / 10)
        
        # Check for pitch rise (question ending)
        elif features.pitch_slope > 2:
            score += weights['pitch_rise'] * min(1.0, features.pitch_slope / 10)
        
        # Check for energy drop
        if features.energy_slope < -0.01:
            score += weights['energy_drop'] * min(1.0, abs(features.energy_slope) / 0.05)
        
        # Check duration (longer segments more likely to be boundaries)
        if features.duration_ms > 100:
            score += weights['duration'] * min(1.0, features.duration_ms / 500)
        
        return score
    
    def _combine_candidates(self, 
                          candidates: List[BoundaryCandidate], 
                          text: str) -> List[BoundaryCandidate]:
        """Combine and rank boundary candidates."""
        if not candidates:
            return []
        
        # Group candidates by position (within 3 characters)
        grouped = {}
        for candidate in candidates:
            found_group = False
            for pos in grouped:
                if abs(candidate.position - pos) <= 3:
                    grouped[pos].append(candidate)
                    found_group = True
                    break
            
            if not found_group:
                grouped[candidate.position] = [candidate]
        
        # Combine grouped candidates
        combined = []
        for position, group in grouped.items():
            if len(group) == 1:
                combined.append(group[0])
            else:
                # Multiple indicators at same position - increase confidence
                max_confidence = max(c.confidence for c in group)
                boost = min(0.2, len(group) * 0.05)  # Boost for multiple indicators
                
                # Create combined candidate
                combined_candidate = BoundaryCandidate(
                    position=position,
                    word_index=group[0].word_index,
                    confidence=min(1.0, max_confidence + boost),
                    boundary_type=BoundaryType.COMBINED,
                    reason=f"Multiple indicators ({len(group)} signals)"
                )
                combined.append(combined_candidate)
        
        # Sort by confidence
        combined.sort(key=lambda c: c.confidence, reverse=True)
        
        return combined
    
    def _time_to_text_position(self, time_seconds: float, text: str) -> int:
        """Convert time position to approximate text position."""
        # Simple estimation - would be more accurate with word timings
        words = text.split()
        estimated_word_index = int(time_seconds * 2.5)  # Assume ~2.5 words/second
        
        if estimated_word_index >= len(words):
            return len(text)
        
        # Find character position of word
        position = 0
        for i, word in enumerate(words):
            if i == estimated_word_index:
                break
            position += len(word) + 1  # +1 for space
        
        return position
    
    def _word_timing_to_position(self, 
                                word_index: int, 
                                text: str, 
                                word_timings: List[Dict]) -> int:
        """Convert word index to text position."""
        words = text.split()
        
        if word_index >= len(words):
            return len(text)
        
        position = 0
        for i in range(word_index + 1):
            position += len(words[i]) + 1
        
        return position - 1  # Remove last space