"""Audio mixing service for adding background noise to TTS outputs."""
import os
import random
import base64
import numpy as np
from typing import Dict, List, Optional, Tuple
import soundfile as sf
import librosa
import io
from pydub import AudioSegment
from pydub.effects import normalize
import json
from loguru import logger

class AudioMixingService:
    """Service for mixing background noise with TTS audio."""
    
    def __init__(self, noise_dir: str = None):
        self.noise_dir = noise_dir or os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 
            'data', 'noise'
        )
        self.noise_files = self._scan_noise_files()
        self.noise_cache = {}  # Cache loaded noise files
        self.click_pattern_cache = {}  # Cache for stitched click patterns
        logger.info(f"Found {len(self.noise_files)} noise files")
    
    def _scan_noise_files(self) -> List[Dict]:
        """Scan and catalog available noise files with metadata."""
        noise_files = []
        supported_formats = {'.wav', '.mp3', '.flac', '.ogg', '.m4a'}
        
        if not os.path.exists(self.noise_dir):
            logger.warning(f"Noise directory not found: {self.noise_dir}")
            return noise_files
        
        for filename in os.listdir(self.noise_dir):
            ext = os.path.splitext(filename)[1].lower()
            if ext in supported_formats:
                filepath = os.path.join(self.noise_dir, filename)
                try:
                    # Get audio metadata
                    info = sf.info(filepath)
                    noise_files.append({
                        'filename': filename,
                        'path': filepath,
                        'type': self._categorize_noise(filename),
                        'duration': info.duration,
                        'sample_rate': info.samplerate,
                        'channels': info.channels,
                        'format': ext[1:]
                    })
                except Exception as e:
                    logger.warning(f"Could not read metadata for {filename}: {e}")
        
        return noise_files
    
    def _categorize_noise(self, filename: str) -> str:
        """Enhanced categorization based on filename and content."""
        filename_lower = filename.lower()
        
        # More specific categorization
        if 'click' in filename_lower:
            return 'click'
        elif 'vibration' in filename_lower or 'vibrate' in filename_lower:
            return 'vibration'
        elif 'typing' in filename_lower:
            return 'typing'
        elif 'talking' in filename_lower or 'conversation' in filename_lower:
            return 'talking'
        elif 'office' in filename_lower:
            return 'office'
        elif 'chair' in filename_lower or 'furniture' in filename_lower:
            return 'furniture'
        elif 'room' in filename_lower or 'ambient' in filename_lower:
            return 'ambient'
        else:
            return 'other'
    
    def get_noise_types(self) -> List[str]:
        """Get available noise types."""
        types = set(nf['type'] for nf in self.noise_files)
        return sorted(list(types))
    
    def _standardize_audio(self, audio: AudioSegment, target_sample_rate: int = 44100) -> AudioSegment:
        """Standardize audio format for consistent processing."""
        # Convert to standard sample rate
        if audio.frame_rate != target_sample_rate:
            audio = audio.set_frame_rate(target_sample_rate)
        
        # Convert to stereo if mono
        if audio.channels == 1:
            audio = audio.set_channels(2)
        
        # Normalize audio levels
        audio = normalize(audio)
        
        return audio
    
    def _create_click_pattern(self, duration_ms: int, clicks_per_second: float = 2.0) -> AudioSegment:
        """Create a pattern of mouse clicks for the specified duration."""
        pattern_key = f"{duration_ms}_{clicks_per_second}"
        
        # Check cache
        if pattern_key in self.click_pattern_cache:
            return self.click_pattern_cache[pattern_key]
        
        # Get click files
        click_files = [nf for nf in self.noise_files if nf['type'] == 'click']
        if not click_files:
            logger.warning("No click files found")
            return AudioSegment.silent(duration=duration_ms)
        
        # Create empty audio of target duration
        pattern = AudioSegment.silent(duration=duration_ms)
        
        # Calculate click intervals
        interval_ms = int(1000 / clicks_per_second)
        
        # Add clicks at random intervals
        current_pos = 0
        while current_pos < duration_ms:
            # Random variation in interval (±30%)
            varied_interval = interval_ms + random.randint(-int(interval_ms * 0.3), int(interval_ms * 0.3))
            
            # Select random click
            click_file = random.choice(click_files)
            click_audio = self._load_noise_file(click_file['path'])
            
            if click_audio and current_pos + len(click_audio) < duration_ms:
                # Random volume variation (50-100% of original)
                volume_factor = random.uniform(0.5, 1.0)
                click_audio = click_audio + (20 * np.log10(volume_factor))
                
                # Overlay click at current position
                pattern = pattern.overlay(click_audio, position=current_pos)
            
            current_pos += varied_interval
        
        # Cache the pattern
        self.click_pattern_cache[pattern_key] = pattern
        return pattern
    
    def _load_noise_file(self, filepath: str) -> Optional[AudioSegment]:
        """Load and cache a noise file."""
        # Check cache
        if filepath in self.noise_cache:
            return self.noise_cache[filepath]
        
        try:
            ext = os.path.splitext(filepath)[1].lower()
            if ext == '.mp3':
                audio = AudioSegment.from_mp3(filepath)
            elif ext == '.wav':
                audio = AudioSegment.from_wav(filepath)
            elif ext == '.flac':
                audio = AudioSegment.from_flac(filepath)
            else:
                audio = AudioSegment.from_file(filepath)
            
            # Standardize audio
            audio = self._standardize_audio(audio)
            
            # Cache if not too large (< 10MB)
            if len(audio.raw_data) < 10 * 1024 * 1024:
                self.noise_cache[filepath] = audio
            
            return audio
        except Exception as e:
            logger.error(f"Error loading noise file {filepath}: {e}")
            return None
    
    def add_background_noise(self, audio_base64: str, noise_config: Dict) -> str:
        """
        Enhanced background noise addition with better mixing logic.
        
        Args:
            audio_base64: Base64 encoded audio (MP3)
            noise_config: Configuration for noise mixing
                - noise_type: Type of noise ('office', 'phone', 'quiet', 'busy', etc.)
                - noise_level: Volume level (0.0 to 1.0, default 0.1)
                - sporadic: Whether to add noise sporadically (default True)
                - sporadic_chance: Chance of noise in each segment (0.0 to 1.0, default 0.3)
                - mix_multiple: Whether to mix multiple noise types (default False)
        
        Returns:
            Base64 encoded audio with noise
        """
        try:
            # Decode input audio
            audio_data = base64.b64decode(audio_base64)
            
            # Load audio using pydub
            audio = AudioSegment.from_mp3(io.BytesIO(audio_data))
            audio = self._standardize_audio(audio)
            
            # Get noise configuration
            noise_type = noise_config.get('noise_type', 'random')
            noise_level = float(noise_config.get('noise_level', 0.1))
            sporadic = noise_config.get('sporadic', True)
            sporadic_chance = float(noise_config.get('sporadic_chance', 0.3))
            mix_multiple = noise_config.get('mix_multiple', False)
            
            logger.info(f"Adding noise: type={noise_type}, level={noise_level}, sporadic={sporadic}, chance={sporadic_chance}")
            
            # Apply noise based on profile
            if noise_type == 'office':
                mixed_audio = self._apply_office_noise(audio, noise_level, sporadic, sporadic_chance)
            elif noise_type == 'phone':
                mixed_audio = self._apply_phone_noise(audio, noise_level, sporadic, sporadic_chance)
            elif noise_type == 'quiet':
                mixed_audio = self._apply_quiet_noise(audio, noise_level)
            elif noise_type == 'busy':
                mixed_audio = self._apply_busy_noise(audio, noise_level, sporadic, sporadic_chance)
            else:
                # Default random noise
                mixed_audio = self._apply_random_noise(audio, noise_level, sporadic, sporadic_chance)
            
            # Export to MP3
            output_buffer = io.BytesIO()
            mixed_audio.export(output_buffer, format='mp3', bitrate='192k')
            output_buffer.seek(0)
            
            # Encode to base64
            return base64.b64encode(output_buffer.read()).decode('utf-8')
            
        except Exception as e:
            logger.error(f"Error adding background noise: {e}")
            # Return original audio on error
            return audio_base64
    
    def _apply_office_noise(self, audio: AudioSegment, noise_level: float, 
                           sporadic: bool, sporadic_chance: float) -> AudioSegment:
        """Apply office environment noise (typing, talking, ambient)."""
        mixed_audio = audio
        
        # Get relevant noise files
        office_files = [nf for nf in self.noise_files if nf['type'] in ['office', 'typing', 'talking', 'ambient']]
        
        if office_files:
            # Add continuous ambient office noise
            ambient_files = [nf for nf in office_files if nf['type'] in ['office', 'ambient'] and nf['duration'] > 5]
            if ambient_files:
                ambient_file = random.choice(ambient_files)
                ambient_noise = self._load_noise_file(ambient_file['path'])
                if ambient_noise:
                    # Lower volume for ambient
                    ambient_level = noise_level * 0.5
                    db_reduction = -20 + (ambient_level * 20)
                    ambient_noise = ambient_noise + db_reduction
                    mixed_audio = self._add_continuous_noise(mixed_audio, ambient_noise)
            
            # Add sporadic typing
            typing_files = [nf for nf in office_files if nf['type'] == 'typing']
            if typing_files and sporadic:
                typing_file = random.choice(typing_files)
                typing_noise = self._load_noise_file(typing_file['path'])
                if typing_noise:
                    db_reduction = -20 + (noise_level * 20)
                    typing_noise = typing_noise + db_reduction
                    mixed_audio = self._add_sporadic_noise(mixed_audio, typing_noise, sporadic_chance * 0.7)
        
        return mixed_audio
    
    def _apply_phone_noise(self, audio: AudioSegment, noise_level: float,
                          sporadic: bool, sporadic_chance: float) -> AudioSegment:
        """Apply phone call noise (clicks, vibrations)."""
        mixed_audio = audio
        
        # Add sporadic clicks throughout
        if sporadic:
            click_pattern = self._create_click_pattern(len(audio), clicks_per_second=0.5)
            db_reduction = -20 + (noise_level * 20)
            click_pattern = click_pattern + db_reduction
            mixed_audio = self._add_sporadic_noise(mixed_audio, click_pattern, sporadic_chance)
        
        # Add occasional vibration
        vibration_files = [nf for nf in self.noise_files if nf['type'] == 'vibration']
        if vibration_files and random.random() < 0.3:  # 30% chance of vibration
            vibration_file = random.choice(vibration_files)
            vibration_noise = self._load_noise_file(vibration_file['path'])
            if vibration_noise:
                # Place vibration at random position
                position = random.randint(0, max(0, len(audio) - len(vibration_noise)))
                db_reduction = -15 + (noise_level * 15)
                vibration_noise = vibration_noise + db_reduction
                mixed_audio = mixed_audio.overlay(vibration_noise, position=position)
        
        return mixed_audio
    
    def _apply_quiet_noise(self, audio: AudioSegment, noise_level: float) -> AudioSegment:
        """Apply minimal ambient noise."""
        mixed_audio = audio
        
        # Only add very quiet room tone
        ambient_files = [nf for nf in self.noise_files if nf['type'] == 'ambient' and 'room' in nf['filename'].lower()]
        if ambient_files:
            ambient_file = random.choice(ambient_files)
            ambient_noise = self._load_noise_file(ambient_file['path'])
            if ambient_noise:
                # Very low volume
                db_reduction = -30 + (noise_level * 10)
                ambient_noise = ambient_noise + db_reduction
                mixed_audio = self._add_continuous_noise(mixed_audio, ambient_noise)
        
        return mixed_audio
    
    def _apply_busy_noise(self, audio: AudioSegment, noise_level: float,
                         sporadic: bool, sporadic_chance: float) -> AudioSegment:
        """Apply multiple noise types for busy environment."""
        mixed_audio = audio
        
        # Mix multiple noise types
        noise_types = ['office', 'click', 'furniture', 'talking']
        selected_types = random.sample(noise_types, min(3, len(noise_types)))
        
        for noise_type in selected_types:
            type_files = [nf for nf in self.noise_files if nf['type'] == noise_type]
            if type_files:
                noise_file = random.choice(type_files)
                noise_audio = self._load_noise_file(noise_file['path'])
                if noise_audio:
                    # Vary the level for each type
                    type_level = noise_level * random.uniform(0.5, 1.0)
                    db_reduction = -20 + (type_level * 20)
                    noise_audio = noise_audio + db_reduction
                    
                    if sporadic and noise_type in ['click', 'furniture']:
                        mixed_audio = self._add_sporadic_noise(mixed_audio, noise_audio, sporadic_chance)
                    else:
                        mixed_audio = self._add_continuous_noise(mixed_audio, noise_audio)
        
        return mixed_audio
    
    def _apply_random_noise(self, audio: AudioSegment, noise_level: float,
                           sporadic: bool, sporadic_chance: float) -> AudioSegment:
        """Apply random noise selection."""
        if not self.noise_files:
            return audio
        
        # Select random noise file
        noise_file = random.choice(self.noise_files)
        noise_audio = self._load_noise_file(noise_file['path'])
        
        if noise_audio:
            db_reduction = -20 + (noise_level * 20)
            noise_audio = noise_audio + db_reduction
            
            if sporadic:
                return self._add_sporadic_noise(audio, noise_audio, sporadic_chance)
            else:
                return self._add_continuous_noise(audio, noise_audio)
        
        return audio
    
    def _add_sporadic_noise(self, audio: AudioSegment, noise: AudioSegment, 
                          chance: float) -> AudioSegment:
        """Add noise sporadically throughout the audio."""
        # Split audio into segments (500ms each)
        segment_length = 500  # milliseconds
        segments = []
        
        for i in range(0, len(audio), segment_length):
            segment = audio[i:i+segment_length]
            
            # Randomly decide whether to add noise to this segment
            if random.random() < chance:
                # Get corresponding noise segment
                noise_segment = noise[i % len(noise):i % len(noise) + len(segment)]
                
                # Ensure noise segment matches audio segment length
                if len(noise_segment) < len(segment):
                    # Loop noise if too short
                    noise_segment = noise_segment * (len(segment) // len(noise_segment) + 1)
                    noise_segment = noise_segment[:len(segment)]
                
                # Mix audio with noise
                segment = segment.overlay(noise_segment)
            
            segments.append(segment)
        
        # Combine all segments
        return sum(segments, AudioSegment.empty())
    
    def _add_continuous_noise(self, audio: AudioSegment, noise: AudioSegment) -> AudioSegment:
        """Add continuous background noise."""
        # Loop noise to match audio length
        if len(noise) < len(audio):
            loops_needed = len(audio) // len(noise) + 1
            noise = noise * loops_needed
        
        # Trim noise to match audio length
        noise = noise[:len(audio)]
        
        # Overlay noise on audio
        return audio.overlay(noise)
    
    def create_noise_profile(self, scenario: str) -> Dict:
        """
        Create enhanced noise profiles for specific scenarios.
        
        Scenarios:
        - 'office': Office environment with typing, talking
        - 'phone': Phone call with occasional clicks and vibrations
        - 'quiet': Minimal ambient noise
        - 'busy': Multiple noise types mixed
        """
        profiles = {
            'office': {
                'noise_type': 'office',
                'noise_level': 0.15,
                'sporadic': True,
                'sporadic_chance': 0.5,
                'mix_multiple': True,
                'description': 'Office environment with typing and background conversation'
            },
            'phone': {
                'noise_type': 'phone',
                'noise_level': 0.2,
                'sporadic': True,
                'sporadic_chance': 0.3,
                'mix_multiple': False,
                'description': 'Phone call with interface sounds and occasional vibrations'
            },
            'quiet': {
                'noise_type': 'quiet',
                'noise_level': 0.05,
                'sporadic': False,
                'sporadic_chance': 0,
                'mix_multiple': False,
                'description': 'Minimal ambient room tone'
            },
            'busy': {
                'noise_type': 'busy',
                'noise_level': 0.25,
                'sporadic': True,
                'sporadic_chance': 0.6,
                'mix_multiple': True,
                'description': 'Busy environment with multiple overlapping noise sources'
            }
        }
        
        return profiles.get(scenario, profiles['quiet'])