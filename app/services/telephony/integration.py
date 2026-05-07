"""Telephony integration layer for SIP, PSTN, and VoIP systems."""

import asyncio
import time
from typing import Dict, Any, Optional, List, Callable, Union
from dataclasses import dataclass, field
from enum import Enum
import numpy as np
from loguru import logger
import struct
import audioop


class CodecType(Enum):
    """Supported telephony codecs."""
    PCMU = "G.711 µ-law"  # 8kHz, 64kbps - North America/Japan
    PCMA = "G.711 A-law"  # 8kHz, 64kbps - Europe
    G722 = "G.722"        # 16kHz, 64kbps - Wideband
    OPUS = "Opus"         # 8-48kHz, 6-510kbps - Modern VoIP
    LINEAR16 = "Linear PCM 16-bit"  # Raw PCM


@dataclass
class TelephonyConfig:
    """Configuration for telephony integration."""
    codec: CodecType = CodecType.OPUS
    sample_rate: int = 16000
    channels: int = 1
    packet_time_ms: int = 20  # ptime for RTP
    enable_dtmf: bool = True
    enable_comfort_noise: bool = True
    enable_echo_cancellation: bool = True
    enable_vad: bool = True  # Voice Activity Detection
    jitter_buffer_enabled: bool = True
    max_latency_ms: int = 150  # Maximum acceptable latency


@dataclass
class RTPPacket:
    """RTP packet structure for telephony."""
    version: int = 2
    padding: bool = False
    extension: bool = False
    csrc_count: int = 0
    marker: bool = False
    payload_type: int = 0
    sequence_number: int = 0
    timestamp: int = 0
    ssrc: int = 0
    payload: bytes = b''
    
    def to_bytes(self) -> bytes:
        """Convert RTP packet to bytes."""
        byte0 = (self.version << 6) | (self.padding << 5) | \
                (self.extension << 4) | self.csrc_count
        byte1 = (self.marker << 7) | self.payload_type
        
        header = struct.pack('!BBHII',
                            byte0, byte1,
                            self.sequence_number,
                            self.timestamp,
                            self.ssrc)
        return header + self.payload
    
    @classmethod
    def from_bytes(cls, data: bytes) -> 'RTPPacket':
        """Parse RTP packet from bytes."""
        if len(data) < 12:
            raise ValueError("RTP packet too short")
        
        byte0, byte1, seq, ts, ssrc = struct.unpack('!BBHII', data[:12])
        
        packet = cls()
        packet.version = (byte0 >> 6) & 0x3
        packet.padding = bool((byte0 >> 5) & 0x1)
        packet.extension = bool((byte0 >> 4) & 0x1)
        packet.csrc_count = byte0 & 0xF
        packet.marker = bool((byte1 >> 7) & 0x1)
        packet.payload_type = byte1 & 0x7F
        packet.sequence_number = seq
        packet.timestamp = ts
        packet.ssrc = ssrc
        packet.payload = data[12 + packet.csrc_count * 4:]
        
        return packet


class CodecProcessor:
    """Process audio for different telephony codecs."""
    
    def __init__(self, codec: CodecType, sample_rate: int = 16000):
        """
        Initialize codec processor.
        
        Args:
            codec: Codec type to use
            sample_rate: Audio sample rate
        """
        self.codec = codec
        self.sample_rate = sample_rate
        
        # Codec-specific parameters
        self.codec_params = {
            CodecType.PCMU: {'rate': 8000, 'bits': 8},
            CodecType.PCMA: {'rate': 8000, 'bits': 8},
            CodecType.G722: {'rate': 16000, 'bits': 16},
            CodecType.OPUS: {'rate': sample_rate, 'bits': 16},
            CodecType.LINEAR16: {'rate': sample_rate, 'bits': 16}
        }
        
        logger.info(f"CodecProcessor initialized for {codec.value} @ {sample_rate}Hz")
    
    def encode(self, audio: np.ndarray) -> bytes:
        """
        Encode audio to codec format.
        
        Args:
            audio: Audio samples as numpy array
            
        Returns:
            Encoded audio bytes
        """
        # Convert to int16 for processing
        if audio.dtype != np.int16:
            audio_int16 = (audio * 32767).astype(np.int16)
        else:
            audio_int16 = audio
        
        # Convert to bytes
        audio_bytes = audio_int16.tobytes()
        
        if self.codec == CodecType.PCMU:
            # G.711 µ-law encoding
            return audioop.lin2ulaw(audio_bytes, 2)
        elif self.codec == CodecType.PCMA:
            # G.711 A-law encoding
            return audioop.lin2alaw(audio_bytes, 2)
        elif self.codec == CodecType.G722:
            # G.722 encoding (simplified - would need proper codec)
            # Resample to 16kHz if needed
            if self.sample_rate != 16000:
                audio_bytes = audioop.ratecv(audio_bytes, 2, 1, 
                                            self.sample_rate, 16000, None)[0]
            return audio_bytes
        elif self.codec == CodecType.OPUS:
            # Opus encoding (simplified - would need opus library)
            return audio_bytes
        else:
            # Linear PCM
            return audio_bytes
    
    def decode(self, data: bytes) -> np.ndarray:
        """
        Decode audio from codec format.
        
        Args:
            data: Encoded audio bytes
            
        Returns:
            Audio samples as numpy array
        """
        if self.codec == CodecType.PCMU:
            # G.711 µ-law decoding
            pcm_data = audioop.ulaw2lin(data, 2)
            return np.frombuffer(pcm_data, dtype=np.int16).astype(np.float32) / 32767
        elif self.codec == CodecType.PCMA:
            # G.711 A-law decoding
            pcm_data = audioop.alaw2lin(data, 2)
            return np.frombuffer(pcm_data, dtype=np.int16).astype(np.float32) / 32767
        elif self.codec == CodecType.G722:
            # G.722 decoding (simplified)
            return np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32767
        elif self.codec == CodecType.OPUS:
            # Opus decoding (simplified)
            return np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32767
        else:
            # Linear PCM
            return np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32767


class TelephonyIntegration:
    """
    Main telephony integration layer for SIP/PSTN/VoIP.
    Bridges the audio streaming system with telephony networks.
    """
    
    def __init__(self, 
                 config: TelephonyConfig,
                 audio_manager: 'TelephonyAudioStreamManager'):
        """
        Initialize telephony integration.
        
        Args:
            config: Telephony configuration
            audio_manager: Audio stream manager instance
        """
        self.config = config
        self.audio_manager = audio_manager
        
        # Codec processor
        self.codec = CodecProcessor(config.codec, config.sample_rate)
        
        # RTP session state
        self.rtp_sequence = 0
        self.rtp_timestamp = 0
        self.rtp_ssrc = self._generate_ssrc()
        
        # DTMF detection
        self.dtmf_detector = DTMFDetector() if config.enable_dtmf else None
        
        # Echo cancellation
        self.echo_canceller = EchoCanceller() if config.enable_echo_cancellation else None
        
        # Voice Activity Detection
        self.vad = VoiceActivityDetector() if config.enable_vad else None
        
        # Comfort noise generator
        self.cng = ComfortNoiseGenerator() if config.enable_comfort_noise else None
        
        # Statistics
        self.stats = {
            'packets_sent': 0,
            'packets_received': 0,
            'bytes_sent': 0,
            'bytes_received': 0,
            'dtmf_events': [],
            'vad_speech_ratio': 0.0
        }
        
        logger.info(f"TelephonyIntegration initialized with codec {config.codec.value}")
    
    def _generate_ssrc(self) -> int:
        """Generate random SSRC for RTP session."""
        import random
        return random.randint(0, 2**32 - 1)
    
    async def process_incoming_rtp(self, rtp_data: bytes) -> Optional[np.ndarray]:
        """
        Process incoming RTP packet from telephony network.
        
        Args:
            rtp_data: Raw RTP packet data
            
        Returns:
            Decoded audio samples or None
        """
        try:
            # Parse RTP packet
            packet = RTPPacket.from_bytes(rtp_data)
            
            # Update statistics
            self.stats['packets_received'] += 1
            self.stats['bytes_received'] += len(rtp_data)
            
            # Decode audio payload
            audio = self.codec.decode(packet.payload)
            
            # Apply echo cancellation if enabled
            if self.echo_canceller:
                audio = self.echo_canceller.process(audio)
            
            # Detect DTMF if enabled
            if self.dtmf_detector:
                dtmf = self.dtmf_detector.detect(audio)
                if dtmf:
                    self.stats['dtmf_events'].append({
                        'digit': dtmf,
                        'timestamp': time.time()
                    })
                    logger.info(f"DTMF detected: {dtmf}")
            
            # Voice Activity Detection
            if self.vad:
                is_speech = self.vad.is_speech(audio)
                self.vad.update_statistics()
                
                if not is_speech and self.cng:
                    # Generate comfort noise for silence
                    audio = self.cng.generate(len(audio))
            
            # Add to audio manager with telephony buffer
            from .telephony_audio_stream_manager import TelephonyAudioBuffer
            
            buffer = TelephonyAudioBuffer(
                audio_data=audio,
                sample_rate=self.config.sample_rate,
                chunk_id=f"rtp_{packet.sequence_number}",
                timestamp=time.time(),
                duration_ms=len(audio) / self.config.sample_rate * 1000,
                sequence_number=packet.sequence_number,
                is_complete=True
            )
            
            # Queue for playback
            await self.audio_manager.queue_audio_chunk(audio, priority=5)
            
            return audio
            
        except Exception as e:
            logger.error(f"Error processing RTP packet: {e}")
            return None
    
    def create_outgoing_rtp(self, audio: np.ndarray) -> bytes:
        """
        Create RTP packet for outgoing audio.
        
        Args:
            audio: Audio samples to send
            
        Returns:
            RTP packet bytes
        """
        # Apply VAD if enabled
        if self.vad and not self.vad.is_speech(audio):
            # Don't send silence packets to save bandwidth
            return b''
        
        # Encode audio
        payload = self.codec.encode(audio)
        
        # Create RTP packet
        packet = RTPPacket()
        packet.payload_type = self._get_payload_type()
        packet.sequence_number = self.rtp_sequence
        packet.timestamp = self.rtp_timestamp
        packet.ssrc = self.rtp_ssrc
        packet.payload = payload
        
        # Update sequence and timestamp
        self.rtp_sequence = (self.rtp_sequence + 1) & 0xFFFF
        self.rtp_timestamp += len(audio)
        
        # Update statistics
        self.stats['packets_sent'] += 1
        self.stats['bytes_sent'] += len(payload) + 12
        
        return packet.to_bytes()
    
    def _get_payload_type(self) -> int:
        """Get RTP payload type for codec."""
        payload_types = {
            CodecType.PCMU: 0,
            CodecType.PCMA: 8,
            CodecType.G722: 9,
            CodecType.OPUS: 111,
            CodecType.LINEAR16: 97
        }
        return payload_types.get(self.config.codec, 0)
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get telephony statistics."""
        stats = self.stats.copy()
        
        # Add VAD statistics
        if self.vad:
            stats['vad_speech_ratio'] = self.vad.get_speech_ratio()
        
        # Add audio manager metrics
        stats['audio_metrics'] = self.audio_manager.get_performance_metrics()
        
        return stats


class DTMFDetector:
    """Detect DTMF tones in audio stream."""
    
    def __init__(self):
        """Initialize DTMF detector."""
        # DTMF frequencies
        self.row_freqs = [697, 770, 852, 941]
        self.col_freqs = [1209, 1336, 1477, 1633]
        
        # DTMF digit mapping
        self.digit_map = {
            (697, 1209): '1', (697, 1336): '2', (697, 1477): '3', (697, 1633): 'A',
            (770, 1209): '4', (770, 1336): '5', (770, 1477): '6', (770, 1633): 'B',
            (852, 1209): '7', (852, 1336): '8', (852, 1477): '9', (852, 1633): 'C',
            (941, 1209): '*', (941, 1336): '0', (941, 1477): '#', (941, 1633): 'D'
        }
        
        self.last_digit = None
        self.detection_threshold = 0.1
    
    def detect(self, audio: np.ndarray, sample_rate: int = 16000) -> Optional[str]:
        """
        Detect DTMF digit in audio.
        
        Args:
            audio: Audio samples
            sample_rate: Sample rate
            
        Returns:
            Detected DTMF digit or None
        """
        # Simple energy-based detection (simplified)
        # In production, use Goertzel algorithm or FFT
        
        # Calculate FFT
        fft = np.fft.fft(audio)
        freqs = np.fft.fftfreq(len(audio), 1/sample_rate)
        magnitude = np.abs(fft)
        
        # Find peak frequencies
        detected_row = None
        detected_col = None
        
        for freq in self.row_freqs:
            idx = np.argmin(np.abs(freqs - freq))
            if magnitude[idx] > self.detection_threshold * np.max(magnitude):
                detected_row = freq
                break
        
        for freq in self.col_freqs:
            idx = np.argmin(np.abs(freqs - freq))
            if magnitude[idx] > self.detection_threshold * np.max(magnitude):
                detected_col = freq
                break
        
        # Map to digit
        if detected_row and detected_col:
            digit = self.digit_map.get((detected_row, detected_col))
            if digit and digit != self.last_digit:
                self.last_digit = digit
                return digit
        else:
            self.last_digit = None
        
        return None


class EchoCanceller:
    """Simple echo cancellation for telephony."""
    
    def __init__(self, filter_length: int = 256):
        """Initialize echo canceller."""
        self.filter_length = filter_length
        self.adaptive_filter = np.zeros(filter_length)
        self.reference_buffer = np.zeros(filter_length)
        self.step_size = 0.01
    
    def process(self, audio: np.ndarray) -> np.ndarray:
        """
        Apply echo cancellation.
        
        Args:
            audio: Input audio
            
        Returns:
            Processed audio with reduced echo
        """
        # Simplified NLMS adaptive filter
        output = np.zeros_like(audio)
        
        for i in range(len(audio)):
            # Estimate echo
            if i >= self.filter_length:
                reference = audio[i-self.filter_length:i]
                echo_estimate = np.dot(self.adaptive_filter, reference)
                
                # Subtract echo
                output[i] = audio[i] - echo_estimate
                
                # Update filter (NLMS)
                error = output[i]
                norm = np.dot(reference, reference) + 0.001
                self.adaptive_filter += self.step_size * error * reference / norm
            else:
                output[i] = audio[i]
        
        return output


class VoiceActivityDetector:
    """Detect speech in audio stream."""
    
    def __init__(self, threshold: float = 0.02):
        """Initialize VAD."""
        self.threshold = threshold
        self.speech_frames = 0
        self.total_frames = 0
        self.hangover_count = 0
        self.hangover_max = 10
    
    def is_speech(self, audio: np.ndarray) -> bool:
        """
        Detect if audio contains speech.
        
        Args:
            audio: Audio samples
            
        Returns:
            True if speech detected
        """
        # Simple energy-based VAD
        energy = np.mean(np.abs(audio))
        
        is_speech = energy > self.threshold
        
        # Apply hangover to avoid choppy detection
        if is_speech:
            self.hangover_count = self.hangover_max
            return True
        elif self.hangover_count > 0:
            self.hangover_count -= 1
            return True
        
        return False
    
    def update_statistics(self):
        """Update VAD statistics."""
        self.total_frames += 1
        if self.hangover_count > 0:
            self.speech_frames += 1
    
    def get_speech_ratio(self) -> float:
        """Get ratio of speech to total frames."""
        if self.total_frames == 0:
            return 0.0
        return self.speech_frames / self.total_frames


class ComfortNoiseGenerator:
    """Generate comfort noise for silence periods."""
    
    def __init__(self, noise_level: float = 0.001):
        """Initialize comfort noise generator."""
        self.noise_level = noise_level
    
    def generate(self, num_samples: int) -> np.ndarray:
        """
        Generate comfort noise.
        
        Args:
            num_samples: Number of samples to generate
            
        Returns:
            Comfort noise audio
        """
        # Pink noise generation (1/f noise)
        white = np.random.normal(0, self.noise_level, num_samples)
        
        # Apply simple low-pass filter for pink noise
        pink = np.zeros_like(white)
        pink[0] = white[0]
        
        for i in range(1, len(white)):
            pink[i] = 0.99 * pink[i-1] + white[i]
        
        return pink.astype(np.float32)