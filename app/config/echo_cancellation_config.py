"""Configuration for Echo Cancellation in Telephony Systems."""

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class FilterAlgorithm(Enum):
    """Available adaptive filter algorithms."""
    NLMS = "nlms"  # Normalized Least Mean Squares
    RLS = "rls"    # Recursive Least Squares
    FAST_NLMS = "fast_nlms"  # Fast NLMS with variable step size


class EchoScenario(Enum):
    """Common telephony echo scenarios."""
    MOBILE_SPEAKERPHONE = "mobile_speakerphone"  # High acoustic echo
    LANDLINE = "landline"  # Network echo dominant
    VOIP_HEADSET = "voip_headset"  # Minimal echo
    CONFERENCE_ROOM = "conference_room"  # Complex acoustic environment
    PSTN_GATEWAY = "pstn_gateway"  # Network echo from PSTN
    CUSTOM = "custom"  # User-defined settings


@dataclass
class EchoCancellationConfig:
    """Configuration for echo cancellation system."""
    
    # Basic settings
    enabled: bool = True
    scenario: EchoScenario = EchoScenario.MOBILE_SPEAKERPHONE
    sample_rate: int = 16000  # Hz (8000, 16000, or 48000 for telephony)
    
    # Adaptive filter configuration
    filter_algorithm: FilterAlgorithm = FilterAlgorithm.FAST_NLMS
    filter_length_ms: int = 32  # milliseconds (128-512ms typical)
    nlms_step_size: float = 0.5  # μ parameter (0-2)
    nlms_regularization: float = 1e-8  # Prevent division by zero
    rls_forgetting_factor: float = 0.999  # λ parameter for RLS
    
    # Double-talk detection
    enable_double_talk_detection: bool = True
    correlation_threshold: float = 0.5  # For correlation-based detection
    geigel_threshold: float = 2.0  # Energy ratio threshold
    double_talk_recovery_ms: float = 500.0  # Recovery time after double-talk
    
    # Non-linear processing
    enable_nlp: bool = True
    nlp_suppression_factor: float = 0.5  # Aggressiveness (0-1)
    center_clip_threshold: float = 0.01  # Threshold for center clipping
    spectral_floor_factor: float = 0.1  # Minimum spectral magnitude
    
    # Comfort noise generation
    enable_comfort_noise: bool = True
    comfort_noise_level_db: float = -45.0  # Target noise level
    match_far_end_spectrum: bool = True  # Match far-end noise characteristics
    
    # Performance tuning
    frame_size_ms: int = 10  # Processing frame size
    overlap_factor: float = 0.5  # Frame overlap for processing
    max_filter_adaptation_rate: float = 1.0  # Maximum adaptation speed
    min_filter_adaptation_rate: float = 0.01  # Minimum adaptation speed
    
    # Echo path characteristics
    expected_echo_delay_ms: float = 0.0  # Known echo delay (0 = auto-detect)
    expected_echo_attenuation_db: float = -20.0  # Expected echo level
    
    # Performance targets
    target_erle_db: float = 20.0  # Target Echo Return Loss Enhancement
    min_acceptable_erle_db: float = 15.0  # Minimum acceptable ERLE
    max_convergence_time_ms: float = 2000.0  # Maximum time to converge
    max_processing_latency_ms: float = 5.0  # Maximum processing delay
    
    # Monitoring and logging
    enable_metrics: bool = True
    metrics_interval_ms: int = 100  # Metrics update interval
    log_performance: bool = True
    log_convergence: bool = True
    save_filter_coefficients: bool = False
    
    @classmethod
    def from_scenario(cls, scenario: EchoScenario) -> "EchoCancellationConfig":
        """Create configuration from predefined scenario."""
        config = cls(scenario=scenario)
        
        if scenario == EchoScenario.MOBILE_SPEAKERPHONE:
            # High acoustic echo, moderate network echo
            config.filter_length_ms = 48  # Longer filter for room acoustics
            config.nlms_step_size = 0.7  # Faster adaptation
            config.nlp_suppression_factor = 0.6  # More aggressive NLP
            config.comfort_noise_level_db = -40.0
            
        elif scenario == EchoScenario.LANDLINE:
            # Low acoustic echo, high network echo
            config.filter_length_ms = 64  # Longer for network delays
            config.nlms_step_size = 0.5
            config.nlp_suppression_factor = 0.4
            config.comfort_noise_level_db = -45.0
            
        elif scenario == EchoScenario.VOIP_HEADSET:
            # Minimal echo, optimize for low latency
            config.filter_length_ms = 16  # Short filter
            config.nlms_step_size = 0.3  # Conservative adaptation
            config.nlp_suppression_factor = 0.2  # Light NLP
            config.enable_comfort_noise = False  # Not needed
            
        elif scenario == EchoScenario.CONFERENCE_ROOM:
            # Complex acoustics, multiple speakers
            config.filter_length_ms = 64  # Long filter for room
            config.filter_algorithm = FilterAlgorithm.RLS  # Better for complex paths
            config.nlms_step_size = 0.8
            config.nlp_suppression_factor = 0.7  # Aggressive NLP
            config.double_talk_recovery_ms = 750.0  # Longer recovery
            config.comfort_noise_level_db = -38.0
            
        elif scenario == EchoScenario.PSTN_GATEWAY:
            # Pure network echo from PSTN
            config.filter_length_ms = 128  # Very long for network delays
            config.nlms_step_size = 0.4
            config.nlp_suppression_factor = 0.3
            config.enable_double_talk_detection = True
            config.comfort_noise_level_db = -48.0
        
        return config
    
    def validate(self) -> bool:
        """Validate configuration parameters."""
        errors = []
        
        # Sample rate validation
        if self.sample_rate not in [8000, 16000, 48000]:
            errors.append(f"Invalid sample rate: {self.sample_rate}Hz. "
                        "Must be 8000, 16000, or 48000 for telephony")
        
        # Filter length validation
        if not 8 <= self.filter_length_ms <= 512:
            errors.append(f"Filter length {self.filter_length_ms}ms out of range [8, 512]")
        
        # NLMS step size validation
        if not 0 < self.nlms_step_size <= 2:
            errors.append(f"NLMS step size {self.nlms_step_size} out of range (0, 2]")
        
        # RLS forgetting factor validation
        if not 0.9 <= self.rls_forgetting_factor < 1:
            errors.append(f"RLS forgetting factor {self.rls_forgetting_factor} "
                        "out of range [0.9, 1)")
        
        # Suppression factor validation
        if not 0 <= self.nlp_suppression_factor <= 1:
            errors.append(f"NLP suppression factor {self.nlp_suppression_factor} "
                        "out of range [0, 1]")
        
        # Frame size validation
        if not 5 <= self.frame_size_ms <= 30:
            errors.append(f"Frame size {self.frame_size_ms}ms out of range [5, 30]")
        
        if errors:
            for error in errors:
                print(f"Configuration error: {error}")
            return False
        
        return True
    
    def to_dict(self) -> dict:
        """Convert configuration to dictionary."""
        return {
            'enabled': self.enabled,
            'scenario': self.scenario.value,
            'sample_rate': self.sample_rate,
            'filter_algorithm': self.filter_algorithm.value,
            'filter_length_ms': self.filter_length_ms,
            'nlms_step_size': self.nlms_step_size,
            'enable_double_talk_detection': self.enable_double_talk_detection,
            'enable_nlp': self.enable_nlp,
            'nlp_suppression_factor': self.nlp_suppression_factor,
            'enable_comfort_noise': self.enable_comfort_noise,
            'comfort_noise_level_db': self.comfort_noise_level_db,
            'target_erle_db': self.target_erle_db,
            'max_convergence_time_ms': self.max_convergence_time_ms,
            'max_processing_latency_ms': self.max_processing_latency_ms
        }


# Preset configurations for common use cases
PRESETS = {
    'mobile_speakerphone': EchoCancellationConfig.from_scenario(
        EchoScenario.MOBILE_SPEAKERPHONE
    ),
    'landline': EchoCancellationConfig.from_scenario(
        EchoScenario.LANDLINE
    ),
    'voip_headset': EchoCancellationConfig.from_scenario(
        EchoScenario.VOIP_HEADSET
    ),
    'conference_room': EchoCancellationConfig.from_scenario(
        EchoScenario.CONFERENCE_ROOM
    ),
    'pstn_gateway': EchoCancellationConfig.from_scenario(
        EchoScenario.PSTN_GATEWAY
    ),
    'high_quality': EchoCancellationConfig(
        filter_algorithm=FilterAlgorithm.RLS,
        filter_length_ms=64,
        nlp_suppression_factor=0.7,
        target_erle_db=25.0
    ),
    'low_latency': EchoCancellationConfig(
        filter_algorithm=FilterAlgorithm.FAST_NLMS,
        filter_length_ms=16,
        frame_size_ms=5,
        nlp_suppression_factor=0.3,
        max_processing_latency_ms=2.0
    )
}