"""Prometheus metrics collector."""

from prometheus_client import (
    CollectorRegistry, Counter, Histogram, Gauge, Info
)
from typing import Dict, Any


class MetricsCollector:
    """Collects and exposes metrics for Prometheus."""
    
    def __init__(self):
        """Initialize metrics collector."""
        # Create custom registry
        self.registry = CollectorRegistry()
        
        # Call metrics
        self.active_calls = Gauge(
            'aivoice_active_calls',
            'Number of active calls',
            registry=self.registry
        )
        
        self.total_calls = Counter(
            'aivoice_total_calls',
            'Total number of calls made',
            ['status'],  # success, failed
            registry=self.registry
        )
        
        # Latency metrics (in seconds for Prometheus convention)
        self.round_trip_latency = Histogram(
            'aivoice_round_trip_latency_seconds',
            'Round-trip latency from user speech to bot response',
            buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 2.0, 5.0),
            registry=self.registry
        )
        
        self.stt_latency = Histogram(
            'aivoice_stt_latency_seconds',
            'Speech-to-text processing latency',
            buckets=(0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 1.0),
            registry=self.registry
        )
        
        self.llm_latency = Histogram(
            'aivoice_llm_latency_seconds',
            'Language model inference latency',
            buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 2.0),
            registry=self.registry
        )
        
        self.tts_latency = Histogram(
            'aivoice_tts_latency_seconds',
            'Text-to-speech synthesis latency',
            buckets=(0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 1.0),
            registry=self.registry
        )
        
        # Barge-in metrics
        self.barge_in_counter = Counter(
            'aivoice_barge_in_total',
            'Total number of barge-in events',
            registry=self.registry
        )
        
        self.barge_in_response_time = Histogram(
            'aivoice_barge_in_response_seconds',
            'Time taken to stop TTS after barge-in detection',
            buckets=(0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5),
            registry=self.registry
        )
        
        # GPU metrics
        self.gpu_utilization = Gauge(
            'aivoice_gpu_utilization_percent',
            'GPU memory utilization percentage',
            ['gpu_id'],
            registry=self.registry
        )
        
        # Audio quality metrics
        self.audio_interruptions = Counter(
            'aivoice_audio_interruptions_total',
            'Total number of audio interruptions/drops',
            registry=self.registry
        )
        
        # Jitter buffer metrics
        self.jitter_buffer_size = Gauge(
            'aivoice_jitter_buffer_size',
            'Current jitter buffer size in packets',
            ['direction'],  # inbound, outbound
            registry=self.registry
        )
        
        self.jitter_buffer_underruns = Counter(
            'aivoice_jitter_buffer_underruns_total',
            'Total number of jitter buffer underruns',
            ['direction'],
            registry=self.registry
        )
        
        self.jitter_buffer_overruns = Counter(
            'aivoice_jitter_buffer_overruns_total',
            'Total number of jitter buffer overruns',
            ['direction'],
            registry=self.registry
        )
        
        self.jitter_buffer_packets_dropped = Counter(
            'aivoice_jitter_buffer_packets_dropped_total',
            'Total number of packets dropped by jitter buffer',
            ['direction'],
            registry=self.registry
        )
        
        self.network_jitter = Histogram(
            'aivoice_network_jitter_seconds',
            'Network jitter measurements',
            buckets=(0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5),
            registry=self.registry
        )
        
        self.jitter_buffer_adaptation = Counter(
            'aivoice_jitter_buffer_adaptations_total',
            'Total number of jitter buffer size adaptations',
            ['direction'],
            registry=self.registry
        )
        
        # Service health
        self.service_up = Gauge(
            'aivoice_service_up',
            'Service availability (1=up, 0=down)',
            ['service'],  # stt, llm, tts, sip
            registry=self.registry
        )
        
        # Policy violations
        self.policy_violations = Counter(
            'aivoice_policy_violations_total',
            'Total number of policy violations detected',
            ['type', 'severity'],  # type: pii_keyword, fear_phrase, etc.
            registry=self.registry
        )
        
        # System info
        self.system_info = Info(
            'aivoice_system',
            'System information',
            registry=self.registry
        )
        
        # Set initial system info
        self.system_info.info({
            'version': '0.1.0',
            'python_version': '3.11',
            'torch_version': '2.1.2',
            'cuda_available': 'true'
        })
    
    def record_call_started(self):
        """Record a new call started."""
        self.active_calls.inc()
    
    def record_call_ended(self, success: bool = True):
        """Record a call ended."""
        self.active_calls.dec()
        self.total_calls.labels(status='success' if success else 'failed').inc()
    
    def record_latency(self, 
                      latency_type: str,
                      value_seconds: float):
        """Record latency measurement."""
        if latency_type == 'stt':
            self.stt_latency.observe(value_seconds)
        elif latency_type == 'llm':
            self.llm_latency.observe(value_seconds)
        elif latency_type == 'tts':
            self.tts_latency.observe(value_seconds)
        elif latency_type == 'round_trip':
            self.round_trip_latency.observe(value_seconds)
    
    def record_barge_in(self, response_time_seconds: float):
        """Record a barge-in event."""
        self.barge_in_counter.inc()
        self.barge_in_response_time.observe(response_time_seconds)
    
    def set_gpu_utilization(self, gpu_id: int, utilization_percent: float):
        """Set GPU utilization metric."""
        self.gpu_utilization.labels(gpu_id=str(gpu_id)).set(utilization_percent)
    
    def set_service_health(self, service: str, is_up: bool):
        """Set service health status."""
        self.service_up.labels(service=service).set(1 if is_up else 0)
    
    def record_policy_violation(self, violation_type: str, severity: str):
        """Record a policy violation."""
        self.policy_violations.labels(
            type=violation_type,
            severity=severity
        ).inc()
    
    def record_audio_interruption(self):
        """Record an audio interruption."""
        self.audio_interruptions.inc() 