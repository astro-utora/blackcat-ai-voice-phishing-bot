"""Configuration settings for AI Voice Agent."""

from typing import Optional, List
from pydantic_settings import BaseSettings
from pydantic import Field, validator
import os
from pathlib import Path


class Settings(BaseSettings):
    """Application settings."""
    
    # Application
    app_name: str = "AI Voice Agent"
    app_version: str = "0.1.0"
    debug: bool = Field(default=False, env="DEBUG")
    
    # API Settings
    api_host: str = Field(default="0.0.0.0", env="API_HOST")
    api_port: int = Field(default=8000, env="API_PORT")
    
    # SIP/VoIP Settings
    sip_username: str = Field(default="", env="SIP_USERNAME")
    sip_password: str = Field(default="", env="SIP_PASSWORD")
    sip_domain: str = Field(default="", env="SIP_DOMAIN")
    sip_proxy: str = Field(default="", env="SIP_PROXY")
    sip_port: int = Field(default=5060, env="SIP_PORT")
    
    # Audio Settings
    sample_rate: int = Field(default=16000, env="SAMPLE_RATE")
    chunk_duration_ms: int = Field(default=30, env="CHUNK_DURATION_MS")  # 20-30ms chunks
    audio_channels: int = Field(default=1, env="AUDIO_CHANNELS")
    
    # Jitter Buffer Settings
    jitter_buffer_min_ms: int = Field(default=60, env="JITTER_BUFFER_MIN_MS")
    jitter_buffer_max_ms: int = Field(default=200, env="JITTER_BUFFER_MAX_MS") 
    jitter_buffer_target_ms: int = Field(default=100, env="JITTER_BUFFER_TARGET_MS")
    jitter_buffer_adaptation_threshold: float = Field(default=0.1, env="JITTER_BUFFER_ADAPTATION_THRESHOLD")
    jitter_buffer_max_late_packets: int = Field(default=3, env="JITTER_BUFFER_MAX_LATE_PACKETS")
    enable_jitter_buffer: bool = Field(default=True, env="ENABLE_JITTER_BUFFER")
    
    # Model Settings
    stt_model: str = Field(default="base", env="STT_MODEL")  # OpenAI Whisper model
    llm_model: str = Field(default="mistralai/Mistral-7B-Instruct-v0.2", env="LLM_MODEL")
    tts_model: str = Field(default="tts_models/multilingual/multi-dataset/xtts_v2", env="TTS_MODEL")
    
    # Service Providers
    stt_provider: str = Field(default="assemblyai", env="STT_PROVIDER")
    llm_provider: str = Field(default="persona", env="LLM_PROVIDER")
    tts_provider: str = Field(default="elevenlabs", env="TTS_PROVIDER")

    # AI API Keys
    assembly_api_key: str = Field(default="", env="ASSEMBLY_API_KEY")
    openai_api_key: str = Field(default="", env="OPENAI_API_KEY")
    elevenlabs_api_key: str = Field(default="", env="ELEVENLABS_API_KEY")
    
    # Fine-tuned Model Settings
    use_fine_tuned_llm: bool = Field(default=False, env="USE_FINE_TUNED_LLM")
    fine_tuned_llm_path: Optional[str] = Field(default=None, env="FINE_TUNED_LLM_PATH")
    
    # GPU Settings
    stt_gpu_id: int = Field(default=0, env="STT_GPU_ID")
    llm_gpu_id: int = Field(default=1, env="LLM_GPU_ID")
    tts_gpu_id: int = Field(default=0, env="TTS_GPU_ID")
    
    # Performance Settings
    max_latency_ms: int = Field(default=700, env="MAX_LATENCY_MS")
    barge_in_threshold_ms: int = Field(default=300, env="BARGE_IN_THRESHOLD_MS")
    vad_threshold_db: float = Field(default=-35.0, env="VAD_THRESHOLD_DB")
    
    # Data Paths
    data_dir: Path = Field(default=Path("data"), env="DATA_DIR")
    models_dir: Path = Field(default=Path("models"), env="MODELS_DIR")
    personas_file: str = Field(default="personas.yaml", env="PERSONAS_FILE")
    pretexts_file: str = Field(default="pretexts.yaml", env="PRETEXTS_FILE")
    phone_numbers_file: str = Field(default="phone_numbers.xlsx", env="PHONE_NUMBERS_FILE")
    spoof_numbers_file: str = Field(default="spoof_numbers.xlsx", env="SPOOF_NUMBERS_FILE")
    
    # Policy Guard Settings
    pii_keywords_file: str = Field(default="pii_keywords.txt", env="PII_KEYWORDS_FILE")
    fear_phrases_file: str = Field(default="fear_phrases.txt", env="FEAR_PHRASES_FILE")
    
    # Observability
    prometheus_port: int = Field(default=9090, env="PROMETHEUS_PORT")
    enable_metrics: bool = Field(default=True, env="ENABLE_METRICS")
    
    # Redis Settings (for state management)
    redis_url: str = Field(default="redis://localhost:6379", env="REDIS_URL")
    
    # Logging
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    log_file: Optional[str] = Field(default=None, env="LOG_FILE")
    
    # NAT/STUN/ICE Settings
    stun_server: str = Field(default="stun.l.google.com:19302", env="STUN_SERVER")
    enable_ice: bool = Field(default=True, env="ENABLE_ICE")
    enable_turn: bool = Field(default=False, env="ENABLE_TURN")
    turn_server: Optional[str] = Field(default=None, env="TURN_SERVER")
    turn_username: Optional[str] = Field(default=None, env="TURN_USERNAME")
    turn_password: Optional[str] = Field(default=None, env="TURN_PASSWORD")
    
    @validator("data_dir")
    def validate_data_dir(cls, v):
        """Ensure data directory exists."""
        path = Path(v)
        path.mkdir(exist_ok=True)
        return path
    
    @validator("models_dir")
    def validate_models_dir(cls, v):
        """Ensure models directory exists."""
        path = Path(v)
        path.mkdir(exist_ok=True)
        return path
    
    @property
    def chunk_size(self) -> int:
        """Calculate chunk size in samples."""
        return int(self.sample_rate * self.chunk_duration_ms / 1000)
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
        extra = "ignore"  # Ignore extra environment variables


# Global settings instance
settings = Settings() 