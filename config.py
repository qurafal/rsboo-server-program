"""Type-safe configuration loaded from .env via pydantic-settings."""
from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent


class Settings(BaseSettings):
    """All tunable constants for the hospital assistant."""

    # 9Router LLM (OpenAI-compatible API)
    ninerouter_base_url: str = ""
    ninerouter_api_key: str = ""
    ninerouter_model: str = "qwen2.5:7b"

    # Ollama LLM (local fallback, OpenAI-compatible API at localhost:11434/v1)
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str = "qwen2.5:7b"

    # HTTP server (Faster-Whisper STT + LLM + RAG)
    server_host: str = "0.0.0.0"
    server_port: int = 8000
    device_token: str = "esp32-local-token"
    whisper_model_size: str = "small"
    enable_tts: bool = True

    # UDP broadcast beacon for ESP32-S3 local discovery
    beacon_enabled: bool = True
    beacon_bind_ip: str | None = None
    beacon_broadcast_ip: str = "255.255.255.255"
    beacon_port: int = 4210
    beacon_interval: float = 2.0

    # Edge TTS (used only when enable_tts=True)
    edge_tts_voice: str = "id-ID-ArdiNeural"
    edge_tts_rate: str = "+15%"

    # RVC
    rvc_model_path: str = "Doraemon.pth"
    rvc_pitch_shift: int = 0
    rvc_f0_method: str = "rmvpe"
    rvc_index_path: str = ""
    rvc_device: str = "cuda:0"

    # ChromaDB
    chroma_db_path: str = "./chroma_db"
    chroma_collection: str = "hospital_knowledge"
    rag_embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    # Audio format (PCM)
    ws_sample_rate: int = 16000
    ws_channels: int = 1
    ws_bits_per_sample: int = 16

    # RAG
    rag_chunk_size: int = 300
    rag_chunk_overlap: int = 50
    rag_top_k: int = 3

    # VAD
    vad_aggressiveness: int = 2
    vad_silence_timeout_ms: int = 1500

    model_config = SettingsConfigDict(
        env_file=ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
