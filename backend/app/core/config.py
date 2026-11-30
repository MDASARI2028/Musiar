"""Application configuration loaded from environment variables."""

from __future__ import annotations

from pathlib import Path
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: str = "development"
    app_name: str = "Music-to-Acoustic-Guitar"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]

    max_upload_mb: int = 50
    max_duration_seconds: int = 600
    allowed_formats: str = "wav,mp3,flac,m4a,aac,ogg"

    storage_backend: str = "local"
    local_storage_dir: str = "./data/storage"
    database_url: str = "sqlite:///./data/musiar.db"
    queue_backend: str = "in_process"
    max_pending_jobs: int = 8
    redis_url: str = "redis://localhost:6379/0"

    compute_device: str = "cpu"
    enable_source_separation: bool = True
    use_event_decoder_v2: bool = Field(
        default=False,
        validation_alias=AliasChoices("USE_EVENT_DECODER_V2", "MUSIAR_USE_EVENT_DECODER_V2"),
    )
    models_manifest_path: str = "./models/manifest.yaml"

    @property
    def allowed_format_list(self) -> list[str]:
        return [ext.strip().lower() for ext in self.allowed_formats.split(",") if ext.strip()]

    @property
    def storage_path(self) -> Path:
        return Path(self.local_storage_dir).resolve()


settings = Settings()
