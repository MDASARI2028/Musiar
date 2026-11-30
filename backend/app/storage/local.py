"""Storage abstraction for uploaded audio and analysis artifacts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


class StorageBackend(ABC):
    @abstractmethod
    def save_bytes(self, key: str, data: bytes) -> Path:
        """Persist bytes under key and return local path if applicable."""

    @abstractmethod
    def get_path(self, key: str) -> Path:
        """Resolve local filesystem path for key."""

    @abstractmethod
    def exists(self, key: str) -> bool:
        """Check if key exists."""

    @abstractmethod
    def delete(self, key: str) -> None:
        """Delete key if present."""


class LocalStorageBackend(StorageBackend):
    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir.resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _safe_resolve(self, key: str) -> Path:
        target = (self.base_dir / key).resolve()
        if self.base_dir not in target.parents and target != self.base_dir:
            raise ValueError(f"Unsafe storage key: {key}")
        return target

    def save_bytes(self, key: str, data: bytes) -> Path:
        target = self._safe_resolve(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return target

    def get_path(self, key: str) -> Path:
        return self._safe_resolve(key)

    def exists(self, key: str) -> bool:
        return self._safe_resolve(key).exists()

    def delete(self, key: str) -> None:
        target = self._safe_resolve(key)
        if target.exists() and target.is_file():
            target.unlink()
