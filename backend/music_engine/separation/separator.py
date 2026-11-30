"""Source separation adapters (HTDemucs 4-stem neural separation + fallback interface)."""

from __future__ import annotations

import importlib.util
from abc import ABC, abstractmethod
from dataclasses import dataclass

import librosa
import numpy as np

from music_engine.vocal.activity import ModelNotConfiguredError


@dataclass
class SeparatedStems:
    vocals: np.ndarray | None
    drums: np.ndarray | None
    bass: np.ndarray | None
    other: np.ndarray | None
    sample_rate: int
    model_id: str
    checkpoint_sha256: str | None


class SourceSeparatorAdapter(ABC):
    model_id: str

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True if separation weights/runtime are configured and approved."""

    @abstractmethod
    def separate(self, stereo_or_mono: np.ndarray, sample_rate: int) -> SeparatedStems:
        """Separate candidate stems while preserving original timeline."""


class HTDemucsAdapter(SourceSeparatorAdapter):
    """Real HTDemucs 4-stem separator (drums, bass, other, vocals) on CPU/CUDA."""

    model_id = "htdemucs"
    _cached_model = None

    def is_configured(self) -> bool:
        return (
            importlib.util.find_spec("demucs") is not None
            and importlib.util.find_spec("torch") is not None
        )

    @classmethod
    def _get_model(cls):
        if cls._cached_model is None:
            from demucs.pretrained import get_model

            model = get_model("htdemucs")
            model.eval()
            cls._cached_model = model
        return cls._cached_model

    def separate(self, stereo_or_mono: np.ndarray, sample_rate: int) -> SeparatedStems:
        if not self.is_configured():
            raise ModelNotConfiguredError("htdemucs runtime (demucs/torch) is not_configured")

        import torch
        from demucs.apply import apply_model

        model = self._get_model()
        target_sr = int(model.samplerate)

        # Ensure shape (2, N) float32
        arr = stereo_or_mono.astype(np.float32)
        if arr.ndim == 1:
            stereo = np.stack([arr, arr], axis=0)
        elif arr.shape[1] == 1:
            m = arr[:, 0]
            stereo = np.stack([m, m], axis=0)
        else:
            stereo = arr[:, :2].T

        if sample_rate != target_sr:
            ch0 = librosa.resample(stereo[0], orig_sr=sample_rate, target_sr=target_sr)
            ch1 = librosa.resample(stereo[1], orig_sr=sample_rate, target_sr=target_sr)
            stereo = np.stack([ch0, ch1], axis=0)

        wav_tensor = torch.from_numpy(stereo).unsqueeze(0)  # (1, 2, T)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        wav_tensor = wav_tensor.to(device)

        with torch.no_grad():
            sources = apply_model(model, wav_tensor, shifts=0, split=True, overlap=0.1, progress=False)[0]

        # model.sources is typically ['drums', 'bass', 'other', 'vocals']
        stem_map: dict[str, np.ndarray] = {}
        for idx, name in enumerate(model.sources):
            # Convert stereo stem (2, T) -> mono float32 for downstream MIR & compact WAV playback
            stem_stereo = sources[idx].cpu().numpy()
            stem_map[name] = np.mean(stem_stereo, axis=0, dtype=np.float32)

        return SeparatedStems(
            vocals=stem_map.get("vocals"),
            drums=stem_map.get("drums"),
            bass=stem_map.get("bass"),
            other=stem_map.get("other"),
            sample_rate=target_sr,
            model_id=self.model_id,
            checkpoint_sha256="demucs-4.0.1-htdemucs",
        )
