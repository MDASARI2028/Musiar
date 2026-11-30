"""Phase 1 TorchCrepe PitchEstimator adapter wrapping the existing baseline."""

from __future__ import annotations

from typing import Literal

import librosa
import numpy as np
import torch
import torchcrepe

from music_engine.audio.timebase import CanonicalTimebase
from music_engine.melody.adapters import PitchEstimator, PitchTrack, to_mono_float32


class TorchCrepePitchEstimator(PitchEstimator):
    """Framewise F0 estimator using TorchCrepe (16 kHz, hop=320 -> 20 ms)."""

    target_sr = 16000
    hop_length = 320

    def __init__(
        self,
        fmin: float = 65.0,
        fmax: float = 1100.0,
        periodicity_threshold: float = 0.25,
        model_variant: Literal["tiny", "full"] = "tiny",
    ) -> None:
        self.fmin = fmin
        self.fmax = fmax
        self.periodicity_threshold = periodicity_threshold
        self.model_variant = model_variant
        self.model_id = f"torchcrepe_{model_variant}"

    def predict(
        self,
        audio: np.ndarray,
        sample_rate: int,
        timebase: CanonicalTimebase,
        *,
        allow_research: bool = False,
    ) -> PitchTrack:
        registry_entry = self.check_license(allow_research=allow_research)
        mono = to_mono_float32(audio)
        if mono.size == 0 or sample_rate <= 0:
            return PitchTrack(
                times_s=np.zeros(0, dtype=np.float64),
                f0_hz=np.zeros(0, dtype=np.float32),
                confidence=np.zeros(0, dtype=np.float32),
                voiced=np.zeros(0, dtype=bool),
                model_id=self.model_id,
                sample_rate=self.target_sr,
                hop_length=self.hop_length,
                metadata={"empty_input": True},
            )
        if sample_rate != self.target_sr:
            mono_16k = librosa.resample(mono, orig_sr=sample_rate, target_sr=self.target_sr).astype(np.float32)
        else:
            mono_16k = mono

        wav_tensor = torch.from_numpy(mono_16k).unsqueeze(0)
        with torch.no_grad():
            f0_t, periodicity_t = torchcrepe.predict(
                wav_tensor,
                self.target_sr,
                self.hop_length,
                self.fmin,
                self.fmax,
                model=self.model_variant,
                batch_size=512,
                device="cpu",
                return_periodicity=True,
                decoder=torchcrepe.decode.weighted_argmax,
            )

        f0_hz = f0_t.squeeze(0).detach().cpu().numpy().astype(np.float32).reshape(-1)
        confidence = np.clip(periodicity_t.squeeze(0).detach().cpu().numpy().astype(np.float32).reshape(-1), 0.0, 1.0)
        voiced = (confidence >= self.periodicity_threshold) & (f0_hz > 0.0)
        f0_hz = np.where(voiced, f0_hz, 0.0).astype(np.float32)

        times_s = np.array(
            [timebase.sample_to_seconds(i * self.hop_length, sample_rate=self.target_sr) for i in range(len(f0_hz))],
            dtype=np.float64,
        )

        return PitchTrack(
            times_s=times_s,
            f0_hz=f0_hz,
            confidence=confidence,
            voiced=voiced,
            model_id=self.model_id,
            sample_rate=self.target_sr,
            hop_length=self.hop_length,
            metadata={
                "source_revision": registry_entry.get("source_revision"),
                "artifact_sha256": registry_entry.get("artifact_sha256"),
                "decoder": "weighted_argmax",
                "periodicity_threshold": self.periodicity_threshold,
            },
        )
