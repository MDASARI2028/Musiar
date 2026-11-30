"""Phase 1 FCPE CPU PitchEstimator adapter."""

from __future__ import annotations

import librosa
import numpy as np
import torch

from music_engine.audio.timebase import CanonicalTimebase
from music_engine.melody.adapters import PitchEstimator, PitchTrack, to_mono_float32


class FCPEPitchEstimator(PitchEstimator):
    """Framewise F0 estimator using torchfcpe on CPU (16 kHz, hop=160 -> 10 ms)."""

    model_id = "fcpe"
    target_sr = 16000
    hop_length = 160

    def __init__(self, f0_min: float = 50.0, f0_max: float = 1100.0, threshold: float = 0.006) -> None:
        self.f0_min = f0_min
        self.f0_max = f0_max
        self.threshold = threshold
        self._model = None

    def _get_model(self):
        if self._model is None:
            import torchfcpe  # noqa: PLC0415

            self._model = torchfcpe.spawn_bundled_infer_model(device="cpu")
        return self._model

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

        target_len = max(1, int(len(mono_16k) // self.hop_length))
        wav_tensor = torch.from_numpy(mono_16k).unsqueeze(0).unsqueeze(-1)
        model = self._get_model()

        with torch.no_grad():
            f0_t, uv_t = model.infer(
                wav_tensor,
                sr=self.target_sr,
                decoder_mode="local_argmax",
                threshold=self.threshold,
                f0_min=self.f0_min,
                f0_max=self.f0_max,
                interp_uv=False,
                output_interp_target_length=target_len,
                retur_uv=True,
            )

        f0_hz = f0_t.squeeze().detach().cpu().numpy().astype(np.float32).reshape(-1)
        uv = uv_t.squeeze().detach().cpu().numpy().astype(np.float32).reshape(-1)
        voiced = (uv < 0.5) & (f0_hz > 0.0)
        f0_hz = np.where(voiced, f0_hz, 0.0).astype(np.float32)
        confidence = np.where(voiced, 1.0 - np.clip(uv, 0.0, 1.0), 0.0).astype(np.float32)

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
                "decoder_mode": "local_argmax",
                "threshold": self.threshold,
            },
        )
