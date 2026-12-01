"""Phase 1 Basic Pitch ONNX NoteCandidateEstimator adapter (Apache-2.0)."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from music_engine.audio.timebase import CanonicalTimebase
from music_engine.melody.adapters import NoteCandidate, NoteCandidateEstimator, NoteCandidateTrack, to_mono_float32


class BasicPitchCandidateEstimator(NoteCandidateEstimator):
    """Generates raw polyphonic/monophonic note-event candidates via Basic Pitch ONNX."""

    model_id = "basic_pitch"

    def __init__(
        self,
        onset_threshold: float = 0.5,
        frame_threshold: float = 0.3,
        minimum_note_length_ms: float = 58.0,
        keep_raw_posteriors: bool = True,
    ) -> None:
        self.onset_threshold = onset_threshold
        self.frame_threshold = frame_threshold
        self.minimum_note_length_ms = minimum_note_length_ms
        self.keep_raw_posteriors = keep_raw_posteriors
        self._model = None

    def _get_model(self):
        if self._model is None:
            from basic_pitch import ICASSP_2022_MODEL_PATH  # noqa: PLC0415
            from basic_pitch.inference import Model  # noqa: PLC0415

            self._model = Model(ICASSP_2022_MODEL_PATH)
        return self._model

    def predict_candidates(
        self,
        audio: np.ndarray,
        sample_rate: int,
        timebase: CanonicalTimebase,
        *,
        allow_research: bool = False,
    ) -> NoteCandidateTrack:
        registry_entry = self.check_license(allow_research=allow_research)
        from basic_pitch.inference import predict  # noqa: PLC0415

        mono = to_mono_float32(audio)
        if mono.size == 0 or sample_rate <= 0:
            return NoteCandidateTrack(
                candidates=[],
                model_id=self.model_id,
                raw_outputs={"empty_input": True},
                metadata={"empty_input": True},
            )
        # Basic Pitch operates at 22050 Hz internally; downsample beforehand to halve memory on long songs
        if sample_rate > 22050:
            import librosa  # noqa: PLC0415

            mono = librosa.resample(mono, orig_sr=sample_rate, target_sr=22050).astype(np.float32)
            sample_rate = 22050
        model = self._get_model()

        fd, tmp_name = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            sf.write(str(tmp_path), mono, sample_rate, subtype="PCM_16")
            model_output, _, note_events = predict(
                str(tmp_path),
                model_or_model_path=model,
                onset_threshold=self.onset_threshold,
                frame_threshold=self.frame_threshold,
                minimum_note_length=self.minimum_note_length_ms,
            )
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

        max_t = timebase.duration_s
        candidates: list[NoteCandidate] = []
        for start_s, end_s, pitch_midi, amplitude, pitch_bend in note_events:
            onset_s = max(0.0, min(float(start_s), max_t))
            offset_s = max(onset_s, min(float(end_s), max_t))
            candidates.append(
                NoteCandidate(
                    onset_s=onset_s,
                    offset_s=offset_s,
                    pitch_midi=float(pitch_midi),
                    confidence=float(np.clip(amplitude, 0.0, 1.0)),
                    model_id=self.model_id,
                    pitch_bend=[float(x) for x in (pitch_bend or [])],
                )
            )
        candidates.sort(key=lambda c: (c.onset_s, c.pitch_midi))

        raw_shapes = {k: list(v.shape) for k, v in model_output.items() if hasattr(v, "shape")}
        raw_out: dict = {"shapes": raw_shapes}
        if self.keep_raw_posteriors:
            raw_out["note"] = np.asarray(model_output.get("note"), dtype=np.float32) if "note" in model_output else None
            raw_out["onset"] = np.asarray(model_output.get("onset"), dtype=np.float32) if "onset" in model_output else None
            raw_out["contour"] = np.asarray(model_output.get("contour"), dtype=np.float32) if "contour" in model_output else None
        return NoteCandidateTrack(
            candidates=candidates,
            model_id=self.model_id,
            raw_outputs=raw_out,
            metadata={
                "source_revision": registry_entry.get("source_revision"),
                "artifact_sha256": registry_entry.get("artifact_sha256"),
                "onset_threshold": self.onset_threshold,
                "frame_threshold": self.frame_threshold,
                "minimum_note_length_ms": self.minimum_note_length_ms,
            },
        )
