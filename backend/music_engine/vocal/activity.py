"""Singing/vocal-activity segmentation adapters with temporal smoothing and hysteresis."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import librosa
import numpy as np

from music_engine.schemas.contracts import VocalActivitySegment


class ModelNotConfiguredError(RuntimeError):
    """Raised when a specialist model checkpoint is missing or not approved."""


class SingingDetectorAdapter(ABC):
    model_id: str

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True if model checkpoint and dependencies are ready."""

    @abstractmethod
    def detect(self, mono: np.ndarray, sample_rate: int, duration_s: float) -> list[VocalActivitySegment]:
        """Produce time-aligned vocal activity segments."""


class SMADCRNNAdapter(SingingDetectorAdapter):
    """Adapter for duclvQ/smad CRNN singing/speech/music classifier."""

    model_id = "smad_crnn"

    def __init__(self, checkpoint_path: Path | None = None) -> None:
        self.checkpoint_path = checkpoint_path

    def is_configured(self) -> bool:
        return bool(self.checkpoint_path and self.checkpoint_path.exists())

    def detect(self, mono: np.ndarray, sample_rate: int, duration_s: float) -> list[VocalActivitySegment]:
        if not self.is_configured():
            raise ModelNotConfiguredError("smad_crnn checkpoint is not_configured")
        raise NotImplementedError("SMAD CRNN inference requires configured checkpoint")


class DSPVocalActivityBaseline(SingingDetectorAdapter):
    """Transparent DSP baseline combining vocal-band pYIN voicing, harmonicity, and hysteresis.

    Not a substitute for a trained singing classifier (SMAD); used when specialist weights
    are not configured so the pipeline remains audio-grounded and never fabricates output.
    """

    model_id = "dsp_vocal_activity_baseline"

    def is_configured(self) -> bool:
        return True

    def detect(
        self,
        mono: np.ndarray,
        sample_rate: int,
        duration_s: float,
        window_s: float = 0.5,
        hop_s: float = 0.25,
        min_segment_s: float = 0.45,
        other_stem: np.ndarray | None = None,
        other_sr: int | None = None,
    ) -> list[VocalActivitySegment]:
        if mono.size == 0 or duration_s <= 0.0:
            return []

        # Resample analysis view to 16 kHz for ~3x-5x faster CPU pYIN while preserving canonical seconds
        analysis_sr = 16000
        y_16k = librosa.resample(mono, orig_sr=sample_rate, target_sr=analysis_sr) if sample_rate != analysis_sr else mono
        hop_length = 256  # 16ms at 16 kHz

        other_rms: np.ndarray | None = None
        if other_stem is not None and other_stem.size > 0:
            src_sr = other_sr or sample_rate
            o_16k = librosa.resample(other_stem, orig_sr=src_sr, target_sr=analysis_sr) if src_sr != analysis_sr else other_stem
            other_rms = librosa.feature.rms(y=o_16k, hop_length=hop_length)[0]

        f0, voiced_flag, voiced_prob = librosa.pyin(
            y_16k,
            fmin=float(librosa.note_to_hz("F2")),
            fmax=float(librosa.note_to_hz("C6")),
            sr=analysis_sr,
            hop_length=hop_length,
        )
        rms = librosa.feature.rms(y=y_16k, hop_length=hop_length)[0]
        flatness = librosa.feature.spectral_flatness(y=y_16k, hop_length=hop_length)[0]
        times = librosa.frames_to_time(np.arange(len(f0)), sr=analysis_sr, hop_length=hop_length)

        # Frame-level pitched singing vs unpitched/speech-like vs instrumental score
        n_frames = len(times)
        win_frames = max(1, int(round(window_s / (hop_length / analysis_sr))))
        step_frames = max(1, int(round(hop_s / (hop_length / analysis_sr))))

        raw_labels: list[tuple[float, float, str, float, float]] = []
        rms_thresh = float(np.max(rms)) * 0.05 if rms.size else 0.0

        for start_f in range(0, n_frames, step_frames):
            end_f = min(n_frames, start_f + win_frames)
            t0 = float(times[start_f])
            t1 = duration_s if end_f >= n_frames else float(times[end_f])
            if t1 <= t0:
                continue

            v_prob = float(np.nanmean(voiced_prob[start_f:end_f])) if end_f > start_f else 0.0
            v_ratio = float(np.mean(voiced_flag[start_f:end_f])) if end_f > start_f else 0.0
            w_rms = float(np.mean(rms[start_f:end_f]))
            w_flat = float(np.mean(flatness[start_f:end_f]))
            w_other_rms = (
                float(np.mean(other_rms[start_f:min(len(other_rms), end_f)]))
                if other_rms is not None and start_f < len(other_rms)
                else 0.0
            )
            stem_bleed_only = other_rms is not None and (w_rms / (w_other_rms + 1e-6)) < 0.35

            if w_rms <= rms_thresh or stem_bleed_only:
                label = "instrumental"
                sing_p = 0.05
                conf = 0.72 if stem_bleed_only else 0.65
            elif w_flat > 0.25 and v_ratio < 0.25:
                # High spectral flatness + low stable voicing -> unpitched speech/percussive noise
                label = "spoken_or_rap"
                sing_p = 0.15
                conf = 0.6
            elif v_prob >= 0.45 and v_ratio >= 0.35:
                label = "singing_lead"
                sing_p = float(np.clip(v_prob, 0.5, 0.95))
                conf = sing_p
            elif v_prob >= 0.25:
                label = "uncertain"
                sing_p = float(v_prob)
                conf = 0.4
            else:
                label = "instrumental"
                sing_p = float(v_prob)
                conf = 0.65

            raw_labels.append((t0, t1, label, conf, sing_p))

        if not raw_labels:
            return []

        # Merge adjacent identical labels and apply minimum-duration hysteresis
        merged: list[list] = [[raw_labels[0][0], raw_labels[0][1], raw_labels[0][2], [raw_labels[0][3]], [raw_labels[0][4]]]]
        for t0, t1, lbl, conf, sp in raw_labels[1:]:
            if lbl == merged[-1][2]:
                merged[-1][1] = max(merged[-1][1], t1)
                merged[-1][3].append(conf)
                merged[-1][4].append(sp)
            else:
                merged.append([t0, t1, lbl, [conf], [sp]])

        # Suppress brief switches shorter than min_segment_s by folding into previous segment
        smoothed: list[list] = []
        for seg in merged:
            if smoothed and (seg[1] - seg[0]) < min_segment_s:
                smoothed[-1][1] = seg[1]
                smoothed[-1][3].extend(seg[3])
                smoothed[-1][4].extend(seg[4])
            else:
                smoothed.append(seg)

        segments: list[VocalActivitySegment] = []
        for idx, (t0, t1, lbl, confs, sps) in enumerate(smoothed):
            segments.append(
                VocalActivitySegment(
                    id=f"va-{idx + 1:03d}",
                    start_s=round(0.0 if idx == 0 else t0, 4),
                    end_s=round(duration_s if idx == len(smoothed) - 1 else t1, 4),
                    label=lbl,
                    confidence=round(float(np.mean(confs)), 3),
                    singing_prob=round(float(np.mean(sps)), 3),
                    source=self.model_id,
                )
            )
        return segments
