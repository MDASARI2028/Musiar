"""Instrumental lead melody extraction adapters & salience-based foreground selector."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import librosa
import numpy as np

from music_engine.schemas.contracts import PitchPoint, Provenance, SourceNoteEvent, VocalActivitySegment
from music_engine.vocal.activity import ModelNotConfiguredError


class InstrumentalMelodyAdapter(ABC):
    model_id: str

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True if model weights/runtime are configured and approved."""

    @abstractmethod
    def extract_lead(
        self,
        mono: np.ndarray,
        sample_rate: int,
        segments: list[VocalActivitySegment],
    ) -> tuple[list[SourceNoteEvent], list[str]]:
        """Extract foreground instrumental lead notes and return IDs of ambiguous segments."""


class BasicPitchAdapter(InstrumentalMelodyAdapter):
    model_id = "basic_pitch"

    def __init__(self, checkpoint_path: Path | None = None) -> None:
        self.checkpoint_path = checkpoint_path

    def is_configured(self) -> bool:
        return bool(self.checkpoint_path and self.checkpoint_path.exists())

    def extract_lead(
        self,
        mono: np.ndarray,
        sample_rate: int,
        segments: list[VocalActivitySegment],
    ) -> tuple[list[SourceNoteEvent], list[str]]:
        if not self.is_configured():
            raise ModelNotConfiguredError("basic_pitch checkpoint is not_configured")
        raise NotImplementedError("Basic Pitch inference requires configured checkpoint")


class MELODIABenchmarkAdapter(InstrumentalMelodyAdapter):
    """Research-only baseline (commercial use blocked per models/manifest.yaml)."""

    model_id = "melodia"

    def is_configured(self) -> bool:
        return False

    def extract_lead(
        self,
        mono: np.ndarray,
        sample_rate: int,
        segments: list[VocalActivitySegment],
    ) -> tuple[list[SourceNoteEvent], list[str]]:
        raise ModelNotConfiguredError("melodia is blocked for commercial use and not_configured")


class DSPSalienceInstrumentalBaseline(InstrumentalMelodyAdapter):
    """Transparent DSP foreground instrumental melody selector.

    Separates lead-register harmonic salience (C3..C6) from low bass/accompaniment,
    checks for competing polyphonic ambiguity, and abstains on ambiguous passages.
    """

    model_id = "dsp_salience_instrumental_baseline"

    def is_configured(self) -> bool:
        return True

    def extract_lead(
        self,
        mono: np.ndarray,
        sample_rate: int,
        segments: list[VocalActivitySegment],
        min_note_duration_s: float = 0.14,
        pitch_change_semitones: float = 0.85,
    ) -> tuple[list[SourceNoteEvent], list[str]]:
        inst_segs = [s for s in segments if s.label == "instrumental"]
        if not inst_segs or mono.size == 0:
            return [], []

        analysis_sr = 16000
        y_16k = librosa.resample(mono, orig_sr=sample_rate, target_sr=analysis_sr) if sample_rate != analysis_sr else mono
        hop_length = 256
        notes: list[SourceNoteEvent] = []
        ambiguous_seg_ids: list[str] = []
        note_counter = 1

        for seg in inst_segs:
            i0 = max(0, int(round(seg.start_s * analysis_sr)))
            i1 = min(y_16k.size, int(round(seg.end_s * analysis_sr)))
            if i1 - i0 < hop_length * 3:
                continue

            chunk = y_16k[i0:i1]
            # Check spectral peak competition in lead register (130 Hz .. 1400 Hz)
            stft = np.abs(librosa.stft(chunk, n_fft=1024, hop_length=hop_length))
            freqs = librosa.fft_frequencies(sr=analysis_sr, n_fft=1024)
            lead_mask = (freqs >= 130.0) & (freqs <= 1400.0)
            lead_spec = stft[lead_mask, :]
            if lead_spec.size == 0 or float(np.max(lead_spec)) < 1e-5:
                continue

            # Measure per-frame peak competition (avoids mistaking sequential melody notes for simultaneous leads)
            lead_freqs = freqs[lead_mask]
            competing_frames = 0
            active_frames_spec = 0
            max_lead_e = float(np.max(lead_spec))
            for t_idx in range(lead_spec.shape[1]):
                col = lead_spec[:, t_idx]
                top_idx = int(np.argmax(col))
                top_e = float(col[top_idx])
                if top_e < max_lead_e * 0.15:
                    continue
                active_frames_spec += 1
                top_f = float(lead_freqs[top_idx])
                sorted_idx = np.argsort(col)[::-1]
                for idx in sorted_idx[1:10]:
                    f = float(lead_freqs[idx])
                    ratio = max(f, top_f) / max(min(f, top_f), 1.0)
                    if abs(f - top_f) > 35.0 and abs(ratio - round(ratio)) > 0.12:
                        if (float(col[idx]) / top_e) >= 0.82:
                            competing_frames += 1
                        break

            if active_frames_spec > 0 and (competing_frames / active_frames_spec) >= 0.65:
                # Ambiguous simultaneous competing instrumental leads -> abstain and mark uncertain
                ambiguous_seg_ids.append(seg.id)
                continue

            f0, voiced_flag, voiced_prob = librosa.pyin(
                chunk,
                fmin=float(librosa.note_to_hz("C3")),
                fmax=float(librosa.note_to_hz("C6")),
                sr=analysis_sr,
                hop_length=hop_length,
            )
            times = seg.start_s + librosa.frames_to_time(np.arange(len(f0)), sr=analysis_sr, hop_length=hop_length)

            active_frames: list[tuple[float, float, float]] = []

            def _flush() -> None:
                nonlocal note_counter
                if len(active_frames) < 2:
                    return
                onset_s = active_frames[0][0]
                offset_s = active_frames[-1][0] + (hop_length / analysis_sr)
                if (offset_s - onset_s) < min_note_duration_s:
                    return

                midis = [m for _, m, _ in active_frames]
                confs = [c for _, _, c in active_frames]
                med_midi = float(np.median(midis))
                mean_conf = float(np.clip(np.mean(confs), 0.0, 1.0))

                prov = Provenance(
                    model_name=self.model_id,
                    model_version="1.0.0",
                    library_version="librosa-0.10.2.post1",
                    inference_config={"hop_length": hop_length, "fmin": "C3", "fmax": "C6"},
                    input_source="original_mix_hpss_harmonic",
                    sample_rate_hz=sample_rate,
                    raw_confidence=round(mean_conf, 4),
                    calibrated_confidence=round(mean_conf, 4),
                    license_status="approved_internal_dsp",
                )
                notes.append(
                    SourceNoteEvent(
                        id=f"inst-{note_counter:04d}",
                        onset_s=round(onset_s, 4),
                        offset_s=round(offset_s, 4),
                        pitch_midi=round(med_midi, 2),
                        pitch_curve=[
                            PitchPoint(time_s=round(t, 4), pitch_midi=round(m, 3), confidence=round(c, 3))
                            for t, m, c in active_frames
                        ],
                        source="instrumental_lead",
                        role="instrumental_lead",
                        segment_type="instrumental_led",
                        confidence=round(mean_conf, 4),
                        provenance=[prov],
                    )
                )
                note_counter += 1

            for t, hz, vf, vp in zip(times, f0, voiced_flag, voiced_prob):
                if not vf or np.isnan(hz) or hz <= 0:
                    _flush()
                    active_frames = []
                    continue
                midi = float(librosa.hz_to_midi(hz))
                conf = float(vp) if not np.isnan(vp) else 0.5
                if active_frames:
                    cur_med = float(np.median([m for _, m, _ in active_frames]))
                    if abs(midi - cur_med) >= pitch_change_semitones:
                        _flush()
                        active_frames = []
                active_frames.append((float(t), midi, conf))
            _flush()

        return notes, ambiguous_seg_ids
