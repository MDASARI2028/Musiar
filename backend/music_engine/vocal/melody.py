"""Vocal melody F0 extraction and note segmentation adapters (TorchCrepe neural + pYIN baseline)."""

from __future__ import annotations

import importlib.util
from abc import ABC, abstractmethod
from pathlib import Path

import librosa
import numpy as np

from music_engine.schemas.contracts import PitchPoint, Provenance, SourceNoteEvent, VocalActivitySegment
from music_engine.vocal.activity import ModelNotConfiguredError


class VocalF0Adapter(ABC):
    model_id: str

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True if F0 model weights are configured."""

    @abstractmethod
    def extract_notes(
        self,
        mono: np.ndarray,
        sample_rate: int,
        vocal_segments: list[VocalActivitySegment],
        beats_s: list[float],
    ) -> list[SourceNoteEvent]:
        """Extract continuous F0 and segment into SourceNoteEvent objects on vocal-led intervals."""


def _segment_f0_to_notes(
    *,
    f0_hz: np.ndarray,
    voiced_flag: np.ndarray,
    voiced_prob: np.ndarray,
    times: np.ndarray,
    chunk_rms: np.ndarray,
    onset_frames: set[int],
    analysis_sr: int,
    hop_length: int,
    model_id: str,
    model_version: str,
    library_version: str,
    license_status: str,
    start_counter: int,
    min_note_duration_s: float = 0.09,
    pitch_change_semitones: float = 1.0,
    min_confidence: float = 0.35,
) -> tuple[list[SourceNoteEvent], set[float], int]:
    """Shared F0-contour cleaner and onset-aware note segmenter."""
    # Use low-percentile noise floor + gentle 1.5% peak floor so soft verses aren't wiped by loud choruses
    if chunk_rms.size:
        noise_floor = float(np.percentile(chunk_rms, 15)) * 1.4
        rms_gate = min(float(np.max(chunk_rms)) * 0.02, max(noise_floor, 1e-4))
    else:
        rms_gate = 0.0

    # 3-frame median outlier filter on voiced MIDI to suppress single-frame octave jumps
    midi_raw = np.where(voiced_flag & ~np.isnan(f0_hz) & (f0_hz > 0), librosa.hz_to_midi(np.maximum(f0_hz, 1.0)), np.nan)
    midi_clean = midi_raw.copy()
    for idx in range(1, len(midi_raw) - 1):
        win = midi_raw[idx - 1 : idx + 2]
        valid = win[~np.isnan(win)]
        if valid.size == 3 and abs(midi_raw[idx] - np.median(valid)) > 5.0:
            midi_clean[idx] = float(np.median(valid))

    notes: list[SourceNoteEvent] = []
    note_counter = start_counter
    active_frames: list[tuple[float, float, float]] = []

    def _flush_note() -> None:
        nonlocal note_counter
        if len(active_frames) < 2:
            return
        onset_s = active_frames[0][0]
        offset_s = active_frames[-1][0] + (hop_length / analysis_sr)
        if (offset_s - onset_s) < min_note_duration_s:
            return

        midis = [m for _, m, _ in active_frames]
        confs = [c for _, _, c in active_frames]
        median_midi = float(np.median(midis))
        mean_conf = float(np.clip(np.mean(confs), 0.0, 1.0))
        if mean_conf < min_confidence:
            return

        curve = [
            PitchPoint(time_s=round(t, 4), pitch_midi=round(m, 3), confidence=round(c, 3))
            for t, m, c in active_frames
        ]
        prov = Provenance(
            model_name=model_id,
            model_version=model_version,
            library_version=library_version,
            inference_config={"hop_length": hop_length, "sr": analysis_sr, "min_dur_s": min_note_duration_s},
            input_source="vocals_stem_or_mix",
            sample_rate_hz=analysis_sr,
            raw_confidence=round(mean_conf, 4),
            calibrated_confidence=round(mean_conf, 4),
            license_status=license_status,
        )
        notes.append(
            SourceNoteEvent(
                id=f"note-{note_counter:04d}",
                onset_s=round(onset_s, 4),
                offset_s=round(offset_s, 4),
                pitch_midi=round(median_midi, 2),
                pitch_curve=curve,
                source="lead_vocal",
                role="melody",
                segment_type="vocal_led",
                confidence=round(mean_conf, 4),
                provenance=[prov],
            )
        )
        note_counter += 1

    split_onsets_s: set[float] = {
        round(float(times[f_idx]), 4) for f_idx in onset_frames if f_idx < len(times)
    }

    for f_idx, (t, midi, vf, vp) in enumerate(zip(times, midi_clean, voiced_flag, voiced_prob)):
        frame_rms = float(chunk_rms[f_idx]) if f_idx < len(chunk_rms) else rms_gate
        if not vf or np.isnan(midi) or frame_rms < rms_gate:
            _flush_note()
            active_frames = []
            continue

        conf = float(vp) if not np.isnan(vp) else 0.5
        if active_frames:
            cur_med = float(np.median([m for _, m, _ in active_frames]))
            if abs(float(midi) - cur_med) >= pitch_change_semitones or f_idx in onset_frames:
                _flush_note()
                active_frames = []
        active_frames.append((float(t), float(midi), conf))

    _flush_note()
    return notes, split_onsets_s, note_counter


def _merge_micro_gaps(notes: list[SourceNoteEvent], split_onsets_s: set[float]) -> list[SourceNoteEvent]:
    merged: list[SourceNoteEvent] = []
    for n in notes:
        if (
            merged
            and (n.onset_s - merged[-1].offset_s) <= 0.12
            and abs(n.pitch_midi - merged[-1].pitch_midi) < 0.75
            and round(n.onset_s, 4) not in split_onsets_s
        ):
            prev = merged[-1]
            merged[-1] = prev.model_copy(
                update={
                    "offset_s": n.offset_s,
                    "pitch_curve": [*prev.pitch_curve, *n.pitch_curve],
                    "confidence": round((prev.confidence + n.confidence) * 0.5, 4),
                }
            )
        else:
            merged.append(n)
    return merged


class RMVPEAdapter(VocalF0Adapter):
    """Adapter for Dream-High/RMVPE vocal F0 extraction."""

    model_id = "rmvpe"

    def __init__(self, checkpoint_path: Path | None = None) -> None:
        self.checkpoint_path = checkpoint_path

    def is_configured(self) -> bool:
        return bool(self.checkpoint_path and self.checkpoint_path.exists())

    def extract_notes(
        self,
        mono: np.ndarray,
        sample_rate: int,
        vocal_segments: list[VocalActivitySegment],
        beats_s: list[float],
    ) -> list[SourceNoteEvent]:
        if not self.is_configured():
            raise ModelNotConfiguredError("rmvpe checkpoint is not_configured")
        raise NotImplementedError("RMVPE inference requires configured checkpoint")


class TorchCrepeVocalAdapter(VocalF0Adapter):
    """Neural vocal F0 extractor using torchcrepe (MIT) with Viterbi decoding."""

    model_id = "torchcrepe"

    def is_configured(self) -> bool:
        return (
            importlib.util.find_spec("torchcrepe") is not None
            and importlib.util.find_spec("torch") is not None
        )

    def extract_notes(
        self,
        mono: np.ndarray,
        sample_rate: int,
        vocal_segments: list[VocalActivitySegment],
        beats_s: list[float],
        min_note_duration_s: float = 0.14,
        pitch_change_semitones: float = 1.15,
        min_confidence: float = 0.45,
    ) -> list[SourceNoteEvent]:
        if not self.is_configured():
            raise ModelNotConfiguredError("torchcrepe is not_configured")

        singing_segs = [s for s in vocal_segments if s.label == "singing_lead"]
        if not singing_segs or mono.size == 0:
            return []

        import torch
        import torchcrepe

        analysis_sr = 16000
        y_16k = librosa.resample(mono, orig_sr=sample_rate, target_sr=analysis_sr) if sample_rate != analysis_sr else mono
        hop_length = 160  # 10ms at 16 kHz (CREPE native hop)
        device = "cuda" if torch.cuda.is_available() else "cpu"

        all_notes: list[SourceNoteEvent] = []
        all_splits: set[float] = set()
        note_counter = 1

        for seg in singing_segs:
            i0 = max(0, int(round(seg.start_s * analysis_sr)))
            i1 = min(y_16k.size, int(round(seg.end_s * analysis_sr)))
            if i1 - i0 < hop_length * 4:
                continue

            chunk = y_16k[i0:i1].astype(np.float32)
            chunk_rms = librosa.feature.rms(y=chunk, hop_length=hop_length)[0]
            onset_env = librosa.onset.onset_strength(y=chunk, sr=analysis_sr, hop_length=hop_length)
            onset_frames = set(
                int(f)
                for f in librosa.onset.onset_detect(
                    onset_envelope=onset_env,
                    sr=analysis_sr,
                    hop_length=hop_length,
                    delta=0.25,
                    wait=12,
                )
            )

            audio_t = torch.from_numpy(chunk).unsqueeze(0).to(device)
            pitch_t, periodicity_t = torchcrepe.predict(
                audio_t,
                analysis_sr,
                hop_length=hop_length,
                fmin=85.0,
                fmax=1050.0,
                model="full",
                decoder=torchcrepe.decode.viterbi,
                return_periodicity=True,
                batch_size=512,
                device=device,
            )
            periodicity_t = torchcrepe.filter.median(periodicity_t, 3)

            f0_hz = pitch_t.squeeze(0).cpu().numpy()
            periodicity = periodicity_t.squeeze(0).cpu().numpy()
            voiced_flag = periodicity >= 0.35
            times = seg.start_s + librosa.frames_to_time(np.arange(len(f0_hz)), sr=analysis_sr, hop_length=hop_length)

            seg_notes, splits, note_counter = _segment_f0_to_notes(
                f0_hz=f0_hz,
                voiced_flag=voiced_flag,
                voiced_prob=periodicity,
                times=times,
                chunk_rms=chunk_rms,
                onset_frames=onset_frames,
                analysis_sr=analysis_sr,
                hop_length=hop_length,
                model_id=self.model_id,
                model_version="0.0.23-tiny",
                library_version="torchcrepe-0.0.23",
                license_status="approved_mit",
                start_counter=note_counter,
                min_note_duration_s=min_note_duration_s,
                pitch_change_semitones=pitch_change_semitones,
                min_confidence=min_confidence,
            )
            all_notes.extend(seg_notes)
            all_splits.update(splits)

        return _merge_micro_gaps(all_notes, all_splits)

    def detect_activity_and_extract_notes(
        self,
        vocal_audio: np.ndarray,
        sample_rate: int,
        duration_s: float,
        beats_s: list[float],
        other_stem: np.ndarray | None = None,
        other_sr: int | None = None,
        window_s: float = 0.5,
        hop_s: float = 0.25,
        min_segment_s: float = 0.45,
    ) -> tuple[list[VocalActivitySegment], list[SourceNoteEvent]]:
        """Single-pass TorchCrepe (full) vocal activity detection + note extraction (no pYIN gate)."""
        if not self.is_configured():
            raise ModelNotConfiguredError("torchcrepe is not_configured")
        if vocal_audio.size == 0 or duration_s <= 0.0:
            return [], []

        import torch
        import torchcrepe

        analysis_sr = 16000
        y_16k = librosa.resample(vocal_audio, orig_sr=sample_rate, target_sr=analysis_sr) if sample_rate != analysis_sr else vocal_audio
        hop_length = 320  # 20ms at 16 kHz (2x faster on CPU while preserving 140ms+ note resolution)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        crepe_model = "full" if device == "cuda" else "tiny"

        other_rms: np.ndarray | None = None
        if other_stem is not None and other_stem.size > 0:
            src_sr = other_sr or sample_rate
            o_16k = librosa.resample(other_stem, orig_sr=src_sr, target_sr=analysis_sr) if src_sr != analysis_sr else other_stem
            other_rms = librosa.feature.rms(y=o_16k, hop_length=hop_length)[0]

        audio_t = torch.from_numpy(y_16k.astype(np.float32)).unsqueeze(0).to(device)
        pitch_t, periodicity_t = torchcrepe.predict(
            audio_t,
            analysis_sr,
            hop_length=hop_length,
            fmin=85.0,
            fmax=1050.0,
            model=crepe_model,
            decoder=torchcrepe.decode.weighted_argmax,
            return_periodicity=True,
            batch_size=512,
            device=device,
        )
        periodicity_t = torchcrepe.filter.median(periodicity_t, 3)
        f0_hz = pitch_t.squeeze(0).cpu().numpy()
        periodicity = periodicity_t.squeeze(0).cpu().numpy()

        rms = librosa.feature.rms(y=y_16k, hop_length=hop_length)[0]
        times = librosa.frames_to_time(np.arange(len(f0_hz)), sr=analysis_sr, hop_length=hop_length)
        n_frames = len(times)
        win_frames = max(1, int(round(window_s / (hop_length / analysis_sr))))
        step_frames = max(1, int(round(hop_s / (hop_length / analysis_sr))))
        rms_thresh = min(float(np.max(rms)) * 0.02, max(float(np.percentile(rms, 15)) * 1.4, 1e-4)) if rms.size else 0.0

        raw_labels: list[tuple[float, float, str, float, float]] = []
        for start_f in range(0, n_frames, step_frames):
            end_f = min(n_frames, start_f + win_frames)
            t0 = float(times[start_f])
            t1 = duration_s if end_f >= n_frames else float(times[end_f])
            if t1 <= t0:
                continue
            w_rms = float(np.mean(rms[start_f:end_f]))
            w_per = float(np.mean(periodicity[start_f:end_f]))
            w_other = (
                float(np.mean(other_rms[start_f:min(len(other_rms), end_f)]))
                if other_rms is not None and start_f < len(other_rms)
                else 0.0
            )
            stem_bleed = other_rms is not None and (w_rms / (w_other + 1e-6)) < 0.25

            if w_rms <= rms_thresh or stem_bleed:
                raw_labels.append((t0, t1, "instrumental", 0.75, 0.05))
            elif w_per >= 0.28:
                conf = float(np.clip(w_per, 0.5, 0.96))
                raw_labels.append((t0, t1, "singing_lead", conf, conf))
            elif w_per >= 0.18:
                raw_labels.append((t0, t1, "uncertain", 0.4, w_per))
            else:
                raw_labels.append((t0, t1, "instrumental", 0.65, w_per))

        if not raw_labels:
            return [], []

        merged: list[list] = [[raw_labels[0][0], raw_labels[0][1], raw_labels[0][2], [raw_labels[0][3]], [raw_labels[0][4]]]]
        for t0, t1, lbl, conf, sp in raw_labels[1:]:
            if lbl == merged[-1][2]:
                merged[-1][1] = max(merged[-1][1], t1)
                merged[-1][3].append(conf)
                merged[-1][4].append(sp)
            else:
                merged.append([t0, t1, lbl, [conf], [sp]])

        smoothed: list[list] = []
        for seg in merged:
            if smoothed and (seg[1] - seg[0]) < min_segment_s:
                smoothed[-1][1] = seg[1]
                smoothed[-1][3].extend(seg[3])
                smoothed[-1][4].extend(seg[4])
            else:
                smoothed.append(seg)

        segments = [
            VocalActivitySegment(
                id=f"va-{idx + 1:03d}",
                start_s=round(0.0 if idx == 0 else t0, 4),
                end_s=round(duration_s if idx == len(smoothed) - 1 else t1, 4),
                label=lbl,
                confidence=round(float(np.mean(confs)), 3),
                singing_prob=round(float(np.mean(sps)), 3),
                source="torchcrepe_full",
            )
            for idx, (t0, t1, lbl, confs, sps) in enumerate(smoothed)
        ]

        onset_env = librosa.onset.onset_strength(y=y_16k, sr=analysis_sr, hop_length=hop_length)
        onset_frames = set(
            int(f)
            for f in librosa.onset.onset_detect(
                onset_envelope=onset_env,
                sr=analysis_sr,
                hop_length=hop_length,
                delta=0.25,
                wait=12,
            )
        )
        singing_mask = np.zeros(n_frames, dtype=bool)
        for s in segments:
            if s.label == "singing_lead":
                f0_i = max(0, int(round(s.start_s * analysis_sr / hop_length)))
                f1_i = min(n_frames, int(round(s.end_s * analysis_sr / hop_length)))
                singing_mask[f0_i:f1_i] = True

        voiced_flag = (periodicity >= 0.28) & singing_mask
        notes, splits, _ = _segment_f0_to_notes(
            f0_hz=f0_hz,
            voiced_flag=voiced_flag,
            voiced_prob=periodicity,
            times=times,
            chunk_rms=rms,
            onset_frames=onset_frames,
            analysis_sr=analysis_sr,
            hop_length=hop_length,
            model_id=self.model_id,
            model_version="0.0.23-full",
            library_version="torchcrepe-0.0.23",
            license_status="approved_mit",
            start_counter=1,
            min_note_duration_s=0.09,
            pitch_change_semitones=1.0,
            min_confidence=0.35,
        )
        cleaned = _merge_micro_gaps(notes, splits)
        return segments, cleaned


class PYINVocalBaselineAdapter(VocalF0Adapter):
    """Transparent pYIN vocal F0 baseline preserving pitch curves prior to note quantization."""

    model_id = "pyin_vocal_baseline"

    def is_configured(self) -> bool:
        return True

    def extract_notes(
        self,
        mono: np.ndarray,
        sample_rate: int,
        vocal_segments: list[VocalActivitySegment],
        beats_s: list[float],
        min_note_duration_s: float = 0.14,
        pitch_change_semitones: float = 0.85,
        min_confidence: float = 0.50,
    ) -> list[SourceNoteEvent]:
        singing_segs = [s for s in vocal_segments if s.label == "singing_lead"]
        if not singing_segs or mono.size == 0:
            return []

        analysis_sr = 16000
        y_16k = librosa.resample(mono, orig_sr=sample_rate, target_sr=analysis_sr) if sample_rate != analysis_sr else mono
        hop_length = 256  # 16ms at 16 kHz
        all_notes: list[SourceNoteEvent] = []
        all_splits: set[float] = set()
        note_counter = 1

        for seg in singing_segs:
            i0 = max(0, int(round(seg.start_s * analysis_sr)))
            i1 = min(y_16k.size, int(round(seg.end_s * analysis_sr)))
            if i1 - i0 < hop_length * 2:
                continue

            chunk = y_16k[i0:i1]
            chunk_rms = librosa.feature.rms(y=chunk, hop_length=hop_length)[0]
            onset_env = librosa.onset.onset_strength(y=chunk, sr=analysis_sr, hop_length=hop_length)
            onset_frames = set(
                int(f)
                for f in librosa.onset.onset_detect(
                    onset_envelope=onset_env,
                    sr=analysis_sr,
                    hop_length=hop_length,
                    delta=0.25,
                    wait=8,
                )
            )

            f0, voiced_flag, voiced_prob = librosa.pyin(
                chunk,
                fmin=float(librosa.note_to_hz("F2")),
                fmax=float(librosa.note_to_hz("C6")),
                sr=analysis_sr,
                hop_length=hop_length,
            )
            times = seg.start_s + librosa.frames_to_time(np.arange(len(f0)), sr=analysis_sr, hop_length=hop_length)

            seg_notes, splits, note_counter = _segment_f0_to_notes(
                f0_hz=f0,
                voiced_flag=voiced_flag,
                voiced_prob=voiced_prob,
                times=times,
                chunk_rms=chunk_rms,
                onset_frames=onset_frames,
                analysis_sr=analysis_sr,
                hop_length=hop_length,
                model_id=self.model_id,
                model_version="1.1.0",
                library_version="librosa-0.10.2.post1",
                license_status="approved_internal_dsp",
                start_counter=note_counter,
                min_note_duration_s=min_note_duration_s,
                pitch_change_semitones=pitch_change_semitones,
                min_confidence=min_confidence,
            )
            all_notes.extend(seg_notes)
            all_splits.update(splits)

        return _merge_micro_gaps(all_notes, all_splits)

    def detect_activity_and_extract_notes(
        self,
        vocal_audio: np.ndarray,
        sample_rate: int,
        duration_s: float,
        beats_s: list[float],
        other_stem: np.ndarray | None = None,
        other_sr: int | None = None,
        window_s: float = 0.5,
        hop_s: float = 0.25,
        min_segment_s: float = 0.45,
    ) -> tuple[list[VocalActivitySegment], list[SourceNoteEvent]]:
        """Single-pass TorchCrepe (full) vocal activity detection + note extraction (no pYIN gate)."""
        if not self.is_configured():
            raise ModelNotConfiguredError("torchcrepe is not_configured")
        if vocal_audio.size == 0 or duration_s <= 0.0:
            return [], []

        import torch
        import torchcrepe

        analysis_sr = 16000
        y_16k = librosa.resample(vocal_audio, orig_sr=sample_rate, target_sr=analysis_sr) if sample_rate != analysis_sr else vocal_audio
        hop_length = 320  # 20ms at 16 kHz (2x faster on CPU while preserving 140ms+ note resolution)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        crepe_model = "full" if device == "cuda" else "tiny"

        other_rms: np.ndarray | None = None
        if other_stem is not None and other_stem.size > 0:
            src_sr = other_sr or sample_rate
            o_16k = librosa.resample(other_stem, orig_sr=src_sr, target_sr=analysis_sr) if src_sr != analysis_sr else other_stem
            other_rms = librosa.feature.rms(y=o_16k, hop_length=hop_length)[0]

        audio_t = torch.from_numpy(y_16k.astype(np.float32)).unsqueeze(0).to(device)
        pitch_t, periodicity_t = torchcrepe.predict(
            audio_t,
            analysis_sr,
            hop_length=hop_length,
            fmin=85.0,
            fmax=1050.0,
            model=crepe_model,
            decoder=torchcrepe.decode.weighted_argmax,
            return_periodicity=True,
            batch_size=512,
            device=device,
        )
        periodicity_t = torchcrepe.filter.median(periodicity_t, 3)
        f0_hz = pitch_t.squeeze(0).cpu().numpy()
        periodicity = periodicity_t.squeeze(0).cpu().numpy()

        rms = librosa.feature.rms(y=y_16k, hop_length=hop_length)[0]
        times = librosa.frames_to_time(np.arange(len(f0_hz)), sr=analysis_sr, hop_length=hop_length)
        n_frames = len(times)
        win_frames = max(1, int(round(window_s / (hop_length / analysis_sr))))
        step_frames = max(1, int(round(hop_s / (hop_length / analysis_sr))))
        rms_thresh = min(float(np.max(rms)) * 0.02, max(float(np.percentile(rms, 15)) * 1.4, 1e-4)) if rms.size else 0.0

        raw_labels: list[tuple[float, float, str, float, float]] = []
        for start_f in range(0, n_frames, step_frames):
            end_f = min(n_frames, start_f + win_frames)
            t0 = float(times[start_f])
            t1 = duration_s if end_f >= n_frames else float(times[end_f])
            if t1 <= t0:
                continue
            w_rms = float(np.mean(rms[start_f:end_f]))
            w_per = float(np.mean(periodicity[start_f:end_f]))
            w_other = (
                float(np.mean(other_rms[start_f:min(len(other_rms), end_f)]))
                if other_rms is not None and start_f < len(other_rms)
                else 0.0
            )
            stem_bleed = other_rms is not None and (w_rms / (w_other + 1e-6)) < 0.25

            if w_rms <= rms_thresh or stem_bleed:
                raw_labels.append((t0, t1, "instrumental", 0.75, 0.05))
            elif w_per >= 0.28:
                conf = float(np.clip(w_per, 0.5, 0.96))
                raw_labels.append((t0, t1, "singing_lead", conf, conf))
            elif w_per >= 0.18:
                raw_labels.append((t0, t1, "uncertain", 0.4, w_per))
            else:
                raw_labels.append((t0, t1, "instrumental", 0.65, w_per))

        if not raw_labels:
            return [], []

        merged: list[list] = [[raw_labels[0][0], raw_labels[0][1], raw_labels[0][2], [raw_labels[0][3]], [raw_labels[0][4]]]]
        for t0, t1, lbl, conf, sp in raw_labels[1:]:
            if lbl == merged[-1][2]:
                merged[-1][1] = max(merged[-1][1], t1)
                merged[-1][3].append(conf)
                merged[-1][4].append(sp)
            else:
                merged.append([t0, t1, lbl, [conf], [sp]])

        smoothed: list[list] = []
        for seg in merged:
            if smoothed and (seg[1] - seg[0]) < min_segment_s:
                smoothed[-1][1] = seg[1]
                smoothed[-1][3].extend(seg[3])
                smoothed[-1][4].extend(seg[4])
            else:
                smoothed.append(seg)

        segments = [
            VocalActivitySegment(
                id=f"va-{idx + 1:03d}",
                start_s=round(0.0 if idx == 0 else t0, 4),
                end_s=round(duration_s if idx == len(smoothed) - 1 else t1, 4),
                label=lbl,
                confidence=round(float(np.mean(confs)), 3),
                singing_prob=round(float(np.mean(sps)), 3),
                source="torchcrepe_full",
            )
            for idx, (t0, t1, lbl, confs, sps) in enumerate(smoothed)
        ]

        onset_env = librosa.onset.onset_strength(y=y_16k, sr=analysis_sr, hop_length=hop_length)
        onset_frames = set(
            int(f)
            for f in librosa.onset.onset_detect(
                onset_envelope=onset_env,
                sr=analysis_sr,
                hop_length=hop_length,
                delta=0.25,
                wait=12,
            )
        )
        singing_mask = np.zeros(n_frames, dtype=bool)
        for s in segments:
            if s.label == "singing_lead":
                f0_i = max(0, int(round(s.start_s * analysis_sr / hop_length)))
                f1_i = min(n_frames, int(round(s.end_s * analysis_sr / hop_length)))
                singing_mask[f0_i:f1_i] = True

        voiced_flag = (periodicity >= 0.28) & singing_mask
        notes, splits, _ = _segment_f0_to_notes(
            f0_hz=f0_hz,
            voiced_flag=voiced_flag,
            voiced_prob=periodicity,
            times=times,
            chunk_rms=rms,
            onset_frames=onset_frames,
            analysis_sr=analysis_sr,
            hop_length=hop_length,
            model_id=self.model_id,
            model_version="0.0.23-full",
            library_version="torchcrepe-0.0.23",
            license_status="approved_mit",
            start_counter=1,
            min_note_duration_s=0.09,
            pitch_change_semitones=1.0,
            min_confidence=0.35,
        )
        cleaned = _merge_micro_gaps(notes, splits)
        return segments, cleaned
