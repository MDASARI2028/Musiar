"""Phase 5 instrumental lead candidate generation, CQT salience, and global melodic-path selection."""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np

from music_engine.audio.timebase import CanonicalTimebase
from music_engine.melody.adapters import NoteCandidate, NoteCandidateTrack, to_mono_float32
from music_engine.melody.basic_pitch_adapter import BasicPitchCandidateEstimator
from music_engine.schemas.contracts import Provenance, SourceNoteEvent


@dataclass
class ScoredCandidate:
    """Polyphonic note candidate enriched with CQT salience and foreground role score."""

    candidate: NoteCandidate
    cqt_salience: float
    chord_density: int
    role_score: float


def _compute_cqt_salience_map(audio: np.ndarray, sample_rate: int, hop_length: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Compute normalized CQT magnitude (84 bins from C1=MIDI 24 to B7=MIDI 107) and frame times."""
    if audio.size < 512 or sample_rate <= 0:
        return np.zeros((84, 0), dtype=np.float32), np.zeros(0, dtype=np.float64)
    # CQT up to MIDI 107 (3951 Hz) only needs 22050 Hz; downsampling saves ~50% RAM on 44.1 kHz tracks
    if sample_rate > 22050:
        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=22050).astype(np.float32)
        sample_rate = 22050
    cqt = np.abs(
        librosa.cqt(
            y=audio,
            sr=sample_rate,
            hop_length=hop_length,
            fmin=librosa.midi_to_hz(24),
            n_bins=84,
            bins_per_octave=12,
        )
    ).astype(np.float32)
    frame_max = np.max(cqt, axis=0, keepdims=True) + 1e-8
    cqt_norm = cqt / frame_max
    times_s = librosa.frames_to_time(np.arange(cqt.shape[1]), sr=sample_rate, hop_length=hop_length)
    return cqt_norm, times_s


def _score_candidates(
    candidates: list[NoteCandidate],
    cqt_norm: np.ndarray,
    cqt_times_s: np.ndarray,
    bass_cutoff_midi: int = 48,
) -> list[ScoredCandidate]:
    """Score each candidate for foreground lead likelihood vs. chordal/bass accompaniment."""
    if not candidates:
        return []

    scored: list[ScoredCandidate] = []
    for cand in candidates:
        # 1. CQT harmonic salience across candidate's active frames
        if cqt_times_s.size > 0:
            mask = (cqt_times_s >= cand.onset_s) & (cqt_times_s <= max(cand.offset_s, cand.onset_s + 0.03))
            if not np.any(mask):
                idx = int(np.argmin(np.abs(cqt_times_s - cand.onset_s)))
                mask = np.zeros_like(cqt_times_s, dtype=bool)
                mask[idx] = True
            bin_idx = int(np.clip(round(cand.pitch_midi) - 24, 0, cqt_norm.shape[0] - 1))
            salience = float(np.mean(cqt_norm[bin_idx, mask]))
        else:
            salience = cand.confidence

        # 2. Simultaneous chord-cluster density (notes starting within +/-50ms or overlapping >60%)
        simultaneous = [
            other
            for other in candidates
            if other is not cand
            and (
                abs(other.onset_s - cand.onset_s) <= 0.05
                or (min(other.offset_s, cand.offset_s) - max(other.onset_s, cand.onset_s))
                > 0.6 * max(0.03, cand.offset_s - cand.onset_s)
            )
        ]
        chord_density = 1 + len(simultaneous)

        # 3. Register prior: acoustic guitar / instrumental lead sweet spot MIDI 52..84
        pitch = cand.pitch_midi
        if 52.0 <= pitch <= 84.0:
            reg_bonus = 0.25
        elif pitch < bass_cutoff_midi:
            reg_bonus = -0.35
        else:
            reg_bonus = 0.05

        # 4. Top-voice bonus when inside a chordal cluster (melody is usually highest salient voice)
        top_voice_bonus = 0.0
        if chord_density >= 3:
            max_sim_pitch = max([cand.pitch_midi] + [o.pitch_midi for o in simultaneous])
            if cand.pitch_midi >= max_sim_pitch - 0.5:
                top_voice_bonus = 0.22
            else:
                top_voice_bonus = -0.35

        dur_s = max(0.0, cand.offset_s - cand.onset_s)
        dur_bonus = min(0.15, dur_s * 0.25)

        role_score = (
            0.45 * cand.confidence
            + 0.35 * salience
            + reg_bonus
            + top_voice_bonus
            + dur_bonus
        )
        scored.append(
            ScoredCandidate(
                candidate=cand,
                cqt_salience=round(salience, 4),
                chord_density=chord_density,
                role_score=round(float(role_score), 4),
            )
        )
    return scored


def _select_global_melodic_path(scored: list[ScoredCandidate], slot_tol_s: float = 0.055) -> list[ScoredCandidate]:
    """Select one coherent monophonic melodic path across time slots using DP."""
    if not scored:
        return []

    ordered = sorted(scored, key=lambda s: (s.candidate.onset_s, -s.role_score))

    # Group nearly-simultaneous candidates into time slots
    slots: list[list[ScoredCandidate]] = []
    for item in ordered:
        if not slots or (item.candidate.onset_s - slots[-1][0].candidate.onset_s) > slot_tol_s:
            slots.append([item])
        else:
            slots[-1].append(item)

    n_slots = len(slots)
    dp_scores: list[list[float]] = []
    back_ptr: list[list[int]] = []

    dp_scores.append([c.role_score for c in slots[0]])
    back_ptr.append([-1] * len(slots[0]))

    for t in range(1, n_slots):
        cur_scores: list[float] = []
        cur_back: list[int] = []
        prev_slot = slots[t - 1]
        prev_dp = dp_scores[t - 1]
        for cur in slots[t]:
            best_val = -1e9
            best_idx = 0
            for p_idx, prev in enumerate(prev_slot):
                pitch_jump = abs(cur.candidate.pitch_midi - prev.candidate.pitch_midi)
                # Penalize large erratic jumps (> 12 semitones) to prevent source/octave flickering
                if pitch_jump <= 7.0:
                    trans_pen = -0.02 * pitch_jump
                elif pitch_jump <= 12.0:
                    trans_pen = -0.05 * pitch_jump
                else:
                    trans_pen = -0.14 * pitch_jump
                val = prev_dp[p_idx] + cur.role_score + trans_pen
                if val > best_val:
                    best_val = val
                    best_idx = p_idx
            cur_scores.append(best_val)
            cur_back.append(best_idx)
        dp_scores.append(cur_scores)
        back_ptr.append(cur_back)

    # Backtrack best path
    chosen: list[ScoredCandidate] = []
    idx = int(np.argmax(dp_scores[-1]))
    for t in range(n_slots - 1, -1, -1):
        chosen.append(slots[t][idx])
        idx = back_ptr[t][idx]
    chosen.reverse()

    # Enforce strict non-overlap & filter very weak background remnants
    filtered: list[ScoredCandidate] = []
    for item in chosen:
        if item.role_score < 0.30:
            continue
        if filtered and item.candidate.onset_s < filtered[-1].candidate.offset_s:
            # Trim previous note offset cleanly to new onset
            prev_c = filtered[-1].candidate
            if item.candidate.onset_s - prev_c.onset_s >= 0.05:
                filtered[-1] = ScoredCandidate(
                    candidate=NoteCandidate(
                        onset_s=prev_c.onset_s,
                        offset_s=item.candidate.onset_s,
                        pitch_midi=prev_c.pitch_midi,
                        confidence=prev_c.confidence,
                        model_id=prev_c.model_id,
                        pitch_bend=prev_c.pitch_bend,
                    ),
                    cqt_salience=filtered[-1].cqt_salience,
                    chord_density=filtered[-1].chord_density,
                    role_score=filtered[-1].role_score,
                )
            else:
                continue
        filtered.append(item)
    return filtered


def rank_instrumental_lead(
    audio: np.ndarray,
    sample_rate: int,
    timebase: CanonicalTimebase,
    *,
    candidate_track: NoteCandidateTrack | None = None,
    bass_cutoff_midi: int = 48,
) -> list[SourceNoteEvent]:
    """Generate and select a coherent monophonic instrumental lead melody without chordal clutter."""
    mono = to_mono_float32(audio)
    if mono.size == 0 or sample_rate <= 0:
        return []

    if candidate_track is None:
        candidate_track = BasicPitchCandidateEstimator(keep_raw_posteriors=False).predict_candidates(
            mono, sample_rate, timebase, allow_research=False
        )
    if not candidate_track.candidates:
        return []

    cqt_norm, cqt_times = _compute_cqt_salience_map(mono, sample_rate)
    scored = _score_candidates(candidate_track.candidates, cqt_norm, cqt_times, bass_cutoff_midi=bass_cutoff_midi)
    selected = _select_global_melodic_path(scored)

    events: list[SourceNoteEvent] = []
    for item in selected:
        c = item.candidate
        if (c.offset_s - c.onset_s) < 0.05:
            continue
        events.append(
            SourceNoteEvent(
                id=f"inst_{len(events) + 1}",
                onset_s=round(c.onset_s, 4),
                offset_s=round(c.offset_s, 4),
                pitch_midi=round(c.pitch_midi, 2),
                source="instrumental_lead",
                role="lead_melody",
                segment_type="instrumental_led",
                confidence=round(float(np.clip(item.role_score, 0.0, 1.0)), 3),
                provenance=[
                    Provenance(
                        model_name=c.model_id,
                        model_version="phase5_cqt_role_dp",
                        input_source="instrumental",
                        sample_rate_hz=sample_rate,
                        raw_confidence=round(float(np.clip(c.confidence, 0.0, 1.0)), 3),
                        calibrated_confidence=round(float(np.clip(item.role_score, 0.0, 1.0)), 3),
                    )
                ],
            )
        )
    return events
