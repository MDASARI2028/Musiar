"""Phase 4 explicit adaptive foreground RoutingState machine with singing/speech & hysteresis."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import librosa
import numpy as np

from music_engine.melody.adapters import NoteCandidateTrack, PitchTrack
from music_engine.schemas.contracts import SourceNoteEvent


class RoutingState(str, Enum):
    LEAD_SINGING = "lead_singing"
    MELODIC_VOCAL = "melodic_vocal"
    SPOKEN_OR_RAP = "spoken_or_rap"
    INSTRUMENTAL_LEAD = "instrumental_lead"
    FILL_CANDIDATE = "fill_candidate"
    REST = "rest"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class RoutingInterval:
    """Time-aligned routing state decision with confidence and diagnostic reason."""

    start_s: float
    end_s: float
    state: RoutingState
    confidence: float
    reason: str


def _window_spectral_flatness(
    audio: np.ndarray,
    sample_rate: int,
    start_s: float,
    end_s: float,
) -> float:
    if audio.size == 0 or sample_rate <= 0:
        return 1.0
    s_idx = max(0, int(round(start_s * sample_rate)))
    e_idx = min(len(audio), int(round(end_s * sample_rate)))
    seg = audio[s_idx:e_idx]
    if seg.size < 256:
        return 1.0
    flat = librosa.feature.spectral_flatness(y=seg, n_fft=min(1024, len(seg)))[0]
    return float(np.median(flat))


def classify_vocal_interval(
    pitch_track: PitchTrack,
    audio: np.ndarray,
    sample_rate: int,
    start_s: float,
    end_s: float,
) -> tuple[RoutingState, float, str]:
    """Distinguish LEAD_SINGING / MELODIC_VOCAL from SPOKEN_OR_RAP / REST using pitch & spectral cues."""
    mask = (pitch_track.times_s >= start_s) & (pitch_track.times_s <= end_s)
    if not np.any(mask):
        return RoutingState.REST, 0.8, "no_frames"

    voiced_m = pitch_track.voiced[mask]
    conf_m = pitch_track.confidence[mask]
    f0_m = pitch_track.f0_hz[mask]
    voiced_frac = float(np.mean(voiced_m))
    flatness = _window_spectral_flatness(audio, sample_rate, start_s, end_s)

    if voiced_frac < 0.15:
        if flatness > 0.25:
            return RoutingState.SPOKEN_OR_RAP, 0.85, f"unpitched_speech_flatness={flatness:.2f}"
        return RoutingState.REST, 0.85, "unvoiced_rest"

    voiced_f0 = f0_m[voiced_m & (f0_m > 0.0)]
    mean_conf = float(np.mean(conf_m[voiced_m])) if np.any(voiced_m) else 0.0
    dt = float(np.median(np.diff(pitch_track.times_s))) if len(pitch_track.times_s) > 1 else 0.020
    if len(voiced_f0) >= 3:
        midi_v = 69.0 + 12.0 * np.log2(voiced_f0 / 440.0)
        # Rapid erratic pitch slope is characteristic of spoken speech/rap vs held singing vowels
        median_step = float(np.median(np.abs(np.diff(midi_v))))
        # Longest sustained pitch plateau within +/-0.85 semitone
        max_run = 1
        cur_run = 1
        for k in range(1, len(midi_v)):
            if abs(midi_v[k] - midi_v[k - 1]) <= 0.85:
                cur_run += 1
                max_run = max(max_run, cur_run)
            else:
                cur_run = 1
        max_plateau_s = max_run * dt
    else:
        median_step = 0.0
        max_plateau_s = 0.0

    # Ordinary speech/rap: high spectral flatness, low voiced fraction, or no sustained pitch plateau
    if (flatness > 0.22 and (voiced_frac < 0.45 or mean_conf < 0.45 or median_step > 1.2)) or (
        max_plateau_s < 0.10 and mean_conf < 0.72
    ):
        return RoutingState.SPOKEN_OR_RAP, round(1.0 - mean_conf * 0.5, 3), f"speech_cues(vf={voiced_frac:.2f},flat={flatness:.2f},plat={max_plateau_s:.2f})"

    if mean_conf >= 0.60 and voiced_frac >= 0.45 and median_step <= 0.85:
        return RoutingState.LEAD_SINGING, round(mean_conf, 3), "sustained_lead_singing"

    if mean_conf >= 0.45 and voiced_frac >= 0.30 and flatness <= 0.20:
        return RoutingState.MELODIC_VOCAL, round(mean_conf, 3), "melodic_vocal_passage"

    return RoutingState.UNKNOWN, round(mean_conf, 3), "ambiguous_vocal_evidence"


def _apply_hysteresis(
    raw_states: list[RoutingState],
    frame_times_s: np.ndarray,
    min_dwell_s: float = 0.12,
) -> list[RoutingState]:
    """Prevent rapid frame-by-frame routing flicker while preserving real rests."""
    if not raw_states or len(frame_times_s) < 2:
        return raw_states
    dt = float(np.median(np.diff(frame_times_s)))
    min_frames = max(1, int(round(min_dwell_s / max(dt, 1e-4))))

    out = list(raw_states)
    i = 0
    while i < len(out):
        j = i
        while j < len(out) and out[j] == out[i]:
            j += 1
        run_len = j - i
        if run_len < min_frames and i > 0 and j < len(out) and out[i - 1] == out[j]:
            for k in range(i, j):
                out[k] = out[i - 1]
        i = j
    return out


def route_foreground_timeline(
    *,
    vocal_pitch_track: PitchTrack,
    vocal_events: list[SourceNoteEvent],
    instrumental_events: list[SourceNoteEvent],
    audio: np.ndarray,
    sample_rate: int,
    duration_s: float,
    window_s: float = 0.20,
    candidate_track: NoteCandidateTrack | None = None,
) -> tuple[list[RoutingInterval], list[SourceNoteEvent]]:
    """Apply explicit RoutingState rules to select the primary foreground TAB events."""
    if duration_s <= 0.0:
        return [], []

    n_win = max(1, int(np.ceil(duration_s / window_s)))
    win_edges = [(i * window_s, min(duration_s, (i + 1) * window_s)) for i in range(n_win)]
    raw_states: list[RoutingState] = []
    win_meta: list[tuple[float, str]] = []

    for ws, we in win_edges:
        v_state, v_conf, v_reason = classify_vocal_interval(vocal_pitch_track, audio, sample_rate, ws, we)
        has_vocal_event = any(ev.offset_s > ws and ev.onset_s < we for ev in vocal_events)
        inst_in_win = [ev for ev in instrumental_events if ev.offset_s > ws and ev.onset_s < we]

        # Polyphonic chord-strumming guard: >= 3 simultaneous distinct pitches with moderate vocal confidence
        if candidate_track is not None and v_state in (RoutingState.LEAD_SINGING, RoutingState.MELODIC_VOCAL) and v_conf < 0.72:
            sim_pitches = {
                int(round(c.pitch_midi))
                for c in candidate_track.candidates
                if c.offset_s > ws and c.onset_s < we and c.confidence >= 0.35
            }
            if len(sim_pitches) >= 3:
                v_state = RoutingState.UNKNOWN
                v_reason = f"chordal_strum_density={len(sim_pitches)}"

        # Rule 1: Lead singing has strict priority over overlapping instruments
        if v_state in (RoutingState.LEAD_SINGING, RoutingState.MELODIC_VOCAL) and (has_vocal_event or v_conf >= 0.55):
            raw_states.append(v_state)
            win_meta.append((v_conf, v_reason))
        # Rule 2: Spoken/rap suppresses false pitched notes
        elif v_state == RoutingState.SPOKEN_OR_RAP:
            raw_states.append(RoutingState.SPOKEN_OR_RAP)
            win_meta.append((v_conf, v_reason))
        # Rule 3: Non-singing instrumental lead
        elif inst_in_win:
            max_inst_conf = max(ev.confidence for ev in inst_in_win)
            if max_inst_conf >= 0.45:
                raw_states.append(RoutingState.INSTRUMENTAL_LEAD)
                win_meta.append((round(max_inst_conf, 3), "instrumental_lead_active"))
            else:
                raw_states.append(RoutingState.UNKNOWN)
                win_meta.append((round(max_inst_conf, 3), "weak_instrumental_evidence"))
        elif v_state == RoutingState.UNKNOWN:
            raw_states.append(RoutingState.UNKNOWN)
            win_meta.append((v_conf, v_reason))
        else:
            raw_states.append(RoutingState.REST)
            win_meta.append((0.9, "rest_interval"))

    win_centers = np.array([0.5 * (ws + we) for ws, we in win_edges], dtype=np.float64)
    smoothed = _apply_hysteresis(raw_states, win_centers, min_dwell_s=0.18)

    # Merge contiguous windows with identical state into RoutingIntervals
    intervals: list[RoutingInterval] = []
    for idx, (ws, we) in enumerate(win_edges):
        st = smoothed[idx]
        conf, reason = win_meta[idx]
        if intervals and intervals[-1].state == st:
            prev = intervals[-1]
            intervals[-1] = RoutingInterval(
                start_s=prev.start_s,
                end_s=round(we, 4),
                state=st,
                confidence=round(0.5 * (prev.confidence + conf), 3),
                reason=prev.reason,
            )
        else:
            intervals.append(
                RoutingInterval(
                    start_s=round(ws, 4),
                    end_s=round(we, 4),
                    state=st,
                    confidence=round(conf, 3),
                    reason=reason,
                )
            )

    # Validate short vocal-gap fills: short INSTRUMENTAL_LEAD intervals sandwiched between singing
    # must pass coherent-phrase validation (>= 2 notes or >= 0.22s with conf >= 0.55), else REST.
    validated_intervals: list[RoutingInterval] = []
    for idx, iv in enumerate(intervals):
        if iv.state == RoutingState.INSTRUMENTAL_LEAD:
            prev_sing = idx > 0 and intervals[idx - 1].state in (RoutingState.LEAD_SINGING, RoutingState.MELODIC_VOCAL)
            next_sing = idx + 1 < len(intervals) and intervals[idx + 1].state in (RoutingState.LEAD_SINGING, RoutingState.MELODIC_VOCAL)
            if prev_sing and next_sing and (iv.end_s - iv.start_s) < 1.2:
                fill_notes = [ev for ev in instrumental_events if ev.offset_s > iv.start_s and ev.onset_s < iv.end_s]
                coherent = len(fill_notes) >= 2 or (
                    len(fill_notes) == 1
                    and (fill_notes[0].offset_s - fill_notes[0].onset_s) >= 0.22
                    and fill_notes[0].confidence >= 0.55
                )
                if coherent:
                    validated_intervals.append(
                        RoutingInterval(iv.start_s, iv.end_s, RoutingState.FILL_CANDIDATE, iv.confidence, "coherent_vocal_gap_fill")
                    )
                else:
                    validated_intervals.append(
                        RoutingInterval(iv.start_s, iv.end_s, RoutingState.REST, 0.85, "weak_fill_rejected")
                    )
                continue
        validated_intervals.append(iv)

    # Filter primary SourceNoteEvents strictly by validated RoutingIntervals
    selected_events: list[SourceNoteEvent] = []
    for iv in validated_intervals:
        if iv.state in (RoutingState.LEAD_SINGING, RoutingState.MELODIC_VOCAL):
            for ev in vocal_events:
                mid_t = 0.5 * (ev.onset_s + ev.offset_s)
                if iv.start_s <= mid_t <= iv.end_s:
                    selected_events.append(ev)
        elif iv.state in (RoutingState.INSTRUMENTAL_LEAD, RoutingState.FILL_CANDIDATE):
            for ev in instrumental_events:
                mid_t = 0.5 * (ev.onset_s + ev.offset_s)
                if iv.start_s <= mid_t <= iv.end_s:
                    selected_events.append(ev)
        # SPOKEN_OR_RAP, REST, UNKNOWN emit no primary notes

    # Deduplicate and sort chronologically
    seen_ids: set[str] = set()
    final_events: list[SourceNoteEvent] = []
    for ev in sorted(selected_events, key=lambda e: (e.onset_s, e.offset_s)):
        if ev.id not in seen_ids:
            seen_ids.add(ev.id)
            final_events.append(ev)

    return validated_intervals, final_events
