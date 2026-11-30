"""Guitar fretboard pitch-to-(string, fret) mapping with explicit octave-shift tracking."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from music_engine.schemas.contracts import ArrangementEvent, SourceNoteEvent


STANDARD_TUNING = [40, 45, 50, 55, 59, 64]  # String 6 (low E2) .. String 1 (high E4)


@dataclass(frozen=True)
class FretCandidate:
    string: int  # 1 (high E) .. 6 (low E)
    fret_relative_to_capo: int
    absolute_fret: int


def enumerate_fret_candidates(
    pitch_midi: int,
    tuning: list[int] | None = None,
    capo: int = 0,
    max_fret: int = 19,
) -> list[FretCandidate]:
    """Enumerate all valid (string, fret) positions using f = p - o[s] - c."""
    active_tuning = tuning or list(STANDARD_TUNING)
    candidates: list[FretCandidate] = []
    for idx, open_pitch in enumerate(active_tuning):
        string_num = 6 - idx  # idx 0 -> string 6 (low E), idx 5 -> string 1 (high E)
        fret_rel = pitch_midi - open_pitch - capo
        abs_fret = pitch_midi - open_pitch
        if 0 <= fret_rel <= max_fret and 0 <= abs_fret <= 24:
            candidates.append(
                FretCandidate(
                    string=string_num,
                    fret_relative_to_capo=fret_rel,
                    absolute_fret=abs_fret,
                )
            )
    return candidates


def fit_pitch_to_guitar_range(
    pitch_midi: int,
    tuning: list[int] | None = None,
    capo: int = 0,
    max_fret: int = 19,
) -> tuple[int, int]:
    """Return (adjusted_midi, octave_shift) without silent pitch modification."""
    active_tuning = tuning or list(STANDARD_TUNING)
    min_pitch = min(active_tuning) + capo
    max_pitch = max(active_tuning) + capo + max_fret

    shift = 0
    adjusted = pitch_midi
    while adjusted < min_pitch:
        adjusted += 12
        shift += 1
    while adjusted > max_pitch:
        adjusted -= 12
        shift -= 1
    return adjusted, shift


def map_notes_to_fretboard_baseline(
    notes: list[SourceNoteEvent],
    tuning: list[int] | None = None,
    capo: int = 0,
    max_fret: int = 19,
) -> list[ArrangementEvent]:
    """Phase 2 continuity-aware greedy fretboard mapper (upgraded to DP in Phase 4)."""
    active_tuning = tuning or list(STANDARD_TUNING)
    arranged: list[ArrangementEvent] = []
    prev_fret: int | None = None
    prev_string: int | None = None

    for note in notes:
        rounded_midi = int(round(note.pitch_midi))
        playable_midi, oct_shift = fit_pitch_to_guitar_range(rounded_midi, active_tuning, capo, max_fret)
        cands = enumerate_fret_candidates(playable_midi, active_tuning, capo, max_fret)
        if not cands:
            continue

        def _cost(c: FretCandidate) -> float:
            if prev_fret is None or prev_string is None:
                # Prefer middle-low playable neck (frets 0..7) initially
                return abs(c.fret_relative_to_capo - 3) * 0.5
            fret_move = abs(c.fret_relative_to_capo - prev_fret)
            str_move = abs(c.string - prev_string) * 0.6
            return fret_move + str_move

        best = min(cands, key=_cost)
        prev_fret = best.fret_relative_to_capo
        prev_string = best.string

        arranged.append(
            ArrangementEvent(
                source_note_id=note.id,
                pitch_midi=playable_midi,
                string=best.string,
                fret_relative_to_capo=best.fret_relative_to_capo,
                absolute_fret=best.absolute_fret,
                left_hand_finger=None,
                onset_s=note.onset_s,
                offset_s=note.offset_s,
                role=note.role,
                technique=None,
                octave_shift=oct_shift,
                confidence=note.confidence,
            )
        )

    return arranged


@dataclass(frozen=True)
class PlayabilityWarning:
    """Explicit warning for string/fret mismatch, unplayable stretch, or octave realisation."""

    source_note_id: str
    code: str
    message: str


def validate_tab_realisation(
    arrangement: list[ArrangementEvent],
    source_notes: list[SourceNoteEvent],
    tuning: list[int] | None = None,
    capo: int = 0,
    max_fret: int = 19,
) -> list[PlayabilityWarning]:
    """Verify standard/custom tuning string-fret-pitch consistency and flag playability limits."""
    active_tuning = tuning or list(STANDARD_TUNING)
    src_by_id = {n.id: n for n in source_notes}
    warnings: list[PlayabilityWarning] = []

    for idx, ev in enumerate(arrangement):
        open_pitch = active_tuning[6 - ev.string]
        expected_midi = open_pitch + ev.absolute_fret
        if expected_midi != ev.pitch_midi:
            warnings.append(
                PlayabilityWarning(
                    ev.source_note_id,
                    "pitch_fret_mismatch",
                    f"String {ev.string} fret {ev.absolute_fret} yields MIDI {expected_midi}, expected {ev.pitch_midi}.",
                )
            )
        if ev.absolute_fret - capo != ev.fret_relative_to_capo or ev.fret_relative_to_capo < 0 or ev.fret_relative_to_capo > max_fret:
            warnings.append(
                PlayabilityWarning(
                    ev.source_note_id,
                    "unavailable_fret",
                    f"Fret relative to capo ({ev.fret_relative_to_capo}) is outside playable range [0, {max_fret}].",
                )
            )
        src = src_by_id.get(ev.source_note_id)
        if src is not None and (ev.octave_shift != 0 or int(round(src.pitch_midi)) != ev.pitch_midi):
            warnings.append(
                PlayabilityWarning(
                    ev.source_note_id,
                    "octave_realisation",
                    f"Source MIDI {src.pitch_midi:.1f} realised at octave_shift={ev.octave_shift} (MIDI {ev.pitch_midi}).",
                )
            )
        if idx > 0:
            prev = arrangement[idx - 1]
            gap_s = max(0.0, ev.onset_s - prev.offset_s)
            if (
                prev.fret_relative_to_capo > 0
                and ev.fret_relative_to_capo > 0
                and abs(ev.fret_relative_to_capo - prev.fret_relative_to_capo) > 5
                and gap_s < 0.20
            ):
                warnings.append(
                    PlayabilityWarning(
                        ev.source_note_id,
                        "unplayable_stretch",
                        f"Rapid fret jump {prev.fret_relative_to_capo}->{ev.fret_relative_to_capo} in {gap_s*1000:.0f} ms.",
                    )
                )
    return warnings


def _ergonomic_transition_cost(
    prev: FretCandidate,
    curr: FretCandidate,
    gap_s: float,
) -> float:
    """Compute ergonomic movement cost between consecutive fret positions."""
    # Phrase boundary (>0.5s rest) relaxes hand-position movement penalty
    if gap_s > 0.5:
        return abs(curr.fret_relative_to_capo - 3) * 0.2

    fret_diff = abs(curr.fret_relative_to_capo - prev.fret_relative_to_capo)
    # Open strings don't force full hand shift, but still have string-change cost
    if curr.fret_relative_to_capo == 0 or prev.fret_relative_to_capo == 0:
        fret_cost = fret_diff * 0.25
    else:
        fret_cost = float(fret_diff)
        if fret_diff > 4:
            fret_cost += (fret_diff - 4) * 2.5  # Penalize excessive position jumps

    string_diff = abs(curr.string - prev.string)
    return fret_cost + string_diff * 0.75


def _unary_position_cost(cand: FretCandidate) -> float:
    open_bonus = -0.35 if cand.fret_relative_to_capo == 0 else 0.0
    high_fret_penalty = max(0, cand.fret_relative_to_capo - 12) * 0.6
    return abs(cand.fret_relative_to_capo - 4) * 0.15 + high_fret_penalty + open_bonus


def _assign_finger(fret_rel: int, hand_anchor: int) -> int | None:
    if fret_rel == 0:
        return None
    offset = fret_rel - hand_anchor + 1
    return max(1, min(4, offset))


def map_notes_to_fretboard_dp(
    notes: list[SourceNoteEvent],
    tuning: list[int] | None = None,
    capo: int = 0,
    max_fret: int = 19,
) -> list[ArrangementEvent]:
    """Sequence-level Viterbi/DP fretboard optimizer minimizing ergonomic hand movement."""
    active_tuning = tuning or list(STANDARD_TUNING)
    if not notes:
        return []

    note_specs: list[tuple[SourceNoteEvent, int, int, list[FretCandidate]]] = []
    for note in notes:
        rounded = int(round(note.pitch_midi))
        playable_midi, oct_shift = fit_pitch_to_guitar_range(rounded, active_tuning, capo, max_fret)
        cands = enumerate_fret_candidates(playable_midi, active_tuning, capo, max_fret)
        if cands:
            note_specs.append((note, playable_midi, oct_shift, cands))

    if not note_specs:
        return []

    n = len(note_specs)
    dp_costs: list[list[float]] = []
    back_ptrs: list[list[int]] = []

    first_cands = note_specs[0][3]
    dp_costs.append([_unary_position_cost(c) for c in first_cands])
    back_ptrs.append([-1] * len(first_cands))

    for i in range(1, n):
        prev_note = note_specs[i - 1][0]
        curr_note = note_specs[i][0]
        gap_s = max(0.0, curr_note.onset_s - prev_note.offset_s)
        prev_cands = note_specs[i - 1][3]
        curr_cands = note_specs[i][3]

        row_costs: list[float] = []
        row_back: list[int] = []
        for c in curr_cands:
            unary = _unary_position_cost(c)
            best_val = float("inf")
            best_j = 0
            for j, p in enumerate(prev_cands):
                total = dp_costs[i - 1][j] + _ergonomic_transition_cost(p, c, gap_s) + unary
                if total < best_val:
                    best_val = total
                    best_j = j
            row_costs.append(best_val)
            row_back.append(best_j)
        dp_costs.append(row_costs)
        back_ptrs.append(row_back)

    # Backtrack optimal sequence
    chosen_indices = [0] * n
    chosen_indices[-1] = min(range(len(dp_costs[-1])), key=lambda k: dp_costs[-1][k])
    for i in range(n - 2, -1, -1):
        chosen_indices[i] = back_ptrs[i + 1][chosen_indices[i + 1]]

    arranged: list[ArrangementEvent] = []
    for i, (note, playable_midi, oct_shift, cands) in enumerate(note_specs):
        best = cands[chosen_indices[i]]
        hand_anchor = max(1, best.fret_relative_to_capo - 1) if best.fret_relative_to_capo > 0 else 1

        technique: str | None = None
        if i > 0:
            prev_arr = arranged[-1]
            gap_s = max(0.0, note.onset_s - prev_arr.offset_s)
            fret_delta = best.fret_relative_to_capo - prev_arr.fret_relative_to_capo
            if prev_arr.string == best.string and gap_s <= 0.12 and 1 <= abs(fret_delta) <= 5:
                if (
                    len(note.pitch_curve) >= 2
                    and gap_s <= 0.04
                    and 1 <= abs(fret_delta) <= 3
                    and prev_arr.fret_relative_to_capo > 0
                    and best.fret_relative_to_capo > 0
                ):
                    technique = "hammer_on" if fret_delta > 0 else "pull_off"
                else:
                    technique = "slide_up" if fret_delta > 0 else "slide_down"
            elif gap_s >= 0.25:
                technique = "cut"

        # Evidence-based vibrato hint when pitch_curve shows sustained oscillation (>= 0.18 st std, >= 0.25s)
        if technique is None and len(note.pitch_curve) >= 8 and (note.offset_s - note.onset_s) >= 0.25:
            curve_pitches = np.array([pt.pitch_midi for pt in note.pitch_curve], dtype=np.float32)
            if float(np.std(curve_pitches)) >= 0.18:
                technique = "vibrato"

        arranged.append(
            ArrangementEvent(
                source_note_id=note.id,
                pitch_midi=playable_midi,
                string=best.string,
                fret_relative_to_capo=best.fret_relative_to_capo,
                absolute_fret=best.absolute_fret,
                left_hand_finger=_assign_finger(best.fret_relative_to_capo, hand_anchor),
                onset_s=note.onset_s,
                offset_s=note.offset_s,
                role=note.role,
                technique=technique,
                octave_shift=oct_shift,
                confidence=note.confidence,
            )
        )

    return arranged


@dataclass(frozen=True)
class PlayabilityWarning:
    """Explicit warning for string/fret mismatch, unplayable stretch, or octave realisation."""

    source_note_id: str
    code: str
    message: str


def validate_tab_realisation(
    arrangement: list[ArrangementEvent],
    source_notes: list[SourceNoteEvent],
    tuning: list[int] | None = None,
    capo: int = 0,
    max_fret: int = 19,
) -> list[PlayabilityWarning]:
    """Verify standard/custom tuning string-fret-pitch consistency and flag playability limits."""
    active_tuning = tuning or list(STANDARD_TUNING)
    src_by_id = {n.id: n for n in source_notes}
    warnings: list[PlayabilityWarning] = []

    for idx, ev in enumerate(arrangement):
        open_pitch = active_tuning[6 - ev.string]
        expected_midi = open_pitch + ev.absolute_fret
        if expected_midi != ev.pitch_midi:
            warnings.append(
                PlayabilityWarning(
                    ev.source_note_id,
                    "pitch_fret_mismatch",
                    f"String {ev.string} fret {ev.absolute_fret} yields MIDI {expected_midi}, expected {ev.pitch_midi}.",
                )
            )
        if ev.absolute_fret - capo != ev.fret_relative_to_capo or ev.fret_relative_to_capo < 0 or ev.fret_relative_to_capo > max_fret:
            warnings.append(
                PlayabilityWarning(
                    ev.source_note_id,
                    "unavailable_fret",
                    f"Fret relative to capo ({ev.fret_relative_to_capo}) is outside playable range [0, {max_fret}].",
                )
            )
        src = src_by_id.get(ev.source_note_id)
        if src is not None and (ev.octave_shift != 0 or int(round(src.pitch_midi)) != ev.pitch_midi):
            warnings.append(
                PlayabilityWarning(
                    ev.source_note_id,
                    "octave_realisation",
                    f"Source MIDI {src.pitch_midi:.1f} realised at octave_shift={ev.octave_shift} (MIDI {ev.pitch_midi}).",
                )
            )
        if idx > 0:
            prev = arrangement[idx - 1]
            gap_s = max(0.0, ev.onset_s - prev.offset_s)
            if (
                prev.fret_relative_to_capo > 0
                and ev.fret_relative_to_capo > 0
                and abs(ev.fret_relative_to_capo - prev.fret_relative_to_capo) > 5
                and gap_s < 0.20
            ):
                warnings.append(
                    PlayabilityWarning(
                        ev.source_note_id,
                        "unplayable_stretch",
                        f"Rapid fret jump {prev.fret_relative_to_capo}->{ev.fret_relative_to_capo} in {gap_s*1000:.0f} ms.",
                    )
                )
    return warnings

