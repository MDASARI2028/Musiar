"""Playable six-string acoustic guitar chord voicing generator & voice-leading scorer."""

from __future__ import annotations

from dataclasses import dataclass

from music_engine.schemas.contracts import ChordEvent, ChordVoicing


STANDARD_TUNING = [40, 45, 50, 55, 59, 64]  # E2 A2 D3 G3 B3 E4

# Common open/movable CAGED shapes relative to nut/capo: (quality, root_string_idx_0_to_5, frets_6, label)
# -1 means muted string.
_SHAPE_TEMPLATES: list[tuple[str, int, list[int], str]] = [
    # E-shape barre / open E
    ("maj", 0, [0, 2, 2, 1, 0, 0], "E-shape"),
    ("min", 0, [0, 2, 2, 0, 0, 0], "Em-shape"),
    ("7", 0, [0, 2, 0, 1, 0, 0], "E7-shape"),
    ("maj7", 0, [0, 2, 1, 1, 0, 0], "Emaj7-shape"),
    ("min7", 0, [0, 2, 0, 0, 0, 0], "Em7-shape"),
    ("sus4", 0, [0, 2, 2, 2, 0, 0], "Esus4-shape"),
    # A-shape barre / open A
    ("maj", 1, [-1, 0, 2, 2, 2, 0], "A-shape"),
    ("min", 1, [-1, 0, 2, 2, 1, 0], "Am-shape"),
    ("7", 1, [-1, 0, 2, 0, 2, 0], "A7-shape"),
    ("maj7", 1, [-1, 0, 2, 1, 2, 0], "Amaj7-shape"),
    ("min7", 1, [-1, 0, 2, 0, 1, 0], "Am7-shape"),
    ("sus2", 1, [-1, 0, 2, 2, 0, 0], "Asus2-shape"),
    ("sus4", 1, [-1, 0, 2, 2, 3, 0], "Asus4-shape"),
    ("dim", 1, [-1, 0, 1, 2, 1, -1], "Adim-shape"),
    # D-shape open/compact
    ("maj", 2, [-1, -1, 0, 2, 3, 2], "D-shape"),
    ("min", 2, [-1, -1, 0, 2, 3, 1], "Dm-shape"),
    ("7", 2, [-1, -1, 0, 2, 1, 2], "D7-shape"),
    ("maj7", 2, [-1, -1, 0, 2, 2, 2], "Dmaj7-shape"),
    ("min7", 2, [-1, -1, 0, 2, 1, 1], "Dm7-shape"),
    ("sus2", 2, [-1, -1, 0, 2, 3, 0], "Dsus2-shape"),
    ("sus4", 2, [-1, -1, 0, 2, 3, 3], "Dsus4-shape"),
    ("dim", 2, [-1, -1, 0, 1, 3, 1], "Ddim-shape"),
    ("aug", 2, [-1, -1, 0, 3, 3, 2], "Daug-shape"),
    # C-shape (open C = root 0 on A string at fret 3, so offset -3 from open A-string shapes)
    ("maj", 1, [-1, 3, 2, 0, 1, 0], "C-open-shape"),
    ("maj7", 1, [-1, 3, 2, 0, 0, 0], "Cmaj7-open-shape"),
    ("7", 1, [-1, 3, 2, 3, 1, 0], "C7-open-shape"),
    # G-shape (open G = root 7 on low E string at fret 3)
    ("maj", 0, [3, 2, 0, 0, 0, 3], "G-open-shape"),
    ("7", 0, [3, 2, 0, 0, 0, 1], "G7-open-shape"),
    ("aug", 0, [3, 2, 1, 0, 0, 3], "Gaug-open-shape"),
]


def is_playable_shape(frets: list[int], max_fret: int = 15, max_span: int = 4) -> bool:
    """Validate physical playability: valid fret range, <=4 fretted fingers, <=4 fret span."""
    if len(frets) != 6:
        return False
    fretted = [f for f in frets if f > 0]
    if any(f < -1 or f > max_fret for f in frets):
        return False
    if not fretted:
        return True
    if max(frets) > max_fret:
        return False
    if (max(fretted) - min(fretted)) > max_span:
        return False
    # Barre on lowest fretted note counts as 1 finger; check distinct non-barre fingers <= 4
    min_f = min(fretted)
    non_barre = [f for f in fretted if f > min_f]
    if len(non_barre) + 1 > 4 and len(fretted) > 4:
        return False
    return True


def _enumerate_candidates_for_chord(
    root_pc: int,
    quality: str,
    tuning: list[int],
    capo: int,
) -> list[tuple[list[int], str]]:
    candidates: list[tuple[list[int], str]] = []
    for tpl_qual, root_str_idx, shape, label in _SHAPE_TEMPLATES:
        if tpl_qual != quality:
            continue

        open_pc = (tuning[root_str_idx] + capo) % 12
        if label.startswith("C-open"):
            # C-open has root at fret 3 on A string
            shift = (root_pc - ((open_pc + 3) % 12)) % 12
        elif label.startswith("G-open") or label.startswith("G7-open") or label.startswith("Gaug-open"):
            # G-open has root at fret 3 on low E string
            shift = (root_pc - ((open_pc + 3) % 12)) % 12
        else:
            shift = (root_pc - open_pc) % 12

        if shift == 0:
            frets = list(shape)
        else:
            # Only transpose movable shapes (or shapes with no open strings when shifted)
            frets = [(-1 if f == -1 else f + shift) for f in shape]

        if is_playable_shape(frets):
            pos_label = f"{label} (fret {min([f for f in frets if f > 0], default=0)})"
            candidates.append((frets, pos_label))

    # Fallback: if no exact quality template matched (e.g. aug/dim edge), try major/minor triad
    if not candidates and quality not in ("maj", "min"):
        fallback_q = "min" if "min" in quality or quality == "dim" else "maj"
        return _enumerate_candidates_for_chord(root_pc, fallback_q, tuning, capo)

    return candidates


def _voicing_distance(a: list[int], b: list[int]) -> float:
    a_frets = [f for f in a if f > 0]
    b_frets = [f for f in b if f > 0]
    a_center = sum(a_frets) / len(a_frets) if a_frets else 0.0
    b_center = sum(b_frets) / len(b_frets) if b_frets else 0.0
    return abs(a_center - b_center)


def generate_voicings(
    chords: list[ChordEvent],
    tuning: list[int] | None = None,
    capo: int = 0,
) -> list[ChordVoicing]:
    """Select playable guitar voicings minimizing hand-position movement across the progression."""
    active_tuning = tuning or list(STANDARD_TUNING)
    voicings: list[ChordVoicing] = []
    prev_frets: list[int] | None = None

    for chord in chords:
        cands = _enumerate_candidates_for_chord(chord.root_pc, chord.quality, active_tuning, capo)
        if not cands:
            continue

        def _score(item: tuple[list[int], str]) -> float:
            frets, _ = item
            open_bonus = -0.5 * sum(1 for f in frets if f == 0)
            avg_fret = sum(f for f in frets if f > 0) / max(1, sum(1 for f in frets if f > 0))
            vl = _voicing_distance(prev_frets, frets) if prev_frets is not None else 0.0
            return vl + 0.25 * avg_fret + open_bonus

        cands.sort(key=_score)
        best_frets, best_label = cands[0]
        vl_cost = round(_voicing_distance(prev_frets, best_frets), 3) if prev_frets is not None else 0.0
        prev_frets = best_frets

        voicings.append(
            ChordVoicing(
                chord_event_id=chord.id,
                tuning=active_tuning,
                capo=capo,
                frets=best_frets,
                fingers=[],
                position_name=best_label,
                voice_leading_cost=vl_cost,
                is_recommended=True,
            )
        )

    return voicings
