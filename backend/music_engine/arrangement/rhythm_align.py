"""Soft beat/subdivision rhythmic alignment for TAB note events."""

from __future__ import annotations

import numpy as np

from music_engine.schemas.contracts import SourceNoteEvent


def align_notes_to_beat_grid(
    notes: list[SourceNoteEvent],
    beats_s: list[float],
    max_snap_s: float = 0.065,
) -> list[SourceNoteEvent]:
    """Gently snap note onsets/offsets toward a 16th-note grid when a stable beat grid exists.

    Leaves timing unchanged when beats are sparse or unstable (rubato/arrhythmic tracks).
    """
    if not notes or len(beats_s) < 6:
        return notes

    ibis = np.diff(beats_s)
    cv = float(np.std(ibis) / (np.mean(ibis) + 1e-6))
    if cv > 0.25:
        return notes

    grid: list[float] = []
    for i in range(len(beats_s) - 1):
        b0, b1 = beats_s[i], beats_s[i + 1]
        step = (b1 - b0) / 4.0
        for sub in range(4):
            grid.append(b0 + sub * step)
    grid.append(beats_s[-1])
    grid_arr = np.array(grid, dtype=np.float64)

    aligned: list[SourceNoteEvent] = []
    for n in notes:
        on = n.onset_s
        off = n.offset_s

        idx_on = int(np.argmin(np.abs(grid_arr - on)))
        if abs(float(grid_arr[idx_on]) - on) <= max_snap_s:
            on = float(grid_arr[idx_on])

        idx_off = int(np.argmin(np.abs(grid_arr - off)))
        if abs(float(grid_arr[idx_off]) - off) <= max_snap_s and float(grid_arr[idx_off]) > on + 0.08:
            off = float(grid_arr[idx_off])

        if aligned and on < aligned[-1].offset_s:
            on = aligned[-1].offset_s
        if off <= on + 0.05:
            off = on + max(0.08, n.offset_s - n.onset_s)

        aligned.append(n.model_copy(update={"onset_s": round(on, 4), "offset_s": round(off, 4)}))

    return aligned
