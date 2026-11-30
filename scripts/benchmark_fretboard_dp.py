"""Experiment #8: Compare DP fretboard optimizer vs naive lowest-fret mapping."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from music_engine.guitar.fretboard import enumerate_fret_candidates, map_notes_to_fretboard_dp
from music_engine.schemas.contracts import SourceNoteEvent


def main() -> None:
    pitches = [64, 67, 69, 71, 72, 74, 76, 74, 72, 71, 69, 67]
    notes = [
        SourceNoteEvent(
            id=f"n-{i}",
            onset_s=i * 0.25,
            offset_s=(i + 1) * 0.25,
            pitch_midi=float(p),
            source="lead_vocal",
            role="vocal_melody",
            segment_type="vocal_led",
            confidence=0.9,
        )
        for i, p in enumerate(pitches)
    ]

    naive_cands = [min(enumerate_fret_candidates(p), key=lambda c: c.fret_relative_to_capo) for p in pitches]
    dp_arr = map_notes_to_fretboard_dp(notes)

    naive_fret_move = sum(abs(naive_cands[i].fret_relative_to_capo - naive_cands[i - 1].fret_relative_to_capo) for i in range(1, len(naive_cands)))
    dp_fret_move = sum(abs(dp_arr[i].fret_relative_to_capo - dp_arr[i - 1].fret_relative_to_capo) for i in range(1, len(dp_arr)))

    print(
        json.dumps(
            {
                "experiment": "8_fretboard_mapping_dp_vs_naive",
                "notes": len(notes),
                "naive_total_fret_movement": naive_fret_move,
                "dp_total_fret_movement": dp_fret_move,
                "dp_positions": [{"string": a.string, "fret": a.fret_relative_to_capo} for a in dp_arr],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
