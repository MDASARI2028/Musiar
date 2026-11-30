"""Experiment #10: End-to-end adaptive routing (intro -> vocal -> fill -> vocal)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from music_engine.arrangement.adaptive_merge import merge_adaptive_melody_timeline
from music_engine.guitar.fretboard import map_notes_to_fretboard_baseline
from music_engine.melody.fills import select_confident_fills
from music_engine.schemas.contracts import SourceNoteEvent, VocalActivitySegment


def main() -> None:
    t0 = time.perf_counter()
    va = [
        VocalActivitySegment(id="va-1", start_s=0.0, end_s=2.0, label="instrumental", confidence=0.85, singing_prob=0.1, source="fixture"),
        VocalActivitySegment(id="va-2", start_s=2.0, end_s=5.0, label="singing_lead", confidence=0.92, singing_prob=0.92, source="fixture"),
        VocalActivitySegment(id="va-3", start_s=5.0, end_s=6.5, label="instrumental", confidence=0.8, singing_prob=0.1, source="fixture"),
        VocalActivitySegment(id="va-4", start_s=6.5, end_s=9.0, label="singing_lead", confidence=0.91, singing_prob=0.91, source="fixture"),
    ]
    vocal_notes = [
        SourceNoteEvent(id="v1", onset_s=2.1, offset_s=3.4, pitch_midi=69.0, source="lead_vocal", role="vocal_melody", segment_type="vocal_led", confidence=0.92),
        SourceNoteEvent(id="v2", onset_s=3.5, offset_s=4.9, pitch_midi=71.0, source="lead_vocal", role="vocal_melody", segment_type="vocal_led", confidence=0.9),
        SourceNoteEvent(id="v3", onset_s=6.6, offset_s=8.8, pitch_midi=72.0, source="lead_vocal", role="vocal_melody", segment_type="vocal_led", confidence=0.91),
    ]
    raw_inst = [
        SourceNoteEvent(id="i1", onset_s=0.1, offset_s=1.9, pitch_midi=64.0, source="instrumental_lead", role="instrumental_lead", segment_type="instrumental_led", confidence=0.85),
        # Overlapping solo during singing_lead (must be excluded by D-04!)
        SourceNoteEvent(id="i_overlap", onset_s=2.3, offset_s=3.2, pitch_midi=76.0, source="instrumental_lead", role="instrumental_lead", segment_type="instrumental_led", confidence=0.85),
        # Confident 2-note fill during 5.0..6.5 pause
        SourceNoteEvent(id="f1", onset_s=5.1, offset_s=5.7, pitch_midi=67.0, source="instrumental_lead", role="instrumental_lead", segment_type="instrumental_led", confidence=0.86),
        SourceNoteEvent(id="f2", onset_s=5.7, offset_s=6.3, pitch_midi=69.0, source="instrumental_lead", role="instrumental_lead", segment_type="instrumental_led", confidence=0.88),
    ]

    leads, fills = select_confident_fills(va, raw_inst)
    _, merged = merge_adaptive_melody_timeline(va, vocal_notes, leads, fills)
    tab = map_notes_to_fretboard_baseline(merged)
    elapsed = time.perf_counter() - t0

    print(
        json.dumps(
            {
                "experiment": "10_end_to_end_adaptive_routing",
                "runtime_s": round(elapsed, 6),
                "timeline_roles": [{"id": n.id, "onset_s": n.onset_s, "role": n.role, "pitch": n.pitch_midi} for n in merged],
                "tab_count": len(tab),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
