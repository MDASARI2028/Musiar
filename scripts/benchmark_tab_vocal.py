"""Experiments #4 & #5: Benchmark Phase 2 vocal activity & pYIN vocal melody baseline."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from music_engine.guitar.fretboard import map_notes_to_fretboard_baseline
from music_engine.vocal.activity import DSPVocalActivityBaseline
from music_engine.vocal.melody import PYINVocalBaselineAdapter


def main() -> None:
    sr = 22050
    # 4s fixture: 0..1s silence/noise, 1..2.5s A4 (69), 2.5..4s B4 (71)
    t1 = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    t2 = np.linspace(0, 1.5, int(sr * 1.5), endpoint=False, dtype=np.float32)
    t3 = np.linspace(0, 1.5, int(sr * 1.5), endpoint=False, dtype=np.float32)

    rng = np.random.default_rng(0)
    seg1 = (0.02 * rng.standard_normal(t1.size)).astype(np.float32)
    seg2 = (0.3 * np.sin(2 * np.pi * 440.0 * t2)).astype(np.float32)
    seg3 = (0.3 * np.sin(2 * np.pi * 493.88 * t3)).astype(np.float32)
    mono = np.concatenate([seg1, seg2, seg3])

    t0 = time.perf_counter()
    va = DSPVocalActivityBaseline().detect(mono, sr, 4.0)
    notes = PYINVocalBaselineAdapter().extract_notes(mono, sr, va, [])
    arr = map_notes_to_fretboard_baseline(notes)
    elapsed = time.perf_counter() - t0

    print(
        json.dumps(
            {
                "experiments": ["4_singing_detector_baseline", "5_pyin_vocal_melody_baseline"],
                "runtime_s": round(elapsed, 4),
                "vocal_activity": [s.model_dump() for s in va],
                "detected_notes": [{"onset_s": n.onset_s, "offset_s": n.offset_s, "pitch_midi": n.pitch_midi} for n in notes],
                "arrangement_count": len(arr),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
