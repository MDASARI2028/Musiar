"""Phase 5 release-gate benchmark: CPU latency per audio second & manifest licence audit."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from music_engine.audio.decoder import decode_audio_file
from music_engine.evaluation.metrics import audit_manifest_licenses
from music_engine.features.extractor import extract_features
from music_engine.guitar.fretboard import map_notes_to_fretboard_dp
from music_engine.guitar.voicings import generate_voicings
from music_engine.harmony.chords import decode_chords
from music_engine.rhythm.analyzer import estimate_key_hypotheses, estimate_tempo_and_beats
from music_engine.vocal.activity import DSPVocalActivityBaseline
from music_engine.vocal.melody import PYINVocalBaselineAdapter


def main() -> None:
    sr = 22050
    dur = 4.0
    t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    sig = (0.25 * np.sin(2 * np.pi * 440.0 * t) + 0.15 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / "bench_4s.wav"
        sf.write(str(wav_path), np.stack([sig, sig], axis=1), sr, subtype="PCM_16")

        t0 = time.perf_counter()
        decoded = decode_audio_file(wav_path)
        mono = decoded.to_mono()
        feats = extract_features(mono, decoded.sample_rate)
        beats, _, _, _ = estimate_tempo_and_beats(feats)
        keys = estimate_key_hypotheses(feats.chroma_cqt)
        chords = decode_chords(feats, dur, beats, keys)
        _ = generate_voicings(chords)
        chord_elapsed = time.perf_counter() - t0

        t1 = time.perf_counter()
        va = DSPVocalActivityBaseline().detect(mono, decoded.sample_rate, dur)
        notes = PYINVocalBaselineAdapter().extract_notes(mono, decoded.sample_rate, va, beats)
        _ = map_notes_to_fretboard_dp(notes)
        tab_elapsed = time.perf_counter() - t1

    audit = audit_manifest_licenses(Path("models/manifest.yaml"))
    print(
        json.dumps(
            {
                "phase5_release_gate_check": {
                    "audio_duration_s": dur,
                    "chord_mode_cpu_s": round(chord_elapsed, 4),
                    "tab_mode_cpu_s": round(tab_elapsed, 4),
                    "license_audit": audit,
                }
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
