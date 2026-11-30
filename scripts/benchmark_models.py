"""Experiment #2: Benchmark Phase 1 chroma-template-Viterbi chord baseline using mir_eval."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import mir_eval
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from music_engine.audio.decoder import decode_audio_file
from music_engine.features.extractor import extract_features
from music_engine.harmony.chords import decode_chords
from music_engine.rhythm.analyzer import estimate_key_hypotheses, estimate_tempo_and_beats


def _to_mireval_label(display_name: str, quality: str) -> str:
    root = display_name
    for suffix in ("maj7", "min7", "m7", "sus2", "sus4", "dim", "aug", "7", "m"):
        if display_name.endswith(suffix) and suffix != "":
            root = display_name[: -len(suffix)]
            break
    q_map = {
        "maj": "maj",
        "min": "min",
        "dim": "dim",
        "aug": "aug",
        "sus2": "sus2",
        "sus4": "sus4",
        "7": "7",
        "maj7": "maj7",
        "min7": "min7",
    }
    return f"{root}:{q_map.get(quality, 'maj')}"


def main() -> None:
    sr = 22050
    ref_segments = [
        (0.0, 2.0, "G:maj", [196.00, 246.94, 293.66]),
        (2.0, 4.0, "D:maj", [146.83, 220.00, 293.66, 369.99]),
        (4.0, 6.0, "E:min", [164.81, 246.94, 329.63, 392.00]),
        (6.0, 8.0, "C:maj", [130.81, 261.63, 329.63, 392.00]),
    ]

    chunks = []
    for t0, t1, _lbl, freqs in ref_segments:
        dur = t1 - t0
        t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
        sig = sum(0.2 * np.sin(2 * np.pi * f * t) for f in freqs)
        chunks.append(sig)
    mono = np.concatenate(chunks)

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / "g_d_em_c.wav"
        sf.write(str(wav_path), np.stack([mono, mono], axis=1), sr, subtype="PCM_16")

        t_start = time.perf_counter()
        decoded = decode_audio_file(wav_path)
        feats = extract_features(decoded.to_mono(), decoded.sample_rate)
        beats_s, _, _, _ = estimate_tempo_and_beats(feats)
        key_hyps = estimate_key_hypotheses(feats.chroma_cqt)
        pred_events = decode_chords(feats, decoded.metadata.duration_s, beats_s, key_hyps)
        elapsed_s = time.perf_counter() - t_start

    ref_intervals = np.array([[s[0], s[1]] for s in ref_segments])
    ref_labels = [s[2] for s in ref_segments]

    est_intervals = np.array([[e.start_s, e.end_s] for e in pred_events])
    est_labels = [_to_mireval_label(e.display_name, e.quality) for e in pred_events]

    scores = mir_eval.chord.evaluate(ref_intervals, ref_labels, est_intervals, est_labels)
    report = {
        "experiment": "2_chroma_chord_baseline",
        "fixture": "synthetic_G_D_Em_C_8s",
        "runtime_s": round(elapsed_s, 4),
        "predicted": [{"start_s": e.start_s, "end_s": e.end_s, "label": e.display_name} for e in pred_events],
        "metrics": {
            "root": round(float(scores["root"]), 4),
            "majmin": round(float(scores["majmin"]), 4),
            "thirds": round(float(scores["thirds"]), 4),
            "triads": round(float(scores["triads"]), 4),
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
