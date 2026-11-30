"""Phase 1 CPU benchmark: compares TorchCrepe, FCPE, and Basic Pitch one model at a time."""

from __future__ import annotations

import csv
import gc
import json
from pathlib import Path

import numpy as np

from music_engine.audio.decoder import decode_audio_file
from music_engine.evaluation.observability import StageProfiler
from music_engine.melody.basic_pitch_adapter import BasicPitchCandidateEstimator
from music_engine.melody.fcpe_adapter import FCPEPitchEstimator
from music_engine.melody.torchcrepe_adapter import TorchCrepePitchEstimator

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "benchmarks" / "manifest.json"


def _hz_to_midi(hz: np.ndarray) -> np.ndarray:
    out = np.zeros_like(hz, dtype=np.float64)
    mask = hz > 0.0
    out[mask] = 69.0 + 12.0 * np.log2(hz[mask] / 440.0)
    return out


def _eval_f0_rpa(times_s: np.ndarray, f0_hz: np.ndarray, voiced: np.ndarray, ref_notes: list[dict]) -> dict:
    if not ref_notes:
        false_voiced = float(np.mean(voiced)) if len(voiced) else 0.0
        return {"rpa_50c": None, "voiced_rate_on_rest": round(false_voiced, 4)}

    pred_midi = _hz_to_midi(f0_hz)
    total = 0
    hits = 0
    for ref in ref_notes:
        s, e, m = float(ref["onset_s"]), float(ref["offset_s"]), float(ref["midi_pitch"])
        mask = (times_s >= s) & (times_s <= e)
        if not np.any(mask):
            continue
        total += int(np.sum(mask))
        ok = mask & voiced & (np.abs(pred_midi - m) <= 0.5)
        hits += int(np.sum(ok))
    rpa = round(hits / total, 4) if total > 0 else 0.0
    return {"rpa_50c": rpa, "voiced_rate_on_rest": None}


def _eval_note_f1(candidates: list, ref_notes: list[dict], tol_s: float = 0.10) -> dict:
    if not ref_notes:
        return {"precision": 1.0 if not candidates else 0.0, "recall": 1.0, "f1": 1.0 if not candidates else 0.0, "false_notes": len(candidates)}
    if not candidates:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "false_notes": 0}

    used = set()
    tp = 0
    for ref in ref_notes:
        r_on, r_m = float(ref["onset_s"]), float(ref["midi_pitch"])
        for idx, c in enumerate(candidates):
            if idx in used:
                continue
            if abs(c.onset_s - r_on) <= tol_s and abs(c.pitch_midi - r_m) <= 0.5:
                used.add(idx)
                tp += 1
                break
    p = tp / len(candidates)
    r = tp / len(ref_notes)
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4), "false_notes": max(0, len(candidates) - tp)}


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    decoded_items = []
    for ex in manifest["excerpts"]:
        d = decode_audio_file(ROOT / ex["audio_relpath"], max_duration_s=60.0, max_upload_mb=50.0)
        decoded_items.append((ex, d))

    rows: list[dict] = []

    # 1. TorchCrepe (approved_candidate)
    crepe = TorchCrepePitchEstimator()
    for ex, d in decoded_items:
        prof = StageProfiler(f"torchcrepe_{ex['id']}")
        with prof.stage("predict"):
            track = crepe.predict(d.to_mono(), d.sample_rate, d.timebase, allow_research=False)
        s = prof.summary(d.metadata.duration_s)
        ev = _eval_f0_rpa(track.times_s, track.f0_hz, track.voiced, ex["reference_notes"])
        rows.append({
            "model": "torchcrepe_tiny",
            "excerpt": ex["id"],
            "runtime_s": s["total_duration_s"],
            "rtf": s["rtf"],
            "peak_rss_mb": s["peak_rss_mb"],
            "rpa_50c": ev["rpa_50c"],
            "voiced_rate_on_rest": ev["voiced_rate_on_rest"],
            "note_f1_100ms": None,
            "pred_count": int(np.sum(track.voiced)),
        })
    del crepe
    gc.collect()

    # 2. FCPE (evaluation_only -> allow_research=True)
    fcpe = FCPEPitchEstimator()
    for ex, d in decoded_items:
        prof = StageProfiler(f"fcpe_{ex['id']}")
        with prof.stage("predict"):
            track = fcpe.predict(d.to_mono(), d.sample_rate, d.timebase, allow_research=True)
        s = prof.summary(d.metadata.duration_s)
        ev = _eval_f0_rpa(track.times_s, track.f0_hz, track.voiced, ex["reference_notes"])
        rows.append({
            "model": "fcpe",
            "excerpt": ex["id"],
            "runtime_s": s["total_duration_s"],
            "rtf": s["rtf"],
            "peak_rss_mb": s["peak_rss_mb"],
            "rpa_50c": ev["rpa_50c"],
            "voiced_rate_on_rest": ev["voiced_rate_on_rest"],
            "note_f1_100ms": None,
            "pred_count": int(np.sum(track.voiced)),
        })
    del fcpe
    gc.collect()

    # 3. Basic Pitch ONNX (approved_candidate)
    bp = BasicPitchCandidateEstimator()
    for ex, d in decoded_items:
        prof = StageProfiler(f"basic_pitch_{ex['id']}")
        with prof.stage("predict_candidates"):
            cand_track = bp.predict_candidates(d.to_mono(), d.sample_rate, d.timebase, allow_research=False)
        s = prof.summary(d.metadata.duration_s)
        ev = _eval_note_f1(cand_track.candidates, ex["reference_notes"], tol_s=0.10)
        rows.append({
            "model": "basic_pitch_onnx",
            "excerpt": ex["id"],
            "runtime_s": s["total_duration_s"],
            "rtf": s["rtf"],
            "peak_rss_mb": s["peak_rss_mb"],
            "rpa_50c": None,
            "voiced_rate_on_rest": None,
            "note_f1_100ms": ev["f1"],
            "pred_count": len(cand_track.candidates),
        })
    del bp
    gc.collect()

    out_json = ROOT / "benchmarks" / "phase1_comparison_report.json"
    out_csv = ROOT / "benchmarks" / "phase1_comparison_report.csv"
    out_json.write_text(json.dumps({"rows": rows}, indent=2), encoding="utf-8")
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps({"rows": rows}, indent=2))


if __name__ == "__main__":
    main()
