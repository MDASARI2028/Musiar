"""Phase 2 benchmark: compares FCPE + Basic Pitch + Event Decoder against Phase 0 baseline."""

from __future__ import annotations

import gc
import json
from pathlib import Path

from music_engine.audio.decoder import decode_audio_file
from music_engine.evaluation.observability import StageProfiler
from music_engine.melody.basic_pitch_adapter import BasicPitchCandidateEstimator
from music_engine.melody.event_decoder import decode_melody_events
from music_engine.melody.fcpe_adapter import FCPEPitchEstimator

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "benchmarks" / "manifest.json"


def _note_f1(events: list, ref_notes: list[dict], tol_s: float = 0.10) -> dict:
    if not ref_notes:
        return {"precision": 1.0 if not events else 0.0, "recall": 1.0, "f1": 1.0 if not events else 0.0, "false_notes": len(events)}
    if not events:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "false_notes": 0}
    used = set()
    tp = 0
    for ref in ref_notes:
        r_on, r_m = float(ref["onset_s"]), float(ref["midi_pitch"])
        for idx, ev in enumerate(events):
            if idx in used:
                continue
            if abs(ev.onset_s - r_on) <= tol_s and abs(ev.pitch_midi - r_m) <= 0.5:
                used.add(idx)
                tp += 1
                break
    p = tp / len(events)
    r = tp / len(ref_notes)
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4), "false_notes": max(0, len(events) - tp)}


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    fcpe = FCPEPitchEstimator()
    bp = BasicPitchCandidateEstimator()

    rows = []
    for ex in manifest["excerpts"]:
        d = decode_audio_file(ROOT / ex["audio_relpath"], max_duration_s=60.0, max_upload_mb=50.0)
        mono = d.to_mono()
        prof = StageProfiler(f"phase2_{ex['id']}")
        with prof.stage("fcpe"):
            pitch_track = fcpe.predict(mono, d.sample_rate, d.timebase, allow_research=True)
        with prof.stage("basic_pitch"):
            cand_track = bp.predict_candidates(mono, d.sample_rate, d.timebase, allow_research=False)
        with prof.stage("event_decoder"):
            events, phrases = decode_melody_events(pitch_track, mono, d.sample_rate, candidate_track=cand_track)

        s = prof.summary(d.metadata.duration_s)
        ev_100 = _note_f1(events, ex["reference_notes"], tol_s=0.10)
        rows.append({
            "excerpt": ex["id"],
            "ref_notes": len(ex["reference_notes"]),
            "pred_notes": len(events),
            "phrases": len(phrases),
            "f1_100ms": ev_100["f1"],
            "false_notes": ev_100["false_notes"],
            "runtime_s": s["total_duration_s"],
            "rtf": s["rtf"],
            "peak_rss_mb": s["peak_rss_mb"],
        })

    del fcpe, bp
    gc.collect()
    out_path = ROOT / "benchmarks" / "phase2_decoder_report.json"
    out_path.write_text(json.dumps({"rows": rows}, indent=2), encoding="utf-8")
    print(json.dumps({"rows": rows}, indent=2))


if __name__ == "__main__":
    main()
