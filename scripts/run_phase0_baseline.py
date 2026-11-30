"""Phase 0 reproducible baseline runner: generates local fixtures, runs baseline, saves metrics."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from music_engine.audio.decoder import decode_audio_file
from music_engine.evaluation.observability import StageProfiler
from music_engine.features.extractor import extract_features
from music_engine.guitar.fretboard import map_notes_to_fretboard_dp
from music_engine.melody.fills import select_confident_fills
from music_engine.melody.instrumental import DSPSalienceInstrumentalBaseline
from music_engine.rhythm.analyzer import estimate_tempo_and_beats
from music_engine.arrangement.adaptive_merge import merge_adaptive_melody_timeline
from music_engine.arrangement.rhythm_align import align_notes_to_beat_grid
from music_engine.vocal.activity import DSPVocalActivityBaseline
from music_engine.vocal.melody import PYINVocalBaselineAdapter, TorchCrepeVocalAdapter


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "benchmarks" / "manifest.json"
OUT_DIR = ROOT / "benchmarks" / "baseline_outputs"


def _midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def _harmonic_tone(t: np.ndarray, freq_hz: np.ndarray | float, amp: float = 0.25) -> np.ndarray:
    if isinstance(freq_hz, (int, float)):
        phase = 2.0 * np.pi * float(freq_hz) * t
    else:
        dt = t[1] - t[0] if len(t) > 1 else 1.0 / 44100.0
        phase = 2.0 * np.pi * np.cumsum(freq_hz) * dt
    sig = 0.65 * np.sin(phase) + 0.25 * np.sin(2.0 * phase) + 0.10 * np.sin(3.0 * phase)
    return (amp * sig).astype(np.float32)


def _ensure_fixtures(manifest: dict) -> None:
    sr = int(manifest["sample_rate"])
    rng = np.random.default_rng(42)

    for ex in manifest["excerpts"]:
        wav_path = ROOT / ex["audio_relpath"]
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        if wav_path.exists():
            continue

        n = int(round(float(ex["duration_s"]) * sr))
        t = np.arange(n, dtype=np.float32) / float(sr)
        audio = np.zeros(n, dtype=np.float32)
        ex_id = ex["id"]

        if ex_id == "vocal_continuity_vibrato_gap":
            # E4 0.10-0.90 with 55ms consonant drop at 0.45-0.505, then G4 1.00-2.10 with vibrato
            m1 = (t >= 0.10) & (t < 0.90) & ~((t >= 0.45) & (t < 0.505))
            audio[m1] += _harmonic_tone(t[m1] - 0.10, _midi_to_hz(64), 0.30)
            m2 = (t >= 1.00) & (t < 2.10)
            vib_hz = _midi_to_hz(67) * (2.0 ** (0.35 * np.sin(2.0 * np.pi * 5.5 * (t[m2] - 1.00)) / 12.0))
            audio[m2] += _harmonic_tone(t[m2] - 1.00, vib_hz, 0.30)
        elif ex_id == "repeated_same_pitch_reattack":
            for s, e, p in [(0.15, 0.55, 69), (0.60, 1.05, 69), (1.10, 1.75, 72)]:
                m = (t >= s) & (t < e)
                env = np.minimum(1.0, (t[m] - s) / 0.02) * np.minimum(1.0, (e - t[m]) / 0.02)
                audio[m] += _harmonic_tone(t[m] - s, _midi_to_hz(p), 0.30) * env.astype(np.float32)
        elif ex_id == "vocal_plus_overlapping_guitar":
            for s, e, p in [(0.15, 1.00, 64), (1.05, 1.95, 66)]:
                m = (t >= s) & (t < e)
                audio[m] += _harmonic_tone(t[m] - s, _midi_to_hz(p), 0.32)
            # Soft overlapping guitar accompaniment
            m_bg = (t >= 0.20) & (t < 2.00)
            audio[m_bg] += _harmonic_tone(t[m_bg], _midi_to_hz(52), 0.10)
        elif ex_id == "instrumental_lead_over_chords":
            # Low chordal pad + prominent higher melody
            audio += _harmonic_tone(t, _midi_to_hz(48), 0.07) + _harmonic_tone(t, _midi_to_hz(55), 0.07)
            for s, e, p in [(0.10, 0.70, 64), (0.75, 1.35, 67), (1.40, 2.05, 69)]:
                m = (t >= s) & (t < e)
                audio[m] += _harmonic_tone(t[m] - s, _midi_to_hz(p), 0.30)
        elif ex_id == "unpitched_speech_rest_abstention":
            # Unpitched consonant-like noise bursts
            burst = rng.normal(0.0, 0.08, size=n).astype(np.float32)
            gate = (((t >= 0.2) & (t < 0.5)) | ((t >= 0.8) & (t < 1.2))).astype(np.float32)
            audio = burst * gate

        stereo = np.stack([audio, audio], axis=1)
        sf.write(str(wav_path), stereo, sr, subtype="PCM_16")


def run_baseline() -> dict:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    _ensure_fixtures(manifest)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for ex in manifest["excerpts"]:
        ex_id = ex["id"]
        wav_path = ROOT / ex["audio_relpath"]
        profiler = StageProfiler(f"baseline_{ex_id}")

        with profiler.stage("decode"):
            decoded = decode_audio_file(wav_path, max_duration_s=60.0, max_upload_mb=50.0)
            mono = decoded.to_mono()

        with profiler.stage("features_and_beats"):
            features = extract_features(mono, decoded.sample_rate)
            beats_s, _, _, _ = estimate_tempo_and_beats(features)

        with profiler.stage("vocal_baseline"):
            crepe = TorchCrepeVocalAdapter()
            if crepe.is_configured():
                vocal_activity, vocal_notes = crepe.detect_activity_and_extract_notes(
                    vocal_audio=mono,
                    sample_rate=decoded.sample_rate,
                    duration_s=decoded.metadata.duration_s,
                    beats_s=beats_s,
                )
                vocal_model = "torchcrepe_tiny"
            else:
                vocal_activity = DSPVocalActivityBaseline().detect(mono, decoded.sample_rate, decoded.metadata.duration_s)
                vocal_notes = PYINVocalBaselineAdapter().extract_notes(mono, decoded.sample_rate, vocal_activity, beats_s)
                vocal_model = "pyin_baseline"

        with profiler.stage("instrumental_baseline"):
            raw_inst, ambiguous_ids = DSPSalienceInstrumentalBaseline().extract_lead(mono, decoded.sample_rate, vocal_activity)
            inst_leads, inst_fills = select_confident_fills(vocal_activity, raw_inst)

        with profiler.stage("merge_and_fretboard"):
            _, source_notes = merge_adaptive_melody_timeline(
                vocal_activity=vocal_activity,
                vocal_notes=vocal_notes,
                instrumental_lead_notes=inst_leads,
                instrumental_fill_notes=inst_fills,
                ambiguous_segment_ids=ambiguous_ids,
            )
            source_notes = align_notes_to_beat_grid(source_notes, beats_s)
            tab_events = map_notes_to_fretboard_dp(source_notes)

        summary = profiler.summary(audio_duration_s=decoded.metadata.duration_s)
        output_payload = {
            "id": ex_id,
            "category": ex["category"],
            "vocal_model": vocal_model,
            "reference_note_count": len(ex["reference_notes"]),
            "predicted_note_count": len(source_notes),
            "tab_event_count": len(tab_events),
            "source_notes": [n.model_dump() for n in source_notes],
            "metrics": summary,
        }
        (OUT_DIR / f"{ex_id}.json").write_text(json.dumps(output_payload, indent=2), encoding="utf-8")

        rows.append(
            {
                "id": ex_id,
                "category": ex["category"],
                "vocal_model": vocal_model,
                "audio_duration_s": round(decoded.metadata.duration_s, 3),
                "runtime_s": summary["total_duration_s"],
                "rtf": summary["rtf"],
                "peak_rss_mb": summary["peak_rss_mb"],
                "ref_notes": len(ex["reference_notes"]),
                "pred_notes": len(source_notes),
                "tab_events": len(tab_events),
            }
        )

    metrics_json = ROOT / "benchmarks" / "baseline_metrics.json"
    metrics_csv = ROOT / "benchmarks" / "baseline_metrics.csv"
    metrics_json.write_text(json.dumps({"rows": rows}, indent=2), encoding="utf-8")

    with metrics_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return {"rows": rows}


if __name__ == "__main__":
    result = run_baseline()
    print(json.dumps(result, indent=2))
