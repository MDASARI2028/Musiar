"""Strict multi-song quantitative accuracy benchmark across 10 diverse song fixtures."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import mir_eval
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from music_engine.arrangement.adaptive_merge import merge_adaptive_melody_timeline
from music_engine.audio.decoder import decode_audio_file
from music_engine.features.extractor import extract_features
from music_engine.guitar.fretboard import STANDARD_TUNING, map_notes_to_fretboard_dp
from music_engine.harmony.chords import apply_repeated_section_consistency, decode_chords
from music_engine.melody.fills import select_confident_fills
from music_engine.melody.instrumental import DSPSalienceInstrumentalBaseline
from music_engine.rhythm.analyzer import estimate_key_hypotheses, estimate_tempo_and_beats
from music_engine.structure.segmenter import propose_sections
from music_engine.vocal.activity import DSPVocalActivityBaseline
from music_engine.vocal.melody import PYINVocalBaselineAdapter


def _synth_rich_chord_track(segments: list[tuple[float, float, str, list[float]]], sr: int = 22050) -> np.ndarray:
    chunks = []
    for t0, t1, _lbl, freqs in segments:
        dur = t1 - t0
        t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
        sig = np.zeros_like(t)
        for idx, f in enumerate(freqs):
            amp = 0.24 if idx == 0 else 0.18
            # Fundamental + 2nd/3rd harmonics with gentle guitar-like envelope
            env = np.exp(-0.35 * t)
            sig += amp * env * (np.sin(2 * np.pi * f * t) + 0.3 * np.sin(2 * np.pi * 2 * f * t))
        chunks.append(sig)
    return np.concatenate(chunks)


def _to_mireval_label(display_name: str, quality: str) -> str:
    root = display_name
    for suffix in ("maj7", "min7", "m7", "sus2", "sus4", "dim", "aug", "7", "m"):
        if display_name.endswith(suffix) and suffix != "":
            root = display_name[: -len(suffix)]
            break
    q_map = {"maj": "maj", "min": "min", "dim": "dim", "aug": "aug", "sus2": "sus2", "sus4": "sus4", "7": "7", "maj7": "maj7", "min7": "min7"}
    return f"{root}:{q_map.get(quality, 'maj')}"


def eval_chord_songs() -> list[dict]:
    sr = 22050
    # Note: bass + full triad frequencies
    songs = [
        (
            "song1_pop_G_D_Em_C",
            [
                (0.0, 2.0, "G:maj", [98.00, 196.00, 246.94, 293.66, 392.00]),
                (2.0, 4.0, "D:maj", [146.83, 220.00, 293.66, 369.99]),
                (4.0, 6.0, "E:min", [82.41, 164.81, 246.94, 329.63]),
                (6.0, 8.0, "C:maj", [130.81, 261.63, 329.63, 392.00]),
            ],
        ),
        (
            "song2_minor_offbeat_Am_F_C_G",
            [
                (0.0, 1.7, "A:min", [110.00, 220.00, 261.63, 329.63]),
                (1.7, 3.3, "F:maj", [87.31, 174.61, 220.00, 261.63]),
                (3.3, 5.1, "C:maj", [130.81, 261.63, 329.63, 392.00]),
                (5.1, 7.0, "G:maj", [98.00, 196.00, 246.94, 293.66]),
            ],
        ),
        (
            "song3_jazz_Dm7_G7_Cmaj7_Am7",
            [
                (0.0, 2.0, "D:min7", [146.83, 220.00, 261.63, 349.23]),
                (2.0, 4.0, "G:7", [98.00, 196.00, 246.94, 349.23]),
                (4.0, 6.0, "C:maj7", [130.81, 246.94, 329.63, 392.00]),
                (6.0, 8.0, "A:min7", [110.00, 220.00, 261.63, 329.63, 392.00]),
            ],
        ),
        (
            "song4_nondiatonic_rock_E_D_A_E",
            [
                (0.0, 2.0, "E:maj", [82.41, 164.81, 207.65, 246.94]),
                (2.0, 4.0, "D:maj", [146.83, 220.00, 293.66, 369.99]),
                (4.0, 6.0, "A:maj", [110.00, 220.00, 277.18, 329.63]),
                (6.0, 8.0, "E:maj", [82.41, 164.81, 207.65, 246.94]),
            ],
        ),
        (
            "song5_waltz_3_4_C_G_F_C",
            [
                (0.0, 1.5, "C:maj", [130.81, 261.63, 329.63, 392.00]),
                (1.5, 3.0, "G:maj", [98.00, 196.00, 246.94, 293.66]),
                (3.0, 4.5, "F:maj", [87.31, 174.61, 220.00, 261.63]),
                (4.5, 6.0, "C:maj", [130.81, 261.63, 329.63, 392.00]),
            ],
        ),
    ]

    results = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for name, segs in songs:
            mono = _synth_rich_chord_track(segs, sr=sr)
            wav_path = Path(tmpdir) / f"{name}.wav"
            sf.write(str(wav_path), np.stack([mono, mono], axis=1), sr, subtype="PCM_16")
            decoded = decode_audio_file(wav_path)
            feats = extract_features(decoded.to_mono(), decoded.sample_rate)
            beats_s, _, _, _ = estimate_tempo_and_beats(feats)
            keys = estimate_key_hypotheses(feats.chroma_cqt)
            secs = propose_sections(feats, decoded.metadata.duration_s)
            chords = decode_chords(feats, decoded.metadata.duration_s, beats_s, keys)
            chords = apply_repeated_section_consistency(chords, secs)

            ref_iv = np.array([[s[0], s[1]] for s in segs])
            ref_lbl = [s[2] for s in segs]
            est_iv = np.array([[c.start_s, c.end_s] for c in chords])
            est_lbl = [_to_mireval_label(c.display_name, c.quality) for c in chords]

            scores = mir_eval.chord.evaluate(ref_iv, ref_lbl, est_iv, est_lbl)
            results.append(
                {
                    "song": name,
                    "ref": ref_lbl,
                    "pred": [c.display_name for c in chords],
                    "root": round(float(scores["root"]), 4),
                    "majmin": round(float(scores["majmin"]), 4),
                    "sevenths": round(float(scores["sevenths"]), 4),
                }
            )
    return results


def eval_tab_songs() -> list[dict]:
    sr = 22050
    results = []

    # Song 6: Vocal melody with harmonics & vibrato + quiet BGM
    t = np.linspace(0, 3.0, sr * 3, endpoint=False, dtype=np.float32)
    vibrato = 4.0 * np.sin(2 * np.pi * 5.0 * t)
    f_mel = np.where(t < 1.5, 440.0 + vibrato, 523.25 + vibrato)
    phase = 2 * np.pi * np.cumsum(f_mel) / sr
    vocal = 0.3 * (np.sin(phase) + 0.25 * np.sin(2 * phase))
    bgm = 0.06 * np.sin(2 * np.pi * 110.0 * t)
    mono6 = (vocal + bgm).astype(np.float32)
    va6 = DSPVocalActivityBaseline().detect(mono6, sr, 3.0)
    notes6 = PYINVocalBaselineAdapter().extract_notes(mono6, sr, va6, [])
    arr6 = map_notes_to_fretboard_dp(notes6)
    pitches6 = [a.pitch_midi for a in arr6]
    pitch_ok6 = all(any(abs(p - tgt) <= 1 for tgt in (69, 72)) for p in pitches6) and len(pitches6) >= 2
    results.append({"song": "song6_vocal_vibrato_bgm", "notes": len(arr6), "pitches": pitches6, "strict_pass": pitch_ok6})

    # Song 7: Legato slide_up (3->5), slide_down (5->3), and cut (|)
    t08 = np.linspace(0, 0.8, int(sr * 0.8), endpoint=False, dtype=np.float32)
    sil = np.zeros(int(sr * 0.45), dtype=np.float32)
    mono7 = np.concatenate([
        0.3 * np.sin(2 * np.pi * 392.0 * t08),  # G4 (67, fret 3)
        0.3 * np.sin(2 * np.pi * 440.0 * t08),  # A4 (69, fret 5 -> slide_up)
        0.3 * np.sin(2 * np.pi * 392.0 * t08),  # G4 (67, fret 3 -> slide_down)
        sil,
        0.3 * np.sin(2 * np.pi * 392.0 * t08),  # G4 (67, fret 3 -> cut)
    ]).astype(np.float32)
    va7 = DSPVocalActivityBaseline().detect(mono7, sr, len(mono7) / sr)
    notes7 = PYINVocalBaselineAdapter().extract_notes(mono7, sr, va7, [])
    arr7 = map_notes_to_fretboard_dp(notes7)
    techs7 = [a.technique for a in arr7]
    strict7 = (
        [a.pitch_midi for a in arr7] == [67, 69, 67, 67]
        and techs7 == [None, "slide_up", "slide_down", "cut"]
        and all(STANDARD_TUNING[6 - a.string] + a.absolute_fret == a.pitch_midi for a in arr7)
    )
    results.append({"song": "song7_slides_and_cut", "pitches": [a.pitch_midi for a in arr7], "techniques": techs7, "strict_pass": strict7})

    # Song 8: Unpitched noise/spoken -> strict 0 notes
    rng = np.random.default_rng(123)
    mono8 = (0.15 * rng.standard_normal(sr * 2)).astype(np.float32)
    va8 = DSPVocalActivityBaseline().detect(mono8, sr, 2.0)
    notes8 = PYINVocalBaselineAdapter().extract_notes(mono8, sr, va8, [])
    inst8, amb8 = DSPSalienceInstrumentalBaseline().extract_lead(mono8, sr, va8)
    _, merged8 = merge_adaptive_melody_timeline(va8, notes8, inst8, [], amb8)
    results.append({"song": "song8_unpitched_abstention", "notes": len(merged8), "strict_pass": len(merged8) == 0})

    # Song 9: Competing equal-amplitude instrumental leads -> uncertain abstention (0 notes)
    t2 = np.linspace(0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    mono9 = (0.25 * np.sin(2 * np.pi * 440.0 * t2) + 0.25 * np.sin(2 * np.pi * 622.25 * t2)).astype(np.float32)
    va9 = DSPVocalActivityBaseline().detect(mono9, sr, 2.0)
    # Force instrumental segment check
    inst9, amb9 = DSPSalienceInstrumentalBaseline().extract_lead(mono9, sr, [va9[0].model_copy(update={"label": "instrumental"})])
    results.append({"song": "song9_competing_leads_abstain", "ambiguous_flagged": len(amb9) == 1, "notes": len(inst9), "strict_pass": len(amb9) == 1 and len(inst9) == 0})

    return results


def main() -> None:
    chord_res = eval_chord_songs()
    tab_res = eval_tab_songs()
    print(json.dumps({"chord_songs": chord_res, "tab_songs": tab_res}, indent=2))


if __name__ == "__main__":
    main()
