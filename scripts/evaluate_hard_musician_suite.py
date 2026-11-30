"""Hard musician-designed test suite: 8 challenging real-world musical edge cases."""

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
from music_engine.schemas.contracts import SourceNoteEvent, VocalActivitySegment
from music_engine.structure.segmenter import propose_sections
from music_engine.vocal.melody import PYINVocalBaselineAdapter


def _synth_guitar_chord_with_strum(
    segments: list[tuple[float, float, str, list[float]]],
    sr: int = 22050,
    add_strum_noise: bool = True,
) -> np.ndarray:
    rng = np.random.default_rng(99)
    chunks = []
    for t0, t1, _lbl, freqs in segments:
        dur = t1 - t0
        t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
        sig = np.zeros_like(t)
        for idx, f in enumerate(freqs):
            env = np.exp(-0.5 * t)
            amp = 0.25 if idx == 0 else 0.17
            sig += amp * env * (np.sin(2 * np.pi * f * t) + 0.28 * np.sin(2 * np.pi * 2 * f * t) + 0.1 * np.sin(2 * np.pi * 3 * f * t))
        if add_strum_noise:
            burst_len = min(len(t), int(0.025 * sr))
            sig[:burst_len] += (0.08 * rng.standard_normal(burst_len) * np.linspace(1.0, 0.0, burst_len)).astype(np.float32)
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


def run_hard_chord_tests() -> list[dict]:
    sr = 22050
    cases = [
        (
            "H1_open_D_subset_trap_E_D_A_E",
            [
                (0.0, 2.0, "E:maj", [82.41, 164.81, 207.65, 246.94]),
                (2.0, 4.0, "D:maj", [146.83, 220.00, 293.66, 369.99]),
                (4.0, 6.0, "A:maj", [110.00, 220.00, 277.18, 329.63]),
                (6.0, 8.0, "E:maj", [82.41, 164.81, 207.65, 246.94]),
            ],
        ),
        (
            "H2_jazz_ii_V_I_vi_Dm7_G7_Cmaj7_Am7",
            [
                (0.0, 2.0, "D:min7", [146.83, 220.00, 261.63, 349.23]),
                (2.0, 4.0, "G:7", [98.00, 196.00, 246.94, 349.23]),
                (4.0, 6.0, "C:maj7", [130.81, 246.94, 329.63, 392.00]),
                (6.0, 8.0, "A:min7", [110.00, 220.00, 261.63, 329.63, 392.00]),
            ],
        ),
        (
            "H3_fast_offbeat_harmonic_rhythm",
            [
                (0.0, 0.75, "C:maj", [130.81, 261.63, 329.63, 392.00]),
                (0.75, 1.50, "G:maj", [98.00, 196.00, 246.94, 293.66]),
                (1.50, 2.25, "A:min", [110.00, 220.00, 261.63, 329.63]),
                (2.25, 3.50, "F:maj", [87.31, 174.61, 220.00, 261.63]),
            ],
        ),
        (
            "H4_slash_chord_walkdown_C_GoverB_Am_F",
            [
                (0.0, 1.8, "C:maj", [130.81, 261.63, 329.63, 392.00]),
                (1.8, 3.6, "G:maj", [123.47, 196.00, 293.66, 392.00]),
                (3.6, 5.4, "A:min", [110.00, 220.00, 261.63, 329.63]),
                (5.4, 7.2, "F:maj", [87.31, 174.61, 220.00, 261.63]),
            ],
        ),
        (
            "H5_modal_mixture_C_Fm_Ab_G",
            [
                (0.0, 1.8, "C:maj", [130.81, 261.63, 329.63, 392.00]),
                (1.8, 3.6, "F:min", [87.31, 174.61, 207.65, 261.63]),
                (3.6, 5.4, "G#:maj", [103.83, 207.65, 261.63, 311.13]),
                (5.4, 7.2, "G:maj", [98.00, 196.00, 246.94, 293.66]),
            ],
        ),
    ]

    out = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for name, segs in cases:
            mono = _synth_guitar_chord_with_strum(segs, sr=sr, add_strum_noise=True)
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
            extra = {}
            if name == "H4_slash_chord_walkdown_C_GoverB_Am_F" and len(chords) >= 2:
                extra["g_over_b_inversion"] = chords[1].inversion
                extra["g_over_b_bass_midi"] = chords[1].bass_midi

            out.append(
                {
                    "test": name,
                    "ref": ref_lbl,
                    "pred": [c.display_name for c in chords],
                    "root": round(float(scores["root"]), 4),
                    "majmin": round(float(scores["majmin"]), 4),
                    "sevenths": round(float(scores["sevenths"]), 4),
                    **extra,
                }
            )
    return out


def run_hard_tab_tests() -> list[dict]:
    sr = 22050
    out = []

    t_seg = lambda d: np.linspace(0, d, int(sr * d), endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(7)
    s_intro = 0.3 * np.sin(2 * np.pi * 196.0 * t_seg(1.5))
    s_voc1 = 0.35 * np.sin(2 * np.pi * 440.0 * t_seg(2.0)) + 0.05 * np.sin(2 * np.pi * 164.81 * t_seg(2.0))
    s_gap_noise = (0.04 * rng.standard_normal(int(sr * 1.5))).astype(np.float32)
    s_voc2 = 0.35 * np.sin(2 * np.pi * 493.88 * t_seg(1.5))
    s_fill = np.concatenate([
        0.3 * np.sin(2 * np.pi * 329.63 * t_seg(0.75)),
        0.3 * np.sin(2 * np.pi * 392.00 * t_seg(0.75)),
    ])
    s_voc3 = 0.35 * np.sin(2 * np.pi * 523.25 * t_seg(1.5))
    mono6 = np.concatenate([s_intro, s_voc1, s_gap_noise, s_voc2, s_fill, s_voc3]).astype(np.float32)

    va6 = [
        VocalActivitySegment(id="va-1", start_s=0.0, end_s=1.5, label="instrumental", confidence=0.9, singing_prob=0.05, source="test"),
        VocalActivitySegment(id="va-2", start_s=1.5, end_s=3.5, label="singing_lead", confidence=0.92, singing_prob=0.92, source="test"),
        VocalActivitySegment(id="va-3", start_s=3.5, end_s=5.0, label="instrumental", confidence=0.7, singing_prob=0.1, source="test"),
        VocalActivitySegment(id="va-4", start_s=5.0, end_s=6.5, label="singing_lead", confidence=0.92, singing_prob=0.92, source="test"),
        VocalActivitySegment(id="va-5", start_s=6.5, end_s=8.0, label="instrumental", confidence=0.85, singing_prob=0.1, source="test"),
        VocalActivitySegment(id="va-6", start_s=8.0, end_s=9.5, label="singing_lead", confidence=0.92, singing_prob=0.92, source="test"),
    ]
    v_notes6 = PYINVocalBaselineAdapter().extract_notes(mono6, sr, va6, [])
    i_notes6, amb6 = DSPSalienceInstrumentalBaseline().extract_lead(mono6, sr, va6)
    leads6, fills6 = select_confident_fills(va6, i_notes6)
    _, merged6 = merge_adaptive_melody_timeline(va6, v_notes6, leads6, fills6, amb6)
    roles6 = [n.role for n in merged6]
    gap_notes = [n for n in merged6 if 3.55 <= n.onset_s <= 4.95]
    out.append(
        {
            "test": "H6_full_song_arc_routing_and_fill_abstention",
            "roles": roles6,
            "empty_gap_notes": len(gap_notes),
            "strict_pass": (
                "instrumental_lead" in roles6
                and "vocal_melody" in roles6
                and "instrumental_fill" in roles6
                and len(gap_notes) == 0
            ),
        }
    )

    high_note = SourceNoteEvent(
        id="hi-1", onset_s=0.0, offset_s=0.6, pitch_midi=91.0,
        source="lead_vocal", role="vocal_melody", segment_type="vocal_led", confidence=0.9
    )
    arr7 = map_notes_to_fretboard_dp([high_note])
    out.append(
        {
            "test": "H7_out_of_range_soprano_octave_shift",
            "pitch_midi": arr7[0].pitch_midi,
            "octave_shift": arr7[0].octave_shift,
            "strict_pass": arr7[0].pitch_midi == 79 and arr7[0].octave_shift == -1,
        }
    )

    scale = [64, 66, 67, 69, 71, 72, 74, 76]
    notes8 = [
        SourceNoteEvent(
            id=f"s-{i}", onset_s=i * 0.25, offset_s=(i + 1) * 0.25, pitch_midi=float(p),
            source="instrumental_lead", role="instrumental_lead", segment_type="instrumental_led", confidence=0.9
        )
        for i, p in enumerate(scale)
    ]
    arr8 = map_notes_to_fretboard_dp(notes8)
    pitch_exact = all(STANDARD_TUNING[6 - a.string] + a.absolute_fret == int(n.pitch_midi) for a, n in zip(arr8, notes8))
    max_jump = max(abs(arr8[i].fret_relative_to_capo - arr8[i - 1].fret_relative_to_capo) for i in range(1, len(arr8)))
    out.append(
        {
            "test": "H8_scalar_run_pitch_invariance_and_ergonomics",
            "positions": [(a.string, a.fret_relative_to_capo) for a in arr8],
            "max_fret_jump": max_jump,
            "strict_pass": pitch_exact and max_jump <= 4,
        }
    )

    return out


def main() -> None:
    print(json.dumps({"hard_chord_tests": run_hard_chord_tests(), "hard_tab_tests": run_hard_tab_tests()}, indent=2))


if __name__ == "__main__":
    main()
