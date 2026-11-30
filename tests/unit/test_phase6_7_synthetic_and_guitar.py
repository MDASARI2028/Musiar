"""Phase 6 & Phase 7 unit tests: synthetic mix generator, zero-leakage splits, and TAB validation."""

from __future__ import annotations

import numpy as np

from music_engine.evaluation.synthetic_mix import (
    SyntheticStemSpec,
    generate_synthetic_mix,
    split_by_source_group,
)
from music_engine.guitar.fretboard import map_notes_to_fretboard_dp, validate_tab_realisation
from music_engine.schemas.contracts import PitchPoint, SourceNoteEvent


def _ev(eid: str, s: float, e: float, midi: float, source: str = "vocal", curve: list[PitchPoint] | None = None) -> SourceNoteEvent:
    return SourceNoteEvent(
        id=eid,
        onset_s=s,
        offset_s=e,
        pitch_midi=midi,
        pitch_curve=curve or [],
        source=source,
        role="lead_melody",
        segment_type="vocal_led" if source == "vocal" else "instrumental_led",
        confidence=0.90,
    )


def test_synthetic_mix_preserves_labels_and_lead_priority() -> None:
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    v_audio = 0.3 * np.sin(2 * np.pi * 440.0 * t)
    i_audio = 0.3 * np.sin(2 * np.pi * 330.0 * t)
    b_audio = 0.2 * np.sin(2 * np.pi * 554.37 * t)

    stems = [
        SyntheticStemSpec("s1", "singer_a", "lead_vocal", v_audio, sr, [_ev("v1", 0.05, 0.50, 69.0, "vocal")]),
        SyntheticStemSpec("s1", "singer_b", "backing_vocal", b_audio, sr, [_ev("b1", 0.05, 0.50, 73.0, "vocal")]),
        SyntheticStemSpec(
            "s1",
            "guitar",
            "instrumental_lead",
            i_audio,
            sr,
            [
                _ev("i_overlap", 0.10, 0.40, 64.0, "instrumental_lead"),
                _ev("i_solo", 0.60, 0.95, 64.0, "instrumental_lead"),
            ],
        ),
    ]
    mix = generate_synthetic_mix(stems, sample_rate=sr, reverb_wet=0.15, seed=42)
    assert mix.mix_audio.shape == (sr, 2)
    gt_ids = [n.id for n in mix.ground_truth_notes]
    assert gt_ids == ["v1", "i_solo"]


def test_split_by_source_group_prevents_leakage() -> None:
    items = [{"source_id": f"song_{i // 3}", "window": i} for i in range(30)]
    train, val, test = split_by_source_group(items, group_key="source_id", seed=42)
    g_train = {x["source_id"] for x in train}
    g_val = {x["source_id"] for x in val}
    g_test = {x["source_id"] for x in test}
    assert g_train.isdisjoint(g_val)
    assert g_train.isdisjoint(g_test)
    assert g_val.isdisjoint(g_test)
    assert len(train) + len(val) + len(test) == len(items)


def test_guitar_realisation_techniques_and_playability_validation() -> None:
    vib_curve = [
        PitchPoint(time_s=round(0.40 + 0.02 * k, 3), pitch_midi=round(64.0 + 0.35 * np.sin(k), 3), confidence=0.9)
        for k in range(18)
    ]
    notes = [
        _ev("n1", 0.05, 0.25, 64.0),  # E4
        _ev("n2", 0.27, 0.39, 66.0),  # F#4 (20ms gap -> hammer_on or slide_up)
        _ev("n3", 0.40, 0.80, 64.0, curve=vib_curve),  # E4 with vibrato
        _ev("n4", 0.82, 1.10, 88.0),  # High E6 -> triggers octave_shift warning
    ]
    tab = map_notes_to_fretboard_dp(notes, capo=0)
    assert len(tab) == 4
    assert tab[1].technique in {"hammer_on", "slide_up"}
    assert tab[2].technique in {"vibrato", "pull_off", "slide_down"}

    warnings = validate_tab_realisation(tab, notes, capo=0)
    codes = {w.code for w in warnings}
    assert "pitch_fret_mismatch" not in codes
    assert "unavailable_fret" not in codes
    assert "octave_realisation" in codes
