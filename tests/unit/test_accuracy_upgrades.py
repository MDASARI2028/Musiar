"""Unit tests for stem-ratio gating, syllable-onset splitting, and beat-grid alignment."""

from __future__ import annotations

import numpy as np

from music_engine.arrangement.rhythm_align import align_notes_to_beat_grid
from music_engine.schemas.contracts import SourceNoteEvent, VocalActivitySegment
from music_engine.vocal.activity import DSPVocalActivityBaseline
from music_engine.vocal.melody import PYINVocalBaselineAdapter, TorchCrepeVocalAdapter


def test_stem_ratio_gate_rejects_instrumental_bleed() -> None:
    sr = 16000
    t = np.linspace(0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    vocal_bleed = 0.03 * np.sin(2 * np.pi * 440.0 * t)
    loud_other = 0.30 * np.sin(2 * np.pi * 330.0 * t)

    segs = DSPVocalActivityBaseline().detect(
        vocal_bleed,
        sr,
        2.0,
        other_stem=loud_other,
        other_sr=sr,
    )
    assert len(segs) >= 1
    assert all(s.label == "instrumental" for s in segs)


def test_syllable_onset_splits_repeated_same_pitch_notes() -> None:
    sr = 16000
    t1 = np.linspace(0, 0.45, int(sr * 0.45), endpoint=False, dtype=np.float32)
    gap = np.zeros(int(sr * 0.04), dtype=np.float32)
    t2 = np.linspace(0, 0.45, int(sr * 0.45), endpoint=False, dtype=np.float32)
    # Two distinct "la - la" syllables on A4 (440 Hz)
    y = np.concatenate([
        0.3 * np.sin(2 * np.pi * 440.0 * t1),
        gap,
        0.3 * np.sin(2 * np.pi * 440.0 * t2),
    ]).astype(np.float32)

    va = [VocalActivitySegment(id="v1", start_s=0.0, end_s=len(y) / sr, label="singing_lead", confidence=0.9, singing_prob=0.9, source="test")]
    notes = PYINVocalBaselineAdapter().extract_notes(y, sr, va, [])
    assert len(notes) == 2
    assert all(abs(n.pitch_midi - 69.0) <= 0.5 for n in notes)


def test_beat_grid_alignment_snaps_jitter_and_preserves_rubato() -> None:
    beats = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    notes = [
        SourceNoteEvent(id="n1", onset_s=0.03, offset_s=0.48, pitch_midi=69.0, source="lead_vocal", role="vocal_melody", segment_type="vocal_led", confidence=0.9),
        SourceNoteEvent(id="n2", onset_s=0.52, offset_s=0.99, pitch_midi=71.0, source="lead_vocal", role="vocal_melody", segment_type="vocal_led", confidence=0.9),
    ]
    aligned = align_notes_to_beat_grid(notes, beats)
    assert aligned[0].onset_s == 0.0
    assert aligned[0].offset_s == 0.5
    assert aligned[1].onset_s == 0.5
    assert aligned[1].offset_s == 1.0

    # Sparse/rubato beats (< 6 beats) -> unchanged
    rubato = align_notes_to_beat_grid(notes, [0.0, 0.7])
    assert rubato[0].onset_s == 0.03


def test_torchcrepe_neural_vocal_f0_adapter() -> None:
    adapter = TorchCrepeVocalAdapter()
    assert adapter.is_configured() is True

    sr = 16000
    t = np.linspace(0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    y = np.where(t < 1.0, 0.3 * np.sin(2 * np.pi * 440.0 * t), 0.3 * np.sin(2 * np.pi * 523.25 * t)).astype(np.float32)
    va = [VocalActivitySegment(id="v1", start_s=0.0, end_s=2.0, label="singing_lead", confidence=0.95, singing_prob=0.95, source="test")]

    notes = adapter.extract_notes(y, sr, va, [])
    assert len(notes) >= 2
    assert any(abs(n.pitch_midi - 69.0) <= 0.6 for n in notes)
    assert any(abs(n.pitch_midi - 72.0) <= 0.6 for n in notes)
    assert notes[0].provenance[0].model_name == "torchcrepe"

    segs, full_notes = adapter.detect_activity_and_extract_notes(y, sr, 2.0, [])
    assert any(s.label == "singing_lead" and s.source == "torchcrepe_full" for s in segs)
    assert len(full_notes) >= 2
