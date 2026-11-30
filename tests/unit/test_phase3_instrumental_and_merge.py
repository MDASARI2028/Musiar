"""Phase 3 unit tests: vocal-overlap priority, fill filtering, ambiguity detection, and boundary merge."""

from __future__ import annotations

import numpy as np

from music_engine.arrangement.adaptive_merge import merge_adaptive_melody_timeline
from music_engine.melody.fills import select_confident_fills
from music_engine.melody.instrumental import DSPSalienceInstrumentalBaseline
from music_engine.schemas.contracts import SourceNoteEvent, VocalActivitySegment


def _make_note(nid: str, onset: float, offset: float, midi: float, source: str, role: str, seg_type: str, conf: float = 0.85) -> SourceNoteEvent:
    return SourceNoteEvent(
        id=nid,
        onset_s=onset,
        offset_s=offset,
        pitch_midi=midi,
        source=source,
        role=role,
        segment_type=seg_type,  # type: ignore[arg-type]
        confidence=conf,
    )


def test_vocal_priority_overrides_overlapping_instrumental_solo() -> None:
    """Covers E2E Scenario #4: active lead vocal suppresses overlapping instrumental solo."""
    va = [
        VocalActivitySegment(id="va-1", start_s=0.0, end_s=2.0, label="singing_lead", confidence=0.9, singing_prob=0.9, source="test"),
    ]
    vocal_notes = [_make_note("v1", 0.2, 1.5, 69.0, "lead_vocal", "vocal_melody", "vocal_led")]
    inst_notes = [_make_note("i1", 0.3, 1.4, 76.0, "instrumental_lead", "instrumental_lead", "instrumental_led")]

    _, merged = merge_adaptive_melody_timeline(va, vocal_notes, inst_notes, [])
    assert len(merged) == 1
    assert merged[0].id == "v1"
    assert merged[0].role == "vocal_melody"


def test_fill_selector_rejects_single_low_confidence_accompaniment_blip() -> None:
    """Covers E2E Scenario #8: vocal pause with no clear fill leaves gap empty."""
    va = [
        VocalActivitySegment(id="va-1", start_s=0.0, end_s=2.0, label="singing_lead", confidence=0.9, singing_prob=0.9, source="test"),
        VocalActivitySegment(id="va-2", start_s=2.0, end_s=3.5, label="instrumental", confidence=0.7, singing_prob=0.1, source="test"),
        VocalActivitySegment(id="va-3", start_s=3.5, end_s=6.0, label="singing_lead", confidence=0.9, singing_prob=0.9, source="test"),
    ]
    # Only 1 weak blip in the pause -> should NOT be promoted to a fill
    weak_blip = [_make_note("i1", 2.4, 2.6, 60.0, "instrumental_lead", "instrumental_lead", "instrumental_led", conf=0.4)]
    leads, fills = select_confident_fills(va, weak_blip)
    assert leads == []
    assert fills == []

    # Clear 2-note coherent phrase in pause -> promoted to instrumental_fill
    clear_fill = [
        _make_note("f1", 2.2, 2.6, 64.0, "instrumental_lead", "instrumental_lead", "instrumental_led", conf=0.85),
        _make_note("f2", 2.6, 3.1, 67.0, "instrumental_lead", "instrumental_lead", "instrumental_led", conf=0.88),
    ]
    leads2, fills2 = select_confident_fills(va, clear_fill)
    assert leads2 == []
    assert len(fills2) == 2
    assert all(n.role == "instrumental_fill" for n in fills2)


def test_ambiguous_competing_instrumental_leads_marked_uncertain() -> None:
    """Covers E2E Scenario #9: competing equal-salience non-harmonic leads -> uncertain."""
    sr = 22050
    t = np.linspace(0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    # Two equal-amplitude non-harmonic lead tones (e.g., 440 Hz and 622.25 Hz tritone)
    mono = (0.25 * np.sin(2 * np.pi * 440.0 * t) + 0.25 * np.sin(2 * np.pi * 622.25 * t)).astype(np.float32)
    va = [VocalActivitySegment(id="va-1", start_s=0.0, end_s=2.0, label="instrumental", confidence=0.8, singing_prob=0.1, source="test")]

    notes, ambiguous_ids = DSPSalienceInstrumentalBaseline().extract_lead(mono, sr, va)
    assert "va-1" in ambiguous_ids
    assert notes == []

    updated_va, merged = merge_adaptive_melody_timeline(va, [], notes, [], ambiguous_segment_ids=ambiguous_ids)
    assert updated_va[0].label == "uncertain"
    assert merged == []


def test_boundary_dedup_prevents_duplicate_transition_notes() -> None:
    va = [
        VocalActivitySegment(id="va-1", start_s=0.0, end_s=1.0, label="instrumental", confidence=0.8, singing_prob=0.1, source="test"),
        VocalActivitySegment(id="va-2", start_s=1.0, end_s=2.0, label="singing_lead", confidence=0.9, singing_prob=0.9, source="test"),
    ]
    inst = [_make_note("i1", 0.5, 1.04, 64.0, "instrumental_lead", "instrumental_lead", "instrumental_led")]
    voc = [_make_note("v1", 1.0, 1.8, 69.0, "lead_vocal", "vocal_melody", "vocal_led")]
    _, merged = merge_adaptive_melody_timeline(va, voc, inst, [])
    assert len(merged) == 2
    assert merged[0].offset_s <= merged[1].onset_s
