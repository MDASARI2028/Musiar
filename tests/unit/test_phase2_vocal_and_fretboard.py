"""Phase 2 unit tests: fretboard mapping, octave shifts, adapters, and vocal activity hysteresis."""

from __future__ import annotations

import numpy as np
import pytest

from music_engine.guitar.fretboard import (
    enumerate_fret_candidates,
    fit_pitch_to_guitar_range,
    map_notes_to_fretboard_baseline,
)
from music_engine.schemas.contracts import SourceNoteEvent
from music_engine.separation.separator import HTDemucsAdapter
from music_engine.vocal.activity import (
    DSPVocalActivityBaseline,
    ModelNotConfiguredError,
    SMADCRNNAdapter,
)
from music_engine.vocal.melody import RMVPEAdapter


def test_fretboard_formula_and_capo() -> None:
    # A4 (MIDI 69): open string 1 (64) -> fret 5 without capo, fret 3 with capo 2
    cands_no_capo = enumerate_fret_candidates(69, capo=0)
    assert any(c.string == 1 and c.fret_relative_to_capo == 5 and c.absolute_fret == 5 for c in cands_no_capo)

    cands_capo2 = enumerate_fret_candidates(69, capo=2)
    assert any(c.string == 1 and c.fret_relative_to_capo == 3 and c.absolute_fret == 5 for c in cands_capo2)


def test_out_of_range_vocal_pitch_records_explicit_octave_shift() -> None:
    # MIDI 90 (F#6) is above high E4 + 19 frets (83) -> shifts down 1 octave to 78
    adj, shift = fit_pitch_to_guitar_range(90)
    assert adj == 78
    assert shift == -1

    note = SourceNoteEvent(
        id="n1",
        onset_s=0.0,
        offset_s=0.5,
        pitch_midi=90.0,
        source="lead_vocal",
        role="melody",
        segment_type="vocal_led",
        confidence=0.9,
    )
    arr = map_notes_to_fretboard_baseline([note])
    assert len(arr) == 1
    assert arr[0].pitch_midi == 78
    assert arr[0].octave_shift == -1


def test_unconfigured_specialist_adapters_raise_explicitly() -> None:
    smad = SMADCRNNAdapter()
    rmvpe = RMVPEAdapter()

    assert smad.is_configured() is False
    assert rmvpe.is_configured() is False

    dummy = np.zeros(16000, dtype=np.float32)
    with pytest.raises(ModelNotConfiguredError, match="not_configured"):
        smad.detect(dummy, 16000, 1.0)
    with pytest.raises(ModelNotConfiguredError, match="not_configured"):
        rmvpe.extract_notes(dummy, 16000, [], [])


def test_unpitched_noise_is_not_classified_as_singing() -> None:
    rng = np.random.default_rng(42)
    noise = (0.15 * rng.standard_normal(22050 * 2)).astype(np.float32)
    detector = DSPVocalActivityBaseline()
    segs = detector.detect(noise, 22050, 2.0)
    assert all(s.label != "singing_lead" for s in segs)
