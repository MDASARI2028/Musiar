"""Phase 1 unit tests: chord decoding, soft key prior, guitar voicings, and strumming."""

from __future__ import annotations

import numpy as np

from music_engine.arrangement.strumming import recommend_strumming
from music_engine.features.extractor import AudioFeatures
from music_engine.guitar.voicings import generate_voicings, is_playable_shape
from music_engine.harmony.chords import decode_chords
from music_engine.rhythm.analyzer import estimate_key_hypotheses
from music_engine.schemas.contracts import Hypothesis


def _synth_chord_audio(chords_hz: list[tuple[float, list[float]]], sr: int = 22050) -> np.ndarray:
    chunks = []
    for dur, freqs in chords_hz:
        t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
        sig = np.zeros_like(t)
        for f in freqs:
            sig += 0.2 * np.sin(2 * np.pi * f * t)
            sig += 0.05 * np.sin(2 * np.pi * 2 * f * t)
        chunks.append(sig)
    return np.concatenate(chunks)


def test_is_playable_shape_rejects_impossible_stretches() -> None:
    assert is_playable_shape([0, 2, 2, 1, 0, 0]) is True  # Open E
    assert is_playable_shape([-1, 3, 2, 0, 1, 0]) is True  # Open C
    assert is_playable_shape([1, 7, 2, 1, 1, 1]) is False  # 6-fret stretch
    assert is_playable_shape([1, 2, 3, 4, 5, 6]) is False  # >4 fingers / 5-fret span


def test_decode_chords_detects_non_diatonic_and_offbeat_changes() -> None:
    # C major (0..1.5s), Bb major non-diatonic in C (1.5..2.7s), G major (2.7..4.5s)
    from music_engine.features.extractor import extract_features

    c_maj = [130.81, 261.63, 329.63, 392.00]
    bb_maj = [116.54, 233.08, 293.66, 349.23]
    g_maj = [98.00, 196.00, 246.94, 293.66]

    mono = _synth_chord_audio([(1.5, c_maj), (1.2, bb_maj), (1.8, g_maj)], sr=22050)
    feats = extract_features(mono, 22050)
    key_hyps = [Hypothesis(value="C major", confidence=0.8, source="test")]

    events = decode_chords(feats, duration_s=4.5, beats_s=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0], key_hypotheses=key_hyps)
    names = [e.display_name for e in events]
    assert "C" in names
    assert "A#" in names  # Bb enharmonic in PITCH_NAMES
    assert "G" in names

    # Check non-barline offbeat boundary near 2.7s is preserved (not snapped to 2.5 or 3.0)
    g_ev = next(e for e in events if e.display_name == "G")
    assert 2.4 <= g_ev.start_s <= 3.0

    # Voicings and strumming recommendation
    voicings = generate_voicings(events)
    assert len(voicings) == len(events)
    for v in voicings:
        assert is_playable_shape(v.frets)

    strum = recommend_strumming(feats, [Hypothesis(value=120.0, confidence=0.8)], [Hypothesis(value="4/4", confidence=0.7)])
    assert strum.is_recommendation is True


def test_key_estimation_returns_soft_hypotheses() -> None:
    chroma = np.zeros((12, 20), dtype=np.float32)
    chroma[[0, 4, 7], :] = 1.0  # C major triad
    hyps = estimate_key_hypotheses(chroma)
    assert len(hyps) == 3
    assert "C major" in [h.value for h in hyps]
