"""Phase 5 unit tests: instrumental lead ranker, chord suppression, and global melodic DP."""

from __future__ import annotations

import numpy as np

from music_engine.audio.timebase import CanonicalTimebase
from music_engine.melody.adapters import NoteCandidate, NoteCandidateTrack
from music_engine.melody.instrumental_ranker import rank_instrumental_lead


def _midi_to_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def test_instrumental_ranker_suppresses_chords_and_selects_lead_line() -> None:
    sr = 16000
    dur = 1.8
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float32) / sr
    # Soft C3+G3 chord pad + prominent E4 -> G4 -> A4 lead
    audio = 0.06 * np.sin(2 * np.pi * _midi_to_hz(48) * t) + 0.06 * np.sin(2 * np.pi * _midi_to_hz(55) * t)
    for s, e, m in [(0.10, 0.55, 64), (0.60, 1.05, 67), (1.10, 1.65, 69)]:
        mask = (t >= s) & (t < e)
        audio[mask] += 0.30 * np.sin(2 * np.pi * _midi_to_hz(m) * (t[mask] - s))

    tb = CanonicalTimebase(original_sample_rate=sr, original_num_samples=n, channels=1)

    # Inject polyphonic chordal candidates + lead candidates
    cands = NoteCandidateTrack(
        candidates=[
            # Slot 1: C3 bass + G3 chord + E4 lead
            NoteCandidate(onset_s=0.10, offset_s=0.55, pitch_midi=48, confidence=0.75, model_id="basic_pitch"),
            NoteCandidate(onset_s=0.11, offset_s=0.55, pitch_midi=55, confidence=0.75, model_id="basic_pitch"),
            NoteCandidate(onset_s=0.10, offset_s=0.55, pitch_midi=64, confidence=0.88, model_id="basic_pitch"),
            # Slot 2: C3 bass + G3 chord + G4 lead
            NoteCandidate(onset_s=0.60, offset_s=1.05, pitch_midi=48, confidence=0.75, model_id="basic_pitch"),
            NoteCandidate(onset_s=0.61, offset_s=1.05, pitch_midi=55, confidence=0.75, model_id="basic_pitch"),
            NoteCandidate(onset_s=0.60, offset_s=1.05, pitch_midi=67, confidence=0.89, model_id="basic_pitch"),
            # Slot 3: A4 lead
            NoteCandidate(onset_s=1.10, offset_s=1.65, pitch_midi=69, confidence=0.90, model_id="basic_pitch"),
        ],
        model_id="basic_pitch",
    )

    events = rank_instrumental_lead(audio, sr, tb, candidate_track=cands)
    assert [int(round(ev.pitch_midi)) for ev in events] == [64, 67, 69]
    assert all(ev.source == "instrumental_lead" for ev in events)
    assert all(ev.role == "lead_melody" for ev in events)


def test_instrumental_ranker_runs_end_to_end_with_basic_pitch_on_lead_over_chords() -> None:
    sr = 16000
    dur = 1.8
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float32) / sr
    audio = 0.05 * np.sin(2 * np.pi * _midi_to_hz(48) * t)
    for s, e, m in [(0.10, 0.55, 64), (0.65, 1.10, 67), (1.20, 1.65, 69)]:
        mask = (t >= s) & (t < e)
        audio[mask] += 0.32 * np.sin(2 * np.pi * _midi_to_hz(m) * (t[mask] - s))
    tb = CanonicalTimebase(original_sample_rate=sr, original_num_samples=n, channels=1)

    events = rank_instrumental_lead(audio, sr, tb)
    pitches = [int(round(ev.pitch_midi)) for ev in events]
    assert 64 in pitches and 67 in pitches and 69 in pitches
    # Ensure non-overlapping monophonic output
    for a, b in zip(events, events[1:]):
        assert a.offset_s <= b.onset_s + 1e-4
