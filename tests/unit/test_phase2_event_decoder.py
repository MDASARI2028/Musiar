"""Phase 2 unit tests for Semi-Markov / Viterbi event decoder acceptance criteria."""

from __future__ import annotations

import numpy as np

from music_engine.audio.timebase import CanonicalTimebase
from music_engine.melody.adapters import NoteCandidate, NoteCandidateTrack, PitchTrack
from music_engine.melody.event_decoder import decode_melody_events, segment_phrases


def _midi_to_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def test_decoder_bridges_consonant_gap_and_preserves_vibrato() -> None:
    sr = 16000
    dur = 2.4
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float32) / sr
    # E4 from 0.1..0.9 with 50ms unvoiced consonant gap at 0.45..0.50; then G4 with +/-40c vibrato 1.25..2.2
    audio = np.zeros(n, dtype=np.float32)
    m1 = (t >= 0.10) & (t < 0.90) & ~((t >= 0.45) & (t < 0.50))
    audio[m1] = 0.3 * np.sin(2 * np.pi * _midi_to_hz(64) * t[m1])
    m2 = (t >= 1.25) & (t < 2.20)
    audio[m2] = 0.3 * np.sin(2 * np.pi * _midi_to_hz(67) * t[m2])

    times_s = np.arange(0.0, dur, 0.010, dtype=np.float64)
    f0_hz = np.zeros(len(times_s), dtype=np.float32)
    conf = np.zeros(len(times_s), dtype=np.float32)
    voiced = np.zeros(len(times_s), dtype=bool)

    for idx, ts in enumerate(times_s):
        if 0.10 <= ts < 0.90 and not (0.45 <= ts < 0.50):
            f0_hz[idx] = _midi_to_hz(64.0)
            conf[idx] = 0.92
            voiced[idx] = True
        elif 1.25 <= ts < 2.20:
            vib = 67.0 + 0.40 * np.sin(2.0 * np.pi * 5.5 * (ts - 1.25))
            f0_hz[idx] = _midi_to_hz(vib)
            conf[idx] = 0.90
            voiced[idx] = True

    track = PitchTrack(times_s=times_s, f0_hz=f0_hz, confidence=conf, voiced=voiced, model_id="fcpe", sample_rate=sr, hop_length=160)
    events, phrases = decode_melody_events(track, audio, sr)

    assert len(events) == 2
    assert events[0].pitch_midi == 64.0
    assert events[0].onset_s <= 0.12 and events[0].offset_s >= 0.88
    assert events[1].pitch_midi == 67.0
    assert len(events[1].pitch_curve) > 10
    # Separated by 0.35s rest -> 2 independent phrases
    assert len(phrases) == 2


def test_decoder_separates_repeated_same_pitch_reattacks() -> None:
    sr = 16000
    dur = 1.6
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float32) / sr
    audio = np.zeros(n, dtype=np.float32)
    for s, e in [(0.10, 0.50), (0.55, 0.95), (1.00, 1.45)]:
        m = (t >= s) & (t < e)
        env = np.minimum(1.0, (t[m] - s) / 0.015) * np.minimum(1.0, (e - t[m]) / 0.015)
        audio[m] = 0.35 * np.sin(2 * np.pi * _midi_to_hz(69) * (t[m] - s)) * env.astype(np.float32)

    times_s = np.arange(0.0, dur, 0.010, dtype=np.float64)
    voiced = (times_s >= 0.10) & (times_s < 1.45)
    f0_hz = np.where(voiced, _midi_to_hz(69.0), 0.0).astype(np.float32)
    conf = np.where(voiced, 0.95, 0.0).astype(np.float32)
    track = PitchTrack(times_s=times_s, f0_hz=f0_hz, confidence=conf, voiced=voiced, model_id="fcpe", sample_rate=sr, hop_length=160)

    cands = NoteCandidateTrack(
        candidates=[
            NoteCandidate(onset_s=0.10, offset_s=0.50, pitch_midi=69, confidence=0.9, model_id="basic_pitch"),
            NoteCandidate(onset_s=0.55, offset_s=0.95, pitch_midi=69, confidence=0.9, model_id="basic_pitch"),
            NoteCandidate(onset_s=1.00, offset_s=1.45, pitch_midi=69, confidence=0.9, model_id="basic_pitch"),
        ],
        model_id="basic_pitch",
    )
    events, phrases = decode_melody_events(track, audio, sr, candidate_track=cands)
    assert len(events) == 3
    assert all(ev.pitch_midi == 69.0 for ev in events)
    assert len(phrases) == 1


def test_decoder_preserves_fast_melisma_and_abstains_on_rest() -> None:
    sr = 16000
    dur = 1.0
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float32) / sr
    # 4 fast 70ms melisma notes: 64, 66, 67, 69 from 0.10 to 0.38, then silence
    melisma = [(0.10, 0.17, 64), (0.17, 0.24, 66), (0.24, 0.31, 67), (0.31, 0.38, 69)]
    audio = np.zeros(n, dtype=np.float32)
    times_s = np.arange(0.0, dur, 0.010, dtype=np.float64)
    f0_hz = np.zeros(len(times_s), dtype=np.float32)
    conf = np.zeros(len(times_s), dtype=np.float32)
    voiced = np.zeros(len(times_s), dtype=bool)

    for s, e, p in melisma:
        m = (t >= s) & (t < e)
        audio[m] = 0.3 * np.sin(2 * np.pi * _midi_to_hz(p) * (t[m] - s))
        fm = (times_s >= s) & (times_s < e)
        f0_hz[fm] = _midi_to_hz(p)
        conf[fm] = 0.92
        voiced[fm] = True

    track = PitchTrack(times_s=times_s, f0_hz=f0_hz, confidence=conf, voiced=voiced, model_id="fcpe", sample_rate=sr, hop_length=160)
    events, _ = decode_melody_events(track, audio, sr)
    assert [int(ev.pitch_midi) for ev in events] == [64, 66, 67, 69]
    assert all(ev.offset_s <= 0.45 for ev in events)
