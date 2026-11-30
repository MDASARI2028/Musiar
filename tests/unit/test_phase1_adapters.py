"""Phase 1 unit tests: PitchEstimator & NoteCandidateEstimator adapters and licence enforcement."""

from __future__ import annotations

import numpy as np
import pytest

from music_engine.audio.timebase import CanonicalTimebase
from music_engine.melody.basic_pitch_adapter import BasicPitchCandidateEstimator
from music_engine.melody.fcpe_adapter import FCPEPitchEstimator
from music_engine.melody.torchcrepe_adapter import TorchCrepePitchEstimator
from music_engine.model_registry.manifest import ModelLicenseGateError


def _sine_440(sr: int = 16000, duration_s: float = 0.8) -> tuple[np.ndarray, CanonicalTimebase]:
    n = int(sr * duration_s)
    t = np.arange(n, dtype=np.float32) / float(sr)
    audio = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    return audio, CanonicalTimebase(original_sample_rate=sr, original_num_samples=n, channels=1)


def test_fcpe_blocked_in_production_and_accurate_in_research() -> None:
    audio, tb = _sine_440()
    fcpe = FCPEPitchEstimator()

    with pytest.raises(ModelLicenseGateError):
        fcpe.predict(audio, 16000, tb, allow_research=False)

    track = fcpe.predict(audio, 16000, tb, allow_research=True)
    assert track.model_id == "fcpe"
    assert len(track.times_s) == len(track.f0_hz) == len(track.voiced)
    assert np.any(track.voiced)
    median_hz = float(np.median(track.f0_hz[track.voiced]))
    assert abs(median_hz - 440.0) < 10.0
    assert track.times_s[-1] <= tb.duration_s + 0.02


def test_torchcrepe_adapter_runs_in_production_mode() -> None:
    audio, tb = _sine_440()
    crepe = TorchCrepePitchEstimator()
    track = crepe.predict(audio, 16000, tb, allow_research=False)
    assert track.model_id == "torchcrepe_tiny"
    assert np.any(track.voiced)
    median_hz = float(np.median(track.f0_hz[track.voiced]))
    assert abs(median_hz - 440.0) < 12.0


def test_basic_pitch_adapter_produces_canonical_candidates() -> None:
    audio, tb = _sine_440()
    bp = BasicPitchCandidateEstimator()
    cand_track = bp.predict_candidates(audio, 16000, tb, allow_research=False)
    assert cand_track.model_id == "basic_pitch"
    assert len(cand_track.candidates) >= 1
    assert any(abs(c.pitch_midi - 69.0) <= 0.5 for c in cand_track.candidates)
    for c in cand_track.candidates:
        assert 0.0 <= c.onset_s <= c.offset_s <= tb.duration_s + 1e-6


def test_adapters_handle_stereo_and_empty_inputs_generically() -> None:
    audio_mono, tb = _sine_440(duration_s=0.4)
    stereo = np.stack([audio_mono, audio_mono], axis=1)
    empty = np.zeros(0, dtype=np.float32)
    empty_tb = CanonicalTimebase(original_sample_rate=16000, original_num_samples=0, channels=1)

    for est, allow_res in [(FCPEPitchEstimator(), True), (TorchCrepePitchEstimator(), False)]:
        t_stereo = est.predict(stereo, 16000, tb, allow_research=allow_res)
        assert np.any(t_stereo.voiced)
        t_empty = est.predict(empty, 16000, empty_tb, allow_research=allow_res)
        assert len(t_empty.f0_hz) == 0

    bp = BasicPitchCandidateEstimator()
    bp_stereo = bp.predict_candidates(stereo, 16000, tb, allow_research=False)
    assert len(bp_stereo.candidates) >= 1
    assert bp_stereo.raw_outputs.get("note") is not None
    bp_empty = bp.predict_candidates(empty, 16000, empty_tb, allow_research=False)
    assert bp_empty.candidates == []
