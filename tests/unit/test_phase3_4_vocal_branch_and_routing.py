"""Phase 3 & Phase 4 unit tests: stereo lead/backing split, branch selector, and RoutingState machine."""

from __future__ import annotations

import numpy as np
import pytest

from music_engine.arrangement.routing import RoutingState, route_foreground_timeline
from music_engine.audio.timebase import CanonicalTimebase
from music_engine.melody.adapters import PitchTrack
from music_engine.melody.torchcrepe_adapter import TorchCrepePitchEstimator
from music_engine.model_registry.manifest import ModelLicenseGateError
from music_engine.schemas.contracts import SourceNoteEvent
from music_engine.separation.vocal_branch import (
    Kara2OnnxSeparator,
    StereoLeadBackingSeparator,
    VocalBranchSelector,
)


def _ev(eid: str, s: float, e: float, midi: float, source: str, conf: float = 0.9) -> SourceNoteEvent:
    return SourceNoteEvent(
        id=eid,
        onset_s=s,
        offset_s=e,
        pitch_midi=midi,
        source=source,
        role="lead_melody",
        segment_type="vocal_led" if source == "vocal" else "instrumental_led",
        confidence=conf,
    )


def test_stereo_lead_backing_separator_and_kara2_gate() -> None:
    sr = 16000
    t = np.arange(int(sr * 0.8), dtype=np.float32) / sr
    lead = 0.35 * np.sin(2 * np.pi * 440.0 * t)
    backing_wide = 0.25 * np.sin(2 * np.pi * 554.37 * t)
    stereo = np.stack([lead + backing_wide, lead - backing_wide], axis=1)

    sep = StereoLeadBackingSeparator()
    split = sep.separate(stereo, sr)
    assert split.method == "mid_side_spectral_mask"
    assert split.side_energy_ratio > 0.1
    assert len(split.lead_vocal) == len(t)

    # KARA_2 must be blocked in production mode
    kara = Kara2OnnxSeparator()
    with pytest.raises(ModelLicenseGateError):
        kara.separate(lead, sr, allow_research=False)


def test_vocal_branch_selector_progressive_inference() -> None:
    sr = 16000
    t = np.arange(int(sr * 0.6), dtype=np.float32) / sr
    clean = 0.35 * np.sin(2 * np.pi * 440.0 * t)
    tb = CanonicalTimebase(original_sample_rate=sr, original_num_samples=len(clean), channels=1)

    selector = VocalBranchSelector(TorchCrepePitchEstimator(), skip_secondary_threshold=0.50)
    res = selector.select_best_branch(clean, sr, tb)
    assert res.selected_branch == "raw_vocal"
    assert "raw_vocal" in res.branch_scores


def test_routing_state_machine_enforces_locked_rules() -> None:
    sr = 16000
    dur = 3.0
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float32) / sr
    rng = np.random.default_rng(7)

    # 0.0-1.0s: Lead singing (440 Hz) + overlapping guitar solo
    # 1.0-2.0s: Unpitched speech/noise
    # 2.0-3.0s: Instrumental lead (330 Hz)
    audio = np.zeros(n, dtype=np.float32)
    m_sing = t < 1.0
    audio[m_sing] = 0.35 * np.sin(2 * np.pi * 440.0 * t[m_sing])
    m_speech = (t >= 1.0) & (t < 2.0)
    audio[m_speech] = rng.normal(0.0, 0.08, size=int(np.sum(m_speech))).astype(np.float32)
    m_inst = t >= 2.0
    audio[m_inst] = 0.30 * np.sin(2 * np.pi * 330.0 * t[m_inst])

    times_s = np.arange(0.0, dur, 0.010, dtype=np.float64)
    voiced = times_s < 1.0
    f0_hz = np.where(voiced, 440.0, 0.0).astype(np.float32)
    conf = np.where(voiced, 0.92, 0.0).astype(np.float32)
    track = PitchTrack(times_s=times_s, f0_hz=f0_hz, confidence=conf, voiced=voiced, model_id="fcpe", sample_rate=sr, hop_length=160)

    vocal_events = [_ev("v1", 0.05, 0.95, 69.0, "vocal", 0.92)]
    inst_events = [
        _ev("i_overlap", 0.20, 0.80, 76.0, "instrumental_lead", 0.90),  # must be excluded!
        _ev("i_solo", 2.05, 2.90, 64.0, "instrumental_lead", 0.88),     # must be selected!
    ]

    intervals, selected = route_foreground_timeline(
        vocal_pitch_track=track,
        vocal_events=vocal_events,
        instrumental_events=inst_events,
        audio=audio,
        sample_rate=sr,
        duration_s=dur,
    )

    states = [iv.state for iv in intervals]
    assert RoutingState.LEAD_SINGING in states
    assert RoutingState.SPOKEN_OR_RAP in states
    assert RoutingState.INSTRUMENTAL_LEAD in states

    selected_ids = [ev.id for ev in selected]
    assert "v1" in selected_ids
    assert "i_overlap" not in selected_ids
    assert "i_solo" in selected_ids
