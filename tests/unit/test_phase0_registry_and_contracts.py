"""Phase 0 regression tests: model licence gate, CanonicalTimebase, source/guitar boundary, profiler."""

from __future__ import annotations

import pytest

from music_engine.audio.timebase import CanonicalTimebase
from music_engine.evaluation.observability import StageProfiler
from music_engine.guitar.fretboard import map_notes_to_fretboard_dp
from music_engine.model_registry.manifest import ModelLicenseGateError, assert_model_allowed
from music_engine.schemas.contracts import SourceNoteEvent


def test_model_registry_production_gate_blocks_unapproved_models() -> None:
    # Approved candidates pass in production
    assert assert_model_allowed("torchcrepe_tiny")["commercial_inference"] == "approved"
    assert assert_model_allowed("basic_pitch")["commercial_inference"] == "approved"

    # Evaluation-only / unverified models are blocked in production, allowed in research
    for model_id in ("htdemucs", "fcpe", "rmvpe", "rosvot"):
        with pytest.raises(ModelLicenseGateError):
            assert_model_allowed(model_id, allow_research=False)
        entry = assert_model_allowed(model_id, allow_research=True)
        assert entry["id"] == model_id

    # Excluded non-commercial models are blocked even in research mode
    for excluded_id in ("mert_v1_330m", "muq"):
        with pytest.raises(ModelLicenseGateError):
            assert_model_allowed(excluded_id, allow_research=False)
        with pytest.raises(ModelLicenseGateError):
            assert_model_allowed(excluded_id, allow_research=True)

    # Unregistered model is always blocked
    with pytest.raises(ModelLicenseGateError):
        assert_model_allowed("nonexistent_model_xyz")


def test_canonical_timebase_preserves_timestamps_across_resampling() -> None:
    tb = CanonicalTimebase(original_sample_rate=44100, original_num_samples=441000, channels=2)
    assert abs(tb.duration_s - 10.0) < 1e-9

    # Map 16 kHz frame index (e.g. hop=320, frame=250 -> 5.0s) back to 44.1 kHz and 22.05 kHz
    idx_16k = 250 * 320  # 80,000 samples = 5.000s
    t_s = tb.sample_to_seconds(idx_16k, sample_rate=16000)
    assert abs(t_s - 5.0) < 1e-9

    idx_44k = tb.map_sample_between_rates(idx_16k, from_sr=16000, to_sr=44100)
    assert idx_44k == 220500
    assert abs(tb.sample_to_seconds(idx_44k) - 5.0) < 1e-9

    idx_22k = tb.map_sample_between_rates(idx_44k, from_sr=44100, to_sr=22050)
    assert idx_22k == 110250
    assert abs(tb.sample_to_seconds(idx_22k, sample_rate=22050) - 5.0) < 1e-9


def test_source_event_and_guitar_realisation_boundary_immutable() -> None:
    notes = [
        SourceNoteEvent(
            id="n1",
            onset_s=0.10,
            offset_s=0.55,
            pitch_midi=64.0,  # E4
            source="vocal",
            role="lead_melody",
            segment_type="vocal_led",
            confidence=0.92,
        ),
        SourceNoteEvent(
            id="n2",
            onset_s=0.60,
            offset_s=1.10,
            pitch_midi=67.0,  # G4
            source="vocal",
            role="lead_melody",
            segment_type="vocal_led",
            confidence=0.89,
        ),
    ]
    snapshot = [(n.id, n.onset_s, n.offset_s, n.pitch_midi, n.source, n.role) for n in notes]

    tab = map_notes_to_fretboard_dp(notes, tuning=[40, 45, 50, 55, 59, 64], capo=0)
    assert len(tab) == 2
    # SourceNoteEvent list must never be mutated by guitar realisation
    assert [(n.id, n.onset_s, n.offset_s, n.pitch_midi, n.source, n.role) for n in notes] == snapshot
    # Realised guitar events must preserve canonical timestamps
    for src, arr in zip(notes, tab):
        assert arr.source_note_id == src.id
        assert abs(arr.onset_s - src.onset_s) < 1e-6
        assert abs(arr.offset_s - src.offset_s) < 1e-6


def test_stage_profiler_records_timings_and_rss() -> None:
    profiler = StageProfiler("test_job")
    with profiler.stage("dummy_step", model="none"):
        _ = sum(range(1000))
    summary = profiler.summary(audio_duration_s=2.0)
    assert summary["job_id"] == "test_job"
    assert len(summary["stages"]) == 1
    assert summary["stages"][0]["stage"] == "dummy_step"
    assert summary["stages"][0]["duration_s"] >= 0.0
    assert summary["peak_rss_mb"] >= 0.0
    assert summary["rtf"] is not None
