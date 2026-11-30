"""Phase 0 unit tests: canonical timebase, schemas, storage, and capability manifest."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from app.storage.local import LocalStorageBackend
from music_engine.audio.timebase import CanonicalTimebase
from music_engine.model_registry.manifest import build_capabilities
from music_engine.schemas.contracts import (
    AnalysisMode,
    ArrangementEvent,
    Job,
    JobStatus,
    Provenance,
    SourceNoteEvent,
)


def test_canonical_timebase_round_trip() -> None:
    tb = CanonicalTimebase(original_sample_rate=44100, original_num_samples=44100 * 3, channels=2)
    assert tb.duration_s == pytest.approx(3.0)

    for sr in (44100, 48000, 22050, 16000):
        idx = tb.seconds_to_sample(1.25, sample_rate=sr)
        sec = tb.sample_to_seconds(idx, sample_rate=sr)
        assert abs(sec - 1.25) < (1.0 / sr)

    mapped = tb.map_sample_between_rates(44100, from_sr=44100, to_sr=16000)
    assert mapped == 16000


def test_schemas_separate_source_note_and_arrangement() -> None:
    prov = Provenance(
        model_name="rmvpe",
        model_version="0.0",
        sample_rate_hz=16000,
        license_status="legal_review_required",
    )
    src = SourceNoteEvent(
        id="note-1",
        onset_s=1.0,
        offset_s=1.5,
        pitch_midi=64.0,
        source="lead_vocal",
        role="melody",
        segment_type="vocal_led",
        confidence=0.9,
        provenance=[prov],
    )
    arr = ArrangementEvent(
        source_note_id=src.id,
        pitch_midi=64,
        string=1,
        fret_relative_to_capo=0,
        absolute_fret=0,
        onset_s=1.0,
        offset_s=1.5,
        role="vocal_melody_arrangement",
        confidence=0.88,
    )
    assert arr.source_note_id == src.id
    assert src.model_dump()["source"] == "lead_vocal"
    assert arr.model_dump()["string"] == 1


def test_job_schema_validation() -> None:
    now = datetime.now(timezone.utc)
    job = Job(
        job_id="job-123",
        status=JobStatus.QUEUED,
        phase="queued",
        progress=0,
        mode=AnalysisMode.CHORDS,
        filename="song.wav",
        created_at=now,
        updated_at=now,
    )
    assert job.tuning == [40, 45, 50, 55, 59, 64]
    assert job.capo == 0


def test_local_storage_blocks_path_traversal(tmp_path: Path) -> None:
    storage = LocalStorageBackend(tmp_path / "storage")
    saved = storage.save_bytes("uploads/j1/test.wav", b"RIFF")
    assert saved.exists()
    assert storage.exists("uploads/j1/test.wav")

    with pytest.raises(ValueError, match="Unsafe storage key"):
        storage.get_path("../../outside.txt")


def test_capabilities_reports_unconfigured_and_blocked_models() -> None:
    caps = build_capabilities(
        manifest_path=Path("models/manifest.yaml"),
        compute_device="cpu",
        supported_formats=["wav", "mp3", "flac"],
        max_upload_mb=50,
        max_duration_seconds=600,
    )
    assert caps.compute_device == "cpu"
    by_id = {m.id: m for m in caps.models}
    assert by_id["ffmpeg_decoder"].status == "ready"
    assert by_id["rmvpe"].status == "not_configured"
    assert by_id["melodia"].status == "blocked"
