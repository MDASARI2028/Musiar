"""Phase 8 deployment hardening tests: SHA-256 verification, queue bounds, subprocess timeout."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch
import subprocess

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from music_engine.audio.decoder import AudioValidationError, inspect_audio_with_ffprobe
from music_engine.model_registry.manifest import ModelLicenseGateError, verify_checkpoint_sha256


def test_verify_checkpoint_sha256_validates_basic_pitch_and_rejects_mismatch(tmp_path: Path) -> None:
    import basic_pitch  # noqa: PLC0415

    onnx_path = Path(basic_pitch.__file__).parent / "saved_models" / "icassp_2022" / "nmp.onnx"
    assert verify_checkpoint_sha256(onnx_path, "basic_pitch") is True

    fake_file = tmp_path / "corrupt.onnx"
    fake_file.write_bytes(b"corrupt-weights")
    with pytest.raises(ModelLicenseGateError):
        verify_checkpoint_sha256(fake_file, "basic_pitch")


def test_ffprobe_timeout_raises_audio_validation_error(tmp_path: Path) -> None:
    dummy = tmp_path / "dummy.wav"
    dummy.write_bytes(b"RIFF")
    with patch("music_engine.audio.decoder.subprocess.run", side_effect=subprocess.TimeoutExpired("ffprobe", 30)):
        with pytest.raises(AudioValidationError, match="timed out"):
            inspect_audio_with_ffprobe(dummy)


def test_queue_saturation_returns_429(tmp_path: Path) -> None:
    cfg = Settings(
        local_storage_dir=str(tmp_path / "storage"),
        database_url=f"sqlite:///{tmp_path / 'test_q.db'}",
        max_pending_jobs=0,
    )
    app = create_app(cfg)
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/jobs",
            files={"file": ("song.wav", b"1234", "audio/wav")},
            data={"mode": "tab"},
        )
        assert resp.status_code == 429


def test_orphaned_jobs_are_marked_failed_on_startup(tmp_path: Path) -> None:
    from app.database.db import JobRecord, init_session_factory  # noqa: PLC0415

    db_url = f"sqlite:///{tmp_path / 'test_orphan.db'}"
    sf = init_session_factory(db_url)
    with sf() as session:
        session.add(
            JobRecord(
                job_id="orphan-1",
                status="transcribing",
                phase="extracting_vocal_melody",
                progress=78,
                mode="tab",
                filename="old.mp3",
                audio_key="uploads/orphan-1/old.mp3",
                tuning_json="[40, 45, 50, 55, 59, 64]",
                capo=0,
            )
        )
        session.commit()

    cfg = Settings(
        local_storage_dir=str(tmp_path / "storage"),
        database_url=db_url,
        max_pending_jobs=1,
    )
    app = create_app(cfg)
    with TestClient(app) as client:
        job = client.get("/api/v1/jobs/orphan-1").json()
        assert job["status"] == "failed"
        assert job["error"]["code"] == "worker_restarted"
