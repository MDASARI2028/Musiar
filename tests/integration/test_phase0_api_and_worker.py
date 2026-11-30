"""Phase 0 integration tests: FFmpeg decode, FastAPI endpoints, and async job worker."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


def _write_stereo_wav(path: Path, sr: int = 44100, duration_s: float = 1.0) -> None:
    t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    left = 0.25 * np.sin(2 * np.pi * 440.0 * t)
    right = 0.25 * np.sin(2 * np.pi * 554.37 * t)
    stereo = np.stack([left, right], axis=1)
    sf.write(str(path), stereo, sr, subtype="PCM_16")


def test_upload_decode_and_result_pipeline(tmp_path: Path) -> None:
    cfg = Settings(
        local_storage_dir=str(tmp_path / "storage"),
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        models_manifest_path="models/manifest.yaml",
    )
    app = create_app(cfg)
    wav_path = tmp_path / "fixture.wav"
    _write_stereo_wav(wav_path, sr=44100, duration_s=1.0)

    with TestClient(app) as client:
        assert client.get("/health/live").status_code == 200
        assert client.get("/health/ready").status_code == 200
        assert client.get("/api/v1/capabilities").status_code == 200

        with wav_path.open("rb") as f:
            resp = client.post(
                "/api/v1/jobs",
                files={"file": ("fixture.wav", f, "audio/wav")},
                data={"mode": "chords", "capo": "0"},
            )
        assert resp.status_code == 202
        job_id = resp.json()["job_id"]

        job_resp = client.get(f"/api/v1/jobs/{job_id}")
        assert job_resp.status_code == 200
        assert job_resp.json()["status"] == "completed"

        result_resp = client.get(f"/api/v1/jobs/{job_id}/result")
        assert result_resp.status_code == 200
        result = result_resp.json()
        assert result["metadata"]["asset"]["channels"] == 2
        assert result["metadata"]["asset"]["original_sample_rate"] == 44100
        assert abs(result["metadata"]["asset"]["duration_s"] - 1.0) < 0.02

        audio_resp = client.get(f"/api/v1/jobs/{job_id}/audio")
        assert audio_resp.status_code == 200
        assert len(audio_resp.content) > 0


def test_corrupt_audio_fails_gracefully(tmp_path: Path) -> None:
    cfg = Settings(
        local_storage_dir=str(tmp_path / "storage"),
        database_url=f"sqlite:///{tmp_path / 'test_err.db'}",
        models_manifest_path="models/manifest.yaml",
    )
    app = create_app(cfg)

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/jobs",
            files={"file": ("bad.wav", b"not-a-real-wav-file", "audio/wav")},
            data={"mode": "chords"},
        )
        assert resp.status_code == 202
        job_id = resp.json()["job_id"]

        job_resp = client.get(f"/api/v1/jobs/{job_id}")
        assert job_resp.status_code == 200
        payload = job_resp.json()
        assert payload["status"] == "failed"
        assert payload["error"]["code"] == "audio_validation_error"


def test_mp3_and_flac_decode_via_ffmpeg(tmp_path: Path) -> None:
    cfg = Settings(
        local_storage_dir=str(tmp_path / "storage"),
        database_url=f"sqlite:///{tmp_path / 'test_fmt.db'}",
        models_manifest_path="models/manifest.yaml",
    )
    app = create_app(cfg)
    wav_path = tmp_path / "src.wav"
    _write_stereo_wav(wav_path, sr=44100, duration_s=1.0)

    mp3_path = tmp_path / "src.mp3"
    flac_path = tmp_path / "src.flac"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(wav_path), str(mp3_path)], check=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(wav_path), str(flac_path)], check=True)

    with TestClient(app) as client:
        for fmt_path, mime in ((mp3_path, "audio/mpeg"), (flac_path, "audio/flac")):
            with fmt_path.open("rb") as f:
                resp = client.post(
                    "/api/v1/jobs",
                    files={"file": (fmt_path.name, f, mime)},
                    data={"mode": "tab"},
                )
            assert resp.status_code == 202
            job_id = resp.json()["job_id"]
            res = client.get(f"/api/v1/jobs/{job_id}/result")
            assert res.status_code == 200
            assert res.json()["metadata"]["asset"]["channels"] == 2
