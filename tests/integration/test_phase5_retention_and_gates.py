"""Phase 5 integration tests: upload rights gate and job deletion/retention cleanup."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


def test_rights_confirmation_and_job_deletion_cleanup(tmp_path: Path) -> None:
    cfg = Settings(
        local_storage_dir=str(tmp_path / "storage"),
        database_url=f"sqlite:///{tmp_path / 'p5.db'}",
        models_manifest_path="models/manifest.yaml",
    )
    app = create_app(cfg)

    sr = 22050
    t = np.linspace(0, 1.5, int(sr * 1.5), endpoint=False, dtype=np.float32)
    sig = (0.25 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    wav_path = tmp_path / "clip.wav"
    sf.write(str(wav_path), np.stack([sig, sig], axis=1), sr, subtype="PCM_16")

    with TestClient(app) as client:
        # 1. Missing rights confirmation must be rejected
        with wav_path.open("rb") as f:
            denied = client.post(
                "/api/v1/jobs",
                files={"file": ("clip.wav", f, "audio/wav")},
                data={"mode": "chords", "rights_confirmed": "false"},
            )
        assert denied.status_code == 400

        # 2. Confirmed upload succeeds, then DELETE removes audio, result, and DB record
        with wav_path.open("rb") as f:
            ok = client.post(
                "/api/v1/jobs",
                files={"file": ("clip.wav", f, "audio/wav")},
                data={"mode": "chords", "rights_confirmed": "true"},
            )
        assert ok.status_code == 202
        job_id = ok.json()["job_id"]
        assert client.get(f"/api/v1/jobs/{job_id}/result").status_code == 200

        deleted = client.delete(f"/api/v1/jobs/{job_id}")
        assert deleted.status_code == 200
        assert deleted.json()["status"] == "deleted"

        assert client.get(f"/api/v1/jobs/{job_id}").status_code == 404
        assert client.get(f"/api/v1/jobs/{job_id}/result").status_code == 404
        assert client.get(f"/api/v1/jobs/{job_id}/audio").status_code == 404
