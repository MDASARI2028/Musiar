"""Integration test for GET /api/v1/jobs completed song history listing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


def test_list_completed_jobs_history(tmp_path: Path) -> None:
    cfg = Settings(
        local_storage_dir=str(tmp_path / "storage"),
        database_url=f"sqlite:///{tmp_path / 'hist.db'}",
        models_manifest_path="models/manifest.yaml",
        enable_source_separation=False,
    )
    app = create_app(cfg)

    sr = 22050
    t = np.linspace(0, 1.5, int(sr * 1.5), endpoint=False, dtype=np.float32)
    sig = (0.25 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    wav_path = tmp_path / "hist_song.wav"
    sf.write(str(wav_path), np.stack([sig, sig], axis=1), sr, subtype="PCM_16")

    with TestClient(app) as client:
        with wav_path.open("rb") as f:
            r1 = client.post("/api/v1/jobs", files={"file": ("song_a.wav", f, "audio/wav")}, data={"mode": "chords"})
        assert r1.status_code == 202
        id1 = r1.json()["job_id"]

        with wav_path.open("rb") as f:
            r2 = client.post("/api/v1/jobs", files={"file": ("song_b.wav", f, "audio/wav")}, data={"mode": "tab"})
        assert r2.status_code == 202
        id2 = r2.json()["job_id"]

        hist = client.get("/api/v1/jobs?status=completed")
        assert hist.status_code == 200
        items = hist.json()
        assert [i["job_id"] for i in items] == [id2, id1]

        assert client.delete(f"/api/v1/jobs/{id1}").status_code == 200
        hist_after = client.get("/api/v1/jobs?status=completed").json()
        assert [i["job_id"] for i in hist_after] == [id2]
