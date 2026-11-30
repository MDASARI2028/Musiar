"""Integration test for processed audio stems, cleanup summary, and deletion cleanup."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


def test_stems_endpoint_and_cleanup_on_delete(tmp_path: Path) -> None:
    cfg = Settings(
        local_storage_dir=str(tmp_path / "storage"),
        database_url=f"sqlite:///{tmp_path / 'stems.db'}",
        models_manifest_path="models/manifest.yaml",
        enable_source_separation=False,
    )
    app = create_app(cfg)

    sr = 22050
    t = np.linspace(0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    vocal = (0.3 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    wav_path = tmp_path / "song.wav"
    sf.write(str(wav_path), np.stack([vocal, vocal], axis=1), sr, subtype="PCM_16")

    with TestClient(app) as client:
        with wav_path.open("rb") as f:
            resp = client.post("/api/v1/jobs", files={"file": ("song.wav", f, "audio/wav")}, data={"mode": "tab"})
        assert resp.status_code == 202
        job_id = resp.json()["job_id"]

        res = client.get(f"/api/v1/jobs/{job_id}/result").json()
        assert len(res["processing_summary"]) >= 3
        stem_names = {s["name"] for s in res["available_stems"]}
        assert {"harmonic", "percussive", "vocal_focused", "cleaned_melody"}.issubset(stem_names)

        for s_name in ("harmonic", "percussive", "vocal_focused", "cleaned_melody"):
            s_resp = client.get(f"/api/v1/jobs/{job_id}/stems/{s_name}")
            assert s_resp.status_code == 200
            assert s_resp.content[:4] == b"RIFF"

        assert client.get(f"/api/v1/jobs/{job_id}/stems/invalid_name").status_code == 400

        assert client.delete(f"/api/v1/jobs/{job_id}").status_code == 200
        assert client.get(f"/api/v1/jobs/{job_id}/stems/harmonic").status_code == 404
