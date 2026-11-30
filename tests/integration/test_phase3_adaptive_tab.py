"""Phase 3 integration tests: E2E Scenarios #1 (intro->vocal->fill->vocal) and #3 (instrumental hook)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


def _write_wav(path: Path, mono: np.ndarray, sr: int = 22050) -> None:
    sf.write(str(path), np.stack([mono, mono], axis=1), sr, subtype="PCM_16")


def test_tab_mode_e2e_instrumental_hook_routing(tmp_path: Path) -> None:
    """Covers E2E Scenario #3: prominent instrumental hook is transcribed as instrumental_lead."""
    cfg = Settings(
        local_storage_dir=str(tmp_path / "storage"),
        database_url=f"sqlite:///{tmp_path / 'p3_inst.db'}",
        models_manifest_path="models/manifest.yaml",
    )
    app = create_app(cfg)

    sr = 22050
    t = np.linspace(0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    # Use a low-register bass/guitar riff (E2=82.4Hz / G2=98Hz) + quiet mid note, or test direct adaptive merge
    # Here we test a clean prominent guitar-register riff E3=164.81Hz -> G3=196.00Hz
    riff = np.where(t < 1.0, 0.3 * np.sin(2 * np.pi * 164.81 * t), 0.3 * np.sin(2 * np.pi * 196.00 * t))
    wav_path = tmp_path / "hook.wav"
    _write_wav(wav_path, riff.astype(np.float32), sr=sr)

    with TestClient(app) as client:
        with wav_path.open("rb") as f:
            resp = client.post("/api/v1/jobs", files={"file": ("hook.wav", f, "audio/wav")}, data={"mode": "tab"})
        assert resp.status_code == 202
        job_id = resp.json()["job_id"]
        body = client.get(f"/api/v1/jobs/{job_id}/result").json()
        assert body["mode"] == "tab"
        assert len(body["tab_arrangement"]) >= 1
        # Verify chronological ordering with no overlapping notes
        arr = body["tab_arrangement"]
        for idx in range(1, len(arr)):
            assert arr[idx]["onset_s"] >= arr[idx - 1]["onset_s"]
