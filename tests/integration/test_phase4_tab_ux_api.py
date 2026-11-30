"""Phase 4 integration tests: alphaTex generation, exports, and TAB manual corrections."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


def test_tab_exports_and_manual_correction_persistence(tmp_path: Path) -> None:
    cfg = Settings(
        local_storage_dir=str(tmp_path / "storage"),
        database_url=f"sqlite:///{tmp_path / 'p4.db'}",
        models_manifest_path="models/manifest.yaml",
    )
    app = create_app(cfg)

    sr = 22050
    t = np.linspace(0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    vocal = (0.3 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    wav_path = tmp_path / "vocal_a4.wav"
    sf.write(str(wav_path), np.stack([vocal, vocal], axis=1), sr, subtype="PCM_16")

    with TestClient(app) as client:
        with wav_path.open("rb") as f:
            resp = client.post("/api/v1/jobs", files={"file": ("vocal_a4.wav", f, "audio/wav")}, data={"mode": "tab"})
        assert resp.status_code == 202
        job_id = resp.json()["job_id"]

        res = client.get(f"/api/v1/jobs/{job_id}/result").json()
        assert res["alphatex"] is not None
        assert len(res["tab_arrangement"]) >= 1

        # Verify all 3 export formats
        for fmt in ("alphatex", "musicxml", "ascii"):
            exp = client.get(f"/api/v1/jobs/{job_id}/export?format={fmt}")
            assert exp.status_code == 200
            assert len(exp.text) > 20

        # Apply manual TAB correction to first note (e.g., move A4=69 to string 2 fret 10)
        first_id = res["tab_arrangement"][0]["source_note_id"]
        patch = client.patch(
            f"/api/v1/jobs/{job_id}/tab-corrections",
            json={"source_note_id": first_id, "string": 2, "fret_relative_to_capo": 10},
        )
        assert patch.status_code == 200
        updated = patch.json()
        assert updated["tab_arrangement"][0]["string"] == 2
        assert updated["tab_arrangement"][0]["fret_relative_to_capo"] == 10
        assert "10.2." in updated["alphatex"]
