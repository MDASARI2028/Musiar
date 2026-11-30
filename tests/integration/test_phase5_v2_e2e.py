"""End-to-end FastAPI integration test for the Phase 1-5 adaptive v2 TAB pipeline."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


def test_v2_adaptive_tab_pipeline_end_to_end(tmp_path: Path) -> None:
    cfg = Settings(
        local_storage_dir=str(tmp_path / "storage"),
        database_url=f"sqlite:///{tmp_path / 'test_v2.db'}",
        enable_source_separation=False,
        use_event_decoder_v2=True,
    )
    app = create_app(cfg)
    fixture = Path("benchmarks/fixtures/vocal_continuity_vibrato_gap.wav")
    assert fixture.exists()

    with TestClient(app) as client:
        with fixture.open("rb") as f:
            resp = client.post(
                "/api/v1/jobs",
                files={"file": ("vocal.wav", f, "audio/wav")},
                data={"mode": "tab", "capo": "0"},
            )
        assert resp.status_code == 202, resp.text
        job_id = resp.json()["job_id"]

        job_info = client.get(f"/api/v1/jobs/{job_id}").json()
        assert job_info["status"] == "completed", job_info
        res = client.get(f"/api/v1/jobs/{job_id}/result")
        assert res.status_code == 200, res.text
        data = res.json()
        assert len(data["source_notes"]) >= 1
        assert len(data["tab_arrangement"]) == len(data["source_notes"])
        assert data["alphatex"] and len(data["alphatex"]) > 0
        # Verify stage metrics artifact was persisted
        metrics_file = tmp_path / "storage" / "results" / f"{job_id}_metrics.json"
        assert metrics_file.exists()
