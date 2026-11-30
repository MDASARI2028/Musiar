"""Phase 2 integration tests: E2E Scenarios #2 (vocal+BGM), #6 (humming), and #7 (spoken/unpitched)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


def _write_wav(path: Path, mono: np.ndarray, sr: int = 22050) -> None:
    stereo = np.stack([mono, mono], axis=1)
    sf.write(str(path), stereo, sr, subtype="PCM_16")


def test_tab_mode_e2e_vocal_melody_with_bgm_and_humming(tmp_path: Path) -> None:
    """Covers E2E Scenario #2 (vocal + BGM -> vocal melody TAB) & #6 (humming -> pitched vocal)."""
    cfg = Settings(
        local_storage_dir=str(tmp_path / "storage"),
        database_url=f"sqlite:///{tmp_path / 'p2.db'}",
        models_manifest_path="models/manifest.yaml",
        enable_source_separation=False,
    )
    app = create_app(cfg)

    sr = 22050
    dur = 3.0
    t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    # Prominent vocal melody (A4=440Hz first 1.5s, C5=523.25Hz next 1.5s) + quieter low BGM chord (A2+E3)
    vocal = np.where(t < 1.5, 0.35 * np.sin(2 * np.pi * 440.0 * t), 0.35 * np.sin(2 * np.pi * 523.25 * t))
    bgm = 0.08 * np.sin(2 * np.pi * 110.0 * t) + 0.08 * np.sin(2 * np.pi * 164.81 * t)
    wav_path = tmp_path / "vocal_bgm.wav"
    _write_wav(wav_path, (vocal + bgm).astype(np.float32), sr=sr)

    with TestClient(app) as client:
        with wav_path.open("rb") as f:
            resp = client.post(
                "/api/v1/jobs",
                files={"file": ("vocal_bgm.wav", f, "audio/wav")},
                data={"mode": "tab", "capo": "0"},
            )
        assert resp.status_code == 202
        job_id = resp.json()["job_id"]

        res = client.get(f"/api/v1/jobs/{job_id}/result")
        assert res.status_code == 200
        body = res.json()

        assert body["mode"] == "tab"
        assert any(s["label"] == "singing_lead" for s in body["vocal_activity"])
        assert len(body["source_notes"]) >= 2
        assert len(body["tab_arrangement"]) == len(body["source_notes"])

        # Verify MIDI pitches correspond to A4 (69) and C5 (72), excluding low BGM A2 (45)
        pitches = [n["pitch_midi"] for n in body["tab_arrangement"]]
        assert any(abs(p - 69) <= 1 for p in pitches)
        assert any(abs(p - 72) <= 1 for p in pitches)
        assert all(p >= 60 for p in pitches)


def test_tab_mode_e2e_unpitched_spoken_does_not_fabricate_notes(tmp_path: Path) -> None:
    """Covers E2E Scenario #7: unpitched/spoken-like audio produces no fabricated pitched TAB."""
    cfg = Settings(
        local_storage_dir=str(tmp_path / "storage"),
        database_url=f"sqlite:///{tmp_path / 'p2_speech.db'}",
        models_manifest_path="models/manifest.yaml",
    )
    app = create_app(cfg)

    sr = 22050
    rng = np.random.default_rng(7)
    noise = (0.12 * rng.standard_normal(sr * 2)).astype(np.float32)
    wav_path = tmp_path / "unpitched.wav"
    _write_wav(wav_path, noise, sr=sr)

    with TestClient(app) as client:
        with wav_path.open("rb") as f:
            resp = client.post(
                "/api/v1/jobs",
                files={"file": ("unpitched.wav", f, "audio/wav")},
                data={"mode": "tab"},
            )
        assert resp.status_code == 202
        job_id = resp.json()["job_id"]
        body = client.get(f"/api/v1/jobs/{job_id}/result").json()
        assert body["source_notes"] == []
        assert body["tab_arrangement"] == []
