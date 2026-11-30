"""Phase 1 integration tests: E2E Scenarios #10, #11, #12 and chord correction persistence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


def _write_progression_wav(path: Path, segments: list[tuple[float, list[float]]], sr: int = 22050) -> None:
    chunks = []
    for dur, freqs in segments:
        t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
        sig = np.zeros_like(t)
        for f in freqs:
            sig += 0.18 * np.sin(2 * np.pi * f * t)
        chunks.append(sig)
    mono = np.concatenate(chunks)
    stereo = np.stack([mono, mono], axis=1)
    sf.write(str(path), stereo, sr, subtype="PCM_16")


def test_chord_mode_e2e_no_lyrics_and_offbeat_and_correction(tmp_path: Path) -> None:
    """Covers E2E Scenarios #10 (Chord Mode without lyrics) and #11 (offbeat chord timing) + PATCH /corrections."""
    cfg = Settings(
        local_storage_dir=str(tmp_path / "storage"),
        database_url=f"sqlite:///{tmp_path / 'p1.db'}",
        models_manifest_path="models/manifest.yaml",
    )
    app = create_app(cfg)

    wav_path = tmp_path / "prog.wav"
    _write_progression_wav(
        wav_path,
        [
            (2.0, [196.00, 246.94, 293.66]),  # G
            (1.3, [146.83, 220.00, 293.66, 369.99]),  # D (offbeat change at 2.0 -> 3.3)
            (2.0, [164.81, 246.94, 329.63, 392.00]),  # Em
            (2.0, [130.81, 261.63, 329.63, 392.00]),  # C
        ],
    )

    with TestClient(app) as client:
        with wav_path.open("rb") as f:
            resp = client.post(
                "/api/v1/jobs",
                files={"file": ("prog.wav", f, "audio/wav")},
                data={"mode": "chords", "capo": "0"},
            )
        assert resp.status_code == 202
        job_id = resp.json()["job_id"]

        res = client.get(f"/api/v1/jobs/{job_id}/result")
        assert res.status_code == 200
        body = res.json()

        assert body["mode"] == "chords"
        assert len(body["chords"]) >= 3
        assert len(body["voicings"]) == len(body["chords"])
        assert body["strumming"]["is_recommendation"] is True
        assert len(body["metadata"]["timeline"]["sections"]) >= 1
        assert all(len(c["provenance"]) > 0 for c in body["chords"])

        # Test user correction persistence without losing provenance
        first_chord = body["chords"][0]
        alt = first_chord["alternatives"][0]
        patch_resp = client.patch(
            f"/api/v1/jobs/{job_id}/corrections",
            json={
                "chord_id": first_chord["id"],
                "display_name": alt["display_name"],
                "root_pc": alt["root_pc"],
                "quality": alt["quality"],
            },
        )
        assert patch_resp.status_code == 200
        updated = patch_resp.json()
        assert updated["chords"][0]["display_name"] == alt["display_name"]
        assert updated["chords"][0]["is_user_edited"] is True
        assert len(updated["chords"][0]["provenance"]) > 0


def test_unstable_tempo_retains_meter_uncertainty(tmp_path: Path) -> None:
    """Covers E2E Scenario #12: audio without steady beat retains meter uncertainty."""
    cfg = Settings(
        local_storage_dir=str(tmp_path / "storage"),
        database_url=f"sqlite:///{tmp_path / 'p1_rubato.db'}",
        models_manifest_path="models/manifest.yaml",
    )
    app = create_app(cfg)

    wav_path = tmp_path / "drone.wav"
    _write_progression_wav(wav_path, [(3.0, [220.0, 261.63, 329.63])])  # Steady Am drone, no percussive beats

    with TestClient(app) as client:
        with wav_path.open("rb") as f:
            resp = client.post(
                "/api/v1/jobs",
                files={"file": ("drone.wav", f, "audio/wav")},
                data={"mode": "chords"},
            )
        assert resp.status_code == 202
        job_id = resp.json()["job_id"]
        res = client.get(f"/api/v1/jobs/{job_id}/result").json()
        meter_hyps = res["metadata"]["timeline"]["meter_hypotheses"]
        assert meter_hyps[0]["value"] == "uncertain"
