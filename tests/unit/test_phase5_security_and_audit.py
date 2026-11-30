"""Phase 5 unit tests: licence manifest audit & rights confirmation."""

from __future__ import annotations

from pathlib import Path

from music_engine.evaluation.metrics import audit_manifest_licenses


def test_manifest_audit_blocks_non_commercial_models() -> None:
    report = audit_manifest_licenses(Path("models/manifest.yaml"))
    assert report["gate_passed"] is True
    assert "melodia" in report["blocked_commercial"]
    assert "melodia" not in report["approved_for_production"]
    assert "smad_crnn" in report["pending_review_or_unconfigured"]
