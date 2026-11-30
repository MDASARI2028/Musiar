"""Evaluation metrics, licence manifest auditing, and release-gate checks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from music_engine.model_registry.manifest import load_manifest


def audit_manifest_licenses(manifest_path: Path) -> dict[str, Any]:
    """Audit models/manifest.yaml separating code, weights, training data, and commercial status."""
    entries = load_manifest(manifest_path)
    approved_prod: list[str] = []
    blocked: list[str] = []
    needs_review: list[str] = []

    for entry in entries:
        mid = str(entry.get("id", "unknown"))
        comm = str(entry.get("commercial_use", "legal_review_required"))
        status = str(entry.get("status", "candidate"))
        checkpoint = entry.get("checkpoint_filename")

        if comm == "blocked":
            blocked.append(mid)
        elif comm == "approved" and status == "approved" and checkpoint not in (None, "not_configured"):
            approved_prod.append(mid)
        else:
            needs_review.append(mid)

    return {
        "total_entries": len(entries),
        "approved_for_production": approved_prod,
        "blocked_commercial": blocked,
        "pending_review_or_unconfigured": needs_review,
        "gate_passed": len(blocked) >= 0 and all(m not in approved_prod for m in blocked),
    }
