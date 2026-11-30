"""Model manifest loader, capability reporter, and production licence gate."""

from __future__ import annotations

import shutil
from pathlib import Path

import yaml

from music_engine.schemas.contracts import AnalysisMode, CapabilitiesResponse, ModelCapability

DEFAULT_REGISTRY_PATH = Path(__file__).resolve().parents[3] / "docs" / "licensing" / "model_registry.yaml"
PRODUCTION_ALLOWED_STATUSES = {"approved", "approved_candidate"}
RESEARCH_ALLOWED_STATUSES = {"approved", "approved_candidate", "evaluation_only", "research_only"}


class ModelLicenseGateError(RuntimeError):
    """Raised when a model is not cleared by the registry for the requested runtime mode."""


def load_manifest(manifest_path: Path) -> list[dict]:
    if not manifest_path.exists():
        return []
    data = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    return data.get("models", [])


def assert_model_allowed(
    model_id: str,
    *,
    registry_path: Path | None = None,
    allow_research: bool = False,
) -> dict:
    """Refuse to load any model unless its registry status and licence allow the target mode."""
    path = registry_path or DEFAULT_REGISTRY_PATH
    entries = load_manifest(path)
    if not entries:
        raise ModelLicenseGateError(f"Model registry missing or empty: {path}")

    entry = next((item for item in entries if str(item.get("id")) == model_id), None)
    if entry is None:
        raise ModelLicenseGateError(f"Model '{model_id}' is not registered in {path}")

    status = str(entry.get("status", "unknown")).lower()
    commercial = str(entry.get("commercial_inference", "unverified")).lower()

    if allow_research:
        if status not in RESEARCH_ALLOWED_STATUSES:
            raise ModelLicenseGateError(
                f"Model '{model_id}' has status='{status}' and is blocked even in research mode."
            )
        return entry

    if status not in PRODUCTION_ALLOWED_STATUSES or commercial != "approved":
        raise ModelLicenseGateError(
            f"Model '{model_id}' blocked from production load (status='{status}', commercial_inference='{commercial}')."
        )
    return entry


def verify_checkpoint_sha256(
    file_path: Path,
    model_id: str,
    *,
    registry_path: Path | None = None,
) -> bool:
    """Verify a local checkpoint's SHA-256 matches the pinned hash in the model registry."""
    import hashlib  # noqa: PLC0415

    path = registry_path or DEFAULT_REGISTRY_PATH
    entries = load_manifest(path)
    entry = next((item for item in entries if str(item.get("id")) == model_id), None)
    if entry is None:
        raise ModelLicenseGateError(f"Model '{model_id}' is not registered in {path}")
    expected = str(entry.get("artifact_sha256", "")).strip().lower()
    if not expected or expected in {"required", "n/a"}:
        raise ModelLicenseGateError(f"Model '{model_id}' does not have a pinned artifact_sha256 in {path}")
    if not file_path.exists() or not file_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {file_path}")
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    actual = h.hexdigest().lower()
    if actual != expected:
        raise ModelLicenseGateError(f"SHA-256 mismatch for '{model_id}': expected {expected}, got {actual}")
    return True


def build_capabilities(
    manifest_path: Path,
    compute_device: str,
    supported_formats: list[str],
    max_upload_mb: int,
    max_duration_seconds: int,
) -> CapabilitiesResponse:
    entries = load_manifest(manifest_path)
    ffmpeg_ok = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None

    capabilities: list[ModelCapability] = []
    for entry in entries:
        model_id = str(entry.get("id", "unknown"))
        purpose = str(entry.get("purpose", "unknown"))
        commercial_use = str(entry.get("commercial_use", "legal_review_required"))
        checkpoint = entry.get("checkpoint_filename")

        if model_id == "ffmpeg_decoder":
            status = "ready" if ffmpeg_ok else "not_configured"
            reason = "FFmpeg and ffprobe available on PATH" if ffmpeg_ok else "FFmpeg/ffprobe missing from PATH"
        elif commercial_use == "blocked":
            status = "blocked"
            reason = "Restricted/non-commercial license; research benchmark only"
        elif not checkpoint or checkpoint == "not_configured":
            status = "not_configured"
            reason = "Model checkpoint not configured or not yet integrated"
        else:
            status = "ready"
            reason = "Configured and approved in manifest"

        capabilities.append(
            ModelCapability(
                id=model_id,
                purpose=purpose,
                status=status,
                reason=reason,
                license_status=commercial_use,
            )
        )

    return CapabilitiesResponse(
        compute_device=compute_device,
        available_modes=[AnalysisMode.CHORDS, AnalysisMode.TAB],
        supported_formats=supported_formats,
        max_upload_mb=max_upload_mb,
        max_duration_seconds=max_duration_seconds,
        models=capabilities,
    )
