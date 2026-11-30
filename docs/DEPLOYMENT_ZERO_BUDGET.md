# Musiar — Zero-Budget Deployment Architecture (Phase 8)

**Budget:** Strict ₹0 mandatory spend (no paid GPU rentals, no paid APIs, no paid overage tiers).

## 1. Independent Frontend & Inference Backend
- **Frontend (`apps/web/`):** Static React + TypeScript + Vite bundle (`npm run build`), deployable on free static hosting (e.g., Cloudflare Pages) pointing `VITE_API_URL` to the backend origin.
- **Inference Backend (`backend/`):** Python 3.11 + FastAPI + FFmpeg + `onnxruntime` + CPU PyTorch, runnable locally or on a free ARM64/x86_64 host (e.g., Oracle Always Free Ampere A1 or self-hosted origin behind Cloudflare Tunnel).
- **No Notebook GPU Runtime Dependency:** All inference runs from pinned local checkpoints (`Basic Pitch ONNX` `nmp.onnx`, `TorchCrepe` `tiny.pth`) verified by `assert_model_allowed(...)` and `verify_checkpoint_sha256(...)`.

## 2. Guardrails & Resource Limits
- **Bounded 1-Worker Serialization:** `_WORKER_SERIAL_LOCK` ensures only 1 heavy inference job executes at a time on 16 GB RAM, while `max_pending_jobs` (default `8`) returns HTTP `429` under queue saturation.
- **Subprocess Timeouts:** `ffprobe` (`30 s`) and `ffmpeg` (`120 s`) enforce hard timeouts and surface `AudioValidationError`.
- **File & Format Validation:** Upload extension allow-list, empty-file rejection, `max_upload_mb` (`50 MB`), and `max_duration_seconds` (`600 s`).
- **Licence & Hash Pinning:** `docs/licensing/model_registry.yaml` blocks `evaluation_only`, `research_only`, and `excluded` weights from production inference.
