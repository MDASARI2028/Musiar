"""FastAPI application and v1 API endpoints."""

from __future__ import annotations

import json
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field
from sqlalchemy import text

from app.core.config import Settings, settings
from app.database.db import JobRecord, init_session_factory
from app.storage.local import LocalStorageBackend
from music_engine.guitar.voicings import generate_voicings
from music_engine.model_registry.manifest import build_capabilities
from music_engine.rendering.exporters import export_alphatex, export_ascii_tab, export_midi, export_musicxml
from music_engine.schemas.contracts import (
    AnalysisMode,
    AnalysisResult,
    CapabilitiesResponse,
    Job,
    JobError,
    JobStatus,
)
from worker.tasks.pipeline import process_analysis_job

_WORKER_SERIAL_LOCK = threading.Lock()


def _run_serialized_job(job_id: str, session_factory, storage, cfg) -> None:
    """Bounded one-worker execution lock so heavy models never run concurrently on 16 GB RAM."""
    with _WORKER_SERIAL_LOCK:
        process_analysis_job(job_id, session_factory, storage, cfg)


class ChordCorrectionPayload(BaseModel):
    chord_id: str
    display_name: str
    root_pc: int = Field(ge=0, le=11)
    quality: str


class TabCorrectionPayload(BaseModel):
    source_note_id: str
    string: int = Field(ge=1, le=6)
    fret_relative_to_capo: int = Field(ge=0, le=24)


def create_app(app_settings: Settings | None = None) -> FastAPI:
    cfg = app_settings or settings
    storage = LocalStorageBackend(cfg.storage_path)
    session_factory = init_session_factory(cfg.database_url)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if cfg.queue_backend == "in_process":
            with session_factory() as session:
                orphaned = (
                    session.query(JobRecord)
                    .filter(JobRecord.status.notin_([JobStatus.COMPLETED.value, JobStatus.FAILED.value]))
                    .all()
                )
                for rec in orphaned:
                    rec.status = JobStatus.FAILED.value
                    rec.phase = "failed"
                    rec.progress = 100
                    rec.error_json = JobError(
                        code="worker_restarted",
                        message="Job interrupted by server restart.",
                    ).model_dump_json()
                if orphaned:
                    session.commit()
        yield

    app = FastAPI(title=cfg.app_name, version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _record_to_job(record: JobRecord) -> Job:
        error = JobError.model_validate_json(record.error_json) if record.error_json else None
        return Job(
            job_id=record.job_id,
            status=JobStatus(record.status),
            phase=record.phase,
            progress=record.progress,
            mode=AnalysisMode(record.mode),
            filename=record.filename,
            tuning=json.loads(record.tuning_json),
            capo=record.capo,
            created_at=record.created_at,
            updated_at=record.updated_at,
            error=error,
        )

    @app.get("/health/live")
    def health_live() -> dict[str, str]:
        return {"status": "live"}

    @app.get("/health/ready")
    def health_ready() -> dict[str, str]:
        with session_factory() as session:
            session.execute(text("SELECT 1"))
        return {"status": "ready", "queue_backend": cfg.queue_backend}

    @app.get("/api/v1/capabilities", response_model=CapabilitiesResponse)
    def get_capabilities() -> CapabilitiesResponse:
        return build_capabilities(
            manifest_path=Path(cfg.models_manifest_path),
            compute_device=cfg.compute_device,
            supported_formats=cfg.allowed_format_list,
            max_upload_mb=cfg.max_upload_mb,
            max_duration_seconds=cfg.max_duration_seconds,
        )

    @app.post("/api/v1/jobs", response_model=Job, status_code=202)
    async def create_job(
        background_tasks: BackgroundTasks,
        file: UploadFile = File(...),
        mode: AnalysisMode = Form(AnalysisMode.CHORDS),
        capo: int = Form(0),
        rights_confirmed: bool = Form(True),
    ) -> Job:
        if not rights_confirmed:
            raise HTTPException(
                status_code=400,
                detail="User must confirm rights/permission to upload and process this audio.",
            )
        if capo < 0 or capo > 12:
            raise HTTPException(status_code=422, detail="capo must be between 0 and 12")

        filename = Path(file.filename or "upload.bin").name
        ext = Path(filename).suffix.lstrip(".").lower()
        if ext and ext not in cfg.allowed_format_list:
            raise HTTPException(status_code=400, detail=f"Unsupported file extension: .{ext}")

        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")
        if len(raw_bytes) > cfg.max_upload_mb * 1024 * 1024:
            raise HTTPException(status_code=413, detail=f"File exceeds {cfg.max_upload_mb} MB limit")

        job_id = str(uuid.uuid4())
        audio_key = f"uploads/{job_id}/{filename}"
        storage.save_bytes(audio_key, raw_bytes)

        with session_factory() as session:
            active_count = (
                session.query(JobRecord)
                .filter(JobRecord.status.notin_([JobStatus.COMPLETED.value, JobStatus.FAILED.value]))
                .count()
            )
            if active_count >= cfg.max_pending_jobs:
                raise HTTPException(
                    status_code=429,
                    detail=f"Worker queue is full ({active_count}/{cfg.max_pending_jobs} active jobs). Retry shortly.",
                )
            record = JobRecord(
                job_id=job_id,
                status=JobStatus.QUEUED.value,
                phase="queued",
                progress=0,
                mode=mode.value,
                filename=filename,
                audio_key=audio_key,
                tuning_json=json.dumps([40, 45, 50, 55, 59, 64]),
                capo=capo,
            )
            session.add(record)
            session.commit()
            session.refresh(record)
            job = _record_to_job(record)

        if cfg.queue_backend == "celery":
            from worker.celery_app import run_analysis_job_task

            run_analysis_job_task.delay(job_id)
        else:
            background_tasks.add_task(_run_serialized_job, job_id, session_factory, storage, cfg)
        return job

    @app.get("/api/v1/jobs", response_model=list[Job])
    def list_jobs(status: JobStatus | None = None, limit: int = Query(50, ge=1, le=200)) -> list[Job]:
        with session_factory() as session:
            stmt = session.query(JobRecord)
            if status is not None:
                stmt = stmt.filter(JobRecord.status == status.value)
            records = stmt.order_by(JobRecord.created_at.desc()).limit(limit).all()
            return [_record_to_job(r) for r in records]

    @app.get("/api/v1/jobs/{job_id}", response_model=Job)
    def get_job(job_id: str) -> Job:
        with session_factory() as session:
            record = session.get(JobRecord, job_id)
            if record is None:
                raise HTTPException(status_code=404, detail="Job not found")
            return _record_to_job(record)

    @app.get("/api/v1/jobs/{job_id}/result", response_model=AnalysisResult)
    def get_job_result(job_id: str) -> AnalysisResult:
        with session_factory() as session:
            record = session.get(JobRecord, job_id)
            if record is None:
                raise HTTPException(status_code=404, detail="Job not found")
            if record.status != JobStatus.COMPLETED.value or not record.result_key:
                raise HTTPException(status_code=409, detail=f"Job is not completed (status={record.status})")
            result_path = storage.get_path(record.result_key)
            if not result_path.exists():
                raise HTTPException(status_code=500, detail="Result artifact missing")
            return AnalysisResult.model_validate_json(result_path.read_text(encoding="utf-8"))

    @app.get("/api/v1/jobs/{job_id}/audio")
    def get_job_audio(job_id: str) -> FileResponse:
        with session_factory() as session:
            record = session.get(JobRecord, job_id)
            if record is None:
                raise HTTPException(status_code=404, detail="Job not found")
            audio_path = storage.get_path(record.audio_key)
            if not audio_path.exists():
                raise HTTPException(status_code=404, detail="Audio file missing")
            return FileResponse(path=audio_path, filename=record.filename)

    @app.get("/api/v1/jobs/{job_id}/stems/{stem_name}")
    def get_job_stem(job_id: str, stem_name: str) -> FileResponse:
        allowed_stems = {"vocals", "drums", "bass", "other", "harmonic", "percussive", "vocal_focused", "cleaned_melody"}
        if stem_name not in allowed_stems:
            raise HTTPException(status_code=400, detail="Invalid stem name")
        with session_factory() as session:
            record = session.get(JobRecord, job_id)
            if record is None:
                raise HTTPException(status_code=404, detail="Job not found")
            stem_path = storage.get_path(f"stems/{job_id}/{stem_name}.wav")
            if not stem_path.exists():
                raise HTTPException(status_code=404, detail="Stem not available for this job")
            return FileResponse(path=stem_path, media_type="audio/wav", filename=f"{stem_name}.wav")

    @app.patch("/api/v1/jobs/{job_id}/corrections", response_model=AnalysisResult)
    def apply_chord_correction(job_id: str, payload: ChordCorrectionPayload) -> AnalysisResult:
        with session_factory() as session:
            record = session.get(JobRecord, job_id)
            if record is None:
                raise HTTPException(status_code=404, detail="Job not found")
            if record.status != JobStatus.COMPLETED.value or not record.result_key:
                raise HTTPException(status_code=409, detail="Job is not completed")
            result_path = storage.get_path(record.result_key)
            result = AnalysisResult.model_validate_json(result_path.read_text(encoding="utf-8"))

            updated = False
            for chord in result.chords:
                if chord.id == payload.chord_id:
                    chord.display_name = payload.display_name
                    chord.root_pc = payload.root_pc
                    chord.quality = payload.quality
                    chord.is_user_edited = True
                    updated = True
                    break

            if not updated:
                raise HTTPException(status_code=404, detail=f"Chord {payload.chord_id} not found")

            tuning = json.loads(record.tuning_json)
            result.voicings = generate_voicings(result.chords, tuning=tuning, capo=record.capo)
            storage.save_bytes(record.result_key, result.model_dump_json(indent=2).encode("utf-8"))
            return result

    @app.patch("/api/v1/jobs/{job_id}/tab-corrections", response_model=AnalysisResult)
    def apply_tab_correction(job_id: str, payload: TabCorrectionPayload) -> AnalysisResult:
        with session_factory() as session:
            record = session.get(JobRecord, job_id)
            if record is None:
                raise HTTPException(status_code=404, detail="Job not found")
            if record.status != JobStatus.COMPLETED.value or not record.result_key:
                raise HTTPException(status_code=409, detail="Job is not completed")
            result_path = storage.get_path(record.result_key)
            result = AnalysisResult.model_validate_json(result_path.read_text(encoding="utf-8"))

            tuning = json.loads(record.tuning_json)
            updated = False
            for ev in result.tab_arrangement:
                if ev.source_note_id == payload.source_note_id:
                    ev.string = payload.string
                    ev.fret_relative_to_capo = payload.fret_relative_to_capo
                    ev.absolute_fret = payload.fret_relative_to_capo + record.capo
                    open_pitch = tuning[6 - payload.string]
                    ev.pitch_midi = open_pitch + payload.fret_relative_to_capo + record.capo
                    updated = True
                    break

            if not updated:
                raise HTTPException(status_code=404, detail=f"Note {payload.source_note_id} not found")

            th = result.metadata.timeline.tempo_hypotheses
            bpm = float(th[0].value) if th and isinstance(th[0].value, (int, float)) else 120.0
            result.alphatex = export_alphatex(result.tab_arrangement, bpm=bpm, capo=record.capo)
            storage.save_bytes(record.result_key, result.model_dump_json(indent=2).encode("utf-8"))
            return result

    @app.get("/api/v1/jobs/{job_id}/export")
    def export_job_score(
        job_id: str,
        format: str = Query("alphatex", pattern="^(alphatex|musicxml|ascii|midi)$"),
    ):
        with session_factory() as session:
            record = session.get(JobRecord, job_id)
            if record is None:
                raise HTTPException(status_code=404, detail="Job not found")
            if record.status != JobStatus.COMPLETED.value or not record.result_key:
                raise HTTPException(status_code=409, detail="Job is not completed")
            result_path = storage.get_path(record.result_key)
            result = AnalysisResult.model_validate_json(result_path.read_text(encoding="utf-8"))
            th = result.metadata.timeline.tempo_hypotheses
            bpm = float(th[0].value) if th and isinstance(th[0].value, (int, float)) else 120.0

            if format == "midi":
                return Response(content=export_midi(result.tab_arrangement, bpm=bpm), media_type="audio/midi")
            if format == "musicxml":
                xml_str = export_musicxml(result.tab_arrangement, bpm=bpm)
                return PlainTextResponse(content=xml_str, media_type="application/xml")
            if format == "ascii":
                return PlainTextResponse(content=export_ascii_tab(result.tab_arrangement, bpm=bpm, capo=record.capo))
            return PlainTextResponse(content=result.alphatex or export_alphatex(result.tab_arrangement, bpm=bpm, capo=record.capo))

    @app.delete("/api/v1/jobs/{job_id}")
    def delete_job(job_id: str) -> dict[str, str]:
        with session_factory() as session:
            record = session.get(JobRecord, job_id)
            if record is None:
                raise HTTPException(status_code=404, detail="Job not found")
            storage.delete(record.audio_key)
            if record.result_key:
                storage.delete(record.result_key)
            for s_name in ("vocals", "drums", "bass", "other", "harmonic", "percussive", "vocal_focused", "cleaned_melody"):
                storage.delete(f"stems/{job_id}/{s_name}.wav")
            session.delete(record)
            session.commit()
            return {"status": "deleted", "job_id": job_id}

    return app


app = create_app()
