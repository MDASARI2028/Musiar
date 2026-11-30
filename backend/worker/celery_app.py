"""Celery application and task wrapper for distributed Redis-backed worker execution."""

from __future__ import annotations

from celery import Celery

from app.core.config import settings
from app.database.db import init_session_factory
from app.storage.local import LocalStorageBackend
from worker.tasks.pipeline import process_analysis_job

celery_app = Celery(
    "musiar_worker",
    broker=settings.redis_url,
    backend=settings.redis_url,
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_track_started=True,
)


@celery_app.task(name="musiar.process_analysis_job")
def run_analysis_job_task(job_id: str) -> None:
    session_factory = init_session_factory(settings.database_url)
    storage = LocalStorageBackend(settings.storage_path)
    process_analysis_job(job_id, session_factory, storage, settings)
