"""Stage-level runtime and process RSS memory observability."""

from __future__ import annotations

import ctypes
import logging
import os
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator

logger = logging.getLogger("musiar.pipeline")


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_process_memory_mb() -> tuple[float, float]:
    """Return (current_rss_mb, peak_rss_mb) for the current process."""
    if sys.platform == "win32":
        try:
            counters = _ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            kernel32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            psapi.GetProcessMemoryInfo.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_ProcessMemoryCounters),
                ctypes.c_ulong,
            ]
            psapi.GetProcessMemoryInfo.restype = ctypes.c_bool
            handle = kernel32.GetCurrentProcess()
            ok = psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
            if ok:
                mb = 1024.0 * 1024.0
                return round(counters.WorkingSetSize / mb, 2), round(counters.PeakWorkingSetSize / mb, 2)
        except Exception:
            pass
    else:
        try:
            import resource  # noqa: PLC0415

            usage = resource.getrusage(resource.RUSAGE_SELF)
            peak_kb = usage.ru_maxrss
            if sys.platform == "darwin":
                peak_mb = round(peak_kb / (1024.0 * 1024.0), 2)
            else:
                peak_mb = round(peak_kb / 1024.0, 2)
            return peak_mb, peak_mb
        except Exception:
            pass
    return 0.0, 0.0


@dataclass
class StageMetric:
    stage: str
    duration_s: float
    rss_mb: float
    peak_rss_mb: float
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "duration_s": round(self.duration_s, 4),
            "rss_mb": self.rss_mb,
            "peak_rss_mb": self.peak_rss_mb,
            **self.extra,
        }


class StageProfiler:
    """Collects per-stage wall-clock timings and process RSS memory."""

    def __init__(self, job_id: str) -> None:
        self.job_id = job_id
        self.stages: list[StageMetric] = []
        self._start_t = time.perf_counter()

    @contextmanager
    def stage(self, name: str, **extra: Any) -> Iterator[dict[str, Any]]:
        t0 = time.perf_counter()
        meta: dict[str, Any] = dict(extra)
        try:
            yield meta
        finally:
            dt = time.perf_counter() - t0
            rss_mb, peak_rss_mb = get_process_memory_mb()
            metric = StageMetric(stage=name, duration_s=dt, rss_mb=rss_mb, peak_rss_mb=peak_rss_mb, extra=meta)
            self.stages.append(metric)
            logger.info(
                "job=%s stage=%s duration_s=%.3f rss_mb=%.2f peak_rss_mb=%.2f extra=%s",
                self.job_id,
                name,
                dt,
                rss_mb,
                peak_rss_mb,
                meta,
            )

    def summary(self, audio_duration_s: float | None = None) -> dict[str, Any]:
        total_s = time.perf_counter() - self._start_t
        rss_mb, peak_rss_mb = get_process_memory_mb()
        rtf = round(total_s / audio_duration_s, 4) if audio_duration_s and audio_duration_s > 0 else None
        return {
            "job_id": self.job_id,
            "total_duration_s": round(total_s, 4),
            "audio_duration_s": round(audio_duration_s, 4) if audio_duration_s is not None else None,
            "rtf": rtf,
            "rss_mb": rss_mb,
            "peak_rss_mb": peak_rss_mb,
            "cpu_count": os.cpu_count(),
            "stages": [s.to_dict() for s in self.stages],
        }
