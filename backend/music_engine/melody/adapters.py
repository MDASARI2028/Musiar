"""Common Phase 1 interfaces for framewise PitchEstimator and NoteCandidateEstimator."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from music_engine.audio.timebase import CanonicalTimebase
from music_engine.model_registry.manifest import assert_model_allowed


def to_mono_float32(audio: np.ndarray) -> np.ndarray:
    """Safely convert 1D or 2D (samples, channels) / (channels, samples) audio to 1D float32 mono."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        # Handle (num_samples, channels) vs (channels, num_samples) generically
        if arr.shape[1] <= arr.shape[0]:
            return np.mean(arr, axis=1, dtype=np.float32)
        return np.mean(arr, axis=0, dtype=np.float32)
    return arr.reshape(-1)


@dataclass
class PitchTrack:
    """Canonical-timebase framewise F0 prediction with confidence and provenance."""

    times_s: np.ndarray
    f0_hz: np.ndarray
    confidence: np.ndarray
    voiced: np.ndarray
    model_id: str
    sample_rate: int
    hop_length: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class NoteCandidate:
    """Raw note-event candidate in canonical seconds (pre-decoder, pre-role)."""

    onset_s: float
    offset_s: float
    pitch_midi: float
    confidence: float
    model_id: str
    pitch_bend: list[float] = field(default_factory=list)


@dataclass
class NoteCandidateTrack:
    """Collection of raw note-event candidates and model metadata."""

    candidates: list[NoteCandidate]
    model_id: str
    raw_outputs: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


class PitchEstimator(ABC):
    """Unified CPU/GPU interface for framewise F0 estimators (TorchCrepe, FCPE, etc.)."""

    model_id: str

    def check_license(self, *, allow_research: bool = False) -> dict[str, Any]:
        return assert_model_allowed(self.model_id, allow_research=allow_research)

    @abstractmethod
    def predict(
        self,
        audio: np.ndarray,
        sample_rate: int,
        timebase: CanonicalTimebase,
        *,
        allow_research: bool = False,
    ) -> PitchTrack:
        """Predict canonical-aligned framewise F0, confidence, and voicing."""


class NoteCandidateEstimator(ABC):
    """Unified interface for note-event candidate generators (e.g. Basic Pitch)."""

    model_id: str

    def check_license(self, *, allow_research: bool = False) -> dict[str, Any]:
        return assert_model_allowed(self.model_id, allow_research=allow_research)

    @abstractmethod
    def predict_candidates(
        self,
        audio: np.ndarray,
        sample_rate: int,
        timebase: CanonicalTimebase,
        *,
        allow_research: bool = False,
    ) -> NoteCandidateTrack:
        """Predict raw note-event candidates aligned to canonical seconds."""
