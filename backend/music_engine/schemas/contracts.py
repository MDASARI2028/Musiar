"""Canonical versioned data contracts for the Music-to-Acoustic-Guitar platform."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


SCHEMA_VERSION = "1.0"


class AnalysisMode(str, Enum):
    CHORDS = "chords"
    TAB = "tab"


class JobStatus(str, Enum):
    QUEUED = "queued"
    VALIDATING = "validating"
    DECODING = "decoding"
    ANALYSING = "analysing"
    SEPARATING = "separating"
    TRANSCRIBING = "transcribing"
    ARRANGING = "arranging"
    RENDERING = "rendering"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobError(BaseModel):
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class Job(BaseModel):
    job_id: str
    status: JobStatus
    phase: str
    progress: int = Field(ge=0, le=100)
    mode: AnalysisMode
    filename: str
    tuning: list[int] = Field(default_factory=lambda: [40, 45, 50, 55, 59, 64])
    capo: int = Field(default=0, ge=0, le=12)
    created_at: datetime
    updated_at: datetime
    error: JobError | None = None


class Provenance(BaseModel):
    model_name: str
    model_version: str
    checkpoint_sha256: str | None = None
    library_version: str | None = None
    inference_config: dict[str, Any] = Field(default_factory=dict)
    input_source: str = "original_mix"
    sample_rate_hz: int
    raw_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    calibrated_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    alternatives: list[dict[str, Any]] = Field(default_factory=list)
    license_status: str = "unreviewed"


class AssetMetadata(BaseModel):
    duration_s: float = Field(ge=0.0)
    original_sample_rate: int = Field(gt=0)
    channels: int = Field(ge=1)
    codec: str
    file_size_bytes: int = Field(ge=0)
    peak_amplitude: float = Field(ge=0.0)
    is_clipping: bool = False


class Hypothesis(BaseModel):
    value: Any
    confidence: float = Field(ge=0.0, le=1.0)
    source: str = "dsp"


class SectionCandidate(BaseModel):
    id: str
    label: str
    start_s: float = Field(ge=0.0)
    end_s: float = Field(ge=0.0)
    confidence: float = Field(ge=0.0, le=1.0)
    is_neutral_label: bool = True


class TimelineMetadata(BaseModel):
    primary_unit: Literal["seconds"] = "seconds"
    beats_s: list[float] = Field(default_factory=list)
    downbeats_s: list[float] = Field(default_factory=list)
    tempo_hypotheses: list[Hypothesis] = Field(default_factory=list)
    meter_hypotheses: list[Hypothesis] = Field(default_factory=list)
    key_hypotheses: list[Hypothesis] = Field(default_factory=list)
    sections: list[SectionCandidate] = Field(default_factory=list)


class AnalysisMetadata(BaseModel):
    schema_version: str = SCHEMA_VERSION
    asset: AssetMetadata
    timeline: TimelineMetadata = Field(default_factory=TimelineMetadata)


class ChordAlternative(BaseModel):
    display_name: str
    root_pc: int = Field(ge=0, le=11)
    quality: str
    confidence: float = Field(ge=0.0, le=1.0)


class ChordEvent(BaseModel):
    id: str
    start_s: float = Field(ge=0.0)
    end_s: float = Field(ge=0.0)
    start_beat: float | None = None
    end_beat: float | None = None
    root_pc: int = Field(ge=0, le=11)
    quality: str
    extensions: list[str] = Field(default_factory=list)
    bass_midi: int | None = None
    inversion: int = Field(default=0, ge=0)
    display_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    alternatives: list[ChordAlternative] = Field(default_factory=list)
    provenance: list[Provenance] = Field(default_factory=list)
    is_user_edited: bool = False


class ChordVoicing(BaseModel):
    chord_event_id: str
    tuning: list[int] = Field(default_factory=lambda: [40, 45, 50, 55, 59, 64])
    capo: int = Field(default=0, ge=0, le=12)
    frets: list[int] = Field(min_length=6, max_length=6)
    fingers: list[int] = Field(default_factory=list)
    position_name: str
    voice_leading_cost: float = 0.0
    is_recommended: bool = True


class StrummingRecommendation(BaseModel):
    pattern: str
    meter: str
    bpm: float | None = None
    note: str = "Generated arrangement recommendation, not a transcription of the original guitarist."
    is_recommendation: Literal[True] = True


class PitchPoint(BaseModel):
    time_s: float = Field(ge=0.0)
    pitch_midi: float
    confidence: float = Field(ge=0.0, le=1.0)


class SourceNoteEvent(BaseModel):
    id: str
    onset_s: float = Field(ge=0.0)
    offset_s: float = Field(ge=0.0)
    onset_beat: float | None = None
    offset_beat: float | None = None
    pitch_midi: float
    pitch_curve: list[PitchPoint] = Field(default_factory=list)
    source: str
    role: str
    segment_type: Literal["vocal_led", "instrumental_led", "spoken_or_rap", "uncertain"]
    confidence: float = Field(ge=0.0, le=1.0)
    alternatives: list[dict[str, Any]] = Field(default_factory=list)
    provenance: list[Provenance] = Field(default_factory=list)


class ArrangementEvent(BaseModel):
    source_note_id: str
    pitch_midi: int = Field(ge=0, le=127)
    string: int = Field(ge=1, le=6)
    fret_relative_to_capo: int = Field(ge=0, le=24)
    absolute_fret: int = Field(ge=0, le=24)
    left_hand_finger: int | None = Field(default=None, ge=1, le=4)
    onset_s: float = Field(ge=0.0)
    offset_s: float = Field(ge=0.0)
    role: str
    technique: str | None = None
    octave_shift: int = 0
    confidence: float = Field(ge=0.0, le=1.0)


class VocalActivitySegment(BaseModel):
    id: str
    start_s: float = Field(ge=0.0)
    end_s: float = Field(ge=0.0)
    label: Literal["singing_lead", "instrumental", "spoken_or_rap", "uncertain"]
    confidence: float = Field(ge=0.0, le=1.0)
    singing_prob: float = Field(ge=0.0, le=1.0)
    source: str


class AudioStemInfo(BaseModel):
    name: str
    label: str
    description: str
    url: str


class AnalysisResult(BaseModel):
    schema_version: str = SCHEMA_VERSION
    job_id: str
    mode: AnalysisMode
    metadata: AnalysisMetadata
    chords: list[ChordEvent] = Field(default_factory=list)
    voicings: list[ChordVoicing] = Field(default_factory=list)
    strumming: StrummingRecommendation | None = None
    vocal_activity: list[VocalActivitySegment] = Field(default_factory=list)
    source_notes: list[SourceNoteEvent] = Field(default_factory=list)
    tab_arrangement: list[ArrangementEvent] = Field(default_factory=list)
    alphatex: str | None = None
    available_stems: list[AudioStemInfo] = Field(default_factory=list)
    processing_summary: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class ModelCapability(BaseModel):
    id: str
    purpose: str
    status: Literal["ready", "not_configured", "blocked"]
    reason: str
    license_status: str


class CapabilitiesResponse(BaseModel):
    schema_version: str = SCHEMA_VERSION
    compute_device: str
    available_modes: list[AnalysisMode]
    supported_formats: list[str]
    max_upload_mb: int
    max_duration_seconds: int
    models: list[ModelCapability] = Field(default_factory=list)
