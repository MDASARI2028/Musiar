"""Tests for MIDI export, repeated-section consistency, Celery task import, and ONNX runtime."""

from __future__ import annotations

import io
from pathlib import Path

import mido
import onnxruntime as ort

from music_engine.harmony.chords import apply_repeated_section_consistency
from music_engine.rendering.exporters import export_midi
from music_engine.schemas.contracts import ArrangementEvent, ChordEvent, SectionCandidate
from worker.celery_app import celery_app, run_analysis_job_task


def test_midi_export_produces_valid_midi_file() -> None:
    events = [
        ArrangementEvent(
            source_note_id="n1",
            pitch_midi=64,
            string=1,
            fret_relative_to_capo=0,
            absolute_fret=0,
            onset_s=0.0,
            offset_s=0.5,
            role="vocal_melody",
            confidence=0.9,
        ),
        ArrangementEvent(
            source_note_id="n2",
            pitch_midi=69,
            string=1,
            fret_relative_to_capo=5,
            absolute_fret=5,
            onset_s=0.5,
            offset_s=1.0,
            role="vocal_melody",
            confidence=0.9,
        ),
    ]
    midi_bytes = export_midi(events, bpm=120.0)
    mid = mido.MidiFile(file=io.BytesIO(midi_bytes))
    note_ons = [m for msg in mid.tracks[0] if (m := msg).type == "note_on" and m.velocity > 0]
    assert [m.note for m in note_ons] == [64, 69]


def test_repeated_section_consistency_aligns_low_confidence_chord() -> None:
    sections = [
        SectionCandidate(id="s1", label="Section 1", start_s=0.0, end_s=8.0, confidence=0.8, is_neutral_label=True),
        SectionCandidate(id="s2", label="Section 2", start_s=8.0, end_s=16.0, confidence=0.8, is_neutral_label=True),
    ]
    chords = [
        ChordEvent(id="c1", start_s=0.0, end_s=2.0, root_pc=7, quality="maj", display_name="G", confidence=0.85),
        ChordEvent(id="c2", start_s=2.0, end_s=4.0, root_pc=2, quality="maj", display_name="D", confidence=0.84),
        ChordEvent(id="c3", start_s=4.0, end_s=6.0, root_pc=4, quality="min", display_name="Em", confidence=0.83),
        ChordEvent(id="c4", start_s=6.0, end_s=8.0, root_pc=0, quality="maj", display_name="C", confidence=0.82),
        ChordEvent(id="c5", start_s=8.0, end_s=10.0, root_pc=7, quality="maj", display_name="G", confidence=0.80),
        ChordEvent(id="c6", start_s=10.0, end_s=12.0, root_pc=2, quality="maj", display_name="D", confidence=0.81),
        ChordEvent(id="c7", start_s=12.0, end_s=14.0, root_pc=4, quality="min", display_name="Em", confidence=0.80),
        ChordEvent(id="c8", start_s=14.0, end_s=16.0, root_pc=9, quality="min", display_name="Am", confidence=0.30),
    ]
    aligned = apply_repeated_section_consistency(chords, sections)
    assert aligned[7].display_name == "C"
    assert aligned[7].confidence > 0.30


def test_celery_and_onnxruntime_ready() -> None:
    assert celery_app.main == "musiar_worker"
    assert run_analysis_job_task.name == "musiar.process_analysis_job"
    assert "CPUExecutionProvider" in ort.get_available_providers()
    assert Path("backend/Dockerfile").exists()
