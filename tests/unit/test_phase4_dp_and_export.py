"""Phase 4 unit tests: DP fretboard optimizer vs naive lowest-fret & score exporters."""

from __future__ import annotations

import xml.etree.ElementTree as ET

from music_engine.guitar.fretboard import (
    STANDARD_TUNING,
    enumerate_fret_candidates,
    map_notes_to_fretboard_dp,
)
from music_engine.rendering.exporters import export_alphatex, export_ascii_tab, export_musicxml
from music_engine.schemas.contracts import SourceNoteEvent


def _make_seq(pitches: list[int]) -> list[SourceNoteEvent]:
    return [
        SourceNoteEvent(
            id=f"n-{i}",
            onset_s=i * 0.3,
            offset_s=(i + 1) * 0.3,
            pitch_midi=float(p),
            source="lead_vocal",
            role="vocal_melody",
            segment_type="vocal_led",
            confidence=0.9,
        )
        for i, p in enumerate(pitches)
    ]


def test_dp_optimizer_preserves_pitch_and_beats_naive_movement_cost() -> None:
    # Phrase around 7th-9th position: B4(71), C#5(73), D#5(75), E5(76), D#5(75), C#5(73)
    notes = _make_seq([71, 73, 75, 76, 75, 73])
    dp_arr = map_notes_to_fretboard_dp(notes)

    assert len(dp_arr) == len(notes)
    for src, arr in zip(notes, dp_arr):
        open_p = STANDARD_TUNING[6 - arr.string]
        assert open_p + arr.absolute_fret == int(src.pitch_midi)
        assert 0 <= arr.fret_relative_to_capo <= 19

    # Compare total fret jump against naive lowest-fret selection
    naive_frets = [min(enumerate_fret_candidates(int(n.pitch_midi)), key=lambda c: c.fret_relative_to_capo).fret_relative_to_capo for n in notes]
    dp_frets = [a.fret_relative_to_capo for a in dp_arr]

    naive_jump = sum(abs(naive_frets[i] - naive_frets[i - 1]) for i in range(1, len(naive_frets)))
    dp_jump = sum(abs(dp_frets[i] - dp_frets[i - 1]) for i in range(1, len(dp_frets)))
    assert dp_jump <= naive_jump


def test_exporters_round_trip_pitch_string_and_fret() -> None:
    notes = _make_seq([64, 67, 69, 71])
    dp_arr = map_notes_to_fretboard_dp(notes)

    tex = export_alphatex(dp_arr, bpm=110.0, capo=0)
    assert "\\tempo 110" in tex
    assert "\\tuning E4 B3 G3 D3 A2 E2" in tex
    for ev in dp_arr:
        assert f"{ev.fret_relative_to_capo}.{ev.string}." in tex

    xml_str = export_musicxml(dp_arr, bpm=110.0)
    root = ET.fromstring(xml_str)
    xml_notes = root.findall(".//note")
    assert len(xml_notes) == len(dp_arr)
    for xml_n, ev in zip(xml_notes, dp_arr):
        assert xml_n.findtext(".//technical/string") == str(ev.string)
        assert xml_n.findtext(".//technical/fret") == str(ev.fret_relative_to_capo)

    ascii_str = export_ascii_tab(dp_arr, bpm=110.0, capo=0)
    assert "Tempo ~110.0 BPM" in ascii_str
    assert "e|-" in ascii_str


def test_dp_suggests_slides_and_cuts_conservatively() -> None:
    # G4(67, fret 3 on E1) -> A4(69, fret 5 on E1, legato 0.02s gap -> slide_up) -> gap 0.4s -> G4(67 -> cut)
    notes = [
        SourceNoteEvent(id="n1", onset_s=0.0, offset_s=0.4, pitch_midi=67.0, source="lead_vocal", role="vocal_melody", segment_type="vocal_led", confidence=0.9),
        SourceNoteEvent(id="n2", onset_s=0.42, offset_s=0.8, pitch_midi=69.0, source="lead_vocal", role="vocal_melody", segment_type="vocal_led", confidence=0.9),
        SourceNoteEvent(id="n3", onset_s=1.2, offset_s=1.6, pitch_midi=67.0, source="lead_vocal", role="vocal_melody", segment_type="vocal_led", confidence=0.9),
    ]
    arr = map_notes_to_fretboard_dp(notes)
    assert arr[1].technique == "slide_up"
    assert arr[2].technique == "cut"
    ascii_str = export_ascii_tab(arr)
    assert "/5" in ascii_str
    assert "|" in ascii_str
