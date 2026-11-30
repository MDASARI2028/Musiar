"""Score & TAB exporters: alphaTex (for alphaTab), MusicXML, and rhythm-annotated ASCII TAB."""

from __future__ import annotations

import io
import xml.etree.ElementTree as ET

import mido

from music_engine.schemas.contracts import ArrangementEvent


_MIDI_TO_STEP_ALTER = [
    ("C", 0),
    ("C", 1),
    ("D", 0),
    ("D", 1),
    ("E", 0),
    ("F", 0),
    ("F", 1),
    ("G", 0),
    ("G", 1),
    ("A", 0),
    ("A", 1),
    ("B", 0),
]


def _duration_to_alphatex_denom(dur_s: float, bpm: float) -> int:
    beats = dur_s * (bpm / 60.0)
    if beats >= 3.0:
        return 1
    if beats >= 1.5:
        return 2
    if beats >= 0.75:
        return 4
    if beats >= 0.375:
        return 8
    return 16


def export_alphatex(
    events: list[ArrangementEvent],
    bpm: float = 120.0,
    capo: int = 0,
    title: str = "Musiar Adaptive Lead TAB",
) -> str:
    """Generate alphaTex notation string for @coderline/alphatab rendering."""
    header = [
        f'\\title "{title}"',
        f"\\tempo {int(round(bpm))}",
        "\\instrument 25",
        f"\\capo {capo}",
        "\\tuning E4 B3 G3 D3 A2 E2",
        ".",
    ]
    if not events:
        return "\n".join([*header, "r.1 |"])

    tokens: list[str] = []
    for ev in events:
        denom = _duration_to_alphatex_denom(max(0.05, ev.offset_s - ev.onset_s), bpm)
        tokens.append(f"{ev.fret_relative_to_capo}.{ev.string}.{denom}")

    # Group 4 notes per bar for clean alphaTab layout
    bars = [" ".join(tokens[i : i + 4]) for i in range(0, len(tokens), 4)]
    return "\n".join([*header, " | ".join(bars) + " |"])


def export_musicxml(
    events: list[ArrangementEvent],
    bpm: float = 120.0,
    title: str = "Musiar Adaptive Lead TAB",
) -> str:
    """Generate MusicXML 3.1 score-partwise with technical string/fret TAB annotations."""
    score = ET.Element("score-partwise", version="3.1")
    work = ET.SubElement(score, "work")
    ET.SubElement(work, "work-title").text = title

    part_list = ET.SubElement(score, "part-list")
    sp = ET.SubElement(part_list, "score-part", id="P1")
    ET.SubElement(sp, "part-name").text = "Acoustic Guitar"

    part = ET.SubElement(score, "part", id="P1")
    measure = ET.SubElement(part, "measure", number="1")
    attrs = ET.SubElement(measure, "attributes")
    ET.SubElement(attrs, "divisions").text = "4"
    clef = ET.SubElement(attrs, "clef")
    ET.SubElement(clef, "sign").text = "TAB"
    ET.SubElement(clef, "line").text = "5"

    for ev in events:
        note_el = ET.SubElement(measure, "note")
        pitch_el = ET.SubElement(note_el, "pitch")
        step, alter = _MIDI_TO_STEP_ALTER[ev.pitch_midi % 12]
        octave = (ev.pitch_midi // 12) - 1
        ET.SubElement(pitch_el, "step").text = step
        if alter:
            ET.SubElement(pitch_el, "alter").text = str(alter)
        ET.SubElement(pitch_el, "octave").text = str(octave)

        dur_beats = max(0.25, (ev.offset_s - ev.onset_s) * (bpm / 60.0))
        ET.SubElement(note_el, "duration").text = str(max(1, int(round(dur_beats * 4))))

        notations = ET.SubElement(note_el, "notations")
        technical = ET.SubElement(notations, "technical")
        ET.SubElement(technical, "string").text = str(ev.string)
        ET.SubElement(technical, "fret").text = str(ev.fret_relative_to_capo)

    return ET.tostring(score, encoding="unicode", xml_declaration=True)


def export_ascii_tab(
    events: list[ArrangementEvent],
    bpm: float = 120.0,
    capo: int = 0,
) -> str:
    """Secondary ASCII TAB export with tempo, capo, and onset-time metadata."""
    lines = [
        f"# Musiar ASCII TAB (Generated playable arrangement | Tempo ~{round(bpm, 1)} BPM | Capo {capo})",
        "# Role legend: V=vocal_melody, I=instrumental_lead, F=instrumental_fill",
    ]
    if not events:
        lines.append("No TAB notes.")
        return "\n".join(lines)

    role_hdr = "Role: " + " ".join(
        f"{('V' if e.role == 'vocal_melody' else 'F' if e.role == 'instrumental_fill' else 'I'):>3}"
        for e in events
    )
    lines.append(role_hdr)
    names = ["e", "B", "G", "D", "A", "E"]
    for s_idx, s_name in enumerate(names, start=1):
        cells: list[str] = []
        for idx_e, e in enumerate(events):
            sep = "|" if e.technique == "cut" else ""
            if e.string == s_idx:
                if e.technique == "slide_up" and idx_e > 0 and events[idx_e - 1].string == s_idx:
                    cells.append(f"/{e.fret_relative_to_capo}-")
                elif e.technique == "slide_down" and idx_e > 0 and events[idx_e - 1].string == s_idx:
                    cells.append(f"\\{e.fret_relative_to_capo}-")
                else:
                    cells.append(f"{sep}{e.fret_relative_to_capo}-")
            else:
                cells.append(f"{sep}---")
        lines.append(f"{s_name}|-" + "".join(cells) + "|")
    return "\n".join(lines)


def export_midi(events: list[ArrangementEvent], bpm: float = 120.0) -> bytes:
    """Export TAB arrangement events as a standard Type-0 MIDI file."""
    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    mid.tracks.append(track)

    tempo_us = mido.bpm2tempo(max(20.0, min(300.0, bpm)))
    track.append(mido.MetaMessage("set_tempo", tempo=tempo_us, time=0))
    track.append(mido.Message("program_change", program=25, time=0))  # Steel acoustic guitar

    # Build chronological note_on / note_off events in ticks
    raw_msgs: list[tuple[int, int, int, str]] = []
    for ev in events:
        on_tick = max(0, int(round(ev.onset_s * (bpm / 60.0) * 480)))
        off_tick = max(on_tick + 60, int(round(ev.offset_s * (bpm / 60.0) * 480)))
        raw_msgs.append((on_tick, 1, ev.pitch_midi, "note_on"))
        raw_msgs.append((off_tick, 0, ev.pitch_midi, "note_off"))

    raw_msgs.sort(key=lambda x: (x[0], x[1]))
    last_tick = 0
    for tick, _order, pitch, msg_type in raw_msgs:
        delta = max(0, tick - last_tick)
        last_tick = tick
        vel = 84 if msg_type == "note_on" else 0
        track.append(mido.Message(msg_type, note=max(0, min(127, pitch)), velocity=vel, time=delta))

    buf = io.BytesIO()
    mid.save(file=buf)
    return buf.getvalue()
