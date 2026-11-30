"""Vocal-pause instrumental fill detection (includes fills only when salient & coherent)."""

from __future__ import annotations

from music_engine.schemas.contracts import SourceNoteEvent, VocalActivitySegment


def select_confident_fills(
    vocal_activity: list[VocalActivitySegment],
    instrumental_notes: list[SourceNoteEvent],
    max_pause_s: float = 4.0,
    min_fill_notes: int = 2,
    min_confidence: float = 0.55,
) -> tuple[list[SourceNoteEvent], list[SourceNoteEvent]]:
    """Split instrumental notes into main instrumental leads vs short vocal-pause fills.

    Short instrumental pauses flanked by singing_lead segments are only kept as fills
    when they contain a coherent melodic phrase (>= min_fill_notes and >= min_confidence).
    Otherwise, the gap is left empty rather than injecting accompaniment noise.
    """
    short_pause_ids: set[str] = set()
    for idx, seg in enumerate(vocal_activity):
        if seg.label != "instrumental":
            continue
        dur = seg.end_s - seg.start_s
        has_prev_vocal = idx > 0 and vocal_activity[idx - 1].label == "singing_lead"
        has_next_vocal = idx + 1 < len(vocal_activity) and vocal_activity[idx + 1].label == "singing_lead"
        if has_prev_vocal and has_next_vocal and dur <= max_pause_s:
            short_pause_ids.add(seg.id)

    seg_by_id = {s.id: s for s in vocal_activity}
    lead_notes: list[SourceNoteEvent] = []
    fill_notes: list[SourceNoteEvent] = []

    # Group notes by whether they fall into a short vocal pause or a full instrumental section
    pause_buckets: dict[str, list[SourceNoteEvent]] = {sid: [] for sid in short_pause_ids}

    for note in instrumental_notes:
        mid = 0.5 * (note.onset_s + note.offset_s)
        matched_pause = None
        for sid in short_pause_ids:
            seg = seg_by_id[sid]
            if seg.start_s <= mid <= seg.end_s:
                matched_pause = sid
                break
        if matched_pause is not None:
            pause_buckets[matched_pause].append(note)
        else:
            lead_notes.append(note)

    for sid, bucket in pause_buckets.items():
        if len(bucket) >= min_fill_notes and all(n.confidence >= min_confidence for n in bucket):
            for n in bucket:
                fill_notes.append(
                    n.model_copy(
                        update={
                            "source": "instrumental_fill",
                            "role": "instrumental_fill",
                        }
                    )
                )

    return lead_notes, fill_notes
