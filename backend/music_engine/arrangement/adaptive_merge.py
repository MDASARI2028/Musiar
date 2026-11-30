"""Adaptive vocal/instrumental timeline merger enforcing D-03 through D-06."""

from __future__ import annotations

from music_engine.schemas.contracts import SourceNoteEvent, VocalActivitySegment


def merge_adaptive_melody_timeline(
    vocal_activity: list[VocalActivitySegment],
    vocal_notes: list[SourceNoteEvent],
    instrumental_lead_notes: list[SourceNoteEvent],
    instrumental_fill_notes: list[SourceNoteEvent],
    ambiguous_segment_ids: list[str] | None = None,
    boundary_dedup_s: float = 0.08,
) -> tuple[list[VocalActivitySegment], list[SourceNoteEvent]]:
    """Merge vocal and instrumental melody events into one chronological TAB timeline.

    - Lead vocal takes priority over any overlapping instrumental solo (D-04).
    - Ambiguous instrumental segments are marked 'uncertain' and excluded.
    - Boundary overlaps are clipped/deduplicated to prevent duplicate notes.
    """
    ambiguous_set = set(ambiguous_segment_ids or [])
    updated_activity = [
        seg.model_copy(update={"label": "uncertain", "confidence": min(seg.confidence, 0.4)})
        if seg.id in ambiguous_set
        else seg
        for seg in vocal_activity
    ]

    singing_windows = [(s.start_s, s.end_s) for s in updated_activity if s.label == "singing_lead"]
    uncertain_windows = [(s.start_s, s.end_s) for s in updated_activity if s.label == "uncertain"]

    def _overlaps(t0: float, t1: float, windows: list[tuple[float, float]]) -> bool:
        for w0, w1 in windows:
            if min(t1, w1) - max(t0, w0) > boundary_dedup_s:
                return True
        return False

    tagged_vocals = [n.model_copy(update={"role": "vocal_melody"}) for n in vocal_notes]

    filtered_inst: list[SourceNoteEvent] = []
    for n in [*instrumental_lead_notes, *instrumental_fill_notes]:
        # Rule D-04: active lead vocal overrides overlapping instrumental solo
        if _overlaps(n.onset_s, n.offset_s, singing_windows):
            continue
        if _overlaps(n.onset_s, n.offset_s, uncertain_windows):
            continue
        filtered_inst.append(n)

    combined = sorted([*tagged_vocals, *filtered_inst], key=lambda n: (n.onset_s, n.offset_s))

    # Deduplicate overlapping monophonic boundary artifacts
    merged: list[SourceNoteEvent] = []
    for note in combined:
        if not merged:
            merged.append(note)
            continue
        prev = merged[-1]
        if note.onset_s < prev.offset_s:
            # If practically simultaneous duplicate across boundary, keep vocal or higher-confidence note
            if abs(note.onset_s - prev.onset_s) <= boundary_dedup_s:
                if prev.role != "vocal_melody" and note.role == "vocal_melody":
                    merged[-1] = note
                elif prev.role == note.role and note.confidence > prev.confidence:
                    merged[-1] = note
                continue
            # Otherwise clip previous note offset cleanly at next note onset
            if note.onset_s - prev.onset_s >= 0.05:
                merged[-1] = prev.model_copy(update={"offset_s": round(note.onset_s, 4)})
            else:
                continue
        merged.append(note)

    return updated_activity, merged
