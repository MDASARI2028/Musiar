"""Song section boundary proposals using neutral labels when semantic confidence is low."""

from __future__ import annotations

import numpy as np

from music_engine.features.extractor import AudioFeatures
from music_engine.schemas.contracts import SectionCandidate


def propose_sections(features: AudioFeatures, duration_s: float) -> list[SectionCandidate]:
    """Propose neutral sections (Section 1, Section 2, ...) from chroma/RMS novelty."""
    if duration_s <= 0.0 or features.frame_times_s.size < 4:
        return [
            SectionCandidate(
                id="sec-1",
                label="Section 1",
                start_s=0.0,
                end_s=round(max(duration_s, 0.0), 4),
                confidence=0.5,
                is_neutral_label=True,
            )
        ]

    # Compute frame-to-frame chroma cosine novelty
    chroma = features.chroma_cqt
    norms = np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-6
    normed = chroma / norms
    diff = np.linalg.norm(np.diff(normed, axis=1), axis=0)

    # Smooth novelty with ~2s window (guard against short clips where win > len(diff))
    if diff.size < 4:
        return [
            SectionCandidate(
                id="sec-1",
                label="Section 1",
                start_s=0.0,
                end_s=round(max(duration_s, 0.0), 4),
                confidence=0.5,
                is_neutral_label=True,
            )
        ]

    frame_dt = float(np.median(np.diff(features.frame_times_s))) if features.frame_times_s.size > 1 else 0.05
    win = min(diff.size, max(3, int(round(2.0 / max(frame_dt, 1e-3)))))
    kernel = np.ones(win, dtype=np.float32) / float(win)
    smooth_diff = np.convolve(diff, kernel, mode="same")[: diff.size]

    min_section_s = 6.0
    boundaries_s = [0.0]
    threshold = float(np.mean(smooth_diff) + 1.1 * np.std(smooth_diff))

    for i in range(1, len(smooth_diff) - 1):
        t = float(features.frame_times_s[i])
        if t - boundaries_s[-1] < min_section_s or duration_s - t < 4.0:
            continue
        if smooth_diff[i] > threshold and smooth_diff[i] >= smooth_diff[i - 1] and smooth_diff[i] >= smooth_diff[i + 1]:
            boundaries_s.append(round(t, 3))

    boundaries_s.append(round(duration_s, 4))

    sections: list[SectionCandidate] = []
    for idx in range(len(boundaries_s) - 1):
        sections.append(
            SectionCandidate(
                id=f"sec-{idx + 1}",
                label=f"Section {idx + 1}",
                start_s=boundaries_s[idx],
                end_s=boundaries_s[idx + 1],
                confidence=0.65,
                is_neutral_label=True,
            )
        )
    return sections
