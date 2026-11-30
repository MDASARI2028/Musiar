"""Strumming pattern recommendation derived from tempo, meter, and onset profile."""

from __future__ import annotations

import numpy as np

from music_engine.features.extractor import AudioFeatures
from music_engine.schemas.contracts import Hypothesis, StrummingRecommendation


def recommend_strumming(
    features: AudioFeatures,
    tempo_hypotheses: list[Hypothesis],
    meter_hypotheses: list[Hypothesis],
) -> StrummingRecommendation:
    """Suggest an acoustic strumming pattern explicitly labelled as a recommendation."""
    bpm = tempo_hypotheses[0].value if tempo_hypotheses and isinstance(tempo_hypotheses[0].value, (int, float)) else None
    meter = str(meter_hypotheses[0].value) if meter_hypotheses else "uncertain"

    mean_onset = float(np.mean(features.onset_env)) if features.onset_env.size else 0.0

    if meter == "3/4":
        pattern = "D - D - U - D - U"
    elif bpm is not None and bpm >= 125:
        pattern = "D - D - U - D - U (driving)"
    elif mean_onset > 1.5:
        pattern = "D - D - U - U - D - U"
    else:
        pattern = "D - (miss) - D - U - (miss) - U - D - U"

    return StrummingRecommendation(
        pattern=pattern,
        meter=meter,
        bpm=float(bpm) if bpm is not None else None,
        note="Suggested acoustic strumming recommendation based on tempo/meter/onset profile, not an exact transcription of the original guitarist.",
        is_recommendation=True,
    )
