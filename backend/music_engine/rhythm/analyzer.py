"""Global rhythm, tempo, beat, meter, and soft key-prior estimation."""

from __future__ import annotations

import librosa
import numpy as np

from music_engine.features.extractor import AudioFeatures
from music_engine.schemas.contracts import Hypothesis


PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Krumhansl-Schmuckler key profiles (major / minor)
_MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float32)
_MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float32)


def estimate_tempo_and_beats(features: AudioFeatures) -> tuple[list[float], list[float], list[Hypothesis], list[Hypothesis]]:
    """Estimate beat timestamps, downbeat proposals, tempo hypotheses, and meter hypotheses."""
    if features.onset_env.size < 4:
        return [], [], [Hypothesis(value=None, confidence=0.0, source="librosa_beat")], [Hypothesis(value="uncertain", confidence=0.0, source="rhythm")]

    tempo, beat_frames = librosa.beat.beat_track(
        onset_envelope=features.onset_env,
        sr=features.sample_rate,
        hop_length=features.hop_length,
    )
    bpm = float(np.atleast_1d(tempo)[0])
    beats_s = [round(float(t), 4) for t in librosa.frames_to_time(beat_frames, sr=features.sample_rate, hop_length=features.hop_length)]

    # Check beat interval stability to avoid claiming false steady meter on rubato/arrhythmic audio
    if len(beats_s) >= 4:
        ibis = np.diff(beats_s)
        cv = float(np.std(ibis) / (np.mean(ibis) + 1e-6))
        tempo_conf = float(np.clip(1.0 - cv * 1.5, 0.15, 0.92))
    else:
        cv = 1.0
        tempo_conf = 0.15

    tempo_hyps = [Hypothesis(value=round(bpm, 2), confidence=round(tempo_conf, 3), source="librosa_beat_track")]
    if bpm > 0:
        if bpm >= 100:
            tempo_hyps.append(Hypothesis(value=round(bpm / 2.0, 2), confidence=round(tempo_conf * 0.55, 3), source="half_time_alt"))
        if bpm <= 110:
            tempo_hyps.append(Hypothesis(value=round(bpm * 2.0, 2), confidence=round(tempo_conf * 0.5, 3), source="double_time_alt"))

    if tempo_conf < 0.35 or len(beats_s) < 4:
        meter_hyps = [Hypothesis(value="uncertain", confidence=round(tempo_conf, 3), source="ibi_stability")]
        downbeats_s = beats_s[:1]
    else:
        meter_hyps = [
            Hypothesis(value="4/4", confidence=round(tempo_conf * 0.75, 3), source="beat_grid_prior"),
            Hypothesis(value="3/4", confidence=round(tempo_conf * 0.35, 3), source="beat_grid_alt"),
        ]
        downbeats_s = beats_s[::4]

    return beats_s, downbeats_s, tempo_hyps, meter_hyps


def estimate_key_hypotheses(chroma_cqt: np.ndarray) -> list[Hypothesis]:
    """Estimate key/tonal-centre hypotheses as soft priors only."""
    mean_chroma = np.mean(chroma_cqt, axis=1)
    if float(np.sum(mean_chroma)) <= 1e-6:
        return [Hypothesis(value="uncertain", confidence=0.0, source="chroma_ks")]

    scores: list[tuple[str, float]] = []
    for root in range(12):
        maj_rot = np.roll(_MAJOR_PROFILE, root)
        min_rot = np.roll(_MINOR_PROFILE, root)
        maj_corr = float(np.corrcoef(mean_chroma, maj_rot)[0, 1])
        min_corr = float(np.corrcoef(mean_chroma, min_rot)[0, 1])
        scores.append((f"{PITCH_NAMES[root]} major", maj_corr))
        scores.append((f"{PITCH_NAMES[root]} minor", min_corr))

    scores.sort(key=lambda x: x[1], reverse=True)
    top = scores[:3]
    return [
        Hypothesis(value=label, confidence=round(float(np.clip((corr + 1.0) / 2.0, 0.0, 1.0)), 3), source="krumhansl_schmuckler")
        for label, corr in top
    ]
