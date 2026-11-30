"""Time-frequency and harmonic feature extraction with canonical time coordinates."""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np


@dataclass
class AudioFeatures:
    sample_rate: int
    hop_length: int
    frame_times_s: np.ndarray  # shape: (T,)
    chroma_cqt: np.ndarray  # shape: (12, T)
    bass_chroma: np.ndarray  # shape: (12, T), low-register harmonic evidence
    onset_env: np.ndarray  # shape: (T,)
    rms: np.ndarray  # shape: (T,)
    tuning_offset_bins: float


def extract_features(mono: np.ndarray, sample_rate: int, hop_length: int = 2048) -> AudioFeatures:
    """Extract CQT chroma, low-register bass chroma, onset envelope, RMS, and tuning offset."""
    if mono.size == 0:
        raise ValueError("Cannot extract features from empty audio")

    # Harmonic/percussive separation for cleaner harmonic chroma and sharper onset tracking
    y_harm, y_perc = librosa.effects.hpss(mono)

    tuning_offset = float(librosa.estimate_tuning(y=y_harm, sr=sample_rate))

    chroma_cqt = librosa.feature.chroma_cqt(
        y=y_harm,
        sr=sample_rate,
        hop_length=hop_length,
        tuning=tuning_offset,
        n_chroma=12,
        bins_per_octave=36,
    )

    # Low-register bass chroma (C1..B3, 3 octaves — covers bass guitar AND acoustic guitar low strings E2..D3..E3)
    bass_chroma = librosa.feature.chroma_cqt(
        y=y_harm,
        sr=sample_rate,
        hop_length=hop_length,
        fmin=float(librosa.note_to_hz("C1")),
        n_octaves=3,
        tuning=tuning_offset,
        n_chroma=12,
        bins_per_octave=24,
    )

    onset_env = librosa.onset.onset_strength(y=y_perc, sr=sample_rate, hop_length=hop_length)
    rms = librosa.feature.rms(y=mono, hop_length=hop_length)[0]

    n_frames = chroma_cqt.shape[1]
    frame_times_s = librosa.frames_to_time(np.arange(n_frames), sr=sample_rate, hop_length=hop_length)

    return AudioFeatures(
        sample_rate=sample_rate,
        hop_length=hop_length,
        frame_times_s=frame_times_s,
        chroma_cqt=chroma_cqt.astype(np.float32),
        bass_chroma=bass_chroma.astype(np.float32),
        onset_env=onset_env[:n_frames].astype(np.float32),
        rms=rms[:n_frames].astype(np.float32),
        tuning_offset_bins=tuning_offset,
    )
