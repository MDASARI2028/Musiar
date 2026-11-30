"""Generate audible processed audio stems (HTDemucs 4-stem or HPSS DSP fallback)."""

from __future__ import annotations

import io

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from app.storage.local import LocalStorageBackend
from music_engine.schemas.contracts import AudioStemInfo, SourceNoteEvent
from music_engine.separation.separator import SeparatedStems


def _to_wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    clipped = np.clip(audio.astype(np.float32), -1.0, 1.0)
    sf.write(buf, clipped, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _bandpass_vocal(audio: np.ndarray, sample_rate: int, low_hz: float = 160.0, high_hz: float = 3800.0) -> np.ndarray:
    nyq = 0.5 * sample_rate
    if nyq <= high_hz + 50 or audio.size < 64:
        return audio
    sos = butter(4, [low_hz / nyq, high_hz / nyq], btype="bandpass", output="sos")
    return sosfiltfilt(sos, audio).astype(np.float32)


def _synth_melody_preview(notes: list[SourceNoteEvent], duration_s: float, sample_rate: int) -> np.ndarray:
    n_samples = max(1, int(round(duration_s * sample_rate)))
    out = np.zeros(n_samples, dtype=np.float32)
    for note in notes:
        i0 = max(0, int(round(note.onset_s * sample_rate)))
        i1 = min(n_samples, int(round(note.offset_s * sample_rate)))
        if i1 <= i0:
            continue
        freq = float(librosa.midi_to_hz(note.pitch_midi))
        t = np.linspace(0, (i1 - i0) / sample_rate, i1 - i0, endpoint=False, dtype=np.float32)
        fade = min(len(t) // 4, int(0.015 * sample_rate))
        env = np.ones_like(t)
        if fade > 0:
            env[:fade] = np.linspace(0.0, 1.0, fade)
            env[-fade:] = np.linspace(1.0, 0.0, fade)
        out[i0:i1] += 0.28 * env * np.sin(2 * np.pi * freq * t)
    return out


def generate_and_save_stems(
    *,
    job_id: str,
    mono: np.ndarray,
    sample_rate: int,
    duration_s: float,
    source_notes: list[SourceNoteEvent],
    storage: LocalStorageBackend,
    separated: SeparatedStems | None = None,
) -> tuple[list[AudioStemInfo], np.ndarray]:
    """Save either HTDemucs neural stems (vocals/drums/bass/other) or HPSS DSP views."""
    stems: list[AudioStemInfo] = []

    def _save(name: str, label: str, desc: str, data: np.ndarray, sr: int) -> None:
        key = f"stems/{job_id}/{name}.wav"
        storage.save_bytes(key, _to_wav_bytes(data, sr))
        stems.append(
            AudioStemInfo(
                name=name,
                label=label,
                description=desc,
                url=f"/api/v1/jobs/{job_id}/stems/{name}",
            )
        )

    if separated is not None and separated.vocals is not None:
        s_sr = separated.sample_rate
        _save(
            "vocals",
            "Isolated Vocals Only (HTDemucs)",
            "Neural HTDemucs vocal stem — drums, bass, and instruments removed.",
            separated.vocals,
            s_sr,
        )
        if separated.other is not None:
            _save(
                "other",
                "Isolated Instruments / Melody Only (HTDemucs)",
                "Neural HTDemucs 'other' stem (guitars, pianos, synths, strings without vocals/drums/bass).",
                separated.other,
                s_sr,
            )
        if separated.drums is not None:
            _save(
                "drums",
                "Isolated Drums Only (HTDemucs)",
                "Neural HTDemucs drum stem.",
                separated.drums,
                s_sr,
            )
        if separated.bass is not None:
            _save(
                "bass",
                "Isolated Bass Only (HTDemucs)",
                "Neural HTDemucs bass stem.",
                separated.bass,
                s_sr,
            )
        vocal_view = separated.vocals
    else:
        y_harm, y_perc = librosa.effects.hpss(mono)
        y_vocal_band = _bandpass_vocal(y_harm, sample_rate)
        _save(
            "harmonic",
            "Harmonic Only (HPSS Fallback)",
            "HPSS harmonic separation — removes percussive transients when neural separation is off.",
            y_harm,
            sample_rate,
        )
        _save(
            "percussive",
            "Percussive / Transients Only (HPSS Fallback)",
            "HPSS percussive layer.",
            y_perc,
            sample_rate,
        )
        _save(
            "vocal_focused",
            "Vocal-Focused Band (160 Hz – 3.8 kHz DSP Fallback)",
            "Bandpass-filtered harmonic audio (neural separation disabled or unconfigured).",
            y_vocal_band,
            sample_rate,
        )
        vocal_view = y_vocal_band

    if source_notes:
        mel_audio = _synth_melody_preview(source_notes, duration_s, sample_rate)
        _save(
            "cleaned_melody",
            "Extracted & Cleaned Melody Preview",
            "Audio preview of the final filtered melody notes after octave-jump removal, micro-gap merging, and confidence gating.",
            mel_audio,
            sample_rate,
        )

    return stems, vocal_view
