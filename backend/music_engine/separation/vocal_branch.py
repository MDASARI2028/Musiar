"""Phase 3 vocal lead/backing separation and confidence-based branch selector."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import librosa
import numpy as np
from scipy.signal import butter, sosfiltfilt

from music_engine.audio.timebase import CanonicalTimebase
from music_engine.melody.adapters import PitchEstimator, PitchTrack, to_mono_float32
from music_engine.model_registry.manifest import assert_model_allowed


@dataclass
class LeadBackingSplit:
    """Result of splitting a vocal or stereo view into lead vs. backing/reverb components."""

    lead_vocal: np.ndarray
    backing_vocal: np.ndarray
    sample_rate: int
    method: str
    side_energy_ratio: float


def extract_harmonic_vocal_band(
    audio: np.ndarray,
    sample_rate: int,
    low_hz: float = 160.0,
    high_hz: float = 3800.0,
    chunk_s: float = 30.0,
) -> np.ndarray:
    """Strip percussive drum/strum transients (HPSS) and sub-160Hz bass / >3.8kHz hiss in bounded chunks."""
    mono = to_mono_float32(audio)
    if mono.size < 512 or sample_rate <= 0:
        return mono

    nyq = 0.5 * float(sample_rate)
    lo = max(20.0, min(low_hz, nyq * 0.8)) / nyq
    hi = max(lo + 0.02, min(high_hz, nyq * 0.95)) / nyq
    sos = butter(4, [lo, hi], btype="bandpass", output="sos") if lo < hi else None

    chunk_len = max(2048, int(round(chunk_s * sample_rate)))
    if mono.size <= chunk_len:
        harm = librosa.effects.harmonic(mono, margin=2.0).astype(np.float32)
        return sosfiltfilt(sos, harm).astype(np.float32) if sos is not None else harm

    out = np.empty_like(mono, dtype=np.float32)
    for start in range(0, mono.size, chunk_len):
        end = min(mono.size, start + chunk_len)
        seg = mono[start:end]
        if seg.size < 512:
            out[start:end] = seg
            continue
        harm = librosa.effects.harmonic(seg, margin=2.0).astype(np.float32)
        if sos is not None and harm.size > 32:
            harm = sosfiltfilt(sos, harm).astype(np.float32)
        out[start:end] = harm
    return out


class StereoLeadBackingSeparator:
    """Zero-cost, commercially cleared Mid/Side spectral mask for center-lead vs. wide backing/reverb."""

    def __init__(self, suppression_alpha: float = 1.6, n_fft: int = 2048, hop_length: int = 512) -> None:
        self.suppression_alpha = suppression_alpha
        self.n_fft = n_fft
        self.hop_length = hop_length

    def separate(self, audio: np.ndarray, sample_rate: int) -> LeadBackingSplit:
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim == 1 or (arr.ndim == 2 and min(arr.shape) == 1):
            mono = to_mono_float32(arr)
            return LeadBackingSplit(
                lead_vocal=mono,
                backing_vocal=np.zeros_like(mono),
                sample_rate=sample_rate,
                method="mono_passthrough",
                side_energy_ratio=0.0,
            )

        # Normalize to (num_samples, 2)
        if arr.shape[0] == 2 and arr.shape[1] != 2:
            arr = arr.T
        left = arr[:, 0]
        right = arr[:, 1]
        mid = 0.5 * (left + right)
        side = 0.5 * (left - right)

        mid_rms = float(np.sqrt(np.mean(mid ** 2)) + 1e-12)
        side_rms = float(np.sqrt(np.mean(side ** 2)))
        side_ratio = float(side_rms / mid_rms)

        if side_ratio < 0.03:
            return LeadBackingSplit(
                lead_vocal=mid.astype(np.float32),
                backing_vocal=side.astype(np.float32),
                sample_rate=sample_rate,
                method="center_dominant_passthrough",
                side_energy_ratio=round(side_ratio, 4),
            )

        chunk_len = max(self.n_fft * 4, int(round(30.0 * sample_rate)))
        lead = np.empty_like(mid, dtype=np.float32)
        for start in range(0, len(mid), chunk_len):
            end = min(len(mid), start + chunk_len)
            m_seg = mid[start:end]
            s_seg = side[start:end]
            if len(m_seg) < self.n_fft:
                lead[start:end] = m_seg
                continue
            stft_mid = librosa.stft(m_seg, n_fft=self.n_fft, hop_length=self.hop_length)
            stft_side = librosa.stft(s_seg, n_fft=self.n_fft, hop_length=self.hop_length)
            mag_m = np.abs(stft_mid)
            mag_s = np.abs(stft_side)
            mask_lead = (mag_m ** 2) / ((mag_m ** 2) + (self.suppression_alpha * mag_s) ** 2 + 1e-10)
            lead[start:end] = librosa.istft(stft_mid * mask_lead, hop_length=self.hop_length, length=len(m_seg)).astype(np.float32)
        backing = (mid - lead).astype(np.float32)

        return LeadBackingSplit(
            lead_vocal=lead,
            backing_vocal=backing,
            sample_rate=sample_rate,
            method="mid_side_spectral_mask",
            side_energy_ratio=round(side_ratio, 4),
        )


class Kara2OnnxSeparator:
    """Registry-gated optional second-stage UVR KARA_2 ONNX lead/backing separator."""

    model_id = "uvr_kara_2_onnx"

    def __init__(self, onnx_path: Path | None = None, n_fft: int = 6144, hop_length: int = 1024) -> None:
        self.onnx_path = onnx_path
        self.n_fft = n_fft
        self.hop_length = hop_length

    def is_available(self) -> bool:
        return self.onnx_path is not None and self.onnx_path.exists()

    def separate(
        self,
        vocal_audio: np.ndarray,
        sample_rate: int,
        *,
        allow_research: bool = False,
    ) -> LeadBackingSplit:
        assert_model_allowed(self.model_id, allow_research=allow_research)
        if not self.is_available():
            raise FileNotFoundError(f"KARA_2 ONNX checkpoint not configured at: {self.onnx_path}")

        import onnxruntime as ort  # noqa: PLC0415

        mono = to_mono_float32(vocal_audio)
        stft = librosa.stft(mono, n_fft=self.n_fft, hop_length=self.hop_length)
        mag = np.abs(stft).astype(np.float32)
        phase = np.exp(1j * np.angle(stft))

        session = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name
        # Generic 2-channel real/imag or mag input adapter depending on exported ONNX shape
        in_shape = session.get_inputs()[0].shape
        if len(in_shape) == 4 and in_shape[1] == 4:
            spec_in = np.stack([stft.real, stft.imag, stft.real, stft.imag], axis=0)[None, ...].astype(np.float32)
        else:
            spec_in = mag[None, None, ...].astype(np.float32)

        out = session.run(None, {input_name: spec_in})[0]
        if out.ndim == 4 and out.shape[1] >= 2:
            lead_stft = out[0, 0] + 1j * out[0, 1]
        else:
            lead_mag = np.squeeze(out)
            lead_stft = lead_mag * phase
        lead = librosa.istft(lead_stft, hop_length=self.hop_length, length=len(mono)).astype(np.float32)
        backing = (mono - lead).astype(np.float32)
        return LeadBackingSplit(
            lead_vocal=lead,
            backing_vocal=backing,
            sample_rate=sample_rate,
            method="uvr_kara_2_onnx",
            side_energy_ratio=0.0,
        )


@dataclass
class BranchSelectionResult:
    """Selected vocal branch and comparison diagnostics."""

    selected_branch: str
    pitch_track: PitchTrack
    selected_audio: np.ndarray
    branch_scores: dict[str, float]


class VocalBranchSelector:
    """Progressive inference selector: only invokes secondary lead/backing split when confidence is low."""

    def __init__(
        self,
        pitch_estimator: PitchEstimator,
        *,
        skip_secondary_threshold: float = 0.78,
        allow_research: bool = False,
    ) -> None:
        self.pitch_estimator = pitch_estimator
        self.skip_secondary_threshold = skip_secondary_threshold
        self.allow_research = allow_research
        self.stereo_sep = StereoLeadBackingSeparator()

    @staticmethod
    def _score_pitch_track(track: PitchTrack) -> float:
        if len(track.voiced) == 0 or not np.any(track.voiced):
            return 0.0
        voiced_conf = track.confidence[track.voiced]
        mean_conf = float(np.mean(voiced_conf))
        voiced_frac = float(np.mean(track.voiced))
        # Penalize erratic frame-to-frame octave/semitone jitter
        f0_v = track.f0_hz[track.voiced]
        if len(f0_v) > 2:
            midi_v = 69.0 + 12.0 * np.log2(np.maximum(f0_v, 1.0) / 440.0)
            jump_rate = float(np.mean(np.abs(np.diff(midi_v)) > 4.0))
        else:
            jump_rate = 0.0
        return round(float(max(0.0, mean_conf * (0.65 + 0.35 * voiced_frac) - 0.35 * jump_rate)), 4)

    def select_best_branch(
        self,
        vocal_audio: np.ndarray,
        sample_rate: int,
        timebase: CanonicalTimebase,
        *,
        apply_harmonic_vocal_filter: bool = True,
    ) -> BranchSelectionResult:
        mono_raw = to_mono_float32(vocal_audio)
        if apply_harmonic_vocal_filter and mono_raw.size >= 512:
            mono_raw = extract_harmonic_vocal_band(mono_raw, sample_rate)
        raw_track = self.pitch_estimator.predict(
            mono_raw,
            sample_rate,
            timebase,
            allow_research=self.allow_research,
        )
        raw_score = self._score_pitch_track(raw_track)
        scores: dict[str, float] = {"raw_vocal": raw_score}

        arr = np.asarray(vocal_audio, dtype=np.float32)
        is_stereo = arr.ndim == 2 and min(arr.shape) >= 2
        if not is_stereo or raw_score >= self.skip_secondary_threshold:
            return BranchSelectionResult(
                selected_branch="raw_vocal",
                pitch_track=raw_track,
                selected_audio=mono_raw,
                branch_scores=scores,
            )

        split = self.stereo_sep.separate(arr, sample_rate)
        if split.side_energy_ratio < 0.03:
            return BranchSelectionResult(
                selected_branch="raw_vocal",
                pitch_track=raw_track,
                selected_audio=mono_raw,
                branch_scores=scores,
            )

        lead_audio = split.lead_vocal
        if apply_harmonic_vocal_filter and lead_audio.size >= 512:
            lead_audio = extract_harmonic_vocal_band(lead_audio, sample_rate)
        lead_track = self.pitch_estimator.predict(
            lead_audio,
            sample_rate,
            timebase,
            allow_research=self.allow_research,
        )
        lead_score = self._score_pitch_track(lead_track)
        scores["center_lead_vocal"] = lead_score

        if lead_score > raw_score + 0.02:
            return BranchSelectionResult(
                selected_branch="center_lead_vocal",
                pitch_track=lead_track,
                selected_audio=lead_audio,
                branch_scores=scores,
            )
        return BranchSelectionResult(
            selected_branch="raw_vocal",
            pitch_track=raw_track,
            selected_audio=mono_raw,
            branch_scores=scores,
        )
