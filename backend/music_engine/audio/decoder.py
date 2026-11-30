"""FFmpeg-based audio validation, inspection, and canonical PCM decoding."""

from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from music_engine.audio.timebase import CanonicalTimebase
from music_engine.schemas.contracts import AssetMetadata


SUPPORTED_CODECS = {
    "pcm_s16le",
    "pcm_s24le",
    "pcm_s32le",
    "pcm_f32le",
    "pcm_f64le",
    "mp3",
    "mp3float",
    "flac",
    "aac",
    "vorbis",
    "opus",
}


class AudioValidationError(ValueError):
    """Raised when an audio file fails format, codec, or bounds validation."""


@dataclass
class DecodedAudio:
    """Preserves canonical stereo/original float PCM alongside immutable timebase."""

    samples: np.ndarray  # shape: (num_samples, channels), float32
    sample_rate: int
    timebase: CanonicalTimebase
    metadata: AssetMetadata

    def to_mono(self) -> np.ndarray:
        """Create a mono view without mutating the canonical stereo master."""
        if self.samples.ndim == 1 or self.samples.shape[1] == 1:
            return self.samples.reshape(-1).copy()
        return np.mean(self.samples, axis=1, dtype=np.float32)


def inspect_audio_with_ffprobe(file_path: Path) -> dict:
    """Inspect container and audio stream metadata using ffprobe."""
    if not file_path.exists() or not file_path.is_file():
        raise AudioValidationError(f"Audio file not found: {file_path}")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=codec_name,sample_rate,channels,duration",
        "-show_entries",
        "format=duration,size,format_name",
        "-of",
        "json",
        str(file_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=30)
    except subprocess.TimeoutExpired as exc:
        raise AudioValidationError("ffprobe timed out inspecting audio file") from exc
    if proc.returncode != 0:
        raise AudioValidationError(f"ffprobe failed to inspect file: {proc.stderr.strip()}")

    try:
        info = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise AudioValidationError("Invalid ffprobe JSON output") from exc

    streams = info.get("streams") or []
    if not streams:
        raise AudioValidationError("No audio stream found in uploaded file")

    stream = streams[0]
    fmt = info.get("format") or {}
    codec = str(stream.get("codec_name") or "").lower()
    if codec not in SUPPORTED_CODECS:
        raise AudioValidationError(f"Unsupported or disallowed audio codec: {codec or 'unknown'}")

    duration_raw = stream.get("duration") or fmt.get("duration")
    try:
        duration_s = float(duration_raw)
    except (TypeError, ValueError) as exc:
        raise AudioValidationError("Could not determine audio duration") from exc

    sample_rate = int(stream.get("sample_rate") or 0)
    channels = int(stream.get("channels") or 0)
    size_bytes = int(fmt.get("size") or file_path.stat().st_size)

    if sample_rate <= 0 or channels <= 0 or duration_s <= 0:
        raise AudioValidationError("Invalid audio stream parameters (sample rate, channels, or duration)")

    return {
        "codec": codec,
        "sample_rate": sample_rate,
        "channels": channels,
        "duration_s": duration_s,
        "file_size_bytes": size_bytes,
    }


def decode_audio_file(
    file_path: Path,
    max_duration_s: float = 600.0,
    max_upload_mb: float = 50.0,
) -> DecodedAudio:
    """Validate and decode audio to float32 PCM preserving original sample rate and channels."""
    size_bytes = file_path.stat().st_size
    if size_bytes > max_upload_mb * 1024 * 1024:
        raise AudioValidationError(f"File exceeds maximum size of {max_upload_mb} MB")

    info = inspect_audio_with_ffprobe(file_path)
    if info["duration_s"] > max_duration_s:
        raise AudioValidationError(
            f"Audio duration {info['duration_s']:.2f}s exceeds limit of {max_duration_s}s"
        )

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_wav = Path(tmp.name)

    try:
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(file_path),
            "-vn",
            "-acodec",
            "pcm_f32le",
            str(tmp_wav),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
        except subprocess.TimeoutExpired as exc:
            raise AudioValidationError("FFmpeg decode timed out") from exc
        if proc.returncode != 0:
            raise AudioValidationError(f"FFmpeg decode failed: {proc.stderr.strip()}")

        samples, sr = sf.read(str(tmp_wav), dtype="float32", always_2d=True)
    finally:
        if tmp_wav.exists():
            tmp_wav.unlink()

    num_samples, channels = samples.shape
    if num_samples == 0:
        raise AudioValidationError("Decoded audio contains zero samples")

    peak = float(np.max(np.abs(samples)))
    timebase = CanonicalTimebase(
        original_sample_rate=sr,
        original_num_samples=num_samples,
        channels=channels,
    )
    metadata = AssetMetadata(
        duration_s=timebase.duration_s,
        original_sample_rate=sr,
        channels=channels,
        codec=info["codec"],
        file_size_bytes=size_bytes,
        peak_amplitude=peak,
        is_clipping=peak >= 0.999,
    )
    return DecodedAudio(samples=samples, sample_rate=sr, timebase=timebase, metadata=metadata)
