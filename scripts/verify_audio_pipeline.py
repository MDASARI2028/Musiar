"""Experiment #1: Verify FFmpeg decode, stereo preservation, and canonical timebase across formats."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from music_engine.audio.decoder import decode_audio_file


def main() -> None:
    sr = 44100
    duration_s = 2.0
    t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    stereo = np.stack(
        [0.3 * np.sin(2 * np.pi * 220.0 * t), 0.3 * np.sin(2 * np.pi * 330.0 * t)],
        axis=1,
    )

    report = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        wav_path = tmp / "fixture.wav"
        sf.write(str(wav_path), stereo, sr, subtype="PCM_16")

        targets = [wav_path]
        for ext in ("mp3", "flac", "m4a"):
            out_path = tmp / f"fixture.{ext}"
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(wav_path), str(out_path)], check=True)
            targets.append(out_path)

        for target in targets:
            decoded = decode_audio_file(target)
            stereo_diff = float(np.mean(np.abs(decoded.samples[:, 0] - decoded.samples[:, 1])))
            report.append(
                {
                    "file": target.name,
                    "codec": decoded.metadata.codec,
                    "sample_rate": decoded.sample_rate,
                    "channels": decoded.metadata.channels,
                    "duration_s": round(decoded.metadata.duration_s, 4),
                    "stereo_preserved": stereo_diff > 0.01,
                }
            )

    print(json.dumps({"experiment": "1_decode_timebase", "results": report}, indent=2))


if __name__ == "__main__":
    main()
