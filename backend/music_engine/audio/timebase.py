"""Canonical audio timebase preserving exact mapping between samples and seconds."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CanonicalTimebase:
    """Authoritative mapping between original sample indices, resampled views, and seconds."""

    original_sample_rate: int
    original_num_samples: int
    channels: int

    @property
    def duration_s(self) -> float:
        if self.original_sample_rate <= 0:
            return 0.0
        return self.original_num_samples / float(self.original_sample_rate)

    def sample_to_seconds(self, sample_idx: int | float, sample_rate: int | None = None) -> float:
        sr = sample_rate or self.original_sample_rate
        if sr <= 0:
            raise ValueError("sample_rate must be positive")
        return float(sample_idx) / float(sr)

    def seconds_to_sample(self, time_s: float, sample_rate: int | None = None) -> int:
        sr = sample_rate or self.original_sample_rate
        if sr <= 0:
            raise ValueError("sample_rate must be positive")
        if time_s < 0:
            raise ValueError("time_s must be non-negative")
        return int(round(time_s * sr))

    def map_sample_between_rates(self, sample_idx: int, from_sr: int, to_sr: int) -> int:
        seconds = self.sample_to_seconds(sample_idx, from_sr)
        return self.seconds_to_sample(seconds, to_sr)
