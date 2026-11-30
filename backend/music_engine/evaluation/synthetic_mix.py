"""Phase 6 deterministic synthetic mix generator and zero-leakage source-grouped splitter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from music_engine.arrangement.routing import RoutingInterval, RoutingState
from music_engine.schemas.contracts import SourceNoteEvent


@dataclass(frozen=True)
class SyntheticStemSpec:
    """Clean stem specification with canonical ground-truth note events."""

    source_id: str
    singer_or_instrument: str
    role: Literal["lead_vocal", "backing_vocal", "instrumental_lead", "accompaniment", "speech"]
    audio: np.ndarray
    sample_rate: int
    notes: list[SourceNoteEvent]


@dataclass
class SyntheticMixResult:
    """Generated stereo/mono mix with preserved canonical ground-truth labels."""

    mix_audio: np.ndarray
    sample_rate: int
    duration_s: float
    ground_truth_notes: list[SourceNoteEvent]
    ground_truth_routing: list[RoutingInterval]
    applied_transforms: list[str]


def apply_deterministic_reverb(audio: np.ndarray, sample_rate: int, rt60_s: float = 0.35, wet: float = 0.20, seed: int = 42) -> np.ndarray:
    """Apply a deterministic exponential-decay impulse response without shifting direct-path onset."""
    if audio.size == 0 or wet <= 0.0:
        return audio.copy()
    rng = np.random.default_rng(seed)
    ir_len = max(1, int(round(rt60_s * sample_rate)))
    t = np.arange(ir_len, dtype=np.float32) / float(sample_rate)
    decay = np.exp(-6.91 * t / max(rt60_s, 1e-3)).astype(np.float32)
    ir = rng.normal(0.0, 1.0, size=ir_len).astype(np.float32) * decay
    ir /= np.sqrt(np.sum(ir ** 2)) + 1e-8
    # Direct path at sample 0 preserves canonical note onsets
    ir[0] = 1.0
    wet_sig = np.convolve(audio, ir, mode="full")[: len(audio)].astype(np.float32)
    out = (1.0 - wet) * audio + wet * wet_sig
    return out.astype(np.float32)


def generate_synthetic_mix(
    stems: list[SyntheticStemSpec],
    *,
    sample_rate: int = 16000,
    reverb_wet: float = 0.15,
    accompaniment_gain: float = 0.35,
    backing_gain: float = 0.30,
    seed: int = 42,
) -> SyntheticMixResult:
    """Mix licensed clean stems into a stereo mix while preserving canonical lead labels."""
    if not stems:
        return SyntheticMixResult(
            mix_audio=np.zeros((0, 2), dtype=np.float32),
            sample_rate=sample_rate,
            duration_s=0.0,
            ground_truth_notes=[],
            ground_truth_routing=[],
            applied_transforms=[],
        )

    max_len = max(len(s.audio) for s in stems)
    left = np.zeros(max_len, dtype=np.float32)
    right = np.zeros(max_len, dtype=np.float32)
    transforms: list[str] = []

    lead_vocal_notes: list[SourceNoteEvent] = []
    inst_lead_notes: list[SourceNoteEvent] = []

    for idx, stem in enumerate(stems):
        sig = np.zeros(max_len, dtype=np.float32)
        sig[: len(stem.audio)] = stem.audio.astype(np.float32)

        if stem.role == "lead_vocal":
            if reverb_wet > 0.0:
                sig = apply_deterministic_reverb(sig, sample_rate, wet=reverb_wet, seed=seed + idx)
                transforms.append(f"reverb(wet={reverb_wet})")
            # Center-panned lead vocal
            left += sig
            right += sig
            lead_vocal_notes.extend(stem.notes)
        elif stem.role == "backing_vocal":
            # Stereo-widened backing harmony
            left += backing_gain * sig
            right -= backing_gain * sig
            transforms.append(f"stereo_backing(gain={backing_gain})")
        elif stem.role == "instrumental_lead":
            left += 0.75 * sig
            right += 0.65 * sig
            inst_lead_notes.extend(stem.notes)
        elif stem.role == "accompaniment":
            left += accompaniment_gain * sig
            right += accompaniment_gain * sig
            transforms.append(f"accompaniment(gain={accompaniment_gain})")
        elif stem.role == "speech":
            left += sig
            right += sig

    peak = float(max(np.max(np.abs(left)), np.max(np.abs(right)), 1e-8))
    if peak > 0.95:
        scale = 0.95 / peak
        left *= scale
        right *= scale

    stereo = np.stack([left, right], axis=1).astype(np.float32)
    duration_s = max_len / float(sample_rate)

    # Preserve locked routing policy: lead vocal overrides overlapping instrumental lead
    gt_notes: list[SourceNoteEvent] = list(lead_vocal_notes)
    for ev in inst_lead_notes:
        overlaps_vocal = any(
            min(ev.offset_s, v.offset_s) - max(ev.onset_s, v.onset_s) > 0.02
            for v in lead_vocal_notes
        )
        if not overlaps_vocal:
            gt_notes.append(ev)
    gt_notes.sort(key=lambda n: (n.onset_s, n.offset_s))

    routing: list[RoutingInterval] = []
    for n in gt_notes:
        st = RoutingState.LEAD_SINGING if n.source == "vocal" else RoutingState.INSTRUMENTAL_LEAD
        routing.append(RoutingInterval(n.onset_s, n.offset_s, st, 1.0, "ground_truth"))

    return SyntheticMixResult(
        mix_audio=stereo,
        sample_rate=sample_rate,
        duration_s=round(duration_s, 4),
        ground_truth_notes=gt_notes,
        ground_truth_routing=routing,
        applied_transforms=sorted(set(transforms)),
    )


def split_by_source_group(
    items: list[dict],
    *,
    group_key: str = "source_id",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Split dataset items by whole song/singer/source group so zero leakage occurs across splits."""
    groups = sorted({str(item[group_key]) for item in items})
    rng = np.random.default_rng(seed)
    perm = list(rng.permutation(len(groups)))
    shuffled = [groups[i] for i in perm]

    n = len(shuffled)
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))

    train_groups = set(shuffled[:n_train])
    val_groups = set(shuffled[n_train : n_train + n_val])

    train, val, test = [], [], []
    for item in items:
        g = str(item[group_key])
        if g in train_groups:
            train.append(item)
        elif g in val_groups:
            val.append(item)
        else:
            test.append(item)
    return train, val, test
