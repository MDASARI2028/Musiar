"""Conservative chord estimation with bass evidence, soft key prior, and Viterbi smoothing."""

from __future__ import annotations

import numpy as np

from music_engine.features.extractor import AudioFeatures
from music_engine.rhythm.analyzer import PITCH_NAMES
from music_engine.schemas.contracts import ChordAlternative, ChordEvent, Hypothesis, Provenance, SectionCandidate


# (quality_name, display_suffix, intervals_semitones, weights)
# Higher weight on chord-defining 3rds and 7ths; lower on 5th.
CHORD_TEMPLATES: list[tuple[str, str, tuple[int, ...], tuple[float, ...]]] = [
    ("maj", "", (0, 4, 7), (1.0, 1.25, 0.75)),
    ("min", "m", (0, 3, 7), (1.0, 1.25, 0.75)),
    ("dim", "dim", (0, 3, 6), (1.0, 1.2, 1.0)),
    ("aug", "aug", (0, 4, 8), (1.0, 1.2, 1.0)),
    ("sus2", "sus2", (0, 2, 7), (1.0, 1.15, 0.8)),
    ("sus4", "sus4", (0, 5, 7), (1.0, 1.15, 0.8)),
    ("7", "7", (0, 4, 7, 10), (1.0, 1.2, 0.65, 1.15)),
    ("maj7", "maj7", (0, 4, 7, 11), (1.0, 1.2, 0.65, 1.15)),
    ("min7", "m7", (0, 3, 7, 10), (1.0, 1.2, 0.65, 1.15)),
]


def _build_template_matrix() -> tuple[np.ndarray, list[tuple[int, str, str]]]:
    rows: list[np.ndarray] = []
    meta: list[tuple[int, str, str]] = []
    for root in range(12):
        for quality, suffix, intervals, weights in CHORD_TEMPLATES:
            vec = np.zeros(12, dtype=np.float32)
            for iv, w in zip(intervals, weights):
                vec[(root + iv) % 12] = w
            vec /= np.linalg.norm(vec) + 1e-8
            rows.append(vec)
            meta.append((root, quality, f"{PITCH_NAMES[root]}{suffix}"))
    return np.stack(rows, axis=0), meta


_TEMPLATE_MAT, _TEMPLATE_META = _build_template_matrix()


def _soft_key_prior(key_hypotheses: list[Hypothesis]) -> np.ndarray:
    """Compute a mild log-prior bonus for diatonic roots without blocking non-diatonic chords."""
    prior = np.zeros(len(_TEMPLATE_META), dtype=np.float32)
    if not key_hypotheses:
        return prior
    top_val = str(key_hypotheses[0].value)
    if top_val == "uncertain" or " " not in top_val:
        return prior

    key_name, mode = top_val.split(" ", 1)
    if key_name not in PITCH_NAMES:
        return prior
    tonic = PITCH_NAMES.index(key_name)
    scale_intervals = {0, 2, 4, 5, 7, 9, 11} if mode == "major" else {0, 2, 3, 5, 7, 8, 10}
    diatonic_pcs = {(tonic + iv) % 12 for iv in scale_intervals}

    for idx, (root, _quality, _label) in enumerate(_TEMPLATE_META):
        if root in diatonic_pcs:
            prior[idx] = 0.03  # Soft prior only
    return prior


def _viterbi_decode(log_probs: np.ndarray, self_transition_bonus: float = 1.6) -> np.ndarray:
    """Viterbi smoothing over chord-state log-likelihoods to suppress single-frame flicker."""
    n_states, n_frames = log_probs.shape
    if n_frames == 0:
        return np.array([], dtype=np.int32)

    dp = np.zeros((n_states, n_frames), dtype=np.float32)
    back = np.zeros((n_states, n_frames), dtype=np.int32)
    dp[:, 0] = log_probs[:, 0]

    for t in range(1, n_frames):
        prev = dp[:, t - 1]
        best_other_idx = int(np.argmax(prev))
        best_other_val = float(prev[best_other_idx])

        for s in range(n_states):
            stay_val = float(prev[s]) + self_transition_bonus
            if stay_val >= best_other_val:
                dp[s, t] = stay_val + log_probs[s, t]
                back[s, t] = s
            else:
                dp[s, t] = best_other_val + log_probs[s, t]
                back[s, t] = best_other_idx

    path = np.zeros(n_frames, dtype=np.int32)
    path[-1] = int(np.argmax(dp[:, -1]))
    for t in range(n_frames - 2, -1, -1):
        path[t] = back[path[t + 1], t + 1]
    return path


def _time_to_beat(t_s: float, beats_s: list[float]) -> float | None:
    if len(beats_s) < 2:
        return None
    idx = int(np.searchsorted(beats_s, t_s, side="right")) - 1
    idx = max(0, min(idx, len(beats_s) - 2))
    b0, b1 = beats_s[idx], beats_s[idx + 1]
    if b1 <= b0:
        return float(idx)
    return round(float(idx + (t_s - b0) / (b1 - b0)), 3)


def decode_chords(
    features: AudioFeatures,
    duration_s: float,
    beats_s: list[float],
    key_hypotheses: list[Hypothesis],
    self_transition_bonus: float = 1.6,
    min_chord_duration_s: float = 0.25,
) -> list[ChordEvent]:
    """Decode chord sequence from CQT chroma + bass evidence with Viterbi smoothing."""
    chroma = features.chroma_cqt
    n_frames = chroma.shape[1]
    if n_frames == 0 or duration_s <= 0.0:
        return []

    # Normalize chroma and bass chroma per frame
    c_norm = chroma / (np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-8)
    b_norm = features.bass_chroma / (np.linalg.norm(features.bass_chroma, axis=0, keepdims=True) + 1e-8)

    # Half-beat median chroma pooling on full songs (>= 8 beats) to suppress drum/vocal flicker
    # while preserving offbeat chord changes
    if len(beats_s) >= 8:
        times = features.frame_times_s
        half_beats: list[float] = []
        for i in range(len(beats_s) - 1):
            half_beats.append(beats_s[i])
            half_beats.append(0.5 * (beats_s[i] + beats_s[i + 1]))
        half_beats.append(beats_s[-1])
        for hb_i in range(len(half_beats) - 1):
            mask = (times >= half_beats[hb_i]) & (times < half_beats[hb_i + 1])
            if np.any(mask):
                c_med = np.median(c_norm[:, mask], axis=1, keepdims=True)
                b_med = np.median(b_norm[:, mask], axis=1, keepdims=True)
                c_norm[:, mask] = c_med / (np.linalg.norm(c_med) + 1e-8)
                b_norm[:, mask] = b_med / (np.linalg.norm(b_med) + 1e-8)

    # Cosine similarity against chord templates
    sim = _TEMPLATE_MAT @ c_norm  # (n_states, T)

    # Penalize templates that expect a pitch class with near-zero energy in the frame
    # (prevents subset traps like D={D,F#,A} losing to Bm7={B,D,F#,A} when B is absent)
    c_peak = c_norm / (np.max(c_norm, axis=0, keepdims=True) + 1e-8)
    expected_mask = (_TEMPLATE_MAT > 0).astype(np.float32)  # (n_states, 12)
    missing_energy = expected_mask @ np.maximum(0.0, 0.28 - c_peak)  # (n_states, T)

    # Mild bass-root support (0.20 weight) without letting bass alone override 3rds/7ths
    roots = np.array([m[0] for m in _TEMPLATE_META], dtype=np.int32)
    bass_support = b_norm[roots, :]
    scores = sim + 0.20 * bass_support - 0.55 * missing_energy + _soft_key_prior(key_hypotheses)[:, None]

    # Convert to log-softmax-like scores for Viterbi
    scaled = scores * 6.0
    scaled -= np.max(scaled, axis=0, keepdims=True)
    probs = np.exp(scaled)
    probs /= np.sum(probs, axis=0, keepdims=True) + 1e-9
    log_probs = np.log(probs + 1e-9)

    path = _viterbi_decode(log_probs, self_transition_bonus=self_transition_bonus)

    # Run-length encode frame states into segments
    segments: list[tuple[int, int, int]] = []  # (state_idx, start_frame, end_frame_excl)
    cur_state = int(path[0])
    start_f = 0
    for f in range(1, n_frames):
        if int(path[f]) != cur_state:
            segments.append((cur_state, start_f, f))
            cur_state = int(path[f])
            start_f = f
    segments.append((cur_state, start_f, n_frames))

    # Merge ultra-short segments (< min_chord_duration_s) into stronger neighbor
    times = features.frame_times_s
    merged: list[tuple[int, int, int]] = []
    for seg in segments:
        s_idx, f0, f1 = seg
        t0 = float(times[f0])
        t1 = duration_s if f1 >= n_frames else float(times[f1])
        if merged and (t1 - t0) < min_chord_duration_s:
            prev_s, prev_f0, _ = merged[-1]
            merged[-1] = (prev_s, prev_f0, f1)
        else:
            merged.append(seg)

    # Coalesce adjacent identical states after short-segment merging
    final_segs: list[tuple[int, int, int]] = []
    for s_idx, f0, f1 in merged:
        if final_segs and final_segs[-1][0] == s_idx:
            final_segs[-1] = (s_idx, final_segs[-1][1], f1)
        else:
            final_segs.append((s_idx, f0, f1))

    events: list[ChordEvent] = []
    for idx, (s_idx, f0, f1) in enumerate(final_segs):
        t0 = 0.0 if idx == 0 else round(float(times[f0]), 4)
        t1 = round(duration_s, 4) if idx == len(final_segs) - 1 else round(float(times[f1]), 4)

        root_pc, quality, display_name = _TEMPLATE_META[s_idx]
        seg_probs = np.mean(probs[:, f0:f1], axis=1)
        conf = float(np.clip(seg_probs[s_idx], 0.0, 1.0))

        # Top 3 alternatives excluding the winning state
        alt_indices = np.argsort(seg_probs)[::-1]
        alts: list[ChordAlternative] = []
        for a_idx in alt_indices:
            if int(a_idx) == s_idx:
                continue
            a_root, a_qual, a_name = _TEMPLATE_META[int(a_idx)]
            alts.append(
                ChordAlternative(
                    display_name=a_name,
                    root_pc=a_root,
                    quality=a_qual,
                    confidence=round(float(np.clip(seg_probs[int(a_idx)], 0.0, 1.0)), 4),
                )
            )
            if len(alts) >= 3:
                break

        # Detect bass pitch class if clearly distinct from root
        seg_bass = np.mean(b_norm[:, f0:f1], axis=1)
        bass_pc = int(np.argmax(seg_bass))
        bass_midi = 36 + bass_pc  # C2..B2 canonical bass register representation

        prov = Provenance(
            model_name="chroma_template_viterbi",
            model_version="1.0.0",
            library_version="librosa-0.10.2.post1",
            inference_config={"hop_length": features.hop_length, "self_transition_bonus": self_transition_bonus},
            input_source="original_mix_hpss_harmonic",
            sample_rate_hz=features.sample_rate,
            raw_confidence=round(conf, 4),
            calibrated_confidence=round(conf, 4),
            alternatives=[a.model_dump() for a in alts],
            license_status="approved_internal_dsp",
        )

        events.append(
            ChordEvent(
                id=f"chord-{idx + 1:03d}",
                start_s=t0,
                end_s=t1,
                start_beat=_time_to_beat(t0, beats_s),
                end_beat=_time_to_beat(t1, beats_s),
                root_pc=root_pc,
                quality=quality,
                extensions=[],
                bass_midi=bass_midi,
                inversion=0 if bass_pc == root_pc else 1,
                display_name=display_name,
                confidence=round(conf, 4),
                alternatives=alts,
                provenance=[prov],
            )
        )

    return events


def apply_repeated_section_consistency(
    chords: list[ChordEvent],
    sections: list[SectionCandidate],
    low_conf_threshold: float = 0.45,
) -> list[ChordEvent]:
    """Align low-confidence chords with higher-confidence counterparts at matching relative positions."""
    if len(sections) < 2 or not chords:
        return chords

    # Index chords by section
    sec_chords: list[list[ChordEvent]] = []
    for sec in sections:
        group = [c for c in chords if c.end_s > sec.start_s and c.start_s < sec.end_s]
        sec_chords.append(group)

    # Compare sections with matching chord count and high high-confidence overlap
    updated_map: dict[str, ChordEvent] = {}
    for i, s_a in enumerate(sec_chords):
        if not s_a:
            continue
        for j, s_b in enumerate(sec_chords):
            if i == j or len(s_a) != len(s_b):
                continue
            matches = sum(1 for a, b in zip(s_a, s_b) if a.display_name == b.display_name)
            if matches / len(s_a) < 0.65:
                continue
            for a, b in zip(s_a, s_b):
                if a.confidence < low_conf_threshold and b.confidence >= 0.65 and not a.is_user_edited:
                    updated_map[a.id] = a.model_copy(
                        update={
                            "root_pc": b.root_pc,
                            "quality": b.quality,
                            "display_name": b.display_name,
                            "confidence": round(min(0.75, (a.confidence + b.confidence) * 0.5), 4),
                        }
                    )

    return [updated_map.get(c.id, c) for c in chords]
