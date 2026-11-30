"""Phase 2 deterministic Semi-Markov / Viterbi event decoder for continuous vocal/melody notes."""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np

from music_engine.melody.adapters import NoteCandidateTrack, PitchTrack
from music_engine.schemas.contracts import PitchPoint, Provenance, SourceNoteEvent


@dataclass(frozen=True)
class PhraseSegment:
    """Macro-level musical phrase independent of note-level segmentation."""

    phrase_id: str
    onset_s: float
    offset_s: float
    note_ids: list[str]


@dataclass
class DecoderConfig:
    """Configurable, evidence-driven parameters for the event decoder."""

    min_midi: int = 36
    max_midi: int = 96
    min_melisma_duration_s: float = 0.055
    min_isolated_duration_s: float = 0.080
    max_consonant_bridge_s: float = 0.095
    reattack_onset_threshold: float = 0.55
    reattack_min_spacing_s: float = 0.085
    reverb_tail_rms_ratio: float = 0.18
    uncertainty_confidence_threshold: float = 0.45
    phrase_rest_gap_s: float = 0.28


def _compute_frame_rms_and_onset(
    audio: np.ndarray,
    sample_rate: int,
    times_s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute normalized RMS envelope and spectral-flux onset strength aligned to `times_s`."""
    n_frames = len(times_s)
    if n_frames == 0 or audio.size == 0 or sample_rate <= 0:
        return np.zeros(n_frames, dtype=np.float32), np.zeros(n_frames, dtype=np.float32)

    hop_stft = max(128, int(round(sample_rate * 0.010)))
    rms = librosa.feature.rms(y=audio, frame_length=hop_stft * 4, hop_length=hop_stft)[0]
    onset_env = librosa.onset.onset_strength(y=audio, sr=sample_rate, hop_length=hop_stft)

    stft_times = librosa.frames_to_time(np.arange(len(rms)), sr=sample_rate, hop_length=hop_stft)
    onset_times = librosa.frames_to_time(np.arange(len(onset_env)), sr=sample_rate, hop_length=hop_stft)

    rms_aligned = np.interp(times_s, stft_times, rms, left=0.0, right=0.0).astype(np.float32)
    onset_aligned = np.interp(times_s, onset_times, onset_env, left=0.0, right=0.0).astype(np.float32)

    max_rms = float(np.percentile(rms_aligned, 98)) if rms_aligned.size else 1.0
    if max_rms > 1e-8:
        rms_aligned = np.clip(rms_aligned / max_rms, 0.0, 1.5)
    max_on = float(np.percentile(onset_aligned, 98)) if onset_aligned.size else 1.0
    if max_on > 1e-8:
        onset_aligned = np.clip(onset_aligned / max_on, 0.0, 1.5)

    return rms_aligned, onset_aligned


def _align_candidate_onset_evidence(
    times_s: np.ndarray,
    candidate_track: NoteCandidateTrack | None,
) -> np.ndarray:
    """Project Basic Pitch note-candidate onsets onto `times_s` as soft Gaussian impulses."""
    out = np.zeros(len(times_s), dtype=np.float32)
    if candidate_track is None or not candidate_track.candidates or len(times_s) == 0:
        return out

    sigma_s = 0.025
    for cand in candidate_track.candidates:
        w = float(np.clip(cand.confidence, 0.1, 1.0))
        pulse = w * np.exp(-0.5 * ((times_s - cand.onset_s) / sigma_s) ** 2)
        out = np.maximum(out, pulse.astype(np.float32))
    return out


def _viterbi_smooth_pitch_states(
    pitch_track: PitchTrack,
    rms_norm: np.ndarray,
    cfg: DecoderConfig,
) -> np.ndarray:
    """Decode framewise MIDI pitch state (0 = REST, 1..K = MIDI bin) via log-space Viterbi."""
    n_frames = len(pitch_track.times_s)
    if n_frames == 0:
        return np.zeros(0, dtype=np.int32)

    dt = float(np.median(np.diff(pitch_track.times_s))) if n_frames > 1 else 0.010
    max_gap_frames = max(1, int(round(cfg.max_consonant_bridge_s / max(dt, 1e-4))))

    # Build continuous MIDI track where voiced
    voiced = pitch_track.voiced & (pitch_track.f0_hz > 0.0)
    midi_raw = np.zeros(n_frames, dtype=np.float32)
    midi_raw[voiced] = (69.0 + 12.0 * np.log2(pitch_track.f0_hz[voiced] / 440.0)).astype(np.float32)

    # First, evidence-supported short unvoiced gap bridging:
    # Only bridge unvoiced gaps <= max_gap_frames when surrounding voiced pitches are within 1.5 semitones.
    bridged_midi = midi_raw.copy()
    bridged_voiced = voiced.copy()
    i = 0
    while i < n_frames:
        if bridged_voiced[i]:
            i += 1
            continue
        gap_start = i
        while i < n_frames and not bridged_voiced[i]:
            i += 1
        gap_end = i
        gap_len = gap_end - gap_start
        if gap_start > 0 and gap_end < n_frames and gap_len <= max_gap_frames:
            left_p = bridged_midi[gap_start - 1]
            right_p = bridged_midi[gap_end]
            if abs(left_p - right_p) <= 1.5:
                bridged_midi[gap_start:gap_end] = np.linspace(left_p, right_p, gap_len, dtype=np.float32)
                bridged_voiced[gap_start:gap_end] = True

    # Quantized Viterbi over active MIDI bins + REST (index 0)
    n_pitches = cfg.max_midi - cfg.min_midi + 1
    n_states = n_pitches + 1
    dp = np.full((n_frames, n_states), -1e9, dtype=np.float64)
    back = np.zeros((n_frames, n_states), dtype=np.int32)

    # Emission log-likelihoods
    for t in range(n_frames):
        conf = float(np.clip(pitch_track.confidence[t], 0.0, 1.0))
        # Allow evidence-supported bridged frames to stay voiced even if RMS dips briefly during a consonant
        is_bridge_frame = bridged_voiced[t] and not voiced[t]
        if not bridged_voiced[t] or (not is_bridge_frame and rms_norm[t] < 0.03):
            dp[t, 0] = 2.0
            continue
        eff_conf = conf if not is_bridge_frame else 0.55
        m_val = float(bridged_midi[t])
        # Suppress rest strongly when confidently voiced
        dp[t, 0] = -3.0 * eff_conf
        p_grid = np.arange(cfg.min_midi, cfg.max_midi + 1, dtype=np.float64)
        # Allow vibrato (+/- 0.75 semitone) to stay on central pitch without penalty
        dist = np.maximum(0.0, np.abs(p_grid - m_val) - 0.35)
        dp[t, 1:] = 2.5 * max(eff_conf, 0.25) - 2.2 * (dist ** 2)

    # Forward pass with fast vectorized transition (stay bonus vs switch/rest penalty)
    stay_bonus = 1.6
    switch_penalty = -1.8
    rest_enter_penalty = -1.2
    rest_leave_penalty = -1.0

    for t in range(1, n_frames):
        prev = dp[t - 1]
        best_prev_idx = int(np.argmax(prev))
        best_prev_val = prev[best_prev_idx]

        # Transitions into REST (state 0)
        cand_stay_rest = prev[0] + 0.5
        cand_enter_rest = best_prev_val + rest_enter_penalty
        if cand_stay_rest >= cand_enter_rest:
            dp[t, 0] += cand_stay_rest
            back[t, 0] = 0
        else:
            dp[t, 0] += cand_enter_rest
            back[t, 0] = best_prev_idx

        # Transitions into pitch states 1..n_pitches
        # Either stay in same pitch, transition from best pitch, or leave REST
        stay_scores = prev[1:] + stay_bonus
        from_best_scores = best_prev_val + switch_penalty
        from_rest_score = prev[0] + rest_leave_penalty

        best_non_stay_val = max(from_best_scores, from_rest_score)
        best_non_stay_idx = 0 if from_rest_score >= from_best_scores else best_prev_idx

        for s in range(1, n_states):
            if stay_scores[s - 1] >= best_non_stay_val:
                dp[t, s] += stay_scores[s - 1]
                back[t, s] = s
            else:
                dp[t, s] += best_non_stay_val
                back[t, s] = best_non_stay_idx

    # Backtrack
    states = np.zeros(n_frames, dtype=np.int32)
    states[-1] = int(np.argmax(dp[-1]))
    for t in range(n_frames - 1, 0, -1):
        states[t - 1] = back[t, states[t]]

    # Map state index back to MIDI (0 stays 0)
    midi_states = np.where(states > 0, states - 1 + cfg.min_midi, 0).astype(np.int32)
    return midi_states


def decode_melody_events(
    pitch_track: PitchTrack,
    audio: np.ndarray,
    sample_rate: int,
    *,
    candidate_track: NoteCandidateTrack | None = None,
    source: str = "vocal",
    config: DecoderConfig | None = None,
) -> tuple[list[SourceNoteEvent], list[PhraseSegment]]:
    """Decode framewise F0 + onset/offset + candidate evidence into continuous SourceNoteEvents."""
    cfg = config or DecoderConfig()
    times_s = pitch_track.times_s
    n_frames = len(times_s)
    if n_frames == 0:
        return [], []

    rms_norm, flux_onset = _compute_frame_rms_and_onset(audio, sample_rate, times_s)
    cand_onset = _align_candidate_onset_evidence(times_s, candidate_track)
    combined_onset = np.clip(0.55 * flux_onset + 0.65 * cand_onset, 0.0, 1.5)

    midi_states = _viterbi_smooth_pitch_states(pitch_track, rms_norm, cfg)
    dt = float(np.median(np.diff(times_s))) if n_frames > 1 else 0.010

    # Segment contiguous active runs, splitting on pitch change OR same-pitch re-attack onset
    raw_segments: list[tuple[int, int, int, bool]] = []  # (start_idx, end_idx_excl, midi_int, is_melisma)
    i = 0
    while i < n_frames:
        if midi_states[i] == 0:
            i += 1
            continue
        seg_start = i
        cur_midi = int(midi_states[i])
        last_split_t = float(times_s[i])
        connected_from_prev = False
        i += 1
        while i < n_frames and midi_states[i] > 0:
            next_midi = int(midi_states[i])
            if next_midi != cur_midi:
                raw_segments.append((seg_start, i, cur_midi, True))
                seg_start = i
                cur_midi = next_midi
                last_split_t = float(times_s[i])
                connected_from_prev = True
            else:
                # Same-pitch re-attack detection: requires local onset peak AND preceding RMS dip,
                # and must not undo a newly-bridged short unvoiced consonant gap unless neural onset agrees.
                t_now = float(times_s[i])
                win_back = max(seg_start, i - max(2, int(round(0.060 / max(dt, 1e-4)))))
                recently_unvoiced = not bool(np.all(pitch_track.voiced[win_back : i + 1]))
                local_min_rms = float(np.min(rms_norm[win_back : i + 1]))
                local_peak_rms = float(np.max(rms_norm[seg_start : i + 1]))
                has_env_dip = local_peak_rms > 1e-6 and (local_min_rms < 0.70 * local_peak_rms)
                is_local_peak = (
                    combined_onset[i] >= cfg.reattack_onset_threshold
                    and combined_onset[i] >= combined_onset[i - 1]
                    and (i + 1 >= n_frames or combined_onset[i] >= combined_onset[i + 1])
                )
                neural_reattack = cand_onset[i] >= 0.65
                if (
                    is_local_peak
                    and has_env_dip
                    and (not recently_unvoiced or neural_reattack)
                    and (t_now - last_split_t) >= cfg.reattack_min_spacing_s
                ):
                    raw_segments.append((seg_start, i, cur_midi, True))
                    seg_start = i
                    last_split_t = t_now
                    connected_from_prev = True
            i += 1
        raw_segments.append((seg_start, i, cur_midi, connected_from_prev))

    events: list[SourceNoteEvent] = []
    for idx, (s_idx, e_idx, midi_int, is_melisma) in enumerate(raw_segments):
        # Reverb-tail offset trimming: trim trailing frames where RMS decays below ratio & confidence drops
        seg_rms = rms_norm[s_idx:e_idx]
        peak_rms = float(np.max(seg_rms)) if seg_rms.size else 0.0
        trimmed_e = e_idx
        while trimmed_e > s_idx + 1:
            last_f = trimmed_e - 1
            if rms_norm[last_f] < peak_rms * cfg.reverb_tail_rms_ratio and not pitch_track.voiced[last_f]:
                trimmed_e -= 1
            else:
                break

        onset_s = float(times_s[s_idx])
        offset_s = float(times_s[trimmed_e - 1]) + dt
        dur_s = offset_s - onset_s
        min_dur = cfg.min_melisma_duration_s if is_melisma else cfg.min_isolated_duration_s
        if dur_s < min_dur:
            continue

        # Build expressive pitch_curve preserving vibrato & bends
        pitch_curve: list[PitchPoint] = []
        confs: list[float] = []
        for f in range(s_idx, trimmed_e):
            if pitch_track.voiced[f] and pitch_track.f0_hz[f] > 0.0:
                m_f = float(69.0 + 12.0 * np.log2(pitch_track.f0_hz[f] / 440.0))
                c_f = float(np.clip(pitch_track.confidence[f], 0.0, 1.0))
                pitch_curve.append(PitchPoint(time_s=round(float(times_s[f]), 4), pitch_midi=round(m_f, 3), confidence=round(c_f, 3)))
                confs.append(c_f)

        mean_conf = float(np.mean(confs)) if confs else 0.35
        uncertain = mean_conf < cfg.uncertainty_confidence_threshold
        seg_type = "uncertain" if uncertain else ("vocal_led" if source == "vocal" else "instrumental_led")

        events.append(
            SourceNoteEvent(
                id=f"ev_{len(events) + 1}",
                onset_s=round(onset_s, 4),
                offset_s=round(offset_s, 4),
                pitch_midi=float(midi_int),
                pitch_curve=pitch_curve,
                source=source,
                role="uncertain" if uncertain else "lead_melody",
                segment_type=seg_type,
                confidence=round(float(np.clip(mean_conf, 0.0, 1.0)), 3),
                provenance=[
                    Provenance(
                        model_name=pitch_track.model_id,
                        model_version=str(pitch_track.metadata.get("source_revision") or "phase2_viterbi"),
                        checkpoint_sha256=pitch_track.metadata.get("artifact_sha256"),
                        input_source=source,
                        sample_rate_hz=pitch_track.sample_rate,
                        raw_confidence=round(float(np.clip(mean_conf, 0.0, 1.0)), 3),
                        calibrated_confidence=round(float(np.clip(mean_conf, 0.0, 1.0)), 3),
                    )
                ],
            )
        )

    phrases = segment_phrases(events, phrase_rest_gap_s=cfg.phrase_rest_gap_s)
    return events, phrases


def segment_phrases(events: list[SourceNoteEvent], phrase_rest_gap_s: float = 0.28) -> list[PhraseSegment]:
    """Group decoded note events into macro musical phrases separated by true rests."""
    if not events:
        return []
    phrases: list[PhraseSegment] = []
    cur_notes = [events[0]]
    for ev in events[1:]:
        if (ev.onset_s - cur_notes[-1].offset_s) >= phrase_rest_gap_s:
            phrases.append(
                PhraseSegment(
                    phrase_id=f"phrase_{len(phrases) + 1}",
                    onset_s=cur_notes[0].onset_s,
                    offset_s=cur_notes[-1].offset_s,
                    note_ids=[n.id for n in cur_notes],
                )
            )
            cur_notes = [ev]
        else:
            cur_notes.append(ev)

    phrases.append(
        PhraseSegment(
            phrase_id=f"phrase_{len(phrases) + 1}",
            onset_s=cur_notes[0].onset_s,
            offset_s=cur_notes[-1].offset_s,
            note_ids=[n.id for n in cur_notes],
        )
    )
    return phrases
