"""Asynchronous audio validation, decode, and Phase 1 Chord Mode analysis worker."""

from __future__ import annotations

import gc
import json
from datetime import datetime, timezone

from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.database.db import JobRecord
from app.storage.local import LocalStorageBackend
from music_engine.arrangement.adaptive_merge import merge_adaptive_melody_timeline
from music_engine.arrangement.rhythm_align import align_notes_to_beat_grid
from music_engine.arrangement.routing import RoutingState, route_foreground_timeline
from music_engine.arrangement.strumming import recommend_strumming
from music_engine.audio.decoder import AudioValidationError, decode_audio_file
from music_engine.evaluation.observability import StageProfiler
from music_engine.features.extractor import extract_features
from music_engine.guitar.fretboard import map_notes_to_fretboard_dp
from music_engine.guitar.voicings import generate_voicings
from music_engine.harmony.chords import apply_repeated_section_consistency, decode_chords
from music_engine.melody.basic_pitch_adapter import BasicPitchCandidateEstimator
from music_engine.melody.event_decoder import decode_melody_events
from music_engine.melody.fills import select_confident_fills
from music_engine.melody.instrumental import DSPSalienceInstrumentalBaseline
from music_engine.melody.instrumental_ranker import rank_instrumental_lead
from music_engine.melody.torchcrepe_adapter import TorchCrepePitchEstimator
from music_engine.rendering.exporters import export_alphatex
from music_engine.rhythm.analyzer import estimate_key_hypotheses, estimate_tempo_and_beats
from music_engine.schemas.contracts import (
    AnalysisMetadata,
    AnalysisMode,
    AnalysisResult,
    JobError,
    JobStatus,
    TimelineMetadata,
    VocalActivitySegment,
)
from music_engine.separation.separator import HTDemucsAdapter
from music_engine.separation.stems_export import generate_and_save_stems
from music_engine.separation.vocal_branch import VocalBranchSelector
from music_engine.structure.segmenter import propose_sections
from music_engine.vocal.activity import DSPVocalActivityBaseline, SMADCRNNAdapter
from music_engine.vocal.melody import PYINVocalBaselineAdapter, RMVPEAdapter, TorchCrepeVocalAdapter


def _update_job(
    session: Session,
    job_id: str,
    *,
    status: JobStatus,
    phase: str,
    progress: int,
    result_key: str | None = None,
    error: JobError | None = None,
) -> None:
    record = session.get(JobRecord, job_id)
    if record is None:
        return
    record.status = status.value
    record.phase = phase
    record.progress = progress
    record.updated_at = datetime.now(timezone.utc)
    if result_key is not None:
        record.result_key = result_key
    if error is not None:
        record.error_json = error.model_dump_json()
    session.commit()


def process_analysis_job(
    job_id: str,
    session_factory: sessionmaker[Session],
    storage: LocalStorageBackend,
    settings: Settings,
) -> None:
    """Execute audio decode + Phase 1 Chord Mode pipeline (or honest TAB capability notice)."""
    with session_factory() as session:
        record = session.get(JobRecord, job_id)
        if record is None:
            return
        audio_path = storage.get_path(record.audio_key)
        mode = AnalysisMode(record.mode)
        tuning = json.loads(record.tuning_json)
        capo = record.capo

        try:
            profiler = StageProfiler(job_id)
            _update_job(session, job_id, status=JobStatus.VALIDATING, phase="validating_audio", progress=10)
            _update_job(session, job_id, status=JobStatus.DECODING, phase="decoding_pcm", progress=25)

            with profiler.stage("decode_audio"):
                decoded = decode_audio_file(
                    audio_path,
                    max_duration_s=float(settings.max_duration_seconds),
                    max_upload_mb=float(settings.max_upload_mb),
                )

            _update_job(session, job_id, status=JobStatus.ANALYSING, phase="extracting_features", progress=40)
            mono = decoded.to_mono()

            separated = None
            sep_adapter = HTDemucsAdapter()
            if settings.enable_source_separation and sep_adapter.is_configured():
                _update_job(session, job_id, status=JobStatus.SEPARATING, phase="htdemucs_separating", progress=52)
                with profiler.stage("htdemucs_separate"):
                    separated = sep_adapter.separate(decoded.samples, decoded.sample_rate)

            # In Chord Mode, analyze bass + other (vocals & drums removed) when HTDemucs is available
            chord_audio = mono
            chord_sr = decoded.sample_rate
            if mode == AnalysisMode.CHORDS and separated is not None and separated.other is not None:
                chord_audio = separated.other + (separated.bass if separated.bass is not None else 0.0)
                chord_sr = separated.sample_rate

            with profiler.stage("extract_features_and_timeline"):
                features = extract_features(chord_audio if mode == AnalysisMode.CHORDS else mono, chord_sr if mode == AnalysisMode.CHORDS else decoded.sample_rate)

                beats_s, downbeats_s, tempo_hyps, meter_hyps = estimate_tempo_and_beats(features)
                key_hyps = estimate_key_hypotheses(features.chroma_cqt)
                sections = propose_sections(features, decoded.metadata.duration_s)

            timeline = TimelineMetadata(
                primary_unit="seconds",
                beats_s=beats_s,
                downbeats_s=downbeats_s,
                tempo_hypotheses=tempo_hyps,
                meter_hypotheses=meter_hyps,
                key_hypotheses=key_hyps,
                sections=sections,
            )

            if mode == AnalysisMode.CHORDS:
                _update_job(session, job_id, status=JobStatus.TRANSCRIBING, phase="decoding_chords", progress=75)
                chords = decode_chords(
                    features=features,
                    duration_s=decoded.metadata.duration_s,
                    beats_s=beats_s,
                    key_hypotheses=key_hyps,
                )
                chords = apply_repeated_section_consistency(chords, sections)

                _update_job(session, job_id, status=JobStatus.ARRANGING, phase="generating_voicings", progress=90)
                voicings = generate_voicings(chords, tuning=tuning, capo=capo)
                strumming = recommend_strumming(features, tempo_hyps, meter_hyps)
                limitations = [
                    "Chord estimation uses the Phase 1 transparent chroma/template + Viterbi baseline.",
                    "Guitar chord shapes, capo/tuning, and strumming pattern are arrangement recommendations, not guaranteed recovery of the original guitarist's exact fingering.",
                ]
                vocal_activity = []
                source_notes = []
                tab_arrangement = []
                alphatex = None
                available_stems, _ = generate_and_save_stems(
                    job_id=job_id,
                    mono=mono,
                    sample_rate=decoded.sample_rate,
                    duration_s=decoded.metadata.duration_s,
                    source_notes=[],
                    storage=storage,
                    separated=separated,
                )
                processing_summary = [
                    f"Decoded {decoded.metadata.codec} at {decoded.metadata.original_sample_rate} Hz ({decoded.metadata.channels}ch) preserving canonical timebase.",
                    "Extracted chords from HTDemucs (bass + other) stems with vocals and drums removed."
                    if separated is not None
                    else "Applied HPSS harmonic/percussive separation so drum transients do not corrupt chord chroma.",
                    "Extracted half-beat pooled CQT chroma + low-register bass chroma (C1–B3) with missing-tone penalty and Viterbi smoothing.",
                ]
            else:
                chords = []
                voicings = []
                strumming = None
                # TAB mode does not need the heavy chord-feature matrices once beats/sections are extracted
                del features
                gc.collect()

                _update_job(session, job_id, status=JobStatus.TRANSCRIBING, phase="detecting_vocal_activity", progress=70)
                if separated is not None and separated.vocals is not None:
                    vocal_audio = separated.vocals
                    vocal_sr = separated.sample_rate
                    inst_audio = separated.other if separated.other is not None else mono
                    inst_sr = separated.sample_rate
                else:
                    _, y_vocal_band = generate_and_save_stems(
                        job_id=job_id,
                        mono=mono,
                        sample_rate=decoded.sample_rate,
                        duration_s=decoded.metadata.duration_s,
                        source_notes=[],
                        storage=storage,
                    )
                    vocal_audio = y_vocal_band if float(abs(y_vocal_band).max()) > 1e-3 else mono
                    vocal_sr = decoded.sample_rate
                    inst_audio = mono
                    inst_sr = decoded.sample_rate

                if settings.use_event_decoder_v2:
                    _update_job(session, job_id, status=JobStatus.TRANSCRIBING, phase="extracting_vocal_melody", progress=78)
                    with profiler.stage("vocal_branch_and_decoder", model="torchcrepe_v2_decoder"):
                        branch_res = VocalBranchSelector(TorchCrepePitchEstimator()).select_best_branch(
                            vocal_audio=vocal_audio,
                            sample_rate=vocal_sr,
                            timebase=decoded.timebase,
                        )
                        bp_est = BasicPitchCandidateEstimator(keep_raw_posteriors=False)
                        vocal_cands = bp_est.predict_candidates(
                            branch_res.selected_audio, vocal_sr, decoded.timebase, allow_research=False
                        )
                        vocal_notes, _ = decode_melody_events(
                            branch_res.pitch_track,
                            branch_res.selected_audio,
                            vocal_sr,
                            candidate_track=vocal_cands,
                            source="vocal",
                        )
                        del branch_res.selected_audio
                    _update_job(session, job_id, status=JobStatus.TRANSCRIBING, phase="extracting_instrumental_melody", progress=85)
                    gc.collect()
                    with profiler.stage("instrumental_ranker", model="basic_pitch_cqt_dp"):
                        inst_all = rank_instrumental_lead(inst_audio, inst_sr, decoded.timebase)
                    gc.collect()
                    with profiler.stage("routing_state_machine"):
                        intervals, source_notes = route_foreground_timeline(
                            vocal_pitch_track=branch_res.pitch_track,
                            vocal_events=vocal_notes,
                            instrumental_events=inst_all,
                            audio=mono,
                            sample_rate=decoded.sample_rate,
                            duration_s=decoded.metadata.duration_s,
                            candidate_track=vocal_cands,
                        )
                        vocal_activity = [
                            VocalActivitySegment(
                                id=f"v2_seg_{idx + 1}",
                                start_s=iv.start_s,
                                end_s=iv.end_s,
                                label=(
                                    "singing_lead"
                                    if iv.state in (RoutingState.LEAD_SINGING, RoutingState.MELODIC_VOCAL)
                                    else (
                                        "spoken_or_rap"
                                        if iv.state == RoutingState.SPOKEN_OR_RAP
                                        else ("uncertain" if iv.state == RoutingState.UNKNOWN else "instrumental")
                                    )
                                ),
                                confidence=iv.confidence,
                                singing_prob=(
                                    iv.confidence
                                    if iv.state in (RoutingState.LEAD_SINGING, RoutingState.MELODIC_VOCAL)
                                    else 0.0
                                ),
                                source="routing_state_machine",
                            )
                            for idx, iv in enumerate(intervals)
                        ]
                    inst_leads = [n for n in source_notes if n.source != "vocal"]
                    inst_fills = []
                    f0_model_used = f"v2_{branch_res.selected_branch}"
                else:
                    crepe_extractor = TorchCrepeVocalAdapter()
                    if crepe_extractor.is_configured():
                        _update_job(session, job_id, status=JobStatus.TRANSCRIBING, phase="extracting_vocal_melody", progress=78)
                        with profiler.stage("vocal_melody", model="torchcrepe"):
                            vocal_activity, vocal_notes = crepe_extractor.detect_activity_and_extract_notes(
                                vocal_audio=vocal_audio,
                                sample_rate=vocal_sr,
                                duration_s=decoded.metadata.duration_s,
                                beats_s=beats_s,
                                other_stem=separated.other if separated is not None else None,
                                other_sr=separated.sample_rate if separated is not None else None,
                            )
                        f0_model_used = "torchcrepe_full"
                    else:
                        with profiler.stage("vocal_melody", model="pyin_baseline"):
                            activity_detector = DSPVocalActivityBaseline()
                            vocal_activity = activity_detector.detect(
                                vocal_audio,
                                vocal_sr,
                                decoded.metadata.duration_s,
                                other_stem=separated.other if separated is not None else None,
                                other_sr=separated.sample_rate if separated is not None else None,
                            )
                            _update_job(session, job_id, status=JobStatus.TRANSCRIBING, phase="extracting_vocal_melody", progress=78)
                            vocal_notes = PYINVocalBaselineAdapter().extract_notes(vocal_audio, vocal_sr, vocal_activity, beats_s)
                        f0_model_used = "pyin_vocal_baseline"

                    _update_job(session, job_id, status=JobStatus.TRANSCRIBING, phase="extracting_instrumental_melody", progress=85)
                    with profiler.stage("instrumental_melody"):
                        inst_extractor = DSPSalienceInstrumentalBaseline()
                        raw_inst_notes, ambiguous_seg_ids = inst_extractor.extract_lead(inst_audio, inst_sr, vocal_activity)
                        inst_leads, inst_fills = select_confident_fills(vocal_activity, raw_inst_notes)

                    with profiler.stage("adaptive_merge_and_align"):
                        vocal_activity, source_notes = merge_adaptive_melody_timeline(
                            vocal_activity=vocal_activity,
                            vocal_notes=vocal_notes,
                            instrumental_lead_notes=inst_leads,
                            instrumental_fill_notes=inst_fills,
                            ambiguous_segment_ids=ambiguous_seg_ids,
                        )
                source_notes = align_notes_to_beat_grid(source_notes, beats_s)

                with profiler.stage("save_stems"):
                    available_stems, _ = generate_and_save_stems(
                        job_id=job_id,
                        mono=mono,
                        sample_rate=decoded.sample_rate,
                        duration_s=decoded.metadata.duration_s,
                        source_notes=source_notes,
                        storage=storage,
                        separated=separated,
                    )

                _update_job(session, job_id, status=JobStatus.ARRANGING, phase="mapping_fretboard", progress=92)
                with profiler.stage("fretboard_dp"):
                    tab_arrangement = map_notes_to_fretboard_dp(source_notes, tuning=tuning, capo=capo)

                _update_job(session, job_id, status=JobStatus.RENDERING, phase="rendering_alphatex", progress=96)
                with profiler.stage("export_alphatex"):
                    bpm_val = float(tempo_hyps[0].value) if tempo_hyps and isinstance(tempo_hyps[0].value, (int, float)) else 120.0
                    alphatex = export_alphatex(tab_arrangement, bpm=bpm_val, capo=capo)

                sep_label = (
                    "Separated 4 neural stems (vocals, drums, bass, other) via HTDemucs; vocal melody extracted from isolated vocals stem and instrumental lead from isolated 'other' stem."
                    if separated is not None
                    else "Separated HPSS harmonic/percussive layers and bandpass-filtered 160 Hz – 3.8 kHz vocal-focused band."
                )
                processing_summary = [
                    f"Decoded {decoded.metadata.codec} at {decoded.metadata.original_sample_rate} Hz ({decoded.metadata.channels}ch).",
                    sep_label,
                    f"Vocal F0 extracted using {f0_model_used} with 3-frame median outlier filter, >= 140 ms duration gate, and syllable-onset splitting.",
                    f"Adaptive merge + 16th-note beat alignment retained {len(source_notes)} foreground melody notes ({len(vocal_notes)} vocal, {len(inst_leads)} instrumental lead, {len(inst_fills)} fills).",
                ]
                limitations = [
                    "Adaptive TAB uses HTDemucs + pYIN/salience baselines (smad_crnn, rmvpe, basic_pitch checkpoints remain not_configured; melodia is blocked for commercial use)."
                    if separated is not None
                    else "Adaptive TAB uses DSP baselines (htdemucs disabled/unconfigured; smad_crnn, rmvpe, basic_pitch checkpoints are not_configured).",
                    "This TAB is a generated playable foreground-melody arrangement, not a guaranteed recovery of the original guitarist's exact fingering.",
                ]

            result = AnalysisResult(
                job_id=job_id,
                mode=mode,
                metadata=AnalysisMetadata(asset=decoded.metadata, timeline=timeline),
                chords=chords,
                voicings=voicings,
                strumming=strumming,
                vocal_activity=vocal_activity,
                source_notes=source_notes,
                tab_arrangement=tab_arrangement,
                alphatex=alphatex,
                available_stems=available_stems,
                processing_summary=processing_summary,
                limitations=limitations,
            )
            result_key = f"results/{job_id}.json"
            storage.save_bytes(result_key, result.model_dump_json(indent=2).encode("utf-8"))
            metrics_key = f"results/{job_id}_metrics.json"
            storage.save_bytes(
                metrics_key,
                json.dumps(profiler.summary(audio_duration_s=decoded.metadata.duration_s), indent=2).encode("utf-8"),
            )

            _update_job(
                session,
                job_id,
                status=JobStatus.COMPLETED,
                phase="completed",
                progress=100,
                result_key=result_key,
            )
        except AudioValidationError as exc:
            _update_job(
                session,
                job_id,
                status=JobStatus.FAILED,
                phase="failed",
                progress=100,
                error=JobError(code="audio_validation_error", message=str(exc)),
            )
        except Exception as exc:  # pragma: no cover - defensive boundary
            _update_job(
                session,
                job_id,
                status=JobStatus.FAILED,
                phase="failed",
                progress=100,
                error=JobError(code="internal_worker_error", message=str(exc)),
            )
