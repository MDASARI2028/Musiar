# Build Checklist (Phase 0 – Phase 5)

Mapped to [Music_to_Guitar_Antigravity_Build_Plan.md](../Music_to_Guitar_Antigravity_Build_Plan.md).

## Phase 0 — Workspace, Reproducibility & Evaluation Foundation
- [x] Inspect workspace and local environment (Python 3.11.15, Node 22.19, FFmpeg 8.1.1, Docker 29.7.2, CPU-only)
- [x] Create monorepo structure, `.env.example`, `README.md`, `docker-compose.yml`
- [x] Create `docs/DECISIONS.md`, `docs/BUILD_CHECKLIST.md`, `models/manifest.yaml`
- [x] Implement FFmpeg audio validation/decode and `CanonicalTimebase` mapping
- [x] Define versioned Pydantic v2 and TypeScript schemas (`Job`, `AnalysisMetadata`, `ChordEvent`, `SourceNoteEvent`, `ArrangementEvent`, `Provenance`)
- [x] Implement storage abstraction, DB metadata persistence, FastAPI endpoints, and async worker lifecycle
- [x] Implement minimal React + TypeScript upload/progress/audio-playback shell
- [x] Add rights-cleared synthetic fixtures (WAV/MP3/FLAC/M4A/OGG), `scripts/verify_audio_pipeline.py`, `scripts/benchmark_models.py`
- [x] Run Phase 0 unit, integration, and Experiment #1 (decode/timebase) tests

## Phase 1 — Chord Mode End-to-End MVP
- [x] Feature extraction (`STFT`, `CQT/HCQT`, `Chroma/HPCP`, onset strength, RMS, optional HPSS)
- [x] Global analysis (tempo, beats/downbeats, meter, tuning, key soft-prior, neutral/functional sections)
- [x] Chord engine (conservative vocabulary, bass evidence, HMM/Viterbi smoothing, offbeat boundaries)
- [x] Guitar voicing generator (standard tuning + capo, playability filter, voice leading) & recommended strumming
- [x] Frontend Chord Mode result page (Option A sheet, diagrams, cursor sync, chord edit)
- [x] Run Experiments #2 & #3 + Phase 0–1 cumulative tests (Experiment #2 baseline complete; Experiment #3 learned-model comparison pending Phase 5/model checkpoints)

## Phase 2 — Vocal Activity & Vocal Melody TAB
- [x] Singing detector adapter (`SMAD CRNN` adapter + transparent `DSPVocalActivityBaseline` with overlap windows and hysteresis)
- [x] Optional source separation adapter (`HTDemucsAdapter` behind feature flag; reports `not_configured` when weights absent)
- [x] `RMVPE` vocal F0 adapter + `PYINVocalBaselineAdapter` (pitch curves, onset/offset, no fabricated speech notes)
- [x] Pitch-to-fret mapping (`f = p - o[s] - c`), out-of-range octave metadata, vocal TAB render
- [x] Run Experiments #4, #5, #7 + Phase 0–2 cumulative tests (DSP baselines verified; SMAD/RMVPE/HTDemucs checkpoint ablations pending model weights)

## Phase 3 — Instrumental Lead Melody TAB & Adaptive Merge
- [x] Instrumental melody adapters (`MELODIA` commercial-blocked research baseline, `BasicPitchAdapter` + `DSPSalienceInstrumentalBaseline`)
- [x] Custom foreground salience/role ranker & `uncertain` ambiguity handling
- [x] Vocal-pause instrumental fill detection (`select_confident_fills`)
- [x] Vocal-overlap priority & continuous chronological timeline merge (`merge_adaptive_melody_timeline`)
- [x] Run Experiments #6 & #10 + Phase 0–3 cumulative tests (Experiment #10 routing verified; MT3/Basic Pitch checkpoint benchmarks pending weights)

## Phase 4 — Guitar TAB Optimization & Complete Result UX
- [x] Sequence-level DP/beam-search fretboard optimizer (`map_notes_to_fretboard_dp` with hard constraints + ergonomic costs)
- [x] Rhythm notation alignment & `alphaTex` / `MusicXML` / `ASCII` TAB export (`exporters.py` + `GET /export`)
- [x] Complete TAB UI (`@coderline/alphatab` `AlphaTabViewer`, segment loop controls, `0.5x–1.25x` playback speed, cursor sync, `PATCH /tab-corrections`)
- [x] Run Experiments #8 & #9 + Phase 0–4 cumulative tests

## Phase 5 — Accuracy, Dataset Expansion & Production Readiness
- [ ] Expand rights-cleared pilot dataset (30–50+ real songs, song/performer splits) — *external audio acquisition required*
- [ ] Run §13.4 specialist-model ablations & blinded guitarist evaluations — *pending external checkpoints & guitarist review*
- [x] Security, retention/deletion (`DELETE /api/v1/jobs/{job_id}`, `rights_confirmed`), CPU latency benchmarks, and manifest licence audit (`audit_manifest_licenses`)
- [x] Complete architecture, API, data/licensing, and evaluation documentation (`docs/`)
- [x] Full Phase 0–5 cumulative verification (`29 passed`, frontend production build passing)
