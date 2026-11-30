# Model Evaluation & Release Gates

- **Benchmark Scripts:**
  - `scripts/verify_audio_pipeline.py` (Experiment #1: decode & stereo timebase)
  - `scripts/benchmark_models.py` (Experiment #2: `mir_eval.chord` baseline)
  - `scripts/benchmark_tab_vocal.py` (Experiments #4 & #5: vocal activity & pYIN vocal melody)
  - `scripts/benchmark_adaptive_tab.py` (Experiment #10: adaptive vocal/fill/instrumental routing)
  - `scripts/benchmark_fretboard_dp.py` (Experiment #8: DP fretboard optimizer)
  - `scripts/benchmark_phase5_release_gate.py` (Phase 5 CPU latency & manifest licence audit)
- **Release Gate Honesty Rule:** No broad full-song commercial accuracy claim is made until 30–50+ rights-cleared, guitarist-reviewed held-out recordings and specialist model ablations (`smad_crnn`, `rmvpe`, `htdemucs`, `basic_pitch`, `BTC`/`ChordFormer`) are executed.
