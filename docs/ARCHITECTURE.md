# System Architecture

- **Frontend (`apps/web`):** React + TypeScript + Vite + `@coderline/alphatab` (rendering only).
- **API (`backend/app`):** FastAPI modular monolith (`/api/v1/jobs`, `/result`, `/audio`, `/corrections`, `/tab-corrections`, `/export`, `/capabilities`, `/health/*`).
- **Worker (`backend/worker`):** Async pipeline orchestrating FFmpeg validation/decode, `CanonicalTimebase`, feature extraction, Chord Mode engine, and Adaptive TAB Mode engine.
- **Audio/MIR Engine (`backend/music_engine`):**
  - `audio/`: FFmpeg decode + `CanonicalTimebase`
  - `features/`: HPSS, CQT chroma, bass chroma, onset envelope, RMS
  - `rhythm/` & `structure/`: Tempo/beat/meter/key hypotheses & neutral section segmentation
  - `harmony/`: 3rd/7th-weighted chord templates + bass evidence + soft key prior + Viterbi smoothing
  - `vocal/` & `separation/`: `SingingDetectorAdapter`, `VocalF0Adapter`, `SourceSeparatorAdapter`
  - `melody/`: `InstrumentalMelodyAdapter`, fill selection, ambiguity abstention
  - `guitar/`: Voicing playability/voice-leading & DP/Viterbi fretboard optimizer (`f = p - o[s] - c`)
  - `arrangement/` & `rendering/`: Adaptive timeline merger, strumming recommendations, `alphaTex`/`MusicXML`/`ASCII` exporters
  - `model_registry/` & `evaluation/`: Manifest capability loader & licence/metric auditing
