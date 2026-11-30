# Architecture & Product Decisions Log

Source of truth: [Music_to_Guitar_Antigravity_Build_Plan.md](../Music_to_Guitar_Antigravity_Build_Plan.md) and [Antigravity_Kickoff_Instructions.md](../Antigravity_Kickoff_Instructions.md).

## 1. Locked Product Decisions (D-01 – D-10)

| ID | Decision | Status | Notes |
|---|---|---|---|
| D-01 | Two top-level modes: Chord Mode and TAB Mode | Locked | User-selectable at upload/job creation |
| D-02 | Chord Mode uses normal section-based chord progression sheet (Option A), not lyric alignment | Locked | Lyrics excluded from MVP |
| D-03 | TAB Mode switches between lead vocal melody and prominent instrumental melody based on vocal activity | Locked | Continuous synchronized timeline |
| D-04 | During active lead vocals, background accompaniment is excluded from primary TAB | Locked | Lead vocal overrides overlapping solos |
| D-05 | During instrumental-only passages, primary instrumental tune/riff/hook is transcribed | Locked | Salience/continuity ranking, not loudest blindly |
| D-06 | Important instrumental fills may be included in vocal gaps when confidence is sufficient | Locked | Leave gap empty if no clear fill |
| D-07 | Primary TAB is foreground lead melody, not a full-band or full fingerstyle arrangement | Locked for MVP | Polyphonic fingerstyle deferred |
| D-08 | Lyrics are not required for either mode | Locked | Audio pitch is authoritative |
| D-09 | Core note/chord detection must be audio/model/signal grounded, not LLM-generated | Locked | DSP + specialist MIR models only |
| D-10 | Show uncertainty/alternatives rather than inventing uncertain music | Locked | Missing models report `not_configured` |

## 2. Initial Engineering Assumptions (A-01 – A-12)

| ID | Assumption | Initial Default | Can Change Later? |
|---|---|---|---|
| A-01 | Input method | Local audio file upload only (no URL scraping) | Yes |
| A-02 | File formats | MP3, WAV, FLAC, M4A/AAC, OGG (FFmpeg-supported) | Yes |
| A-03 | Guitar | Six-string acoustic guitar | Yes |
| A-04 | Tuning | Standard E-A-D-G-B-E (MIDI 40, 45, 50, 55, 59, 64) | Yes |
| A-05 | Capo | None by default; recommendations shown separately | Yes |
| A-06 | TAB level | One playable default arrangement | Yes |
| A-07 | Chord vocabulary | Common triads + conservative dim/aug/sus/7th set | Yes |
| A-08 | User accounts | Not required for local prototype | Yes |
| A-09 | Persistence | Persist job/result metadata; local storage behind interface | Yes |
| A-10 | Cloud deployment | Not required for initial local milestone; S3/cloud-ready interfaces | Yes |
| A-11 | Lyrics | No lyric display/alignment in MVP | Yes |
| A-12 | Language | Language-independent pitch extraction; multi-language singing tests | Yes |

## 3. Environment & Architecture Decisions (Phase 0)

- **E-01 (CPU-only local runtime):** Local machine has Python 3.11.15, Node 22.19.0, FFmpeg 8.1.1, Docker 29.7.2, and no NVIDIA GPU (`nvidia-smi` absent). All pipelines default to CPU fallback and report runtime capabilities via `/api/v1/capabilities`.
- **E-02 (Modular monolith + async worker):** FastAPI API + async worker queue + React/TypeScript/Vite frontend. `alphaTab` is a rendering component only, never the canonical data model.
- **E-03 (Immutable canonical timebase):** Original uploaded file and stereo float PCM master are preserved; seconds and original sample positions are authoritative.
