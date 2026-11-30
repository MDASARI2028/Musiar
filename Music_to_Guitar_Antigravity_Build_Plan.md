# Music-to-Acoustic-Guitar Platform
## Master Product, Technical Architecture & Antigravity Build Plan

**Document version:** 1.0  
**Date:** 27 November 2026  
**Purpose:** Self-contained implementation handoff for Antigravity  
**Research foundation:** *Music_to_Guitar_Research_Report(1).docx* (39-page research synthesis supplied in this conversation; research cut-off stated as 27 November 2026).  
**Status:** Build-planning baseline. Decisions explicitly marked “locked” are product requirements; “assumption” items are defaults to use unless implementation evidence shows they are unsuitable.

---

# 0. Instructions to Antigravity — Read This First

You are the primary software engineering agent responsible for implementing this product. Treat this document as the source of truth for the initial build. The product is an audio-to-acoustic-guitar platform with two user-selectable output modes: **Chord Mode** and **Adaptive Lead-Melody TAB Mode**.

Do not reduce the task to a generic audio-to-MIDI converter, a static UI mock-up, or an LLM-generated guess. The core musical output must be grounded in audio analysis, specialist models, deterministic music processing, and guitar-specific constraints.

## Non-negotiable implementation rules

1. **Inspect the existing workspace first.** Identify existing code, languages, package managers, environment, available GPU/CPU, and current conventions. Do not overwrite an existing project blindly. If the workspace is empty, create the proposed structure below.
2. **Implement in vertical slices.** First make upload → job → actual audio decode → first real analysis → displayed result work end-to-end. Do not scaffold dozens of empty services before one complete slice works.
3. **No fake results in production paths.** Mock data may be used only for isolated UI development and must be visibly labelled as demo data. If a model/checkpoint is unavailable, report `not_configured` or a clear capability limitation; never fabricate chords or notes and present them as detected results.
4. **Keep model integrations replaceable.** Create adapters/interfaces so one model can be replaced without rewriting the product. Pin versions and record model/checkpoint hashes and licence details.
5. **Preserve audio timing.** Retain original audio and canonical time coordinates. Every resampled or separated signal must map back to the original timeline.
6. **Separate source evidence from the generated guitar arrangement.** A detected vocal pitch is not itself a guitar TAB position. Store detected musical events separately from the selected guitar arrangement.
7. **Confidence and abstention are features.** Preserve alternatives and uncertainty. If evidence is insufficient, mark a passage uncertain or omit it instead of confidently inventing notes/chords.
8. **Run tests and report them.** Do not claim completion without running tests, lint/type checks where configured, and a real audio smoke test. Clearly identify untested model paths.
9. **Do not download arbitrary music or model weights.** Use rights-cleared audio fixtures and approved model checkpoints. Code, model weights and datasets each require their own licence review.
10. **Keep documentation current.** Maintain `README.md`, `.env.example`, setup instructions, architecture decisions, model manifest, known limitations and phase status.
11. **Do not require credentials for local MVP operation.** All core local processing should run without external SaaS APIs wherever practical. If a third-party model requires an access token or licence acceptance, make this an optional, documented configuration.
12. **Do not train a new neural model as the first step.** First reproduce and benchmark existing approaches. Custom training is a later decision supported by data and evaluation evidence.

## First actions

- Inspect the repository and report the discovered environment.
- Convert this plan into an implementation checklist in `docs/BUILD_CHECKLIST.md`.
- Create `docs/DECISIONS.md` and record locked decisions and assumptions.
- Set up the application skeleton and test harness.
- Implement Phase 0 and the first Chord Mode vertical slice before expanding to complex TAB transcription.

---

# 1. Product Overview

## 1.1 Product vision

Build a tool where a user uploads a song/audio recording, chooses the desired guitar output, and receives a useful, confidence-aware acoustic-guitar representation of the song.

**Core promise:** Understand the important musical content of a recording and translate it into either a section-based chord progression sheet or a playable, section-by-section guitar melody TAB.

The product must prioritize musical correctness and playability over producing a visually complete but unreliable sheet.

## 1.2 Two output modes

### Mode A — Chord Mode

Generate a complete, section-organized chord progression sheet for the song.

**Locked format decision: Option A — normal chord progression sheet.** The default output is not lyric-aligned. Lyrics are not required and lyric transcription/alignment is outside the MVP.

Expected output:
- Song duration and analysis summary.
- Key / tonal-centre hypotheses (with confidence if ambiguous).
- Tempo and time-signature hypotheses.
- Guitar tuning and recommended capo (clearly labelled as recommendations, not necessarily detected source settings).
- Section labels where supported: Intro, Verse, Chorus, Bridge, Instrumental, Outro. If labels are uncertain, use neutral labels such as Section 1, Section 2, etc.
- Chord sequence in song order, aligned to timestamps and/or bars/beats.
- Chord root and quality; supported extensions; bass note/inversion only when evidence supports it.
- Guitar chord diagrams/shapes for standard acoustic guitar.
- Suggested strumming or fingerpicking pattern, labelled as a recommendation rather than a transcription of the original guitarist.
- Confidence and alternative chord candidates for ambiguous events.
- Ability to edit a chord in the UI (after the basic result flow works).

Example display (illustrative only):

```text
INTRO
| G | D | Em | C |

VERSE
| G | D | Em | C |

CHORUS
| C | D | G | G |
```

Chord changes do not have to occur only at bar lines. Preserve real event timestamps and support offbeat changes.

### Mode B — Adaptive Lead-Melody TAB Mode

This mode follows the foreground musical tune of the song and switches transcription targets according to whether a lead vocal is actively singing.

**Locked product behaviour:**

- During a lead-vocal/sung section: generate guitar TAB for the actual sung melody. Do not include the background instrumental accompaniment in the primary TAB.
- During an instrumental-only section: generate TAB for the prominent/main instrumental melody, riff, hook or solo.
- During short vocal pauses: include a clearly audible, important instrumental fill when it can be identified confidently. Do not fill every gap with arbitrary notes.
- When a lead vocal returns: switch back to the vocal melody.
- Harmonized/backing vocals: prioritize the dominant lead vocal melody. Secondary vocal harmonies are not part of the primary TAB in the MVP.
- Humming or other clearly pitched vocalization: treat as a vocal melody if detected reliably; lyrics are not needed.
- Spoken voice/rap: do not force ordinary speech into pitched notes. If there is a clearly pitched/rap melody, retain only the measurable pitched material and mark uncertain sections.
- If an instrumental solo overlaps with a lead vocal, follow the lead vocal for the primary TAB, in accordance with the product rule. The instrumental solo remains excluded from the primary TAB during that vocal interval.
- Background music is still analysed as supporting evidence, but it is not rendered as the main TAB during lead-vocal sections.

The output is one continuous, synchronized TAB sheet with segment labels such as `Vocal melody`, `Instrumental lead`, and `Instrumental fill`.

**Important scope boundary:** MVP TAB is a foreground/lead-melody arrangement, not a complete polyphonic fingerstyle cover containing every bass and harmony note. A fuller melody+bass+chord fingerstyle arrangement can be a later premium/advanced mode after note extraction and one-guitar scheduling are validated.

The system must not require lyrics. Optional lyric text alignment can be added later, but audio pitch is authoritative.

## 1.3 What the product is not

- It is not a promise to recover the exact original guitarist's string, fret, fingering, capo, or technique from a stereo master.
- It is not a complete transcription of every instrument in the full mix.
- It is not simply a key detector that guesses common diatonic chords.
- It is not an LLM listening to a song and inventing notes.
- It is not an automatic guarantee that every dense commercial recording can be transcribed perfectly.

The correct target is a playable guitar interpretation of the foreground musical content, constrained by evidence recovered from the audio.

---

# 2. Product Decisions and Assumptions

## 2.1 Locked decisions

| ID | Decision | Status |
|---|---|---|
| D-01 | Two top-level modes: Chord Mode and TAB Mode | Locked |
| D-02 | Chord Mode uses a normal section-based chord progression sheet (Option A), not lyric alignment | Locked |
| D-03 | TAB Mode switches between lead vocal melody and prominent instrumental melody based on vocal activity | Locked |
| D-04 | During active lead vocals, background accompaniment is excluded from the primary TAB | Locked |
| D-05 | During instrumental-only passages, primary instrumental tune/riff/hook is transcribed | Locked |
| D-06 | Important instrumental fills may be included in vocal gaps when confidence is sufficient | Locked |
| D-07 | Primary TAB is foreground lead melody, not a full-band or full fingerstyle arrangement | Locked for MVP |
| D-08 | Lyrics are not required for either mode | Locked |
| D-09 | Core note/chord detection must be audio/model/signal grounded, not LLM-generated | Locked |
| D-10 | Show uncertainty/alternatives rather than inventing uncertain music | Locked |

## 2.2 Assumptions to use for the first build

| ID | Assumption | Initial default | Can change later? |
|---|---|---|---|
| A-01 | Input method | Local audio file upload only | Yes |
| A-02 | File formats | MP3, WAV, FLAC, M4A/AAC, OGG where FFmpeg supports them | Yes |
| A-03 | Guitar | Six-string acoustic guitar | Yes |
| A-04 | Tuning | Standard E-A-D-G-B-E | Yes |
| A-05 | Capo | None by default; recommendations shown separately | Yes |
| A-06 | TAB level | One useful, playable default arrangement; difficulty presets later | Yes |
| A-07 | Chord vocabulary | Begin with common major/minor and a conservative set of diminished, augmented, sus and seventh qualities; expand only after testing | Yes |
| A-08 | User accounts | Not required for local prototype | Yes |
| A-09 | Persistence | Persist job/result metadata; use local development storage behind an abstraction | Yes |
| A-10 | Cloud deployment | Not required for first local milestone; design interfaces so later deployment is possible | Yes |
| A-11 | Lyrics | No lyric display/alignment in MVP | Yes |
| A-12 | Language | Language-independent pitch extraction is a core goal; vocal detector must be tested across languages and genres | Yes |

## 2.3 Product questions deliberately deferred

Do not block initial engineering on these items:
- User accounts, billing and subscription tiers.
- YouTube/Spotify/streaming URL ingestion. Do not scrape or download from services in MVP; use uploaded files only.
- Lyric transcription and chord-above-lyrics alignment.
- Lead/backing-vocal separation and secondary harmony TAB.
- Full acoustic fingerstyle arrangement with simultaneous melody, bass and harmony.
- Alternate tunings beyond the data model and standard-tuning support.
- Mobile app and real-time microphone input.
- Community sharing or public song library.

---

# 3. Core User Journeys

## 3.1 Shared upload journey

1. User opens the application.
2. User uploads an audio file.
3. Frontend validates file type and size before submission.
4. Backend validates the file using metadata and safe decoding checks.
5. User selects `Chord Mode` or `TAB Mode`.
6. User may optionally choose tuning/capo preference; use standard tuning/no capo defaults initially.
7. Backend creates an asynchronous analysis job.
8. UI shows progress stages: Uploading, Validating, Decoding, Analysing, Transcribing, Arranging, Rendering, Complete/Failed.
9. When complete, show the requested mode's result.
10. User can play the original audio and follow the result with a synchronized cursor where timing data is available.

## 3.2 Chord Mode journey

1. Upload song and select Chord Mode.
2. Shared analysis computes audio features, tempo/beat, key hypotheses and song sections.
3. Chord engine estimates chord events across the complete song, including vocal and instrumental portions.
4. Bass evidence and harmonic context refine root/inversion candidates.
5. Chord sequence decoder smooths noisy frame-level labels while preserving genuine changes.
6. Chord voicing service selects playable acoustic shapes.
7. Result displays sections and ordered chord progression, with diagrams, timestamps/bar positions, confidence and alternatives.
8. User can edit an uncertain chord; correction is saved as user data, and is not silently used for training.

## 3.3 TAB Mode journey

1. Upload song and select TAB Mode.
2. Shared analysis estimates timing, sections, features and optional separated stems.
3. Singing/vocal-activity detector creates a time-aligned vocal-activity probability timeline.
4. Timeline is segmented into vocal-led, instrumental-led and uncertain intervals using smoothing/hysteresis.
5. Vocal-led intervals are sent to vocal melody extraction. Instrumental-led intervals are sent to predominant-instrumental-melody extraction.
6. Short gaps are inspected for prominent instrumental fills.
7. Candidate events are reconciled with original-mix and stem evidence.
8. Events are converted to guitar string/fret positions and optimized for continuity/playability.
9. Vocal and instrumental intervals are merged into one ordered TAB timeline.
10. Result is rendered as synchronized tablature with segment labels, tuning/capo and uncertainty markers.

---

# 4. Recommended Technical Architecture

## 4.1 Architecture principles

- One shared analysis foundation, two specialized output engines.
- Modular monolith first; split into independently deployed services only when load or dependency isolation requires it.
- Python for audio/MIR/model processing.
- React + TypeScript for product UI.
- Background workers for long-running analysis.
- A custom internal symbolic event representation is the source of truth.
- `alphaTab` is a rendering component, not the canonical data model.
- Source separation is an optional evidence branch, not a required source of truth.
- Do not run every expensive model on every song. Use staged processing and confidence-triggered re-analysis.

## 4.2 High-level system

```text
Browser UI (React + TypeScript)
    |
    | upload audio, choose mode, poll job, display result
    v
FastAPI application
    |-- validate request and file
    |-- persist job metadata
    |-- enqueue job
    v
Redis-backed worker queue (Celery or equivalent)
    |
    v
Audio analysis worker
    |-- FFmpeg decode / inspect / immutable timebase
    |-- feature extraction: STFT, CQT/HCQT, chroma, onset, RMS
    |-- whole-mix analysis: beat, tempo, key, section candidates
    |-- optional source separation branch
    |-- candidate event/evidence store
    |       |-- Chord Mode decoder -> chord voicing/arrangement
    |       |-- TAB vocal/instrumental router -> melody transcription
    |                                -> guitar fretboard optimizer
    |-- confidence/validation
    |-- symbolic score and export artifacts
    v
PostgreSQL metadata + object/file storage
    |
    v
Frontend results: chord sheet or synchronized TAB via alphaTab
```

## 4.3 Suggested stack

| Layer | Recommended choice | Role / notes |
|---|---|---|
| Frontend | React + TypeScript + Vite | Responsive upload and result application; avoid unnecessary SSR initially |
| UI styling | Tailwind CSS or existing project styling system | Use one consistent system; do not spend early effort on complex design systems |
| Guitar notation | alphaTab | Render interactive guitar TAB/score; keep canonical events separate |
| API | Python FastAPI | Upload, job creation, progress, result endpoints |
| Audio decode | FFmpeg + soundfile/torchaudio as needed | Format support, decode, metadata, resampling |
| DSP/MIR | librosa + NumPy/SciPy | STFT/CQT/chroma/onset/pYIN baselines and features |
| ML runtime | PyTorch | Specialist model inference |
| Queue | Redis + Celery (or RQ if a materially simpler fit) | Asynchronous jobs; choose one, do not add both |
| Database | PostgreSQL for production-oriented setup; SQLite acceptable only for initial local spike if it materially speeds setup | Jobs, settings, metadata, corrections |
| File storage | Local persistent volume behind storage interface; S3-compatible implementation later | Original audio, derived stems, temporary artifacts |
| Symbolic data | Custom versioned JSON schema; Mido/Partitura for MIDI/score interchange | Source-of-truth event representation and exports |
| Evaluation | mir_eval + custom chord/TAB/playability metrics | Standard note metrics plus guitar-specific tests |
| Containers | Docker Compose for local dependencies | Repeatable setup; optional CUDA profile |

## 4.4 Deployment approach

**Development:** Docker Compose for frontend, API, worker, Redis and database. Model inference should support CPU fallback where feasible and CUDA when available.

**Production-ready design later:** separate CPU API workers from GPU inference workers, object storage for large audio artifacts, persistent relational metadata, worker autoscaling and monitoring.

Do not require a cloud provider, GPU instance, paid model API or credentials to run the initial local prototype.

---

# 5. Shared Audio Analysis Pipeline

## 5.1 Ingestion and canonical timeline

Responsibilities:
- Accept supported audio upload formats.
- Inspect codec, duration, sample rate, channels, clipping and file size.
- Decode to floating-point PCM.
- Preserve the original file and stereo signal.
- Create mono/model-specific resampled copies only when a model requires them.
- Keep a canonical mapping between original sample positions, seconds and all derived signals.
- Never repeatedly resample the canonical master.
- Store processing metadata and errors.

Do not aggressively denoise, gate or compress by default; these operations can alter transients and harmonic evidence. Keep any processed copy separate and traceable.

## 5.2 Feature extraction

Use multiple time-frequency views:
- STFT: general spectral evidence and transient/onset timing.
- CQT/HCQT: semitone-aligned pitch and harmonic evidence.
- Chroma/HPCP: harmonic and chord evidence.
- Onset strength/spectral flux: note and chord-boundary evidence.
- RMS/loudness: activity and dynamics support.
- Optional HPSS: harmonic/percussive separation; do not confuse it with instrument source separation.

Features must carry time coordinates and configuration metadata.

## 5.3 Global analysis

Candidate tasks:
- Tempo hypotheses (including half-time/double-time alternatives).
- Beat and downbeat tracking.
- Meter/time-signature hypotheses; do not assume 4/4.
- Global/local tuning estimates.
- Key/tonal-centre hypotheses as soft priors, never as hard chord constraints.
- Song-section boundary proposals and repetition matching.

Preferred beat candidate from the research report: Beat This!, benchmarked against librosa baselines. MSAF can provide a structure/repetition baseline. Validate on target genres before treating either as authoritative.

## 5.4 Optional source separation

Treat the original mix as the reference. Source separation adds candidate views, not ground truth.

Initial experiment candidates from the supplied research report:
- HTDemucs four-stem baseline.
- Selected RoFormer-family model(s) only after checkpoint licence and hash review.
- Vocal and bass candidate stems as supporting evidence.
- Guitar stem only as an experimental input; Demucs six-stem guitar output has known limitations in the report.

For every separated stem record model, version, checkpoint hash, settings, source file and licence approval. Compare note/chord evidence from original mix and stem. If only a poor-quality stem supports a note, confidence must be reduced.

Source separation can be disabled for a first local MVP and added behind a feature flag after an experiment proves value.

---

# 6. Chord Mode — Technical Specification

## 6.1 MVP output

- Key/tonal-centre hypothesis.
- Tempo and meter hypotheses.
- Section sequence.
- Ordered chord progression with timestamps and/or beat/bar positions.
- Root, quality and supported extension; bass note/inversion where reliable.
- Guitar chord shape/diagram.
- Suggested strumming pattern (clearly labelled as generated recommendation).
- Confidence and top alternatives.
- No lyric alignment in MVP.

## 6.2 Chord analysis pipeline

1. Compute chroma/CQT/HCQT or HPCP on original mix.
2. Compute bass/low-register pitch candidates separately where possible.
3. Generate candidate chord labels with conservative templates and/or a validated chord model.
4. Weight chord-defining tones (especially thirds and sevenths) appropriately; do not let a loud bass note alone determine the chord.
5. Use temporal sequence decoding (HMM/Viterbi/CRF or a suitable learned sequence model) to reduce flicker.
6. Generate chord-boundary candidates from harmonic changes and note onsets; use beats as priors, not a rule that every change occurs on a bar.
7. Refine boundaries with local harmonic and bass evidence.
8. Preserve top alternatives for ambiguous pitch-class sets or inversions.
9. Apply key/tonal context as a soft prior only. Non-diatonic chords must remain possible.

## 6.3 Chord vocabulary and normalization

Create a canonical chord structure with independent fields:
- `root_pc` (0–11)
- `quality` (maj/min/dim/aug/sus2/sus4/7/maj7/min7/etc.)
- `extensions` / `alterations`
- `bass_pitch` or `bass_pc`
- `inversion`
- display label
- confidence and alternatives

Start with common triads and a limited seventh/suspended vocabulary. Add more complex labels only after data and model performance support them. Do not overstate extensions if evidence only supports a simpler chord.

## 6.4 Candidate technologies

- Chordino: useful interpretable baseline, but GPL licensing and older/simple algorithm make it a benchmark candidate rather than a default closed-source commercial dependency.
- Essentia ChordsDetection: experimental major/minor triad baseline; AGPL/commercial licensing must be resolved.
- BTC: context-aware research candidate; code, weights and dataset licences must each be verified.
- ChordFormer / SLASH / MuQ-BTC: benchmark candidates; reproduce on our own held-out set and compare identical metrics before selection.
- Custom chroma/template + temporal decoder: transparent MVP baseline and fallback.

Do not hard-code a model winner based only on one benchmark or genre.

## 6.5 Guitar voicing generation

For each chord event:
- Enumerate playable six-string shapes under selected tuning/capo.
- Preserve the chord-defining notes; allow common omissions where appropriate.
- Consider bass/inversion and salient top melody note if available.
- Reject impossible finger counts, excessive stretches and conflicting notes.
- Score voice leading from preceding/following shapes.
- Offer a recommended shape plus alternatives (e.g. easiest / closer voicing) when supported.

A chord symbol is not a unique guitar shape. Voicing must be a separate step.

## 6.6 Strumming recommendation

For MVP, generate a suggested pattern using tempo, meter, onset/accent profile and chord rhythm. Label it as an arrangement recommendation. Do not claim that the exact original guitar strumming direction has been inferred from a full mixed recording unless an isolated guitar source provides adequate evidence.

---

# 7. TAB Mode — Adaptive Vocal/Instrumental Melody Pipeline

This is the key differentiating feature and should be implemented as its own subsystem.

## 7.1 Required routing logic

Create a time-aligned `vocal_activity_timeline` with probabilities and uncertainty. The timeline should distinguish at least:
- `singing_lead` — lead singing/pitched vocal is present.
- `instrumental` — no lead singing; music is instrumental.
- `spoken_or_rap` — speech/rap-like voice; do not automatically treat as pitched melody.
- `uncertain` — evidence is ambiguous or sources overlap.

MVP may initially collapse this to `vocal_led`, `instrumental_led`, `uncertain`, but preserve the richer schema for future use.

**Routing rule:**

```text
if lead singing is confidently active:
    transcribe the lead vocal melody
    exclude background instrumental accompaniment from primary TAB
else if instrumental music is confidently active:
    estimate the predominant/main instrumental melody or hook
    include a short instrumental fill only when salient and confident
else:
    mark the interval uncertain / no reliable lead melody
```

When a lead vocal is active, it takes priority over an overlapping instrumental solo for the primary TAB, matching the product decision. The BGM remains available as context but does not enter the primary note sequence.

## 7.2 Singing detection is a separate technical requirement

The research report discussed vocal pitch extraction, but the product behaviour also needs reliable singing-vs-instrumental segmentation. Do not use ordinary speech VAD as if it were a singing detector.

Candidates to evaluate:
- SMAD CRNN (`duclvQ/smad`) is a newly identified singing/speech/music classifier. Its model card reports four classes: spoken voice over noise, spoken voice over music, sung voice over music, and no voice; it processes 4-second clips and declares an MIT licence. The model card reports its own synthetic test split results; those figures are not evidence of equivalent performance on our real-song domain. Benchmark it against our own annotated clips before adoption.
- inaVAMOS can segment speech, music, speech+music and other; it is useful as a supplementary speech/music timeline, but is not itself a dedicated singing melody detector.
- inaSpeechSegmenter explicitly notes that singing is tagged as music in its segmentation output; therefore do not use it alone to distinguish singing from instrumental music.
- RMVPE voicing/F0 evidence and an optional vocal stem can corroborate singing activity, but pitch evidence alone can miss breathy or unvoiced syllables.

Use overlapping windows and temporal smoothing/hysteresis to avoid rapid switching at individual syllables. Tune thresholds and minimum durations from annotated validation data; make thresholds configurable rather than baking in arbitrary universal values.

**Important:** a 4-second classifier window can be too coarse for precise phrase boundaries. Use overlapping windows, frame-level refinement from vocal-stem energy/voicing/onsets, and preserve uncertain transition ranges.

## 7.3 Vocal melody extraction

Preferred experiment from the research report:
- Run RMVPE directly on the original polyphonic mix.
- Run vocal separation as a parallel evidence path, then run RMVPE and/or CREPE/pYIN on the candidate vocal stem.
- Compare pitch contours, voiced masks, octave candidates, temporal continuity and source quality.

Do not make separator-first the only route. Separator artifacts can erase or distort notes.

Process:
1. Detect vocal-led segment and boundary confidence.
2. Estimate continuous F0 and voicing.
3. Preserve pitch curves before semitone quantization to retain slides/vibrato/expressive movement.
4. Identify stable note events and onsets/offsets.
5. Handle unvoiced consonants without forcing pitch through them.
6. Detect melisma (multiple notes on one syllable) and sustained notes across multiple syllables as ordinary musical cases.
7. For overlapping vocals, prioritize the lead voice if evidence supports it; otherwise retain uncertainty.
8. Convert note events to guitar-range pitches/positions. If the vocal note lies outside a practical guitar range, consider octave placement only as an explicit arrangement choice, never as a silent pitch correction.

Lyrics are not necessary for this stage.

## 7.4 Instrumental melody extraction

This is harder than detecting that vocals are absent. “Main instrumental tune” can be ambiguous: piano, guitar, synth, strings or bass may each be perceived as the foreground melody.

Candidate approaches:
- MELODIA (predominant melody extraction) as a research baseline. The official project describes it as estimating the predominant melody pitch and voicing in polyphonic music. The official page currently states the plug-in is free for non-commercial use only; therefore it must not be bundled into a commercial product without separate permission.
- MT3 as a full-mix multi-instrument note-event research baseline.
- Basic Pitch on a credible isolated instrument/stem; the project's stated guidance is that it works best one instrument at a time.
- Source separation as optional evidence, never as unquestioned truth.
- Custom role/salience ranking over candidate pitch tracks.

Proposed selection signals for the main instrumental line:
- melodic continuity and phrase shape;
- foreground prominence/salience;
- repetition of a recognizable hook;
- register and instrument-source evidence;
- clear note onsets and sustained tonal evidence;
- relationship to section structure and gaps between vocal phrases.

Do not choose the loudest line blindly. A loud bass or chord strum is not necessarily the main melody.

If two plausible instrumental melodies are equally prominent, the system should lower confidence and, in a later iteration, let the user choose the desired line. For MVP, select only when evidence passes validation; otherwise mark the section as uncertain rather than inventing a line.

## 7.5 Instrumental fills during vocal pauses

During a short gap between vocal phrases:
- analyse candidate instrumental notes in the pause;
- identify whether a distinct melodic fill/response exists;
- include it only if it forms a coherent, salient phrase and is not simply accompaniment noise;
- keep the event's source and confidence;
- if no reliable fill exists, leave the gap empty rather than forcing continuity.

This fill-detection logic requires its own annotated test cases.

## 7.6 Interval merging and continuity

After vocal and instrumental paths are transcribed:
- map all events to the original audio timeline;
- resolve overlap at vocal/instrumental boundaries;
- avoid duplicate notes across boundary windows;
- preserve phrase rests and note durations;
- use a short configurable overlap/transition policy to prevent hard cuts from creating false repeated notes;
- label the segment source (`vocal_melody`, `instrumental_lead`, `instrumental_fill`, `uncertain`);
- merge into one chronological TAB event sequence.

## 7.7 TabCNN and guitar-specific transcription

TabCNN is relevant when the input is an actual isolated guitar performance and can provide string/fret evidence beyond pitch. Its reported evaluation domain is solo acoustic GuitarSet recordings; do not assume this model directly solves full mixed-song foreground melody selection. Use it as a research candidate and inspect its code, dependency age and licence before integration.

---

# 8. Guitar Fretboard Mapping and TAB Generation

## 8.1 Standard tuning representation

Standard six-string guitar tuning, low to high:
- E2 (MIDI 40)
- A2 (MIDI 45)
- D3 (MIDI 50)
- G3 (MIDI 55)
- B3 (MIDI 59)
- E4 (MIDI 64)

For pitch `p`, open-string MIDI pitch `o[s]`, capo fret `c` and fret relative to capo `f`:

```text
f = p - o[s] - c
```

Candidate is valid when fret is an integer within the configured physical range, string is available, and tuning/capo metadata is consistent.

Enumerate all valid positions. Never choose the lowest fret by default.

## 8.2 Fretboard optimization

For monophonic melody, create candidate positions for each note and optimize the sequence. Cost terms should include:
- hand-position movement;
- fret jumps and stretch;
- string changes;
- note continuity and legato feasibility;
- open-string suitability;
- melodic register and tone;
- phrase consistency;
- awkward position changes;
- any source-specific string/fret evidence when available.

Use dynamic programming/Viterbi for manageable state spaces; use beam search if candidate combinations grow. Keep hard constraints (correct sounding pitch, playable range, one pitch per string at a simultaneous instant) separate from soft ergonomic preferences.

Do not optimize fret number alone.

## 8.3 TAB event format

Each generated arrangement note should include:
- pitch (MIDI/cents and displayed note name);
- onset and offset seconds;
- beat/bar/subdivision coordinates if available;
- string number;
- fret relative to capo;
- absolute fret;
- optional left-hand finger assignment;
- technique suggestion and confidence;
- segment role/source;
- evidence provenance;
- alternatives and uncertainty reason.

Do not claim a slide, bend, hammer-on or pull-off as fact unless isolated-guitar evidence supports it. Otherwise show a conservative optional articulation suggestion.

## 8.4 Renderer and export

- Canonical truth: custom versioned JSON event/arrangement schema.
- alphaTab: primary web rendering and playback layer.
- MIDI: playback/interoperability; not sufficient to preserve all guitar string/fret information.
- MusicXML / Guitar Pro-compatible format: export after confirming supported technical annotations and round-trip behaviour.
- ASCII TAB: secondary text export only; include rhythm counts/metadata because plain ASCII TAB alone does not reliably communicate all rhythmic detail.

---

# 9. Internal Data Contracts

Create typed Pydantic models (backend) and matching TypeScript types (frontend). Version the schema.

## 9.1 Job object

```json
{
  "job_id": "uuid",
  "status": "queued",
  "phase": "upload_validation",
  "progress": 0,
  "mode": "chords",
  "created_at": "ISO-8601",
  "updated_at": "ISO-8601",
  "error": null
}
```

Suggested statuses: `queued`, `validating`, `decoding`, `analysing`, `separating`, `transcribing`, `arranging`, `rendering`, `completed`, `failed`, `cancelled`.

## 9.2 Analysis metadata

```json
{
  "schema_version": "1.0",
  "asset": {
    "duration_s": 0.0,
    "original_sample_rate": 44100,
    "channels": 2,
    "codec": "..."
  },
  "timeline": {
    "primary_unit": "seconds",
    "beats_s": [],
    "downbeats_s": [],
    "tempo_hypotheses": [],
    "meter_hypotheses": [],
    "key_hypotheses": [],
    "sections": []
  }
}
```

Seconds and sample positions are authoritative. Beat/bar positions are additional coordinates, not replacements.

## 9.3 Chord event

```json
{
  "id": "chord-001",
  "start_s": 1.25,
  "end_s": 3.10,
  "start_beat": 2.0,
  "end_beat": 4.0,
  "root_pc": 7,
  "quality": "maj",
  "extensions": [],
  "bass_midi": 43,
  "inversion": 0,
  "display_name": "G",
  "confidence": 0.82,
  "alternatives": [],
  "provenance": []
}
```

## 9.4 Source note event and TAB arrangement event

```json
{
  "id": "note-001",
  "onset_s": 5.1,
  "offset_s": 5.6,
  "onset_beat": 8.0,
  "offset_beat": 8.5,
  "pitch_midi": 69.0,
  "pitch_curve": [],
  "source": "lead_vocal",
  "role": "melody",
  "segment_type": "vocal_led",
  "confidence": 0.91,
  "alternatives": [],
  "provenance": []
}
```

Arrangement events must be stored separately:

```json
{
  "source_note_id": "note-001",
  "pitch_midi": 69,
  "string": 1,
  "fret_relative_to_capo": 5,
  "absolute_fret": 5,
  "left_hand_finger": 1,
  "onset_s": 5.1,
  "offset_s": 5.6,
  "role": "vocal_melody_arrangement",
  "technique": null,
  "confidence": 0.88
}
```

The actual schema should be stricter and validated. The examples above are illustrative contracts, not final implementation code.

## 9.5 Provenance requirements

Every model-derived prediction should record:
- model name and version;
- checkpoint/model hash;
- library version;
- inference configuration;
- input source (original mix, vocal stem, bass stem, etc.);
- sample-rate/timebase mapping;
- raw confidence and calibrated confidence where available;
- candidate alternatives;
- licence approval/status.

---

# 10. API Contract

Use versioned REST endpoints initially.

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/v1/jobs` | POST | Upload audio, choose mode/options, create analysis job |
| `/api/v1/jobs/{job_id}` | GET | Job status, phase and progress |
| `/api/v1/jobs/{job_id}/result` | GET | Final structured result when complete |
| `/api/v1/jobs/{job_id}/audio` | GET | Authorized audio playback/streaming for result synchronization |
| `/api/v1/jobs/{job_id}/corrections` | PATCH/POST | Save user chord/note corrections (after core vertical slice) |
| `/api/v1/capabilities` | GET | Return available modes, model readiness and supported formats |
| `/health/live` | GET | API liveness |
| `/health/ready` | GET | DB/queue/worker readiness |

`POST /api/v1/jobs` should accept `mode=chords|tab` plus optional tuning/capo/preferences. Return a `job_id` immediately. Do not run heavy inference synchronously in the HTTP request.

The result response should include the selected mode, analysis metadata, relevant chord or TAB events, rendered/export artifact references, confidence/alternatives, and any limitations encountered.

---

# 11. Repository Structure

If no existing repository structure dictates otherwise, create a simple monorepo:

```text
music-to-guitar/
  apps/
    web/                         # React + TypeScript UI
  backend/
    app/
      api/                       # FastAPI routers and request schemas
      core/                      # settings, logging, errors, security helpers
      jobs/                      # job creation/status/queue orchestration
      storage/                   # local/S3-compatible storage interfaces
      database/                  # models, migrations, repositories
    worker/
      tasks/                     # asynchronous analysis tasks
    music_engine/
      audio/                     # decode, validation, timebase mapping
      features/                  # STFT, CQT, chroma, onset, RMS
      separation/                # source separation adapters
      rhythm/                    # beat/downbeat/meter
      structure/                 # sections and repetition
      vocal/                     # singing activity and vocal F0
      melody/                    # predominant instrumental melody and AMT
      harmony/                   # chord candidates and sequence decoder
      guitar/                    # voicing, fretboard, fingering, playability
      arrangement/               # mode-specific arrangement assembly
      rendering/                 # alphaTab/score export preparation
      evaluation/                # metrics and benchmark tools
      schemas/                   # versioned Pydantic/internal event models
      model_registry/            # model manifests and licensing metadata
  models/
    manifest.yaml                # approved models, hashes, licences and status
  data/
    fixtures/                    # only rights-cleared test audio
    annotations/                 # ground-truth test annotations
  docs/
    BUILD_CHECKLIST.md
    DECISIONS.md
    ARCHITECTURE.md
    MODEL_EVALUATION.md
    DATA_AND_LICENSING.md
    API_CONTRACT.md
  scripts/
    benchmark_models.py
    verify_audio_pipeline.py
  tests/
    unit/
    integration/
    e2e/
  docker-compose.yml
  .env.example
  README.md
```

Keep the first implementation modular but not over-engineered. Do not create a separate microservice for every Python module. Separate worker runtime from API where it provides practical dependency and execution isolation.

---

# 12. Model/Library Integration Rules

## 12.1 Initial integration shortlist

| Component | Candidate | Initial role | Adoption rule |
|---|---|---|---|
| Decode | FFmpeg | Audio decode/metadata | Use a compliant build; document configuration |
| Features | librosa, NumPy, SciPy | STFT/CQT/chroma/onsets/pYIN baselines | Integrate |
| ML | PyTorch | Specialist models | Integrate, pin versions |
| Separation | Demucs baseline | Optional stem evidence | Benchmark and verify checkpoint rights |
| Vocal F0 | RMVPE | Vocal melody from mix/stem | Benchmark; verify selected checkpoint/fork licence |
| Monophonic F0 | CREPE / pYIN | Corroboration | Secondary evidence, not polyphonic decoder |
| AMT | Basic Pitch | Individual credible stems | Useful per source; not sole whole-song transcriber |
| AMT | MT3 | Full-mix research baseline | Benchmark; checkpoint/runtime/reproducibility check |
| Guitar tab | TabCNN | Isolated-guitar string/fret research | Evaluate domain gap and old dependencies |
| Beat | Beat This! | Beat/downbeat candidate | Benchmark and pin model/version |
| Chords | Custom chroma/template baseline; BTC/ChordFormer/SLASH/MuQ-BTC comparisons | Chord event generation | Select based on private held-out performance and licence |
| Structure | MSAF / candidate section models | Section/repetition baseline | Optional; use neutral section labels if uncertain |
| Music theory | music21 | Musical transformations/score utilities | Integrate selectively |
| MIDI/score | Mido / Partitura | Event and score interchange | Integrate |
| Renderer | alphaTab | Browser TAB rendering | Integrate; verify desired export round trips |
| Metrics | mir_eval + custom metrics | Note/chord and guitar-specific evaluation | Integrate and extend |

## 12.2 Model manifest

Every model used must have a record similar to:

```yaml
- id: model_identifier
  purpose: vocal_activity | vocal_f0 | chord_estimation | source_separation
  repository: https://...
  version_or_commit: pinned-value
  checkpoint_filename: ...
  checkpoint_sha256: ...
  code_license: ...
  weights_license: ...
  training_data_rights: verified | restricted | unknown
  commercial_use: approved | blocked | legal_review_required
  runtime: pytorch | onnx | other
  input_sample_rate: ...
  status: candidate | benchmarked | approved | deprecated
```

Unknown or unreviewed weights must not enter the production allow-list.

## 12.3 No model should be treated as a complete product

No single listed package solves full-mix source attribution, note transcription, harmony, chord naming, rhythm, section structure, one-guitar role selection, playable fingering and final notation together. The product-specific value is in event reconciliation, uncertainty, guitar-aware arrangement and evaluation.

---

# 13. Evaluation and Accuracy Plan

## 13.1 Pilot evaluation collection

Start by creating a small, carefully annotated, rights-cleared pilot collection (approximately 30–50 varied recordings as an initial engineering target, not a benchmark claim). Expand it as testing matures.

Include:
- solo acoustic guitar;
- solo electric guitar clean/distorted;
- vocal + guitar;
- vocal + piano;
- complete pop/rock mixes;
- instrumental guitar riffs/solos;
- fingerstyle excerpts;
- dense instrumental arrangements;
- harmonized/backing vocals;
- spoken/rap sections;
- humming;
- short vocal pauses with instrumental fills;
- changing tempo, swing, rubato and non-4/4 examples;
- different languages and vocal ranges.

Split by song, performer and recording session, not random audio chunks. Repeated sections from one song must not leak between train/validation/test.

## 13.2 Ground truth

Where possible, collect stems, MIDI/score and actual guitar TAB. For controlled performances, record isolated audio and the actual played string/fret/finger information. Have an experienced guitarist verify annotations. For an arrangement, permit multiple musically valid guitar solutions and use blinded guitarist assessment rather than treating a single fingering as uniquely correct.

Review licensing for each asset. Dataset package licence does not automatically clear underlying recordings for commercial model training.

## 13.3 Metrics

**Chord Mode:**
- root accuracy;
- major/minor and chord-quality accuracy;
- bass-aware chord accuracy;
- seventh/extension accuracy;
- inversion accuracy;
- chord-boundary accuracy;
- progression sequence/edit distance;
- confidence calibration and top-k coverage;
- guitarist rating of chord voicing usefulness.

**TAB Mode:**
- note precision/recall/F1;
- pitch and octave accuracy;
- onset/offset/duration accuracy;
- vocal/instrumental segment classification precision/recall and boundary tolerance;
- foreground melody selection accuracy;
- fill selection precision (avoid adding accompaniment noise as fills);
- exact string/fret accuracy for source-performance tasks;
- playability constraint violations;
- ergonomic movement/stretch score;
- human-rated melody recognizability and ease of playing.

Report source-note transcription separately from playable-arrangement quality.

## 13.4 Required ablation tests

Run comparisons on identical annotated recordings:
- original mix only vs separated stem only vs mix + stem;
- RMVPE on mix vs RMVPE on vocal stem vs both;
- singing detector alone vs detector + pitch evidence vs detector + stem evidence;
- chord template baseline vs candidate chord models;
- instrumental melody candidates versus guitarist-annotated main melody;
- simple fret mapping vs optimized sequence mapping;
- repeated-section correction on/off;
- model A vs model B vs combined evidence.

An ensemble is useful only if its errors are sufficiently independent and it improves held-out results. Record paired differences and confidence intervals where sample size permits.

## 13.5 Release gates

Do not invent a broad “90% accurate” claim. Establish numeric thresholds after baselines and guitarist evaluations.

Chord Mode release gate:
- held-out root/quality/bass/boundary metrics documented;
- acceptable common-chord quality on target genres;
- confidence calibration checked;
- voicings reviewed by guitarists;
- licence approval for deployed components.

Scoped TAB release gate:
- vocal/instrumental routing tested on annotated audio;
- note/onset results measured for supported source types;
- no hard playability violation in accepted output;
- uncertain intervals visibly marked;
- guitarist review confirms playable and recognizable melody lines.

Full-mix TAB broad release gate:
- verified full-band evaluation data;
- model/stem ablation evidence;
- instrument-lead selection validation;
- repeated-section checks;
- explicit abstention on ambiguous passages;
- measured quality across genres and source density.

---

# 14. Testing Requirements

## 14.1 Unit tests

- audio metadata extraction and supported-format validation;
- sample-rate conversion and timebase mapping;
- MIDI pitch/string/fret formula;
- tuning/capo transformations;
- chord normalization and chord-label parser;
- sequence smoothing and segment hysteresis;
- segment merge logic and boundary overlap handling;
- confidence/alternative serialization;
- API schema validation.

## 14.2 Integration tests

- uploaded WAV/MP3/FLAC is decoded correctly;
- API creates a job and worker advances states;
- a worker can process a known test fixture;
- result JSON contains valid timestamps and provenance;
- chord sheet renders in alphaTab-compatible structure;
- TAB note events map to valid guitar positions;
- playback timeline synchronizes with result cursor;
- a missing model produces a clear capability message, not fake output.

## 14.3 End-to-end scenarios

1. Instrumental intro → vocal verse → instrumental fill → vocal chorus.
2. Continuous vocal with dense BGM: primary TAB follows only vocal melody.
3. Instrumental passage with prominent piano/guitar hook: TAB follows the selected instrumental lead.
4. Vocal + overlapping instrumental solo: primary TAB remains vocal melody.
5. Backing vocals harmonizing with lead: primary TAB selects lead melody or marks uncertain.
6. Humming without words: use pitched vocal melody when confidence supports it.
7. Spoken/rap section: no fabricated note sequence.
8. Vocal pauses with no clear fill: leave gap rather than generating arbitrary notes.
9. Ambiguous instrumental foreground: report uncertainty.
10. Chord Mode with no lyrics: produce a normal sectioned progression sheet.
11. Chord changes between beats: preserve event timing.
12. Song with no stable tempo: retain beat/tempo uncertainty; do not force a false meter.

---

# 15. Security, Privacy, Rights and Licensing

- Treat uploaded audio as private user data.
- Validate file contents, not only extensions; apply file-size/duration limits via configuration.
- Store files outside public web directories and use authorization for playback/download.
- Provide deletion controls and define retention defaults before public launch.
- Avoid logging raw audio or sensitive file contents.
- Do not scrape or download from YouTube/Spotify or other services in the MVP.
- Ask users to confirm they have the rights or permission needed to upload and process a file; legal review is required for launch terms and derivative tab distribution.
- Keep code licence, model weight licence, training-data rights and source-music rights as separate review items.
- Treat Essentia/AGPL, Chordino/GPL, madmom pretrained non-commercial assets, Open-Unmix non-commercial weights and research datasets as requiring explicit review before closed commercial deployment.
- The supplied research report flags several datasets/models as research-only or non-commercial. Do not use restricted assets for commercial training or production inference without the required permission.
- A permissive code licence does not automatically grant rights to the model weights or training data.

---

# 16. Build Roadmap and Milestones

Implement these milestones in order. Work on TAB research spikes in parallel where practical, but do not let them delay a functioning Chord Mode vertical slice.

## Phase 0 — Workspace, reproducibility and evaluation foundation

Tasks:
1. Inspect workspace/environment and report findings.
2. Create repo structure and developer setup.
3. Build FFmpeg audio validation/decode and canonical timebase layer.
4. Define Pydantic and TypeScript schemas.
5. Add test fixtures using generated synthetic tones/chords plus rights-cleared clips.
6. Build benchmark runner and annotation loader.
7. Create model manifest and licence checklist.
8. Add Docker Compose for API/worker/Redis/database if compatible with environment.

Exit criteria:
- clean setup documented;
- supported test file decodes;
- sample/time mapping tested;
- job lifecycle works;
- baseline evaluation script runs reproducibly.

## Phase 1 — Chord Mode end-to-end MVP

Tasks:
1. Implement chroma/CQT feature extraction.
2. Implement transparent chord template candidate generation.
3. Implement chord sequence smoothing and offbeat boundary refinement.
4. Implement conservative chord vocabulary.
5. Add key/tempo/beat hypotheses.
6. Add neutral/functional section labels; use semantic labels only when confidence supports them.
7. Add guitar chord shape library/generator for standard tuning.
8. Add simple strumming recommendation derived from rhythm, clearly labelled as suggested.
9. Return confidence and alternatives.
10. Render section-based progression sheet in frontend.

Exit criteria:
- user can upload a song and receive an actual computed chord sheet;
- no lyric alignment is required;
- output preserves timestamps and uncertain chords;
- held-out baseline metrics are produced;
- basic edits can be saved or at least planned in UI.

## Phase 2 — Vocal activity and vocal melody TAB

Tasks:
1. Add singing detector adapter.
2. Benchmark SMAD on annotated real-song clips; compare to other segmentation signals.
3. Implement overlap windows, timeline smoothing and uncertain transitions.
4. Add RMVPE adapter on original mix.
5. Add optional separator + vocal-stem corroboration.
6. Convert F0 curves to note events with onset/offset logic.
7. Implement pitch-to-fret mapping for standard tuning.
8. Render monophonic vocal melody TAB.

Exit criteria:
- vocal-led intervals are detected with documented metrics;
- lead vocal melody is transcribed on supported test clips;
- background accompaniment is excluded from primary TAB;
- output note sequence is playable in standard tuning or marked when outside range.

## Phase 3 — Instrumental lead melody TAB and adaptive merge

Tasks:
1. Benchmark MELODIA as a non-commercial/research baseline only unless commercial permission is obtained.
2. Benchmark MT3/Basic Pitch on original mix and suitable stems.
3. Develop candidate instrumental melody ranking/selection.
4. Add instrumental fill detection for vocal pauses.
5. Add vocal-overlap priority rule.
6. Merge vocal and instrumental events into one continuous timeline.
7. Add uncertainty for ambiguous instrumental lead selection.

Exit criteria:
- instrumental-only sections yield a plausible main tune on validated supported cases;
- vocals override BGM in overlapping intervals;
- short confident fills are inserted without adding general accompaniment noise;
- full timeline has no duplicate or missing-boundary artifacts beyond defined tolerances.

## Phase 4 — Guitar TAB optimization and complete result experience

Tasks:
1. Implement sequence-level fretboard optimizer using DP/beam search.
2. Add physical playability checks and phrase look-ahead.
3. Add rhythm notation and segment labels.
4. Integrate alphaTab display and synchronized playback cursor.
5. Add looping and playback speed controls.
6. Add alternate playable positions/arrangements where useful.
7. Add manual correction affordances for uncertain notes/chords.

Exit criteria:
- generated TAB is correctly pitched and physically playable on supported examples;
- synchronized playback works;
- corrections update structured data, not only rendered text.

## Phase 5 — Accuracy, expansion and production readiness

Tasks:
1. Expand rights-cleared dataset and annotations.
2. Fine-tune specialist models only if benchmark results justify it and rights allow.
3. Add selective reprocessing for low-confidence sections.
4. Improve repeated-section consistency.
5. Benchmark compute, latency, memory and cost per song.
6. Add deletion/retention controls, monitoring, logs and production configuration.
7. Complete legal/privacy/licence review.
8. Publish internal quality dashboard and release gates.

Exit criteria:
- measured improvements are repeatable;
- model/data rights cleared;
- failure handling and monitoring in place;
- product claims match evaluated capabilities.

---

# 17. First Experiments Antigravity Should Run

Run these as small, isolated experiments before committing to a final model set.

| Priority | Experiment | Input | Measurement / decision |
|---|---|---|---|
| 1 | Decode/timebase | WAV, MP3, FLAC, M4A fixtures | Sample mapping, duration, stereo preservation |
| 2 | Chroma chord baseline | Rights-cleared songs with chord annotations | Root/quality/boundary accuracy; inspect failure cases |
| 3 | Chord model comparison | Same held-out chord clips | Same metric, same vocabulary, licence reviewed |
| 4 | Singing detector | Vocal/instrumental annotated 5–10 second clips | Frame/segment precision, recall and boundary error; include languages/genres |
| 5 | RMVPE | Original mixed song + separated vocal | Voicing coverage, pitch cents error, octave errors, note F1 |
| 6 | Instrumental melody | Instrumental clips with lead-line annotation | Predominant melody pitch accuracy and correct foreground-line selection |
| 7 | Separator value | Original mix vs stems | Does stem inference actually improve the downstream note/chord metric? |
| 8 | Fretboard mapping | Known monophonic MIDI/note sequences | Correct pitch, valid fret positions, movement cost and playability |
| 9 | alphaTab | Generated score with rhythms, sections, tuning and strings/frets | Render correctness and export/import round-trip |
| 10 | End-to-end test | Intro → vocal → fill → instrumental → vocal fixture | Correct routing and continuous output timeline |

For each experiment save: input fixture ID, model versions/hashes, config, output JSON/MIDI, metric report, runtime, memory use, known limitations and conclusion.

---

# 18. Explicit Technical Risks and How to Handle Them

| Risk | Mitigation |
|---|---|
| Singing classifier mistakes instrumental as vocal | Combine classifier with vocal-stem and pitch evidence; calibrate on real data; retain uncertain segments |
| Ordinary speech detector fails on singing | Do not use generic speech VAD as the sole singing detector |
| Humming is missed | Test humming specifically; use pitched-vocal evidence as a corroborating path |
| Lead and backing vocals overlap | Lead-vocal priority model; if inseparable, mark uncertain rather than mix melodies |
| Instrumental lead is ambiguous | Score candidates for salience/continuity/repetition; allow uncertainty and later user selection |
| Source separation artifacts | Keep original mix; compare stem evidence; gate by separator quality |
| Chord labels overfit common key | Key is a soft prior; retain non-diatonic candidates and bass evidence |
| Chord boundaries only at bars | Use local harmonic/onset changes; beat grid is a prior only |
| Fret mapping is pitch-correct but awkward | Sequence optimizer with hand movement, string, stretch and phrase costs |
| Plain ASCII TAB loses rhythm | Use structured score/alphaTab as primary display; ASCII is secondary |
| Model dependencies conflict | Separate model adapters/environments or containers where required; pin versions |
| Model weights have unclear rights | Block from production until approved in manifest |
| GPU unavailable | CPU fallback where viable; disable optional expensive passes and state capability clearly |
| Unsupported passage yields fabricated output | Abstain, show uncertainty and preserve alternatives |

---

# 19. Product UI Requirements

## 19.1 Main page

- Clear product name/description (working name only; do not invent permanent branding).
- Audio upload drop zone and browse button.
- Supported formats and configurable limit displayed.
- Two large mode choices: Chords and TAB.
- Brief explanation of each mode.

## 19.2 Processing page

- Uploaded file name, duration and playback.
- Current stage and progress.
- No fake percentage if worker cannot calculate it; use stage-based progress where appropriate.
- Clear failure and retry details.

## 19.3 Chord result page

- Song summary: key, tempo, meter, tuning/capo recommendation.
- Section navigator.
- Chord progression sheet (Option A only in MVP).
- Chord diagrams.
- Suggested strumming pattern.
- Timeline/playback cursor.
- Confidence markers and alternative chord candidates.
- Export/copy options after core format is stable.

## 19.4 TAB result page

- Tuning, capo and tempo/meter information.
- One continuous synchronized TAB.
- Segment labels: Vocal melody / Instrumental lead / Instrumental fill / Uncertain.
- Playback cursor and current-note highlight.
- Loop section and slow playback controls as a priority enhancement.
- Confidence/alternative display for uncertain notes.
- Explicit note that the sheet is a generated playable arrangement, not guaranteed recovery of original guitar fingering.

## 19.5 Visual design guidance

Use a clean, modern, music-focused interface. Prioritize readable notation and clear playback. Avoid dashboards full of technical audio plots in the primary user experience; detailed analysis can be placed in an optional “Analysis details” panel.

---

# 20. Definition of Done for the Initial Product

The initial build is not “done” merely because the frontend loads or the upload button works.

## Foundation done
- [ ] Developer setup and Docker/local run instructions work.
- [ ] Frontend, API, worker and data store communicate.
- [ ] Audio upload and decoding work for supported formats.
- [ ] Original stereo and timestamp mapping are preserved.
- [ ] Jobs expose reliable states, progress and errors.
- [ ] Test suite covers core schemas and timing functions.

## Chord Mode done for MVP
- [ ] Chord Mode is selectable and end-to-end functional.
- [ ] Output is a section-based chord progression sheet (not lyric-aligned).
- [ ] Chords derive from audio features/model output, not hard-coded sample results.
- [ ] Chord sequence includes timestamps/beat positions.
- [ ] Basic chord voicings/diagrams are playable.
- [ ] Confidence/alternatives are represented.
- [ ] Suggested strumming is labelled as a recommendation.
- [ ] Evaluation results are documented.

## TAB Mode done for a scoped release
- [ ] Singing/instrumental timeline is generated from audio.
- [ ] Vocal-led intervals prioritize lead vocal melody.
- [ ] Background music is excluded from the primary TAB while lead vocals are active.
- [ ] Instrumental-only intervals select a prominent instrumental melody when confident.
- [ ] Instrumental fills are inserted only when supported by evidence.
- [ ] Output is a single chronological TAB timeline.
- [ ] Guitar string/fret assignments sound the intended pitch.
- [ ] Playability checks reject impossible note arrangements.
- [ ] Ambiguous sections are marked, not fabricated.
- [ ] Test report covers different genres and vocal/instrumental transition cases.

## Production readiness done
- [ ] Licence manifest reviewed.
- [ ] Upload security, authorization and retention/deletion decisions implemented.
- [ ] Logs/monitoring and error recovery available.
- [ ] CPU/GPU requirements and cost per song measured.
- [ ] Product claims match the validated scope.

---

# 21. Antigravity Kickoff Prompt

Copy the following instruction into Antigravity along with this document:

> You are responsible for implementing the Music-to-Acoustic-Guitar platform described in `Music_to_Guitar_Antigravity_Build_Plan.md`. Read the entire document before coding. First inspect the current workspace and environment, then summarize the discovered project structure and propose a short execution checklist mapped to the phases in the document. Treat the locked product decisions as requirements: (1) Chord Mode outputs a normal section-based chord progression sheet, not lyric-aligned chords; (2) TAB Mode is adaptive: when lead singing is active, transcribe the lead vocal melody and exclude BGM from the primary TAB; when no lead singing is active, transcribe the prominent instrumental melody; include confident instrumental fills during vocal pauses; merge the result into one continuous TAB. Lyrics are not required. Primary TAB is a foreground melody arrangement, not a full polyphonic fingerstyle arrangement in the MVP.
>
> Build in working vertical slices. Implement the real audio pipeline and Chord Mode first, while creating isolated proof-of-concept experiments for singing detection, RMVPE vocal melody, instrumental melody extraction and guitar fretboard mapping. Use existing open-source libraries and pretrained models through adapters; do not train a custom model until benchmarks justify it. Do not use an LLM to guess notes/chords. Do not fabricate results if a model is missing. Mark unconfigured/uncertain capabilities clearly. Keep original audio and timestamp mappings, retain model provenance and confidence, and separate source note events from generated guitar TAB events.
>
> Use the recommended stack unless inspection shows a clear incompatibility: React + TypeScript frontend, Python FastAPI API, asynchronous worker queue, Python audio/MIR modules using FFmpeg/librosa/PyTorch, custom chord and guitar arrangement logic, and alphaTab for notation display. Keep the project modular but avoid unnecessary microservices. Create tests, `.env.example`, Docker/local setup, model/licence manifest, `README.md`, `docs/DECISIONS.md`, `docs/BUILD_CHECKLIST.md`, and benchmark outputs. Pin versions and verify code/model/data licences independently. Never add copyrighted test songs or unapproved model weights to the repository.
>
> At every phase, report exactly what works, what is mocked, what models/checkpoints are unavailable, which tests were run and passed, what accuracy has actually been measured, and what remains incomplete. Do not claim full-song TAB accuracy until it has been measured on representative held-out recordings and guitarist-reviewed arrangements.

---

# 22. Research References and Provenance

## 22.1 Primary project research source

- User-supplied document: *Music_to_Guitar_Research_Report(1).docx*, 39 pages, research cut-off stated as 27 November 2026. This build plan adopts its central conclusions: shared timestamp-preserving analysis layer; separate Chord and TAB engines; original mix plus optional stem evidence; DSP/specialist models rather than LLM note guessing; custom guitar-aware arrangement/fretboard optimizer; internal symbolic event representation; confidence/uncertainty; evaluation and licensing gates.

## 22.2 Additional research used to close a TAB-routing gap

- SMAD CRNN model card: https://huggingface.co/duclvQ/smad — candidate singing/speech/music classifier with `singing_music` and `none` labels. Treat published metrics as model-card test-set results only; validate on our own annotated songs. The model card declares MIT licensing; confirm the exact repository revision and artifact before deployment.
- inaVAMOS repository: https://github.com/ina-foss/inaVAMOS — speech/music/speech+music/other segmentation; supplementary evidence, not a singing-specific melody detector.
- MELODIA official project page: https://www.upf.edu/web/mtg/melodia — predominant melody and voicing estimation in polyphonic audio; official page states free non-commercial use only. Research benchmark only unless separate commercial permission is obtained.

## 22.3 Other key repositories from the original research report

- Basic Pitch: https://github.com/spotify/basic-pitch
- MT3: https://github.com/magenta/mt3
- TabCNN: https://github.com/andywiggins/tab-cnn
- RMVPE: https://github.com/Dream-High/RMVPE
- Beat This!: https://github.com/CPJKU/beat_this
- Demucs: https://github.com/facebookresearch/demucs
- librosa: https://github.com/librosa/librosa
- MSAF: https://github.com/urinieto/msaf
- BTC: https://github.com/jayg996/BTC-ISMIR19
- alphaTab: https://github.com/CoderLine/alphaTab
- Partitura: https://github.com/CPJKU/partitura
- Mido: https://github.com/mido/mido
- mir_eval: https://github.com/mir-evaluation/mir_eval

**Licence warning:** These links are starting points, not a blanket approval to use every repository, checkpoint, dataset or model weight commercially. Recheck the exact commit, dependency, checkpoint, training data and distribution terms at implementation and before release.

---

# 23. Final Build Direction

Build the platform around **audio evidence → musical interpretation → mode-specific guitar output → validation**.

The first release target is a useful, confidence-aware Chord Mode. In parallel, prove the critical TAB routing and transcription pieces on controlled audio. Then combine vocal melody and instrumental lead segments into one playable, synchronized TAB timeline.

The key technical differentiator is not simply calling more models. It is deciding which musical line should be represented, reconciling evidence from the mix and stems, selecting a practical guitar position, and refusing to invent uncertain notes. Do not optimize for the largest feature list; optimize for a small number of real, tested, musically correct end-to-end capabilities.
