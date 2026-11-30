# Antigravity kickoff instructions

Read `Music_to_Guitar_Antigravity_Build_Plan.md` in full before implementation.

You are responsible for building the Music-to-Acoustic-Guitar platform described in that document. First inspect the existing workspace, repository and environment. Do not overwrite existing code blindly. Summarize what you found, then create a phase-based checklist and decision log.

The product has two modes:

1. **Chord Mode:** output a normal section-based chord progression sheet (Option A). Do not make lyric alignment a core MVP requirement. Provide chord names, timestamps/beats, section labels, playable guitar chord shapes, recommended capo/tuning and suggested strumming guidance. Label strumming as a recommendation, not an exact transcription of the source guitarist.
2. **Adaptive Lead-Melody TAB Mode:** automatically segment vocal-led and instrumental-led intervals. When lead singing is active, transcribe the lead vocal melody and exclude the background accompaniment from the primary TAB. When no lead singing is active, identify and transcribe the prominent instrumental melody/hook. Include important instrumental fills during vocal pauses only when the evidence is clear. Merge selected events into one continuous, synchronized TAB. Lyrics are not required. Primary MVP TAB is a foreground melody line, not a complete polyphonic fingerstyle arrangement.

Build in working vertical slices. Implement audio upload, validation, decoding, immutable timebase and job processing first. Then deliver a real Chord Mode vertical slice. In parallel, create isolated experiments for singing detection, RMVPE vocal melody, predominant instrumental melody, source-separation value and guitar fretboard mapping.

Use existing libraries/models through replaceable adapters. Do not train models initially. Do not use an LLM to guess notes or chords. Do not present mock data as actual analysis. If a model/checkpoint is absent or not licensed, expose the capability as unavailable and explain why. Preserve original-mix evidence, stem provenance, timestamps, confidence, alternatives and uncertainty. Keep detected source notes separate from the generated guitar arrangement.

Recommended stack: React + TypeScript frontend; Python FastAPI; asynchronous worker queue; FFmpeg, librosa, NumPy/SciPy and PyTorch for audio; model adapters; custom chord decoding and guitar-aware fretboard/arrangement logic; PostgreSQL and file/object storage behind interfaces; alphaTab for tab rendering. Keep the first system modular but avoid needless microservices.

Required engineering hygiene:
- Maintain README, `.env.example`, `docs/DECISIONS.md`, `docs/BUILD_CHECKLIST.md`, architecture and model/licence manifest.
- Pin dependency versions and model hashes.
- Review code, weight, training-data and source-audio rights separately.
- Use rights-cleared fixtures only.
- Run unit, integration and end-to-end tests after each vertical slice.
- Report what is real, mocked, unconfigured, tested and untested.
- Never claim full-song TAB accuracy until representative held-out tests and guitarist review support the claim.

Start by inspecting the workspace and producing the execution checklist. Then implement Phase 0 and the first Chord Mode vertical slice.
