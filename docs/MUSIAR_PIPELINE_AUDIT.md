# MUSIAR — Phase 0 Pipeline Audit & Baseline Freeze

**Audit Date:** 2026-11-30  
**Target Hardware:** 13th Gen Intel(R) Core(TM) i5-1340P (12 cores / 16 logical processors), 15.65 GB RAM, CPU-only  
**Environment:** Windows, Python 3.11.15 (`backend/.venv`), Node v22.19.0, FFmpeg 8.1.1

---

## 1. Existing Directory & Module Map

- **Frontend (`apps/web/`):** React `18.3.1`, TypeScript `5.7.2`, Vite `6.0.6`, `@coderline/alphatab` `1.9.0`
  - `apps/web/src/App.tsx` — main SPA, upload, job polling, history logs, chord/TAB views
  - `apps/web/src/components/AlphaTabViewer.tsx`, `TabSheet.tsx`, `ChordSheet.tsx`, `ChordDiagram.tsx`
  - `apps/web/src/audio/guitarSynth.ts` — Web Audio Karplus-Strong acoustic-guitar synthesizer
- **Backend API & Worker (`backend/app/`, `backend/worker/`):** FastAPI `0.115.6`, SQLAlchemy `2.0.36`, Celery `5.4.0`
  - `backend/app/main.py` — REST API endpoints & in-process/Celery job dispatch
  - `backend/app/core/config.py`, `backend/app/database/db.py`, `backend/app/storage/local.py`
  - `backend/worker/tasks/pipeline.py` — synchronous/async analysis orchestrator
- **Music Engine (`backend/music_engine/`):**
  - `audio/decoder.py`, `audio/timebase.py` — FFmpeg validation/decode + `CanonicalTimebase`
  - `separation/separator.py`, `separation/stems_export.py` — `HTDemucsAdapter` + stem WAV export
  - `features/extractor.py`, `rhythm/analyzer.py`, `harmony/chords.py`, `structure/segmenter.py`
  - `vocal/activity.py`, `vocal/melody.py` — `TorchCrepeVocalAdapter`, `DSPVocalActivityBaseline`, `PYINVocalBaselineAdapter`
  - `melody/instrumental.py`, `melody/fills.py` — `DSPSalienceInstrumentalBaseline`, `select_confident_fills`
  - `arrangement/adaptive_merge.py`, `arrangement/rhythm_align.py`, `arrangement/strumming.py`
  - `guitar/fretboard.py`, `guitar/voicings.py`, `rendering/exporters.py`
  - `model_registry/manifest.py`, `evaluation/metrics.py`, `schemas/contracts.py`

---

## 2. Current Transcription Flow (Uploaded Audio → TAB)

1. **Decode (`decoder.py`):** `ffprobe` inspects container/stream; `ffmpeg` decodes to canonical float32 PCM (`samples`, `original_sample_rate`, `channels`) and constructs immutable `CanonicalTimebase`.
2. **Separation (`separator.py`):** If `enable_source_separation` is enabled and `HTDemucsAdapter.is_configured()`, separates into `vocals`, `drums`, `bass`, `other` at 44.1 kHz (`shifts=0`, `overlap=0.1`). Otherwise falls back to HPSS + 160 Hz–3.8 kHz bandpass.
3. **Timeline & Features (`extractor.py`, `analyzer.py`, `segmenter.py`):** Extracts CQT/chroma/onset features, beats, downbeats, tempo/meter/key hypotheses, and structural sections.
4. **Vocal Branch (`vocal/melody.py`, `vocal/activity.py`):** `TorchCrepeVocalAdapter` computes `vocals`/`other` RMS ratio gate (< 0.25 suppressed), noise-floor percentile gate, TorchCrepe (`tiny` on CPU, `16 kHz`, `hop_length=320`, `weighted_argmax`), 3-frame median octave-jump filter, `librosa.onset.onset_detect` splitting, 120 ms gap bridging, and 90 ms minimum note duration.
5. **Instrumental & Fills (`melody/instrumental.py`, `melody/fills.py`):** `DSPSalienceInstrumentalBaseline` runs per-frame spectral competition + `librosa.pyin` on `other`; `select_confident_fills` filters short vocal-gap fills.
6. **Merge, Align, Realize (`adaptive_merge.py`, `rhythm_align.py`, `fretboard.py`, `exporters.py`):** `merge_adaptive_melody_timeline` → `align_notes_to_beat_grid` (soft 16th-note ±65 ms) → `map_notes_to_fretboard_dp` (standard tuning DP with `slide_up`, `slide_down`, `cut`) → `export_alphatex`.

---

## 3. Sample-Rate Transformations & Canonical Offset Mappings

| Stage | Input Rate | Processing Rate | Hop / Frame | Mapping back to Canonical Seconds |
|---|---|---|---|---|
| FFmpeg Decode | Container native | Original `sr` preserved | PCM samples | `CanonicalTimebase.sample_to_seconds(idx, sr)` |
| `HTDemucsAdapter` | Original `sr` | `44100 Hz` | Chunked | Resampled output aligned to `44100 Hz`, duration preserved |
| `TorchCrepeVocalAdapter` | `vocal_sr` | `16000 Hz` | `hop_length=320` (20 ms) | `frame_idx * 320 / 16000.0` |
| `DSPVocalActivityBaseline` | `vocal_sr` | `22050 Hz` (librosa default) | `hop_length=512` (~23.2 ms) | `librosa.frames_to_time(..., sr=22050, hop_length=512)` |
| `DSPSalienceInstrumentalBaseline` | `inst_sr` | `inst_sr` | `hop_length=512` | `librosa.frames_to_time(..., sr=inst_sr, hop_length=512)` |

All downstream `SourceNoteEvent`, `VocalActivitySegment`, and `ArrangementEvent` timestamps are stored in canonical seconds (`primary_unit="seconds"`).

---

## 4. Existing Model Assets, Sizes, SHA-256 Hashes & Licences

| Asset Path | Model ID | Size (Bytes) | SHA-256 | Declared Licence / Status |
|---|---|---|---|---|
| `C:\Users\monis\.cache\torch\hub\checkpoints\955717e8-8726e21a.th` | `htdemucs` | `84,141,911` | `8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4` | MIT code; training data `restricted` (`evaluation_only` / legal review required) |
| `C:\Users\monis\.cache\torch\hub\checkpoints\955717e8-8726e21a.th.fab61f0bdfa848638b25bff6161f2a46.partial` | `htdemucs` (partial) | `10,878,976` | `d59993f5cfa71dc8d72e8ee719747a27cf6c9553dd7e0bf820db3ab4a5fa903c` | Incomplete download artifact |
| `backend\.venv\Lib\site-packages\torchcrepe\assets\full.pth` | `torchcrepe_full` | `88,991,291` | `133225604dedd2e4005f8bbd1bd0a2ec073ba8b7a6cd31ff6d5edbbfa3539986` | MIT code & weights (`approved_candidate`) |
| `backend\.venv\Lib\site-packages\torchcrepe\assets\tiny.pth` | `torchcrepe_tiny` | `1,962,363` | `d4993eea36ed1a0ad9ac549c740dae5265b049ce72004f00c2f59e01c0be8432` | MIT code & weights (`approved_candidate`) |

See `docs/licensing/model_registry.yaml` and `docs/licensing/dataset_registry.csv` for full governance metadata.

---

## 5. Observed Baseline Test Findings

- `tests/unit`: **27 passed** in `22.02s`.
- `tests/integration/test_phase0_api_and_worker.py::test_upload_decode_and_result_pipeline`: Hit `Windows fatal exception: access violation` inside `torch/nn/modules/conv.py` → `demucs/hdemucs.py` when `HTDemucsAdapter` ran under default PyTorch CPU threading inside `anyio` TestClient threads.
- **Action:** Phase 0 adds stage-level timing & peak RSS observability (`stage_metrics` in logs/results), a strict production licence gate in `model_registry/manifest.py`, and regression tests for `CanonicalTimebase` and `SourceNoteEvent` / `ArrangementEvent` separation without altering existing user-facing behaviour.
