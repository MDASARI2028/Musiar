# Music-to-Acoustic-Guitar Platform (Musiar)

Audio-to-acoustic-guitar analysis platform with two user-selectable modes:
1. **Chord Mode (Option A):** Section-based chord progression sheet (no lyric alignment), key/tempo/meter hypotheses, playable standard-tuning guitar voicings, recommended capo/tuning, and suggested strumming patterns.
2. **Adaptive Lead-Melody TAB Mode:** Foreground melody TAB that switches between lead vocal melody (excluding BGM) and prominent instrumental lead/fills, merged into one continuous synchronized TAB.

## Prerequisites
- Python 3.11+
- Node.js 22+
- FFmpeg (`ffmpeg` and `ffprobe` on `PATH`)
- Optional: Docker + Docker Compose (for PostgreSQL & Redis profile)

## Quick Start (Local Development)

### 1. Backend & Worker
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

### 2. Frontend
```powershell
cd apps/web
npm install
npm run dev
```

### 3. Verify Phase 0 Audio Pipeline & Tests
```powershell
python scripts/verify_audio_pipeline.py
pytest tests/
```

## Documentation
- [Build Checklist](docs/BUILD_CHECKLIST.md)
- [Decisions Log](docs/DECISIONS.md)
- [Model & Licence Manifest](models/manifest.yaml)
