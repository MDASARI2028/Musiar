# API Contract (`/api/v1`)

| Endpoint | Method | Purpose |
|---|---|---|
| `/health/live` | GET | API liveness |
| `/health/ready` | GET | DB & queue readiness |
| `/api/v1/capabilities` | GET | Compute device, modes, formats, limits, and model readiness |
| `/api/v1/jobs` | POST | Upload audio (`mode`, `capo`, `rights_confirmed`), return `202` + `Job` |
| `/api/v1/jobs/{job_id}` | GET | Poll job status, phase, progress, and errors |
| `/api/v1/jobs/{job_id}` | DELETE | Delete uploaded audio, result artifact, and job record |
| `/api/v1/jobs/{job_id}/result` | GET | Retrieve canonical `AnalysisResult` JSON |
| `/api/v1/jobs/{job_id}/audio` | GET | Stream original uploaded audio for synchronized playback |
| `/api/v1/jobs/{job_id}/corrections` | PATCH | Save user chord edit & recompute voicings |
| `/api/v1/jobs/{job_id}/tab-corrections` | PATCH | Save user TAB `(string, fret)` edit & regenerate `alphaTex` |
| `/api/v1/jobs/{job_id}/export` | GET | Export TAB (`format=alphatex|musicxml|ascii`) |
