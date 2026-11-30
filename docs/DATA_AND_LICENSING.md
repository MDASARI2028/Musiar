# Data, Privacy & Licensing Policy

1. **Uploaded User Audio:** Stored outside public webroot (`LOCAL_STORAGE_DIR`), streamed only via `/api/v1/jobs/{job_id}/audio`, and deletable via `DELETE /api/v1/jobs/{job_id}`. Requires `rights_confirmed=true` at upload. Raw audio is never logged.
2. **Test Fixtures:** Only synthetic or rights-cleared audio fixtures are used in `data/fixtures/` and `tests/`. No YouTube/Spotify scraping.
3. **Separate Licence Review:** Code, model weights, training data, and source audio are tracked separately in `models/manifest.yaml`. Commercial-blocked assets (e.g., `melodia`) are strictly flagged `blocked` and excluded from production allow-lists.
