# backend: OCR Import Service

FastAPI service that reads KuroBot build cards for wuwa.build imports.

## Start here

`README.md` holds the API contract, the environment and the table that routes to `docs/`. Read the relevant doc before changing that surface, source code stays authoritative. Forgery forensics beyond the card gate and production observability live in the private `lb` repo (`lb/docs/card-forgery.md`, `lb/docs/ocr-observability.md`).

| Area | Location |
| --- | --- |
| HTTP routes, process pool and rate limits | `server.py` |
| Region recognition | `card.py` |
| Vocabularies and templates | `data.py`, `Data/` |
| Card gate and forgery scoring | `image_integrity.py` |
| R2 persistence and issue reports | `r2_storage.py`, `issue_reports.py` |
| Tests | `tests/` |
| Echo inventory scanner, excluded from the deployed image | `scanner/`, with its own `AGENTS.md` |

## Guardrails

- Update the owning file in `docs/` when behavior or an invariant changes
- A recognition change is an accuracy change, and so is a bump of `opencv-python-headless`, `numpy` or `Pillow`. Gate it in the production image on `r2-backup/`, following "Gating a recognition change" in `docs/ocr-recognition.md`. A green test suite does not cover it.
- Check "Rejected approaches" in `docs/ocr-recognition.md` before trying a speedup or a new reader
- `Data/` comes from `wuwabuilds/scripts/sync_backend.py`, and the service never fetches game data at runtime
- `card.py` and `Dockerfile` are CRLF in the index and `data.py` is mixed, while the rest is LF. Write a file with its own line endings or the diff is the whole file.
- This repo is public. Production hosts and service names, detection thresholds with their measurements, and anything that tells a cheater what is checked go in `lb/docs/`, never here
- Keep raw image keys and player UIDs out of committed docs

## Verification

- Run `py -m pytest tests -q` (fake S3 clients and in-memory images, no network)
- Run `git diff --stat` after touching `card.py`, `data.py` or `Dockerfile`, since a whole-file diff means the line endings changed
