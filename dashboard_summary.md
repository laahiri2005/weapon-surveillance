# Dashboard Summary

## Overview

This is a small FastAPI web UI for live weapon detection. It displays MJPEG video streams from cameras or video files and lists recorded detection alerts.

## Key Files

- `app.py` — FastAPI app, routes, MJPEG stream generator, and static/media mounts.
- `templates/index.html` — Dashboard HTML template.
- `static/style.css` — Dashboard styling.
- `camera.py` — Camera abstraction (webcam / video file).
- `detector.py` — Detection wrappers (`WeaponDetector`, `SSDWeaponDetector`).
- `alerts.py` — Alert creation and persistence (writes `alerts/alerts.json` and stores media in `alerts/images/`).
- `config.py`, `model.py`, `backbone.py`, `anchors.py` — model and configuration utilities.

## Endpoints

- `GET /` — Dashboard UI (renders the template).
- `GET /video/{cam_id}` — MJPEG stream (multipart/x-mixed-replace).
- `GET /alerts` — Returns JSON from `alerts/alerts.json`.
- Static mounts: `/static` → `static`, `/media` → `alerts/`.

## Data and Models

- Alerts JSON: `alerts/alerts.json`.
- Alert images: `alerts/images/`.
- Model checkpoints and weights: `models/`, `ssd_resnet50/` (not tracked in git by default).

## How to Run

1. Install dependencies:

    ```bash
    python -m pip install -r requirements.txt
    ```

2. Start the app with Uvicorn:

    ```bash
    uvicorn app:app --reload --host 0.0.0.0 --port 8000
    ```

3. Open the dashboard at `http://localhost:8000/`.

## Notes

- Keep large model files and recorded media out of git; use Git LFS, releases, or external storage (S3/Drive) for those.
- Check `config.py` for camera settings and model selection before running.

---
Generated and added to repository.
