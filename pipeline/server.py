"""FastAPI backend serving tracked hockey clips, video streaming, manual overrides, and GPU upload jobs."""

from __future__ import annotations

import json
import re
import threading
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from pipeline.run_pipeline import run_pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = PROJECT_ROOT / "data" / "runs"
UPLOADS_DIR = PROJECT_ROOT / "data" / "uploads"
RUNS_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="HockeyAnalyzer API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory background job state
JOBS: dict[str, dict[str, Any]] = {}


class OverridesPayload(BaseModel):
    team_overrides: dict[str, str] = {}  # track_id (str) -> "home" | "away" | "referee"
    team_names: dict[str, str] = {}  # "home" | "away" -> display name
    team_colors: dict[str, str] = {}  # "home" | "away" -> hex color
    jersey_numbers: dict[str, str] = {}  # track_id (str) -> jersey number string


def _safe_clip_dir(clip_id: str) -> Path:
    if not re.match(r"^[A-Za-z0-9._-]+$", clip_id):
        raise HTTPException(status_code=400, detail="Invalid clip_id")
    d = (RUNS_DIR / clip_id).resolve()
    if not str(d).startswith(str(RUNS_DIR.resolve())) or not d.exists():
        raise HTTPException(status_code=404, detail=f"Clip not found: {clip_id}")
    return d


@app.get("/api/clips")
def list_clips() -> list[dict[str, Any]]:
    clips = []
    for d in sorted(RUNS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        tracks_file = d / "tracks.json"
        if not d.is_dir() or not tracks_file.exists():
            continue
        try:
            data = json.loads(tracks_file.read_text(encoding="utf-8"))
            clips.append(
                {
                    "clip_id": d.name,
                    "source_name": data.get("source_name", d.name),
                    "duration_s": data.get("duration_s", 0),
                    "fps": data.get("fps", 30),
                    "summary": data.get("summary", {}),
                    "has_debug": (d / "debug.mp4").exists(),
                }
            )
        except Exception:
            continue
    return clips


@app.get("/api/clips/{clip_id}/tracks")
def get_tracks(clip_id: str) -> dict[str, Any]:
    d = _safe_clip_dir(clip_id)
    tracks_file = d / "tracks.json"
    if not tracks_file.exists():
        raise HTTPException(status_code=404, detail="tracks.json missing")
    data = json.loads(tracks_file.read_text(encoding="utf-8"))
    overrides_file = d / "overrides.json"
    if overrides_file.exists():
        data["overrides"] = json.loads(overrides_file.read_text(encoding="utf-8"))
    else:
        data["overrides"] = {
            "team_overrides": {},
            "team_names": {},
            "team_colors": {},
            "jersey_numbers": {},
        }
    return data


@app.post("/api/clips/{clip_id}/overrides")
def save_overrides(clip_id: str, payload: OverridesPayload) -> dict[str, Any]:
    d = _safe_clip_dir(clip_id)
    overrides_file = d / "overrides.json"
    overrides_file.write_text(payload.model_dump_json(indent=2), encoding="utf-8")
    return {"ok": True}


@app.get("/api/clips/{clip_id}/video/{kind}")
def stream_video(clip_id: str, kind: str) -> FileResponse:
    d = _safe_clip_dir(clip_id)
    fname = "debug.mp4" if kind == "debug" else "source.mp4"
    fpath = d / fname
    if not fpath.exists():
        raise HTTPException(status_code=404, detail=f"{fname} not found")
    return FileResponse(fpath, media_type="video/mp4")


@app.post("/api/upload")
async def upload_and_process(file: UploadFile = File(...)) -> dict[str, Any]:
    orig = Path(file.filename or "clip.mp4")
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", orig.stem).strip("_") or "clip"
    job_id = uuid.uuid4().hex[:8]
    clip_id = f"{stem}_{job_id}"
    in_path = UPLOADS_DIR / f"{clip_id}{orig.suffix or '.mp4'}"

    with in_path.open("wb") as fp:
        while chunk := await file.read(1024 * 1024):
            fp.write(chunk)

    JOBS[job_id] = {
        "job_id": job_id,
        "clip_id": clip_id,
        "status": "running",
        "stage": "queued",
        "progress": 0.0,
        "detail": "Queued for GPU processing",
        "error": None,
    }

    def _worker() -> None:
        try:
            def _cb(stage: str, pct: float, detail: str) -> None:
                JOBS[job_id].update({"stage": stage, "progress": pct, "detail": detail})

            run_pipeline(in_path, RUNS_DIR / clip_id, render_debug=True, progress_cb=_cb)
            JOBS[job_id].update({"status": "done", "progress": 100.0, "stage": "done"})
        except Exception as exc:
            JOBS[job_id].update({"status": "error", "error": str(exc)})

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": job_id, "clip_id": clip_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    return JOBS[job_id]


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"ok": True, "runs_dir": str(RUNS_DIR)}


_VIEWER_DIST = PROJECT_ROOT / "viewer" / "dist"
if _VIEWER_DIST.exists():
    app.mount("/", StaticFiles(directory=str(_VIEWER_DIST), html=True), name="viewer")

