"""FastAPI backend serving tracked hockey clips, video streaming, manual anchors, and GPU jobs."""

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

from pipeline.arena_memory import (
    create_ad_landmark,
    create_reference_view,
    list_arenas,
    load_arena_ads,
    load_arena_views,
    safe_arena_id,
    save_arena_ads,
    save_arena_views,
)
from pipeline.homography import ManualAnchor, detect_static_hud_mask, solve_manual_anchor_homography
from pipeline.ptz_camera import (
    LineCorrespondence,
    estimate_3d_tripod_from_homographies,
    solve_mixed_points_and_lines,
)
from pipeline.recalibrate import (
    ANCHORS_FILENAME,
    CACHE_FILENAME,
    apply_arena_to_clip,
    recalibrate_clip,
    save_manual_anchors,
)
from pipeline.run_pipeline import run_pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = PROJECT_ROOT / "data" / "runs"
UPLOADS_DIR = PROJECT_ROOT / "data" / "uploads"
RUNS_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="HockeyAnalyzer API", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

JOBS: dict[str, dict[str, Any]] = {}


class OverridesPayload(BaseModel):
    team_overrides: dict[str, str] = {}
    team_names: dict[str, str] = {}
    team_colors: dict[str, str] = {}
    jersey_numbers: dict[str, str] = {}


class AnchorPoint(BaseModel):
    img_x: float
    img_y: float
    rink_x: float
    rink_y: float
    label: str | None = None


class AnchorLine(BaseModel):
    line_id: str
    img_x1: float
    img_y1: float
    img_x2: float
    img_y2: float


class ManualAnchorRequest(BaseModel):
    frame: int
    points: list[AnchorPoint] = []
    lines: list[AnchorLine] = []


class PreviewHomographyRequest(BaseModel):
    width: int
    height: int
    points: list[AnchorPoint] = []
    lines: list[AnchorLine] = []


class AddArenaViewRequest(BaseModel):
    arena_name: str
    clip_id: str
    frame: int


class AddArenaAdRequest(BaseModel):
    arena_name: str
    clip_id: str
    frame: int
    x1: float
    y1: float
    x2: float
    y2: float
    label: str = ""


class ApplyArenaRequest(BaseModel):
    arena_id: str | None = None
    stride: int = 12


def _safe_clip_dir(clip_id: str) -> Path:
    if not re.match(r"^[A-Za-z0-9._-]+$", clip_id):
        raise HTTPException(status_code=400, detail="Invalid clip_id")
    d = (RUNS_DIR / clip_id).resolve()
    if not str(d).startswith(str(RUNS_DIR.resolve())) or not d.exists():
        raise HTTPException(status_code=404, detail=f"Clip not found: {clip_id}")
    return d


def _load_clip_response(d: Path) -> dict[str, Any]:
    tracks_file = d / "tracks.json"
    if not tracks_file.exists():
        raise HTTPException(status_code=404, detail="tracks.json missing")
    data = json.loads(tracks_file.read_text(encoding="utf-8"))
    data["has_cache"] = (d / CACHE_FILENAME).exists()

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

    anchors_file = d / ANCHORS_FILENAME
    if anchors_file.exists():
        data["anchors"] = json.loads(anchors_file.read_text(encoding="utf-8"))
    else:
        data["anchors"] = []

    return data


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
                    "has_cache": (d / CACHE_FILENAME).exists(),
                    "has_debug": (d / "debug.mp4").exists(),
                }
            )
        except Exception:
            continue
    return clips


@app.get("/api/clips/{clip_id}/tracks")
def get_tracks(clip_id: str) -> dict[str, Any]:
    return _load_clip_response(_safe_clip_dir(clip_id))


@app.post("/api/clips/{clip_id}/overrides")
def save_overrides(clip_id: str, payload: OverridesPayload) -> dict[str, Any]:
    d = _safe_clip_dir(clip_id)
    (d / "overrides.json").write_text(payload.model_dump_json(indent=2), encoding="utf-8")
    return {"ok": True}


@app.post("/api/preview-homography")
def preview_homography(req: PreviewHomographyRequest) -> dict[str, Any]:
    """Compute live homography preview + per-point pixel errors + 3D tripod estimate from points & drawn lines."""
    pts = [(p.img_x, p.img_y, p.rink_x, p.rink_y) for p in req.points]
    lns = [
        LineCorrespondence(ln.line_id, ln.img_x1, ln.img_y1, ln.img_x2, ln.img_y2)
        for ln in req.lines
    ]
    solved = solve_mixed_points_and_lines(pts, lns, req.width, req.height)
    if solved is None:
        raise HTTPException(
            status_code=422,
            detail="Need at least 4 well-spread constraints (points + intersecting rink lines)",
        )
    H_i2r, H_r2i, med_err, per_pt_errs = solved
    tripod = None
    try:
        model, _, _ = estimate_3d_tripod_from_homographies([H_r2i], req.width, req.height)
        tripod = {"x_m": model.position_m[0], "y_m": model.position_m[1], "z_m": model.position_m[2]}
    except Exception:
        pass
    return {
        "H_r2i": [round(float(v), 6) for v in H_r2i.ravel()],
        "H_i2r": [round(float(v), 6) for v in H_i2r.ravel()],
        "reproj_err_px": med_err,
        "per_point_errs": per_pt_errs,
        "tripod_3d": tripod,
    }


@app.post("/api/clips/{clip_id}/anchors")
def upsert_anchor(clip_id: str, req: ManualAnchorRequest) -> dict[str, Any]:
    """Save a manual keyframe anchor (points + drawn lines) and recalibrate the shot in < 1s."""
    d = _safe_clip_dir(clip_id)
    if len(req.points) + len(req.lines) < 4:
        raise HTTPException(status_code=400, detail="Need at least 4 constraints (points + lines)")
    if not (d / CACHE_FILENAME).exists():
        raise HTTPException(
            status_code=409,
            detail="Clip cache missing — re-process this clip once to enable instant anchor recalibration.",
        )

    anchors_file = d / ANCHORS_FILENAME
    existing: list[dict[str, Any]] = (
        json.loads(anchors_file.read_text(encoding="utf-8")) if anchors_file.exists() else []
    )
    existing = [a for a in existing if int(a["frame"]) != int(req.frame)]
    existing.append(
        {
            "frame": int(req.frame),
            "points": [p.model_dump() for p in req.points],
            "lines": [ln.model_dump() for ln in req.lines],
        }
    )
    existing.sort(key=lambda a: int(a["frame"]))
    save_manual_anchors(d, existing)

    recalibrate_clip(d)
    return _load_clip_response(d)


@app.delete("/api/clips/{clip_id}/anchors/{frame_idx}")
def delete_anchor(clip_id: str, frame_idx: int) -> dict[str, Any]:
    """Remove a manual keyframe anchor and immediately re-solve calibration."""
    d = _safe_clip_dir(clip_id)
    anchors_file = d / ANCHORS_FILENAME
    if anchors_file.exists():
        existing = json.loads(anchors_file.read_text(encoding="utf-8"))
        existing = [a for a in existing if int(a["frame"]) != int(frame_idx)]
        save_manual_anchors(d, existing)
    if (d / CACHE_FILENAME).exists():
        recalibrate_clip(d)
    return _load_clip_response(d)


@app.get("/api/arenas")
def get_arenas() -> list[dict[str, Any]]:
    return list_arenas()


@app.post("/api/arenas/add-view")
def add_arena_view(req: AddArenaViewRequest) -> dict[str, Any]:
    """Save the current calibrated frame's static RootSIFT features into an Arena Profile."""
    import pickle
    import cv2
    import numpy as np

    d = _safe_clip_dir(req.clip_id)
    tracks = json.loads((d / "tracks.json").read_text(encoding="utf-8"))
    if not (0 <= req.frame < len(tracks["frames"])):
        raise HTTPException(status_code=400, detail="Frame out of range")
    fr_data = tracks["frames"][req.frame]
    if not fr_data.get("valid") or not fr_data.get("H_r2i"):
        raise HTTPException(status_code=400, detail="Current frame is not calibrated yet")

    H_r2i = np.array(fr_data["H_r2i"], dtype=np.float64).reshape(3, 3)
    H_i2r = np.linalg.inv(H_r2i)
    H_i2r = H_i2r / H_i2r[2, 2]

    cap = cv2.VideoCapture(str(d / "source.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, req.frame)
    ok, frame_bgr = cap.read()
    cap.release()
    if not ok:
        raise HTTPException(status_code=500, detail="Could not read video frame")

    player_boxes = None
    cache_path = d / CACHE_FILENAME
    if cache_path.exists():
        with cache_path.open("rb") as fp:
            cache = pickle.load(fp)
        player_boxes = cache.get("player_boxes_by_frame", {}).get(req.frame)

    aid = safe_arena_id(req.arena_name)
    views = load_arena_views(aid)
    view_id = f"{req.clip_id}_f{req.frame}"
    views = [v for v in views if v.view_id != view_id]
    hud_mask = detect_static_hud_mask(d / "source.mp4", frame_bgr.shape[1], frame_bgr.shape[0])
    new_view = create_reference_view(
        frame_bgr,
        H_i2r,
        source_clip=req.clip_id,
        frame_idx=req.frame,
        player_boxes=player_boxes,
        hud_mask_full=hud_mask,
        view_id=view_id,
    )
    views.append(new_view)
    meta = save_arena_views(aid, req.arena_name, views)
    return meta


@app.post("/api/arenas/add-ad")
def add_arena_ad(req: AddArenaAdRequest) -> dict[str, Any]:
    """Pin a permanent stadium ad sign (e.g. JULIUS, DOMOLIFT, alperia) to an Arena Profile."""
    import cv2
    import numpy as np

    d = _safe_clip_dir(req.clip_id)
    tracks = json.loads((d / "tracks.json").read_text(encoding="utf-8"))
    if not (0 <= req.frame < len(tracks["frames"])):
        raise HTTPException(status_code=400, detail="Frame out of range")
    fr_data = tracks["frames"][req.frame]
    if not fr_data.get("valid") or not fr_data.get("H_r2i"):
        raise HTTPException(status_code=400, detail="Calibrate this frame first before pinning an ad")

    H_r2i = np.array(fr_data["H_r2i"], dtype=np.float64).reshape(3, 3)
    H_i2r = np.linalg.inv(H_r2i)
    H_i2r = H_i2r / H_i2r[2, 2]

    cap = cv2.VideoCapture(str(d / "source.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, req.frame)
    ok, frame_bgr = cap.read()
    cap.release()
    if not ok:
        raise HTTPException(status_code=500, detail="Could not read video frame")

    aid = safe_arena_id(req.arena_name)
    ads = load_arena_ads(aid)
    try:
        new_ad = create_ad_landmark(
            frame_bgr,
            H_i2r,
            (req.x1, req.y1, req.x2, req.y2),
            label=req.label,
            source_clip=req.clip_id,
            frame_idx=req.frame,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    ads.append(new_ad)
    return save_arena_ads(aid, req.arena_name, ads)


@app.delete("/api/arenas/{arena_id}/ads/{ad_id}")
def delete_arena_ad(arena_id: str, ad_id: str) -> dict[str, Any]:
    """Remove a pinned permanent ad landmark from an Arena Profile."""
    aid = safe_arena_id(arena_id)
    ads = [a for a in load_arena_ads(aid) if a.ad_id != ad_id]
    meta_file = PROJECT_ROOT / "data" / "arenas" / aid / "meta.json"
    display_name = aid
    if meta_file.exists():
        try:
            display_name = json.loads(meta_file.read_text(encoding="utf-8")).get("name", aid)
        except Exception:
            pass
    return save_arena_ads(aid, display_name, ads)


@app.post("/api/clips/{clip_id}/apply-arena")
def apply_arena(clip_id: str, req: ApplyArenaRequest) -> dict[str, Any]:
    """Auto-localize an entire clip against a saved Arena Visual Memory profile (zero clicks!)."""
    d = _safe_clip_dir(clip_id)
    try:
        apply_arena_to_clip(d, req.arena_id, stride=max(2, min(15, req.stride)))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return _load_clip_response(d)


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

            run_pipeline(in_path, RUNS_DIR / clip_id, progress_cb=_cb)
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
