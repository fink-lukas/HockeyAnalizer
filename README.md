# HockeyAnalyzer

Offline computer-vision player & puck tracking from standard single-camera ice hockey broadcast footage, projected onto an interactive 2D IIHF (60m × 30m) tactical rink with coach telestration.

Built for small- and mid-market European leagues (AlpsHL, ICEHL, Serie A, EIHL, Ligue Magnus) where arenas only have a single main broadcast camera, overhead glare washes out painted ice lines, and installing NHL EDGE-style multi-camera/RFID rigs isn't financially viable.

## Core Workflow: Calibrate an Arena Once → Auto-Track Every Home Game

1. **Onboard an Arena (~3 minutes, once per season):**
   - Run or upload one clip covering all three zones of the rink.
   - Use **Calibrate Frame** (`Add Points` with 56 IIHF snap landmarks + `Draw Lines` for blue/red/goal/board lines) on ~6 frames (2 defensive, 2 neutral, 2 offensive).
   - Click **Save Frame to Arena** on each calibrated frame to build a reusable **Arena Visual Memory** profile (`data/arenas/<arena_id>/`) storing `meta.json` (solved 3D camera-booth tripod `(X, Y, Z)`), `views.pkl` (reference views with precomputed features), and optional `ads.pkl`.
   - Optionally use **Pin Ad** to box permanent wall/board signs (e.g. stadium sponsors) on calibrated frames so future games and tight zooms lock onto them across seasons.
2. **Auto-Track Unseen Clips & Full Periods (0 manual clicks):**
   - Select the Arena Profile and click **Apply Arena** (or pass `--arena <arena_id>` on the CLI).
   - Every main-camera frame localizes via **Arena Visual Memory v2** (GPU **XFeat** sparse matching with selective semi-dense **XFeat\*** fallback, pinned ad matching, automatic TV scorebug/HUD masking, and `USAC_MAGSAC`), stabilizes on the arena's **3D Fixed-Tripod `SO(3)` PTZ rotation manifold** with Rodrigues SLERP and focal-breathing rejection, and rejects close-ups, behind-the-net cuts, replays, and bench shots.

### Verified Cross-Game Generalization (Zero Manual Clicks)
| Test Clip | Arena Profile | Coverage | Median Err | Jitter | Physics Health |
|---|---|---|---|---|---|
| **AlpsHL Cavs vs. Celje** (different game/day, Würtharena) | `w_rtharena` (6 views from Cavs vs. Meran) | **100.0%** (312/312) | **1.7 px** | **0.65 cm** | **98.7% Good / 0.0% Bad** |
| **AlpsHL Cavs vs. Meran** (unseen 03:58–04:07, TV overlay + zoom) | `w_rtharena` | **100.0%** (216/216) | **1.3 px** | **1.92 cm** | **94.9% Good / 0.0% Bad** |
| **2025 IIHF Worlds Final SUI vs. USA** (unseen P2, cuts + sweep) | `iihf` (5 views from P1) | **100.0% of live cam** (427/427; 0 false cuts) | **1.3 px** | **1.15 cm** | **97.0% Good / 0.0% Bad** |

<sub>Benchmarks above were recorded with the v1 RootSIFT Arena Visual Memory profile prior to the v2 XFeat upgrade.</sub>

## Key Capabilities

- **Arena Visual Memory v2 & Permanent Ad Bank:** GPU **XFeat** (Apache-2.0) sparse matching with selective semi-dense **XFeat\*** fallback on the top candidate views, automatic static TV scorebug/HUD detection, player masking, and user-boxed permanent wall/board ad landmarks (`ads.pkl`) that survive zoom shifts, resolution changes (`720p ↔ 1080p`), and lighting differences. Keeps backwards compatibility with v1 RootSIFT `views.pkl` profiles.
- **DINOv2 Player Re-ID & Team Classification:** FP16 `dinov2_vits14` embeddings combined with ice-masked CIE Lab/HSV jersey descriptors and referee stripe/armband cues to separate dark/white/yellow and sponsor-heavy jerseys. Includes cross-class/banner referee deduplication, crease-bounded goalie consensus, 2D teleport track splitting, bench-aware Hungarian rink-space tracklet stitching, and Hermite gap interpolation.
- **Zero-Label Puck Detection & Possession HMM:** Fuses camera-motion-compensated 3-frame dark-on-ice differencing (inside the calibrated ice polygon with skaters masked) with batched FP16 high-resolution YOLO puck detection (`1280px`, capped at `960px` on long clips). Motion-only candidates are gated to fast open-ice passes/shots, glass reflections and V-spikes are filtered, and a velocity-aligned HMM decodes `carry` vs. `flight` possession with temporal hysteresis and goal-net locks.
- **Full-Period Scaling & Fast-Pan Continuity:** Batched FP16 YOLO inference, standalone `BOTSORT` (`gmc_method="none"`) with in-memory resets on hard cuts, skipped 56-keypoint rink inference when an Arena Profile is supplied, adaptive arena stride (`12` for clips >4,000 frames, `6` otherwise), and `h264_nvenc` (with `libx264` fallback) zero-PTS short-GOP MP4 encoding. Lowered Shi-Tomasi thresholds, wider PyrLK tolerances, and a `phaseCorrelate` fallback preserve continuous shots across fast neutral-zone pans.
- **Interactive Frame-Accurate Viewer:** Uses `requestVideoFrameCallback` + seek guards to keep boxes and rink overlays locked to the rendered video frame. Surfaces puck bounding boxes, detection status pills, possession halos, goal-net locks, and clickable **Peak Skater Speed** jumps with team/threshold filtering.

## Requirements

- **Python** `3.10–3.12` managed with [`uv`](https://docs.astral.sh/uv/)
- **Node.js & npm** for building/running `viewer/`
- **`ffmpeg`** in `PATH` for browser-playable H.264 encoding (`h264_nvenc` preferred, `libx264` fallback)
- **NVIDIA CUDA GPU** recommended (PyTorch `cu124` configured in `pyproject.toml`; falls back to CPU)

Pretrained weights download automatically on first run:
- `SimulaMet-HOST/HockeyRink` & `SimulaMet-HOST/HockeyAI` from Hugging Face into `models/` (MIT)
- `verlab/accelerated_features` (`XFeat`) and `facebookresearch/dinov2` (`dinov2_vits14`) via `torch.hub` (Apache-2.0)

## Quickstart

### 1. Install Dependencies
```bash
uv sync
cd viewer && npm install && cd ..
```

### 2. Run the Tracking Pipeline on a Video Clip
```bash
# Auto-detect rink keypoints (or cache for manual arena onboarding)
uv run python -m pipeline.run_pipeline data/raw/your_clip.mp4 --out data/runs/your_clip

# Zero-click tracking using an existing Arena Visual Memory profile
uv run python -m pipeline.run_pipeline data/raw/your_clip.mp4 --out data/runs/your_clip --arena w_rtharena

# Optional quick test run with a frame limit
uv run python -m pipeline.run_pipeline data/raw/your_clip.mp4 --out data/runs/your_clip --max-frames 300
```

CLI flags:
- `video` — input broadcast video file (`.mp4`, `.mkv`, `.mov`)
- `--out` — output directory (default: `data/runs/<stem>`)
- `--arena` — Arena Profile ID for zero-drift localization
- `--max-frames` — optional frame limit for quick tests

Each run directory (`data/runs/<clip_name>/`) writes:
- `tracks.json` — stabilized per-frame homographies, player/goalie/referee & puck tracks, physics health scores, and summary stats
- `source.mp4` — browser-playable, zero-PTS, short-GOP (12-frame) H.264 video copy
- `pipeline_cache.pkl` — cached detections and camera tracking for sub-second anchor/arena recalibration
- `anchors.json` / `overrides.json` — created when manual calibration anchors or team/jersey overrides are saved in the UI

### 3. Launch the Interactive Tactical Viewer + Backend
```bash
# Production build (FastAPI serves viewer/dist on port 8000)
cd viewer && npm run build && cd ..
uv run uvicorn pipeline.server:app --host 127.0.0.1 --port 8000

# Or dev mode with Vite HMR on :5173
./dev.sh
```

Open **http://127.0.0.1:8000** (or **http://localhost:5173** in dev mode) to:
- Watch the broadcast video with a live projected IIHF rink overlay, visible-ice camera frustum (`Cam FOV`), puck bounding box + status pill, and frame-locked sync (`requestVideoFrameCallback`).
- Scrub frame-by-frame (`Space` play/pause, `←`/`→` step 1 frame, `Shift+←/→` step 10 frames) with a color-coded physics health timeline and **Next Issue** jump.
- Inspect **Puck** coverage (toggleable), possession halos, goal-net locks, and clickable **Peak Skater Speed** entries to jump straight to speed-clamp spikes.
- Calibrate keyframes with draggable pins, drawn official rink lines, live projection preview, and per-pin pixel error readouts.
- Save calibrated frames to reusable **Arena Profiles**, **Pin Ad** boxes for permanent stadium signs, and run **Apply Arena** on unseen clips in one click.
- Draw arrows, freehand routes, and coverage zones on the 2D rink; click any player dot to inspect speed or override team/jersey # (`overrides.json`).
- Upload new `.mp4` clips directly from the browser for background GPU processing.

## Architecture

- `pipeline/run_pipeline.py` — End-to-end CLI/job pipeline: batched FP16 YOLO detection, standalone `BOTSORT` tracking (`gmc_method="none"`), puck candidate extraction, cache serialization, NVENC/`libx264` encoding, and Arena localization.
- `pipeline/models.py` — Device selection and automatic Hugging Face download for `HockeyRink.pt` and `HockeyAI_model_weight.pt`.
- `pipeline/rink_template.py` — Official IIHF 60m × 30m geometry & verified 56-keypoint coordinate map (`SimulaMet-HOST/HockeyRink`, MIT).
- `pipeline/ptz_camera.py` — 3D Fixed-Tripod camera booth solver, mixed point + drawn-line Levenberg-Marquardt homography solver, and Kabsch `SO(3)` unit-ray rotation + Rodrigues SLERP trajectory solver with static-camera deadzone and adaptive focal-breathing rejection.
- `pipeline/arena_memory.py` — Arena Visual Memory v2: GPU **XFeat** / selective **XFeat\*** matching, Permanent Ad Landmark Bank, automatic static TV HUD masking, 2D spatial-spread collinearity guards, fixed-tripod pose persistence, and RootSIFT v1 backwards compatibility.
- `pipeline/homography.py` — Per-frame `USAC_MAGSAC` homography, player-masked LK optical flow with `phaseCorrelate` fast-pan fallback, HSV/spatial-L1 shot-cut detection, static HUD detection, and unified `SO(3)` PTZ stabilization.
- `pipeline/appearance.py` — FP16 DINOv2-ViT-S/14 embeddings + ice-masked CIE Lab/HSV jersey descriptors and referee stripe/armband cues.
- `pipeline/tracking.py` — Team/referee classification, cross-class/banner referee deduplication, crease-bounded goalie consensus, teleport splitting, bench-aware Hungarian rink-space stitching, and Hermite gap interpolation + smoothing.
- `pipeline/puck_detector.py` — Camera-motion-compensated 3-frame dark-on-ice differencing fused with batched FP16 high-resolution YOLO puck detection.
- `pipeline/puck.py` — Motion-only gating, glass/V-spike rejection, ballistic Viterbi/DAG tracklet linking, velocity-aligned `carry`/`flight` possession HMM with hysteresis, and goal-net locks.
- `pipeline/physics.py` — Per-frame physics health scorer (`0–100`) checking skating speeds, 0.25s-stride accelerations, teleports, and crease bounds.
- `pipeline/recalibrate.py` — Sub-second recalibration and `apply_arena_to_clip` from `pipeline_cache.pkl`.
- `pipeline/server.py` — FastAPI backend for clip streaming, Arena & ad-landmark management, live homography preview, anchors, overrides, and background upload jobs.
- `viewer/` — React + Vite + TypeScript HTML5 Canvas 2D tactical rink (`RinkCanvas.tsx`), frame-synced video overlay (`VideoOverlayCanvas.tsx`), calibration & ad-pinning UI, diagnostics, and telestration (`App.tsx`).

### Key API Endpoints
| Endpoint | Purpose |
|---|---|
| `GET /api/clips`, `GET /api/clips/{clip_id}/tracks` | List processed clips and fetch `tracks.json` |
| `GET /api/clips/{clip_id}/video/{kind}` | Stream `source.mp4` (or debug video) |
| `POST /api/upload`, `GET /api/jobs/{job_id}` | Upload a video for background GPU processing and poll progress |
| `POST /api/preview-homography` | Live homography preview from draft pins/lines |
| `POST /api/clips/{clip_id}/anchors`, `DELETE /api/clips/{clip_id}/anchors/{frame_idx}` | Save or remove manual keyframe calibration anchors |
| `POST /api/clips/{clip_id}/overrides` | Persist player team/jersey # overrides (`overrides.json`) |
| `GET /api/arenas`, `POST /api/arenas/add-view`, `POST /api/clips/{clip_id}/apply-arena` | Manage Arena Visual Memory profiles and apply them to clips |
| `POST /api/arenas/add-ad`, `DELETE /api/arenas/{arena_id}/ads/{ad_id}` | Add or remove pinned permanent stadium ad landmarks |
| `GET /api/health` | Backend health check |

## Tests
```bash
PYTHONPATH=. uv run python tests/test_pipeline_geometry.py
```

## Licensing & Roadmap

- Pretrained weights and visual backbones: `HockeyRink` & `HockeyAI` (**MIT**), `XFeat` & `DINOv2` (**Apache-2.0**).
- Note that the `ultralytics` Python runtime is **AGPL-3.0**.

See [ROADMAP.md](ROADMAP.md) for the commercialization & V2 roadmap (including ONNX Runtime migration to replace `ultralytics`, jersey OCR, `TransNetV2`, TrackNetV3 puck tracking, and serverless cloud GPU deployment).
