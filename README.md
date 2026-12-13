# HockeyAnalyzer

Offline computer-vision player & puck tracking from standard single-camera ice hockey broadcast footage, projected onto an interactive 2D IIHF (60m × 30m) tactical rink with coach telestration.

Built for small- and mid-market European leagues (AlpsHL, ICEHL, Serie A, EIHL, Ligue Magnus) where arenas only have a single main broadcast camera, overhead glare washes out painted ice lines, and installing NHL EDGE-style multi-camera/RFID rigs isn't financially viable.

## Core Workflow: Calibrate an Arena Once → Auto-Track Every Home Game

1. **Onboard an Arena (~3 minutes, once per season):**
   - Upload or run one short clip covering all three zones of the rink.
   - Use **Calibrate Frame** (`Add Points` with 56 IIHF snap landmarks + `Draw Lines` for blue/red/goal/board lines) on ~6 frames (2 defensive, 2 neutral, 2 offensive).
   - Click **Save Frame to Arena** on each calibrated frame to build a reusable **Arena Visual Memory** profile (`data/arenas/<arena_id>/`) storing player-masked RootSIFT static-ad/board features and the solved 3D camera-booth tripod `(X, Y, Z)`.
2. **Auto-Track Unseen Clips & Future Home Games (0 manual clicks):**
   - Select the Arena Profile and click **Apply Arena** (or pass `--arena <arena_id>` on the CLI).
   - Every main-camera frame localizes via **Multi-View Pooled RootSIFT + USAC_MAGSAC**, stabilizes on the arena's **3D Fixed-Tripod `SO(3)` PTZ rotation manifold** with Rodrigues SLERP and focal-breathing rejection, and automatically rejects close-ups, behind-the-net cuts, replays, and bench shots.

### Verified Cross-Game Generalization (Zero Manual Clicks)
| Test Clip | Arena Profile | Coverage | Median Err | Jitter | Physics Health |
|---|---|---|---|---|---|
| **AlpsHL Cavs vs. Celje** (different game/day, Würtharena) | `w_rtharena` (6 views from Cavs vs. Meran) | **100.0%** (312/312) | **1.7 px** | **0.65 cm** | **98.7% Good / 0.0% Bad** |
| **AlpsHL Cavs vs. Meran** (unseen 03:58–04:07, TV overlay + zoom) | `w_rtharena` | **100.0%** (216/216) | **1.3 px** | **1.92 cm** | **94.9% Good / 0.0% Bad** |
| **2025 IIHF Worlds Final SUI vs. USA** (unseen P2, cuts + sweep) | `iihf` (5 views from P1) | **100.0% of live cam** (427/427; 0 false cuts) | **1.3 px** | **1.15 cm** | **97.0% Good / 0.0% Bad** |

## Quickstart

### 1. Run the GPU Tracking Pipeline on a Video Clip
```bash
# Auto-detect (or cache for manual arena onboarding)
uv run python -m pipeline.run_pipeline data/raw/your_clip.mp4 --out data/runs/your_clip

# Zero-click tracking using an existing Arena Visual Memory profile
uv run python -m pipeline.run_pipeline data/raw/your_clip.mp4 --out data/runs/your_clip --arena w_rtharena
```
Outputs `tracks.json`, browser-playable `source.mp4`, and `pipeline_cache.pkl` (for sub-second anchor/arena recalibration) under `data/runs/<clip_name>/`.

### 2. Launch the Interactive Tactical Viewer + Backend
```bash
# Production build (FastAPI serves viewer/dist on port 8000)
cd viewer && npm run build && cd ..
uv run uvicorn pipeline.server:app --host 127.0.0.1 --port 8000

# Or dev mode with Vite HMR on :5173
./dev.sh
```
Open **http://127.0.0.1:8000** to:
- Watch the broadcast video with a live 60fps projected IIHF rink overlay & visible-ice camera frustum (`Cam FOV`) synced to the 2D tactical rink.
- Scrub frame-by-frame (`Space` play/pause, `←`/`→` step 1 frame, `Shift+←/→` step 10 frames) with a color-coded physics health timeline and **Next Issue** jump.
- Calibrate keyframes interactively with unlimited draggable pins, drawn official rink lines, live projection preview, and per-pin pixel error readouts.
- Save calibrated views to reusable **Arena Profiles** and apply them to unseen clips in one click.
- Draw arrows, freehand routes, and coverage zones on the 2D rink; click any player dot to inspect speed or override team/jersey # (`overrides.json`).
- Upload new `.mp4` clips directly from the browser for background GPU processing.

## Architecture
- `pipeline/rink_template.py` — Official IIHF 60m × 30m geometry & verified 56-keypoint coordinate map (`SimulaMet-HOST/HockeyRink`, MIT).
- `pipeline/ptz_camera.py` — 3D Fixed-Tripod camera booth solver, mixed point + drawn-line Levenberg-Marquardt homography solver, and Kabsch `SO(3)` 3D unit-ray rotation + Rodrigues SLERP trajectory solver with static-camera deadzone and adaptive focal-breathing rejection.
- `pipeline/arena_memory.py` — Multi-view pooled RootSIFT Arena Visual Memory with 2D spatial-spread collinearity guards and fixed-tripod pose persistence.
- `pipeline/homography.py` — Per-frame USAC_MAGSAC homography, player-masked LK optical flow & HSV/spatial-L1 shot-cut detection, and unified `SO(3)` PTZ stabilization (merging manual anchors cleanly with Arena Memory).
- `pipeline/tracking.py` — Skater/goalie/referee detection (`SimulaMet-HOST/HockeyAI`, MIT) + BoT-SORT tracking + occlusion-gap interpolation + whole-clip CIE Lab K-Means jersey clustering + 2D Savitzky-Golay smoothing.
- `pipeline/physics.py` — Per-frame physics health scorer (`0–100`) checking skating speeds, 0.25s-stride accelerations, teleports, and crease bounds.
- `pipeline/recalibrate.py` — Sub-second recalibration & `apply_arena_to_clip` from `pipeline_cache.pkl`.
- `pipeline/puck.py` — Velocity-gated puck filtering + short-gap interpolation (hidden by default in viewer).
- `pipeline/server.py` — FastAPI backend for clip streaming, Arena Memory API, live homography preview, overrides, and background GPU jobs.
- `viewer/` — React + Vite + TypeScript HTML5 Canvas 2D tactical rink, live 60fps video overlay, calibration studio, and telestration UI.

## Tests
```bash
PYTHONPATH=. uv run python tests/test_pipeline_geometry.py
```

See [ROADMAP.md](ROADMAP.md) for the commercialization & V2 roadmap (including ONNX Runtime migration to replace AGPL `ultralytics` runtime, player re-ID / jersey OCR, and TrackNetV3 puck tracking).
