# HockeyAnalyzer

Offline computer-vision player & puck tracking from standard ice hockey broadcast footage, projected onto an interactive 2D IIHF (60m × 30m) tactical rink with coach telestration.

## Quickstart

### 1. Run the GPU Tracking Pipeline on a Video Clip
```bash
uv run python -m pipeline.run_pipeline data/raw/your_clip.mp4
```
Outputs `tracks.json`, browser-playable `source.mp4`, and calibration QA overlay `debug.mp4` under `data/runs/<clip_name>/`.

### 2. Launch the Interactive Tactical Viewer + Upload Backend
```bash
./dev.sh
```
Open **http://localhost:5173**. You can:
- Watch the broadcast video synced side-by-side with the 2D IIHF rink (toggle **Original** vs **Calibration QA**).
- Scrub frame-by-frame (`Space` play/pause, `←`/`→` step 1 frame, `Shift+←/→` step 10 frames).
- Draw arrows, freehand routes, and coverage zones directly on the 2D rink.
- Click any player dot to inspect their speed, assign a jersey #, or override their team (persisted to `overrides.json`).
- Upload new `.mp4` clips directly from the browser for background GPU processing.

## Architecture
- `pipeline/rink_template.py` — Official IIHF 60m × 30m geometry & verified 56-keypoint coordinate map (`SimulaMet-HOST/HockeyRink`, MIT).
- `pipeline/homography.py` — USAC_MAGSAC rink-to-image homography (pixel-space reprojection minimization), broadcast shot-cut filtering, and offline 4-anchor Savitzky-Golay homography smoothing.
- `pipeline/tracking.py` — Skater/goalie/referee detection (`SimulaMet-HOST/HockeyAI`, MIT) + BoT-SORT tracking + skate-plane projection + whole-clip CIE Lab K-Means jersey clustering + 2D trajectory smoothing.
- `pipeline/puck.py` — Velocity-gated puck filtering + offline pass/occlusion gap interpolation.
- `pipeline/server.py` — FastAPI backend for clip streaming, overrides persistence, and background GPU jobs.
- `viewer/` — React + Vite + TypeScript HTML5 Canvas 2D rink & telestration studio.
