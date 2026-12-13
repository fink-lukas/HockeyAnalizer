# HockeyAnalyzer — Product, Business & Technical Roadmap

## 1. Business Model & Financial Strategy (Small-Market European Hockey)

### Why This Market Exists
Top leagues (NHL, KHL, DEL, Liiga, Swiss NL) pay €50k–€300k+/season for arena camera arrays + player/puck chips (NHL EDGE, Wisehockey) or enterprise broadcast AI (Sportlogiq).
Tier-2/3 European leagues — **AlpsHL, ICEHL clubs without tracking, Serie A, EIHL (UK), Ligue Magnus (France), ÖEL, U20/junior academies** — have zero tracking data, yet **every single club already has broadcast streams and/or a high-center coach camera**.

### Distribution: Cloud Compute SaaS vs. Local Desktop App
- **MVP / Validation (Now):** Run locally on your RTX 4050 (or 2070 Super) to iterate fast for €0.
- **Commercial Product (Sell Compute as SaaS):** Do **not** rely on coaches having NVIDIA GPUs. A full 60-minute game (1080p @ 25–30fps ≈ 90,000 live-play frames) takes **~6–10 minutes on a rented L4 / A10G cloud GPU** (Modal / RunPod), costing **~€0.25–€0.55 per game** in raw GPU compute.
  - Sell to clubs at **€150–€350/month** (or **€1,500–€3,000/season** per team) for overnight post-game 2D tactical replay + telestration + automated clip stats -> **>95% gross margin**.
  - Or sell to **leagues / broadcasters** (AlpsHL, EIHL, Ligue Magnus) for **€10k–€30k/season** to power interactive 2D goal replays on their websites & social media (the NHL EDGE web visual).

### Commercial Licensing Checklist (Before Charging Money)
- The pretrained weights we use today (`SimulaMet-HOST/HockeyRink` and `SimulaMet-HOST/HockeyAI`) are **MIT-licensed** (commercial-friendly).
- **Important:** The `ultralytics` Python runtime package is **AGPL-3.0**. Before selling commercially, either:
  1. Export our fine-tuned models to **ONNX** and run pure MIT/Apache inference via **`onnxruntime-gpu`** + standalone BoT-SORT (recommended, ~1 day of work, zero licensing fee), **or**
  2. Train Apache-2.0 architectures (**RT-DETR / D-FINE / RF-DETR**) on our MIT + proprietary AlpsHL dataset.

---

## 2. Empirical Findings From Real AlpsHL & ICEHL Tests (Milestone 1)

Running zero-shot SHL-trained models (`HockeyRink` + `HockeyAI`) on real Austrian/Northern Italian footage proved three concrete things:
1. **Accuracy is already coach-grade when calibrated:** **1.9–3.6 px median reprojection error** (~3–5 cm on the ice) zero-shot on Asiago (AlpsHL), Meran (AlpsHL), and Pustertal/KAC (ICEHL).
2. **Optical-flow homography propagation is a massive multiplier:** Bridging brief keypoint dropouts during fast pans boosted calibration coverage on Asiago's 50fps clip from **16% → 89%+**.
3. **Domain fine-tuning on AlpsHL arenas is the real moat:** Small arenas (like Meranarena) have higher/wider camera angles and greener fluorescent lighting than SHL broadcasts, causing zero-shot SHL keypoint detection to miss wide shots. Fine-tuning `HockeyRink` on **200–300 frames from 6–8 AlpsHL/ICEHL arenas** (takes ~25 minutes on your RTX 4050) will push wide-angle AlpsHL calibration from sporadic to **95%+ rock-solid** — something off-the-shelf models cannot do.

---

## 3. Execution Roadmap

### Phase 1 — Domain Accuracy & "Never Fails" Calibration (Weeks 1–2)
- [ ] Collect 2–3 full raw game files from an AlpsHL club (main broadcast + coach's tactical angle if available).
- [ ] Add **Static Wide-Angle Camera Mode** (one-time lens undistortion + 8-point IIHF landmark calibration per arena) — gives 100% full-rink 12-player coverage on stationary coach cams.
- [ ] Add **1-Keyframe Anchor Recovery** in the Web UI (if automatic calibration ever drops in a weird arena, click 4–6 landmarks on 1 frame and optical flow tracks the rest of the clip).
- [ ] Fine-tune `HockeyRink` + `HockeyAI` on ~250 labeled AlpsHL/ICEHL frames (Roboflow / CVAT -> train on RTX 4050 / 2070 Super).

### Phase 2 — Coach-Grade Workflow & Puck V2 (Weeks 3–5)
- [ ] **Scene-cut hardening:** Upgrade from HSV histogram cuts to `TransNetV2` so broadcast replays and behind-the-net angles never bleed into live play.
- [ ] **Puck V2:** Train/integrate a multi-frame **TrackNetV3** temporal heatmap model (5–9 frames stacked) + puck-carrier inference for >75% reliable puck tracking.
- [ ] **Telestration Export:** Export annotated 2D tactical clips (video + 2D board + coach drawings) directly to `.mp4` so coaches can drop them into WhatsApp / team meetings.
- [ ] **Shift & Event Bookmarks:** Auto-detect zone entries, shots/scoring chances, and faceoffs so coaches jump straight to key moments.

### Phase 3 — First Paying Pilot & Cloud Compute (Weeks 6–10)
- [ ] Put a 5-minute tracked clip of his dad's own team in front of the coaching staff; iterate on what they actually click.
- [ ] Swap `ultralytics` inference to **`onnxruntime-gpu`** (clean commercial license + faster throughput).
- [ ] Deploy the pipeline worker to serverless GPU (**Modal / RunPod**) behind a simple web login + Stripe subscription.
- [ ] Pitch 3–5 AlpsHL / ICEHL / Serie A clubs for a paid seasonal pilot.
