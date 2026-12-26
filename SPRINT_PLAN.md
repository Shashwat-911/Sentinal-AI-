# SENTINEL AI — v2.0 Build Sprint Plan (21–30 Dec 2026)

> **Event:** ATOM — Albrix × The Skillians AI Hackathon (Phase 2: Build Sprint)  
> **Baseline:** v1.0 exhibition prototype (`f2b7637` — 2nd place among 70 teams)  
> **Goal:** Upgrade the existing working desktop prototype into a judge-ready, benchmarked, deployable v2.0 surveillance platform with daily verifiable commits.

---

## 1. Day 1 Baseline Audit (Verified 21 Dec 2026)

### Automated Checks Executed
- **Core unit test suite (`unittest`):** **58 / 58 passed** in `2.727s`
  - `test_voting.py`, `test_context.py`, `test_review_audit.py`, `test_incident_reports.py`, `test_behavior.py`, `test_controlled_scenarios.py`
- **Additional smoke & metric checks:** exited with code `0`
  - `test_evaluation_metrics.py`: **1 / 1 passed** (`5.892s`)
  - Headless YOLOv9s person-only check on `LeftBag.mpg` (CPU): **250 raw person detections**, `REPEATED_MOVEMENT: TESTED + PASSED`, `1` alert fired
  - Timing audit (CPU baseline): **200 frames (`8.00s` video)** processed in **`35.40s` wall time** (`~5.6 FPS` on CPU)

### Existing Repository Assets Confirmed
- Runtime models: `yolov9s.pt` (COCO class `0` only), `yolov8n-pose.pt` (17 keypoints, face indices `0–4` excluded for privacy), local Ollama `qwen3-vl:4b-instruct`
- Training log (`models/train/results.csv`, epoch 30): Precision `94.96%`, Recall `84.58%`, mAP@50 `93.07%`, mAP@50-95 `72.86%`
- Demo & evaluation clips tracked via Git LFS (`demo_videos/MANIFEST.json`, `diversity_50`, `additional`)
- Existing deliverables: `SENTINEL_AI_Poster_A3.pdf`, `SENTINEL_AI_Interface_Walkthrough.pdf`, `SENTINEL_AI_Presentation.pptx`, `evaluation/compare_pipelines.py`, `run.bat`

### Backlog Gaps Logged from Audit
1. **No unified fusion benchmark report:** Need one repeatable script comparing **Rules-only** vs. **80/20 AI Fusion** across demo clips (false-positive counts, latency, safety overrides).
2. **No external real-time alerting:** Incidents are saved locally only; no webhook/Telegram/Discord dispatch yet.
3. **Desktop-only UI:** Tkinter dashboard (`app.py`) requires local setup; a lightweight FastAPI + web dashboard makes judging and side-by-side comparison much easier.
4. **Known edge-case gaps (`QUALITY_DIVERSITY_50_REVIEW.md`):** Unresolved fire/smoke (`Arson053`) and throwing (`Vandalism026`) recognition misses, plus black-ending-frame sampler coverage loss (`Arson053` `200–225.8s`).
5. **Packaging & resilience:** `requirements.txt` omits explicit `pymupdf` (and will need `fastapi`/`uvicorn` once the web layer is added); RTSP reconnect and explicit degraded-mode status when Ollama is offline need tightening.

---

## 2. 10-Day v2.0 Sprint Schedule

| Day | Date | Status | Milestone | Key Files / Deliverables |
| :--- | :--- | :---: | :--- | :--- |
| **Day 1** | 21 Dec | Done | Baseline Audit & Sprint Scoping | Run test suite & CPU smoke check; lock backlog in `SPRINT_PLAN.md` (`5323418`) |
| **Day 2** | 22 Dec | Done | Quantitative Fusion Benchmark | `evaluation/benchmark_fusion.py` + `test_benchmark_fusion.py` + `evaluation/benchmark_results/` across 247 saved windows (`459cbf0`) |
| **Day 3** | 23 Dec | Done* | Instant External Alert Dispatch | `sentinel/notifier.py` + `test_notifier.py` (Webhook/Discord/Telegram, cooldown, retry backoff, safety override) (`7425c84`) |
| **Day 4** | 24 Dec | Done* | FastAPI Backend Service | `api/server.py` + `test_api.py` (health/degraded Ollama, benchmark, incidents, snapshot guard, test alert) (`6cfc42f`) |
| **Day 5** | 25 Dec | Done* | Lightweight Web Dashboard (MVP) | `web/index.html` served by FastAPI (KPI cards, chart, window explorer, incidents feed, degraded-mode banner) (`038ef7e`) |
| **Day 6** | 26 Dec | Done | Side-by-Side Comparison & Fixes | Split-screen Rules vs 80/20 comparator in `web/index.html`, `Arson053` black-frame guard in `sentinel/context.py`, `sentinel/risk.py` comment fix, `requirements.txt` sync |
| **Day 7** | 27 Dec | Next | Live Video Stream & RTSP Resilience | Add MJPEG replay endpoint / RTSP reconnect backoff + FPS/latency telemetry |
| **Day 8** | 28 Dec | Planned | One-Command Setup & Docs | Update `requirements.txt`, add `.env.example`, `run_hackathon_demo.py` preflight checker, refresh `README.md` |
| **Day 9** | 29 Dec | Planned | End-to-End QA, Demo & Pitch Deck | Full regression run; 3-clip manual QA (normal/bridge, fall/safety, burglary); record 90s demo; update pitch deck with benchmark charts |
| **Day 10** | 30 Dec | Planned | Final Freeze & Submission | Final bug fixes, tag `v2.0-hackathon`, verify repo/demo links in incognito, publish Build-in-Public summary |

> \* *Days 3–5 were backfilled and committed together with Day 6 on 26 Dec 2026 upon returning from travel.*

---

## 3. Target Architecture (v1.0 → v2.0 Additions)

```text
Existing v1.0 Core (kept intact):
  Video Input → YOLOv9s (class 0) + Centroid/EMA Tracker + YOLOv8n-Pose (no face kpts 0–4)
              → Local Qwen3-VL-4B (Ollama, ORB <= 5 keyframes)
              → 80% AI / 20% Rules Fusion (sentinel/voting.py, sentinel/risk.py)

New v2.0 Sprint Layers:
  ├── evaluation/benchmark_fusion.py   (Day 2: repeatable comparison & charts)
  ├── sentinel/notifier.py             (Day 3: Telegram / Discord / Webhook alerts)
  ├── api/server.py + web dashboard    (Days 4–6: FastAPI + side-by-side comparison UI)
  ├── sampler & RTSP resilience        (Day 7: coverage fix + degraded-mode banner)
  └── run_hackathon_demo.py + docs     (Day 8: preflight checks & clean setup)
```

---

## 4. Definition of Done (Per Day)
- Focused commit on `main` (or PR merged into `main`) with a clear message.
- Unit/smoke tests pass for all modified modules (no regressions on the 58 core tests).
- Daily Build Sprint log submitted with verified metrics and the exact commit URL.
