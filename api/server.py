"""
SENTINEL AI v2.0 — FastAPI Backend Service (Day 4 Build Sprint)

Exposes read/replay APIs over the existing SENTINEL AI repository:
  - GET  /api/health                  Model weights, Ollama status (online/degraded), notifier channels
  - GET  /api/benchmark               Verified 247-window fusion benchmark summary JSON
  - GET  /api/benchmark/chart         2-panel benchmark PNG chart
  - GET  /api/benchmark/windows       Filterable per-window comparison rows (Rules vs 50/50 vs 80/20)
  - GET  /api/incidents               Persisted incident reports from incidents/reports/
  - GET  /api/incidents/snapshot/{fn} Safe snapshot image delivery (blocks path traversal)
  - GET  /api/demo/clips              Curated local surveillance clips discovered under demo_videos/
  - POST /api/alerts/test             Runs a test payload through sentinel.notifier.AlertNotifier
  - GET  /                            Serves web/index.html when present

Bind locally by default: uvicorn api.server:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import csv
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from sentinel.incident_reports import REPORT_DIR, load_reports
from sentinel.notifier import AlertNotifier, build_alert_payload
from sentinel.voting import AI_WEIGHT, RULE_WEIGHT

ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = ROOT / "evaluation" / "benchmark_results"
INCIDENTS_DIR = ROOT / "incidents"
DEMO_DIR = ROOT / "demo_videos"
WEB_DIR = ROOT / "web"


class TestAlertRequest(BaseModel):
    category: str = "SUSPICIOUS_LOITERING"
    track_id: int = 1
    severity: str = "HIGH"
    fused_score: Optional[float] = 85.0
    ai_classification: str = "suspicious"
    ai_summary: str = "Test dispatch from SENTINEL AI v2.0 API."


def check_ollama_status(timeout: float = 0.4) -> Dict[str, Any]:
    """Probe local Ollama HTTP endpoint without blocking startup or faking online state."""
    req = urllib.request.Request("http://127.0.0.1:11434/api/tags", method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
            models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
            return {"status": "online", "mode": "full_ai_fusion", "models": models}
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        return {
            "status": "degraded",
            "mode": "rules_only_fallback",
            "reason": f"Ollama unreachable: {exc}",
            "models": [],
        }


def _discover_demo_clips(demo_dir: Path = DEMO_DIR) -> list[Dict[str, Any]]:
    manifest = demo_dir / "MANIFEST.json"
    clips: list[Dict[str, Any]] = []
    if manifest.is_file():
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
            for item in data.get("files", []):
                rel = str(item.get("file", "")).replace("\\", "/")
                path = demo_dir / rel
                clips.append({
                    "id": path.stem,
                    "file": rel,
                    "group": item.get("group", "unknown"),
                    "original_label": item.get("original_label", "unknown"),
                    "exists": path.is_file(),
                })
        except (OSError, ValueError):
            pass

    # Include key Pixabay bridge false-alarm test clip if present
    bridge = demo_dir / "additional" / "pixabay_argument_50312.mp4"
    if bridge.is_file():
        clips.append({
            "id": bridge.stem,
            "file": "additional/pixabay_argument_50312.mp4",
            "group": "false_alarm_control",
            "original_label": "Benign Interaction",
            "exists": True,
        })
    return clips


def create_app(
    root_dir: Path = ROOT,
    ollama_probe: Optional[Callable[[], Dict[str, Any]]] = None,
    notifier: Optional[AlertNotifier] = None,
) -> FastAPI:
    app = FastAPI(title="SENTINEL AI v2.0 API", version="2.0.0-sprint")
    bench_dir = root_dir / "evaluation" / "benchmark_results"
    incidents_dir = root_dir / "incidents"
    report_dir = incidents_dir / "reports" if root_dir != ROOT else REPORT_DIR
    demo_dir = root_dir / "demo_videos"
    web_dir = root_dir / "web"
    probe_fn = ollama_probe or check_ollama_status
    active_notifier = notifier or AlertNotifier()

    @app.get("/api/health")
    def health() -> Dict[str, Any]:
        ollama = probe_fn()
        return {
            "service": "SENTINEL AI",
            "version": "2.0.0-sprint",
            "weights": {"ai": AI_WEIGHT, "rules": RULE_WEIGHT},
            "models": {
                "yolov9s.pt": (root_dir / "yolov9s.pt").is_file(),
                "yolov8n-pose.pt": (root_dir / "yolov8n-pose.pt").is_file(),
            },
            "ollama": ollama,
            "notifier_channels": active_notifier.configured_channels,
            "benchmark_ready": (bench_dir / "fusion_benchmark_summary.json").is_file(),
        }

    @app.get("/api/benchmark")
    def benchmark_summary() -> JSONResponse:
        summary_path = bench_dir / "fusion_benchmark_summary.json"
        if not summary_path.is_file():
            raise HTTPException(status_code=404, detail="Benchmark summary not generated yet.")
        return JSONResponse(json.loads(summary_path.read_text(encoding="utf-8")))

    @app.get("/api/benchmark/chart")
    def benchmark_chart() -> FileResponse:
        chart_path = bench_dir / "fusion_benchmark_chart.png"
        if not chart_path.is_file():
            raise HTTPException(status_code=404, detail="Benchmark chart not generated yet.")
        return FileResponse(chart_path, media_type="image/png")

    @app.get("/api/benchmark/windows")
    def benchmark_windows(
        suite: Optional[str] = Query(default=None),
        disagreement_only: bool = Query(default=False),
        q: Optional[str] = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> Dict[str, Any]:
        csv_path = bench_dir / "fusion_benchmark_windows.csv"
        if not csv_path.is_file():
            raise HTTPException(status_code=404, detail="Benchmark windows CSV not generated yet.")
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))

        if suite:
            rows = [r for r in rows if r.get("suite") == suite]
        if disagreement_only:
            rows = [r for r in rows if r.get("disagreement_type") != "none"]
        if q:
            needle = q.lower()
            rows = [r for r in rows if needle in f"{r.get('window_id', '')} {r.get('file', '')}".lower()]
        total = len(rows)
        return {"total": total, "returned": min(total, limit), "windows": rows[:limit]}

    @app.get("/api/incidents")
    def list_incidents(limit: int = Query(default=50, ge=1, le=200)) -> Dict[str, Any]:
        items = load_reports(report_dir) if report_dir.is_dir() else []
        out = []
        for item in reversed(items[-limit:]):
            snap = item.get("snapshot_path") or item.get("image_path") or ""
            snap_name = Path(snap).name if snap else None
            out.append({
                "id": item.get("id"),
                "category": item.get("category"),
                "severity": item.get("severity"),
                "track_id": item.get("track_id"),
                "source": item.get("source"),
                "date": item.get("date"),
                "time": item.get("time"),
                "summary": item.get("summary"),
                "acknowledged": bool(item.get("acknowledged")),
                "dismissed": bool(item.get("dismissed")),
                "snapshot_url": f"/api/incidents/snapshot/{snap_name}" if snap_name else None,
            })
        return {"total": len(items), "incidents": out}

    @app.get("/api/incidents/snapshot/{filename}")
    def incident_snapshot(filename: str) -> FileResponse:
        if "/" in filename or "\\" in filename or ".." in filename:
            raise HTTPException(status_code=400, detail="Invalid snapshot filename.")
        target = (incidents_dir / filename).resolve()
        if target.parent != incidents_dir.resolve() or not target.is_file():
            raise HTTPException(status_code=404, detail="Snapshot not found.")
        return FileResponse(target, media_type="image/jpeg")

    @app.get("/api/demo/clips")
    def demo_clips() -> Dict[str, Any]:
        clips = _discover_demo_clips(demo_dir)
        return {"total": len(clips), "clips": clips}

    @app.post("/api/alerts/test")
    def test_alert(req: TestAlertRequest) -> Dict[str, Any]:
        payload = build_alert_payload(
            event_category=req.category,
            track_id=req.track_id,
            severity=req.severity,
            fused_score=req.fused_score,
            ai_classification=req.ai_classification,
            ai_summary=req.ai_summary,
            source="API_Test",
        )
        return active_notifier.dispatch(payload)

    @app.get("/")
    def index():
        index_path = web_dir / "index.html"
        if index_path.is_file():
            return FileResponse(index_path, media_type="text/html")
        return {"message": "SENTINEL AI v2.0 API is running. Add web/index.html for the dashboard UI."}

    return app


app = create_app()
