import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from api.server import create_app
from sentinel.notifier import AlertNotifier


class ApiServerTests(unittest.TestCase):
    def _build_client(self, tmp_path: Path, ollama_online: bool = False):
        bench = tmp_path / "evaluation" / "benchmark_results"
        bench.mkdir(parents=True)
        (bench / "fusion_benchmark_summary.json").write_text(
            json.dumps({"total_windows": 2, "overall": {"review_required_80_20": 0}}), encoding="utf-8"
        )
        (bench / "fusion_benchmark_windows.csv").write_text(
            "suite,window_id,file,disagreement_type,legacy_50_50,sentinel_80_20\n"
            "paired_25,pixabay_argument_50312,additional/pixabay_argument_50312.mp4,rule_only_alert_vs_ai_benign,review_required,not_suspicious\n"
            "paired_25,RoadAccidents001_x264,context_safety/RoadAccidents001_x264.mp4,none,safety_concern,safety_concern\n",
            encoding="utf-8",
        )
        inc = tmp_path / "incidents"
        rep = inc / "reports"
        rep.mkdir(parents=True)
        (inc / "snap_1.jpg").write_bytes(b"\xff\xd8\xff\xd9")
        (rep / "r1.json").write_text(
            json.dumps({
                "category": "REPEATED_MOVEMENT",
                "summary": "Test movement",
                "source": "Video",
                "track_id": 2,
                "severity": "HIGH",
                "time": "12:00:00",
                "date": "2026-12-26",
                "object_label": "PERSON #2",
                "class_name": "person",
                "acknowledged": False,
                "dismissed": False,
                "snapshot_path": str(inc / "snap_1.jpg"),
            }),
            encoding="utf-8",
        )
        probe = lambda: (
            {"status": "online", "mode": "full_ai_fusion", "models": ["qwen3-vl:4b-instruct"]}
            if ollama_online
            else {"status": "degraded", "mode": "rules_only_fallback", "models": []}
        )
        notifier = AlertNotifier(webhook_url="", telegram_token="", telegram_chat_id="")
        app = create_app(root_dir=tmp_path, ollama_probe=probe, notifier=notifier)
        return TestClient(app)

    def test_health_surfaces_degraded_ollama_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = self._build_client(Path(tmp), ollama_online=False)
            res = client.get("/api/health")
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertEqual(body["ollama"]["status"], "degraded")
            self.assertEqual(body["ollama"]["mode"], "rules_only_fallback")
            self.assertEqual(body["weights"], {"ai": 0.8, "rules": 0.2})

    def test_benchmark_and_window_filters(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = self._build_client(Path(tmp))
            s = client.get("/api/benchmark")
            self.assertEqual(s.status_code, 200)
            self.assertEqual(s.json()["total_windows"], 2)

            w = client.get("/api/benchmark/windows?disagreement_only=true")
            self.assertEqual(w.status_code, 200)
            self.assertEqual(w.json()["total"], 1)
            self.assertEqual(w.json()["windows"][0]["sentinel_80_20"], "not_suspicious")

    def test_incidents_and_snapshot_traversal_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = self._build_client(Path(tmp))
            inc = client.get("/api/incidents")
            self.assertEqual(inc.status_code, 200)
            self.assertEqual(inc.json()["total"], 1)

            ok = client.get("/api/incidents/snapshot/snap_1.jpg")
            self.assertEqual(ok.status_code, 200)

            bad = client.get("/api/incidents/snapshot/..%2Fsecret.txt")
            self.assertIn(bad.status_code, (400, 404))

    def test_alert_test_endpoint_reports_unconfigured(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = self._build_client(Path(tmp))
            res = client.post("/api/alerts/test", json={"category": "POSSIBLE_FALL", "ai_classification": "not_suspicious"})
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json()["status"], "unconfigured")


if __name__ == "__main__":
    unittest.main()
