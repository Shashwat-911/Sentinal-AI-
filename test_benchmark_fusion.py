import json
import tempfile
import unittest
from pathlib import Path

from evaluation.benchmark_fusion import evaluate_record, run_benchmark, summarize_rows


class FusionBenchmarkTests(unittest.TestCase):
    def _sample_record(self, file_name, ai_cls, rule_assessment="review", signals=None,
                       safety_event=False, req_start=0, ev_time=0):
        return {
            "window": {"file": file_name, "start": req_start, "end": req_start + 20},
            "report": {"subject_scope": "people", "classification": ai_cls},
            "packet": {
                "rule_assessment": rule_assessment,
                "safety_event": safety_event,
                "requested_window": {"start": req_start, "end": req_start + 20},
                "evidence": [{
                    "time": ev_time,
                    "people": [{"track_id": 1, "signals": signals or [], "behavior": "MEDIUM"}],
                }],
            },
        }

    def test_rule_alarm_overridden_by_ai_benign(self):
        rec = self._sample_record("additional/pixabay_argument_50312.mp4", "not_suspicious", signals=["REPEATED_MOVEMENT"])
        row = evaluate_record("paired_25", "pixabay_argument_50312", rec)
        self.assertEqual(row["legacy_50_50"], "review_required")
        self.assertEqual(row["sentinel_80_20"], "not_suspicious")
        self.assertEqual(row["concern_vote_percent_80_20"], 20)
        self.assertEqual(row["disagreement_type"], "rule_only_alert_vs_ai_benign")

    def test_ai_suspicious_elevated_even_when_rule_benign(self):
        rec = self._sample_record("Burglary/Burglary005_x264.mp4", "suspicious", rule_assessment="observe")
        row = evaluate_record("diversity_50", "Burglary005_x264/0", rec)
        self.assertEqual(row["legacy_50_50"], "review_required")
        self.assertEqual(row["sentinel_80_20"], "suspicious")
        self.assertEqual(row["disagreement_type"], "ai_suspicious_vs_rule_benign")

    def test_safety_and_incomplete_coverage_guards(self):
        safety_rec = self._sample_record("RoadAccidents/001.mp4", "safety_concern", safety_event=True)
        self.assertEqual(evaluate_record("paired_25", "acc", safety_rec)["sentinel_80_20"], "safety_concern")

        gap_rec = self._sample_record("Arson/Arson053_x264.mp4", "not_suspicious", req_start=200, ev_time=225)
        gap_row = evaluate_record("diversity_50", "arson_gap", gap_rec)
        self.assertTrue(gap_row["incomplete_coverage"])
        self.assertEqual(gap_row["sentinel_80_20"], "uncertain")

    def test_summarize_and_run_benchmark_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            paired = tmp_path / "paired_25"
            out = tmp_path / "out"
            paired.mkdir()
            (paired / "pixabay_argument_50312.json").write_text(
                json.dumps(self._sample_record("additional/pixabay_argument_50312.mp4", "not_suspicious", signals=["REPEATED_MOVEMENT"])),
                encoding="utf-8",
            )
            (paired / "acc.json").write_text(
                json.dumps(self._sample_record("context_safety/RoadAccidents001_x264.mp4", "safety_concern", safety_event=True)),
                encoding="utf-8",
            )
            summary, paths = run_benchmark(suites={"paired_25": paired}, out_dir=out, generate_chart=False)
            self.assertEqual(summary["total_windows"], 2)
            self.assertEqual(summary["overall"]["review_required_legacy"], 1)
            self.assertEqual(summary["overall"]["review_required_80_20"], 0)
            self.assertEqual(summary["overall"]["safety_retention_pct"], 100.0)
            self.assertTrue(paths["csv"].is_file())
            self.assertTrue(paths["json"].is_file())
            self.assertTrue(paths["markdown"].is_file())


if __name__ == "__main__":
    unittest.main()
