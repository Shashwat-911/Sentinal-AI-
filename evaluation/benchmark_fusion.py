"""
SENTINEL AI — Quantitative Fusion Benchmark (Day 2 v2.0 Sprint)

Compares three decision policies deterministically over saved real inference
evidence windows (no fabricated labels and no fresh VLM calls required):
  1. Rules-Only (strict strong telemetry signals or safety_event; plus rule_vote == 1)
  2. Legacy 50/50 Equal Fusion (pre-alignment tie -> review_required on disagreement)
  3. SENTINEL AI v2 80/20 AI-Weighted Fusion (current sentinel.voting.classify_window)

Outputs compact, git-trackable artifacts under evaluation/benchmark_results/:
  - fusion_benchmark_windows.csv
  - fusion_benchmark_summary.json
  - fusion_benchmark_report.md
  - fusion_benchmark_chart.png
"""

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sentinel.risk import calculate_entity_risk
from sentinel.voting import AI_WEIGHT, RULE_WEIGHT, classify_window

STRONG_SIGNALS = {
    "SUSPICIOUS_LOITERING",
    "HIGH_CONFIDENCE_SUSPICIOUS",
    "REPEATED_MOVEMENT",
    "SUDDEN_RUNNING",
    "LONG_DWELL",
}

DEFAULT_SUITES = {
    "paired_25": ROOT / "evaluation" / "context_review" / "paired_25_v2_audited",
    "diversity_50": ROOT / "evaluation" / "context_review" / "diversity_50_audited",
}
DEFAULT_OUT_DIR = ROOT / "evaluation" / "benchmark_results"


def discover_window_files(suite_name, suite_dir):
    """Return sorted saved inference window JSON files for an audited suite."""
    suite_dir = Path(suite_dir)
    if not suite_dir.is_dir():
        return []
    if suite_name == "paired_25":
        return sorted(
            p for p in suite_dir.glob("*.json")
            if p.name != "audit_summary.json"
        )
    if suite_name == "diversity_50":
        return sorted(
            p for p in suite_dir.rglob("*.json")
            if p.parent != suite_dir
        )
    return sorted(
        p for p in suite_dir.rglob("*.json")
        if p.name not in {"audit_summary.json", "audit_metadata.json", "changes.json",
                          "report_issues.json", "visual_triage.json"}
    )


def legacy_equal_vote(report, packet, v80=None):
    """Reproduce the pre-alignment 50/50 equal-weight fusion decision."""
    if v80 is None:
        v80 = classify_window(report, packet)
    ai_vote = v80["ai_vote"]
    rule_vote = v80["rule_vote"]
    safety = report.get("classification") == "safety_concern" or bool(packet.get("safety_event"))
    if safety:
        verdict = "safety_concern"
    elif ai_vote is not None and rule_vote is not None:
        if ai_vote != rule_vote:
            verdict = "review_required"
        else:
            verdict = "suspicious" if ai_vote == 1 else "not_suspicious"
    elif rule_vote is None and ai_vote == 1:
        verdict = "suspicious"
    else:
        verdict = "uncertain"

    if v80["incomplete_window_coverage"] and verdict == "not_suspicious":
        verdict = "uncertain"
    return verdict


def evaluate_record(suite_name, window_id, record):
    """Evaluate one saved (window, report, packet) record under all three policies."""
    report = record.get("report", {})
    packet = record.get("packet", {})
    window = record.get("window", {})
    v80 = classify_window(report, packet)
    v50 = legacy_equal_vote(report, packet, v80)

    people = [p for e in packet.get("evidence", []) for p in e.get("people", [])]
    observed_signals = sorted({s for p in people for s in p.get("signals", [])})
    strong_signal_triggered = bool((set(observed_signals) & STRONG_SIGNALS) or packet.get("safety_event"))
    rule_vote = v80["rule_vote"]
    ai_vote = v80["ai_vote"]
    ai_cls = report.get("classification", "unknown")

    if rule_vote == 1 and ai_vote == 0:
        disagreement_type = "rule_only_alert_vs_ai_benign"
    elif rule_vote == 0 and ai_vote == 1:
        disagreement_type = "ai_suspicious_vs_rule_benign"
    else:
        disagreement_type = "none"

    file_rel = str(window.get("file", window_id)).replace("\\", "/")
    is_normal_source = (
        "normal/" in file_rel.lower()
        or "normal_videos" in file_rel.lower()
        or Path(file_rel).stem.lower() in {
            "pixabay_argument_50312",
            "pixabay_city_walk_31822",
            "pixabay_crosswalk_crowd_3630",
            "pixabay_mall_crowd_6387",
            "pixabay_night_walk_331127",
            "pixabay_parking_man_85427",
            "pixabay_street_crowd_1694",
            "pixabay_urban_walk_30667",
        }
    )

    return {
        "suite": suite_name,
        "window_id": window_id,
        "file": file_rel,
        "start_s": window.get("start"),
        "end_s": window.get("end"),
        "subject_scope": report.get("subject_scope", "unclear"),
        "source_group": "normal_control_or_benign_walk" if is_normal_source else "anomaly_or_review_category",
        "rule_assessment": packet.get("rule_assessment", "unknown"),
        "strong_signal_triggered": strong_signal_triggered,
        "observed_signals": ";".join(observed_signals),
        "safety_event": bool(packet.get("safety_event")),
        "rule_vote": rule_vote,
        "ai_classification": ai_cls,
        "ai_vote": ai_vote,
        "incomplete_coverage": v80["incomplete_window_coverage"],
        "legacy_50_50": v50,
        "sentinel_80_20": v80["classification"],
        "concern_vote_percent_80_20": v80["concern_vote_percent"],
        "disagreement_type": disagreement_type,
    }


def _pct(num, den):
    return round((100.0 * num / den), 2) if den else 0.0


def summarize_rows(rows):
    """Aggregate metrics honestly across all evaluated windows and per suite."""
    total = len(rows)
    by_suite = {}
    for suite in sorted({r["suite"] for r in rows}):
        s_rows = [r for r in rows if r["suite"] == suite]
        by_suite[suite] = _aggregate_subset(s_rows)

    normal_rows = [r for r in rows if r["source_group"] == "normal_control_or_benign_walk"]
    overall = _aggregate_subset(rows)

    # Disagreement breakdown
    rule_vs_ai_benign = sum(1 for r in rows if r["disagreement_type"] == "rule_only_alert_vs_ai_benign")
    ai_susp_vs_rule_benign = sum(1 for r in rows if r["disagreement_type"] == "ai_suspicious_vs_rule_benign")
    overridden_to_not_susp = sum(
        1 for r in rows
        if r["disagreement_type"] == "rule_only_alert_vs_ai_benign"
        and r["sentinel_80_20"] == "not_suspicious"
    )
    overridden_held_uncertain = sum(
        1 for r in rows
        if r["disagreement_type"] == "rule_only_alert_vs_ai_benign"
        and r["sentinel_80_20"] == "uncertain"
    )
    caught_ai_susp = sum(
        1 for r in rows
        if r["disagreement_type"] == "ai_suspicious_vs_rule_benign"
        and r["sentinel_80_20"] == "suspicious"
    )

    # Representative track-level risk score delta via sentinel.risk.calculate_entity_risk
    risk_examples = []
    for label, threats, behavior_state in [
        ("REPEATED_MOVEMENT", {"REPEATED_MOVEMENT"}, "MEDIUM"),
        ("SUDDEN_RUNNING", {"SUDDEN_RUNNING"}, "HIGH"),
        ("SUSPICIOUS_LOITERING", {"SUSPICIOUS_LOITERING"}, "ALERT"),
        ("HIGH_CONFIDENCE_SUSPICIOUS", {"HIGH_CONFIDENCE_SUSPICIOUS"}, "CRITICAL"),
        ("POSSIBLE_FALL (safety)", {"POSSIBLE_FALL"}, "NORMAL"),
    ]:
        track = {
            "track_id": 1,
            "class_name": "person",
            "active_threats": set(threats),
            "behavior_state": behavior_state,
            "suspicion_score": 0,
        }
        r_score, r_tier, _ = calculate_entity_risk(track, ai_context=None)
        f_score, f_tier, _ = calculate_entity_risk(track, ai_context={"classification": "not_suspicious"})
        risk_examples.append({
            "signal": label,
            "rules_only_score": r_score,
            "rules_only_tier": r_tier,
            "fused_when_ai_benign_score": f_score,
            "fused_when_ai_benign_tier": f_tier,
            "suppressed": f_score < r_score,
        })

    return {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "weights": {"ai_weight": AI_WEIGHT, "rule_weight": RULE_WEIGHT},
        "total_windows": total,
        "methodology_note": (
            "Deterministic policy replay over saved real inference windows from "
            "paired_25_v2_audited and diversity_50_audited. Dataset category names are "
            "not per-window ground truth; metrics measure policy behavior, discrepancy "
            "resolution, safety-event retention, and fail-safe coverage handling."
        ),
        "overall": overall,
        "by_suite": by_suite,
        "normal_control_subset": _aggregate_subset(normal_rows),
        "disagreements": {
            "rule_concern_vs_ai_benign_total": rule_vs_ai_benign,
            "resolved_to_not_suspicious_80_20": overridden_to_not_susp,
            "held_uncertain_due_to_incomplete_coverage": overridden_held_uncertain,
            "ai_suspicious_vs_rule_benign_total": ai_susp_vs_rule_benign,
            "elevated_to_suspicious_80_20": caught_ai_susp,
        },
        "risk_score_alignment_examples": risk_examples,
    }


def _aggregate_subset(rows):
    n = len(rows)
    legacy_counts = dict(Counter(r["legacy_50_50"] for r in rows))
    fused_counts = dict(Counter(r["sentinel_80_20"] for r in rows))
    ai_counts = dict(Counter(r["ai_classification"] for r in rows))

    strong_sig = sum(1 for r in rows if r["strong_signal_triggered"])
    rule_vote_1 = sum(1 for r in rows if r["rule_vote"] == 1)
    rule_vote_0 = sum(1 for r in rows if r["rule_vote"] == 0)
    rule_vote_none = sum(1 for r in rows if r["rule_vote"] is None)
    in_scope = rule_vote_1 + rule_vote_0
    incomplete = sum(1 for r in rows if r["incomplete_coverage"])

    safety_ai = sum(1 for r in rows if r["ai_classification"] == "safety_concern" or r["safety_event"])
    safety_fused = fused_counts.get("safety_concern", 0)
    susp_ai = sum(1 for r in rows if r["ai_classification"] == "suspicious")
    susp_legacy = legacy_counts.get("suspicious", 0)
    susp_fused = fused_counts.get("suspicious", 0)
    review_legacy = legacy_counts.get("review_required", 0)
    review_fused = fused_counts.get("review_required", 0)

    return {
        "windows": n,
        "in_scope_person_windows": in_scope,
        "incomplete_coverage_windows": incomplete,
        "rules_only_strong_signal_flagged": strong_sig,
        "rules_only_strong_signal_pct": _pct(strong_sig, n),
        "rules_only_vote_concern": rule_vote_1,
        "rules_only_vote_concern_pct_of_all": _pct(rule_vote_1, n),
        "rules_only_vote_concern_pct_of_in_scope": _pct(rule_vote_1, in_scope),
        "rule_vote_abstain": rule_vote_none,
        "ai_classification_counts": ai_counts,
        "legacy_50_50_counts": legacy_counts,
        "sentinel_80_20_counts": fused_counts,
        "review_required_legacy": review_legacy,
        "review_required_80_20": review_fused,
        "discrepancy_reduction_pct": _pct(review_legacy - review_fused, review_legacy) if review_legacy else 0.0,
        "safety_source_count": safety_ai,
        "safety_retained_80_20": safety_fused,
        "safety_retention_pct": _pct(safety_fused, safety_ai) if safety_ai else 100.0,
        "ai_suspicious_source_count": susp_ai,
        "suspicious_retained_legacy": susp_legacy,
        "suspicious_retained_80_20": susp_fused,
        "suspicious_retention_pct_80_20": _pct(susp_fused, susp_ai) if susp_ai else 100.0,
    }


def write_chart(summary, chart_path):
    """Render a crisp 2-panel comparison PNG suitable for Pitch Deck & README."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    overall = summary["overall"]
    norm = summary["normal_control_subset"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=160)
    fig.patch.set_facecolor("#0F172A")
    for ax in (ax1, ax2):
        ax.set_facecolor("#1E293B")
        ax.tick_params(colors="#E2E8F0", labelsize=9)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color("#475569")
        ax.yaxis.grid(True, linestyle="--", alpha=0.25, color="#94A3B8")
        ax.set_axisbelow(True)

    # Panel 1: Overall outcome comparison (N = total windows)
    labels = ["Rules-Only\n(Flagged)", "Legacy 50/50\n(Review Req.)", "SENTINEL 80/20\n(Review Req.)",
              "Legacy 50/50\n(Cleared)", "SENTINEL 80/20\n(Cleared)"]
    values = [
        overall["rules_only_vote_concern"],
        overall["review_required_legacy"],
        overall["review_required_80_20"],
        overall["legacy_50_50_counts"].get("not_suspicious", 0),
        overall["sentinel_80_20_counts"].get("not_suspicious", 0),
    ]
    colors = ["#EF4444", "#F59E0B", "#14B8A6", "#64748B", "#22C55E"]
    bars1 = ax1.bar(labels, values, color=colors, width=0.62, edgecolor="#0F172A", linewidth=0.8)
    ax1.set_title(
        f"Policy Outcomes Across {summary['total_windows']} Saved Evidence Windows",
        color="#F8FAFC", fontsize=11, fontweight="bold", pad=12
    )
    ax1.set_ylabel("Number of Evidence Windows", color="#CBD5E1", fontsize=9.5)
    ax1.set_ylim(0, max(values + [10]) * 1.18)
    for bar, val in zip(bars1, values):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 3, f"{val}",
                 ha="center", va="bottom", color="#F8FAFC", fontsize=9.5, fontweight="bold")
    ax1.tick_params(axis="x", labelsize=7.8)

    # Panel 2: Track-level HUD Risk Score Alignment (when AI = not_suspicious)
    risk_rows = summary["risk_score_alignment_examples"]
    sig_labels = [
        "Repeated\nMove", "Sudden\nRunning", "Loitering\nAlert", "Critical\nRule", "Possible\nFall*"
    ]
    r_scores = [r["rules_only_score"] for r in risk_rows]
    f_scores = [r["fused_when_ai_benign_score"] for r in risk_rows]
    x = list(range(len(sig_labels)))
    w = 0.36
    b_r = ax2.bar([i - w / 2 for i in x], r_scores, width=w, color="#EF4444", label="Rules-Only Score")
    b_f = ax2.bar([i + w / 2 for i in x], f_scores, width=w, color="#14B8A6", label="80/20 Score (AI Benign)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(sig_labels, fontsize=8.3)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("HUD Risk Score (0–100)", color="#CBD5E1", fontsize=9.5)
    ax2.set_title("Risk Alignment When AI Sees Benign Context\n(*POSSIBLE_FALL never suppressed)",
                  color="#F8FAFC", fontsize=10.5, fontweight="bold", pad=10)
    for bar, val in zip(b_r, r_scores):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 2, f"{val}",
                 ha="center", va="bottom", color="#FCA5A5", fontsize=8.2, fontweight="bold")
    for bar, val in zip(b_f, f_scores):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 2, f"{val}",
                 ha="center", va="bottom", color="#5EEAD4", fontsize=8.2, fontweight="bold")
    ax2.legend(facecolor="#0F172A", edgecolor="#475569", labelcolor="#E2E8F0", fontsize=8.2, loc="upper left")

    fig.suptitle(
        f"SENTINEL AI v2.0 — Fusion Benchmark  |  Normal/Benign Subset Cleared: "
        f"{norm['sentinel_80_20_counts'].get('not_suspicious', 0)}/{norm['windows']}  "
        f"|  Safety Retention: {overall['safety_retained_80_20']}/{overall['safety_source_count']} "
        f"({overall['safety_retention_pct']:.0f}%)",
        color="#38BDF8", fontsize=10.5, fontweight="bold", y=0.98
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chart_path, facecolor=fig.get_facecolor(), dpi=160)
    plt.close(fig)


def write_markdown_report(summary, md_path):
    """Write a concise, transparent Markdown summary table."""
    o = summary["overall"]
    n = summary["normal_control_subset"]
    d = summary["disagreements"]
    lines = [
        "# SENTINEL AI — Quantitative Fusion Benchmark Report",
        "",
        f"> Generated: `{summary['generated_at_utc']}`  ",
        f"> Weights: **AI {round(AI_WEIGHT * 100)}% / Rules {round(RULE_WEIGHT * 100)}%** (`sentinel/voting.py`)  ",
        f"> Sample: **{summary['total_windows']} saved evidence windows** "
        + ", ".join(f"`{k}`: {v['windows']}" for k, v in summary["by_suite"].items()),
        "",
        "## Methodology & Scope Honesty",
        summary["methodology_note"],
        "",
        "## Overall Policy Comparison",
        "",
        "| Metric | Rules-Only | Legacy 50/50 | SENTINEL AI 80/20 |",
        "| :--- | :---: | :---: | :---: |",
        f"| Rule-concern / flagged windows (all {o['windows']}) | {o['rules_only_vote_concern']} ({o['rules_only_vote_concern_pct_of_all']}%) | — | — |",
        f"| Strong-telemetry signal or safety_event | {o['rules_only_strong_signal_flagged']} ({o['rules_only_strong_signal_pct']}%) | — | — |",
        f"| Unresolved `review_required` discrepancies | — | **{o['review_required_legacy']}** | **{o['review_required_80_20']}** (−{o['discrepancy_reduction_pct']}%) |",
        f"| Resolved `not_suspicious` windows | — | {o['legacy_50_50_counts'].get('not_suspicious', 0)} | **{o['sentinel_80_20_counts'].get('not_suspicious', 0)}** |",
        f"| Visual `suspicious` retained (of {o['ai_suspicious_source_count']}) | — | {o['suspicious_retained_legacy']} | **{o['suspicious_retained_80_20']}** ({o['suspicious_retention_pct_80_20']}%) |",
        f"| `safety_concern` retained (of {o['safety_source_count']}) | — | {o['legacy_50_50_counts'].get('safety_concern', 0)} | **{o['safety_retained_80_20']}** ({o['safety_retention_pct']}%) |",
        f"| `uncertain` (incl. {o['incomplete_coverage_windows']} incomplete-coverage windows) | — | {o['legacy_50_50_counts'].get('uncertain', 0)} | {o['sentinel_80_20_counts'].get('uncertain', 0)} |",
        "",
        "## Per-Suite Breakdown",
        "",
        "| Suite | Windows | Rules Concern | Legacy 50/50 `review_required` | 80/20 `not_suspicious` | 80/20 `suspicious` | 80/20 `safety_concern` | 80/20 `uncertain` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for suite, s in summary["by_suite"].items():
        fc = s["sentinel_80_20_counts"]
        lines.append(
            f"| `{suite}` | {s['windows']} | {s['rules_only_vote_concern']} | "
            f"{s['review_required_legacy']} | {fc.get('not_suspicious', 0)} | "
            f"{fc.get('suspicious', 0)} | {fc.get('safety_concern', 0)} | {fc.get('uncertain', 0)} |"
        )
    lines.extend([
        "",
        "## Normal / Benign Control Subset",
        f"- Windows in subset (`Normal_Videos*` + benign Pixabay walk/crowd/bridge clips): **{n['windows']}**",
        f"- Rules-only flagged: **{n['rules_only_vote_concern']}** ({n['rules_only_vote_concern_pct_of_all']}%)",
        f"- Legacy 50/50 `review_required`: **{n['review_required_legacy']}** → 80/20 `review_required`: **{n['review_required_80_20']}**",
        f"- Resolved `not_suspicious`: Legacy 50/50 **{n['legacy_50_50_counts'].get('not_suspicious', 0)}** → SENTINEL 80/20 **{n['sentinel_80_20_counts'].get('not_suspicious', 0)}**",
        "",
        "## Disagreement Resolution Detail",
        f"- `Rule=1` vs `AI=0` (rule alert on benign AI scene): **{d['rule_concern_vs_ai_benign_total']}** "
        f"→ **{d['resolved_to_not_suspicious_80_20']}** cleared to `not_suspicious`, "
        f"**{d['held_uncertain_due_to_incomplete_coverage']}** kept `uncertain` (fail-safe: incomplete window coverage).",
        f"- `Rule=0` vs `AI=1` (AI suspicious missed by rules): **{d['ai_suspicious_vs_rule_benign_total']}** "
        f"→ **{d['elevated_to_suspicious_80_20']}** elevated to `suspicious`.",
        "",
        "## Track-Level Risk Score Alignment (`sentinel/risk.py`)",
        "",
        "| Trigger Signal | Rules-Only | 80/20 Fused (when AI = `not_suspicious`) | Suppressed? |",
        "| :--- | :---: | :---: | :---: |",
    ])
    for r in summary["risk_score_alignment_examples"]:
        lines.append(
            f"| `{r['signal']}` | {r['rules_only_score']} ({r['rules_only_tier']}) | "
            f"{r['fused_when_ai_benign_score']} ({r['fused_when_ai_benign_tier']}) | "
            f"{'Yes' if r['suppressed'] else 'No (safety preserved)'} |"
        )
    lines.extend([
        "",
        "![SENTINEL AI Fusion Benchmark Chart](fusion_benchmark_chart.png)",
        "",
    ])
    md_path.write_text("\n".join(lines), encoding="utf-8")


def run_benchmark(suites=None, out_dir=DEFAULT_OUT_DIR, generate_chart=True):
    suites = suites or DEFAULT_SUITES
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for suite_name, suite_dir in suites.items():
        for path in discover_window_files(suite_name, suite_dir):
            record = json.loads(path.read_text(encoding="utf-8"))
            window_id = f"{path.parent.name}/{path.stem}" if suite_name == "diversity_50" else path.stem
            rows.append(evaluate_record(suite_name, window_id, record))

    if not rows:
        raise FileNotFoundError(
            "No audited evaluation window JSON files found. "
            "Expected evaluation/context_review/{paired_25_v2_audited,diversity_50_audited}."
        )

    csv_path = out_dir / "fusion_benchmark_windows.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = summarize_rows(rows)
    json_path = out_dir / "fusion_benchmark_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_path = out_dir / "fusion_benchmark_report.md"
    write_markdown_report(summary, md_path)

    chart_path = out_dir / "fusion_benchmark_chart.png"
    if generate_chart:
        write_chart(summary, chart_path)

    return summary, {
        "csv": csv_path,
        "json": json_path,
        "markdown": md_path,
        "chart": chart_path if generate_chart else None,
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark Rules-Only vs 50/50 vs 80/20 AI Fusion.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--no-chart", action="store_true")
    args = parser.parse_args()

    summary, paths = run_benchmark(out_dir=args.out_dir, generate_chart=not args.no_chart)
    o = summary["overall"]
    print(f"Benchmark complete across {summary['total_windows']} saved windows.")
    print(f"  Rules-only concern votes: {o['rules_only_vote_concern']} ({o['rules_only_vote_concern_pct_of_all']}%)")
    print(f"  Legacy 50/50 review_required: {o['review_required_legacy']} -> 80/20: {o['review_required_80_20']}")
    print(f"  Cleared not_suspicious: Legacy 50/50 {o['legacy_50_50_counts'].get('not_suspicious', 0)} -> 80/20 {o['sentinel_80_20_counts'].get('not_suspicious', 0)}")
    print(f"  Safety retained: {o['safety_retained_80_20']}/{o['safety_source_count']} ({o['safety_retention_pct']}%)")
    for k, p in paths.items():
        if p is not None:
            print(f"  Wrote {k}: {p}")


if __name__ == "__main__":
    main()
