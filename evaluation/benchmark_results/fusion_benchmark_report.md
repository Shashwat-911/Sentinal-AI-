# SENTINEL AI — Quantitative Fusion Benchmark Report

> Generated: `2026-12-22T17:39:47Z`  
> Weights: **AI 80% / Rules 20%** (`sentinel/voting.py`)  
> Sample: **247 saved evidence windows** `diversity_50`: 222, `paired_25`: 25

## Methodology & Scope Honesty
Deterministic policy replay over saved real inference windows from paired_25_v2_audited and diversity_50_audited. Dataset category names are not per-window ground truth; metrics measure policy behavior, discrepancy resolution, safety-event retention, and fail-safe coverage handling.

## Overall Policy Comparison

| Metric | Rules-Only | Legacy 50/50 | SENTINEL AI 80/20 |
| :--- | :---: | :---: | :---: |
| Rule-concern / flagged windows (all 247) | 147 (59.51%) | — | — |
| Strong-telemetry signal or safety_event | 146 (59.11%) | — | — |
| Unresolved `review_required` discrepancies | — | **128** | **0** (−100.0%) |
| Resolved `not_suspicious` windows | — | 22 | **143** |
| Visual `suspicious` retained (of 13) | — | 12 | **13** (100.0%) |
| `safety_concern` retained (of 13) | — | 13 | **13** (100.0%) |
| `uncertain` (incl. 20 incomplete-coverage windows) | — | 72 | 78 |

## Per-Suite Breakdown

| Suite | Windows | Rules Concern | Legacy 50/50 `review_required` | 80/20 `not_suspicious` | 80/20 `suspicious` | 80/20 `safety_concern` | 80/20 `uncertain` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `diversity_50` | 222 | 129 | 115 | 128 | 11 | 9 | 74 |
| `paired_25` | 25 | 18 | 13 | 15 | 2 | 4 | 4 |

## Normal / Benign Control Subset
- Windows in subset (`Normal_Videos*` + benign Pixabay walk/crowd/bridge clips): **72**
- Rules-only flagged: **51** (70.83%)
- Legacy 50/50 `review_required`: **51** → 80/20 `review_required`: **0**
- Resolved `not_suspicious`: Legacy 50/50 **5** → SENTINEL 80/20 **55**

## Disagreement Resolution Detail
- `Rule=1` vs `AI=0` (rule alert on benign AI scene): **127** → **121** cleared to `not_suspicious`, **6** kept `uncertain` (fail-safe: incomplete window coverage).
- `Rule=0` vs `AI=1` (AI suspicious missed by rules): **1** → **1** elevated to `suspicious`.

## Track-Level Risk Score Alignment (`sentinel/risk.py`)

| Trigger Signal | Rules-Only | 80/20 Fused (when AI = `not_suspicious`) | Suppressed? |
| :--- | :---: | :---: | :---: |
| `REPEATED_MOVEMENT` | 45 (MEDIUM) | 9 (NORMAL) | Yes |
| `SUDDEN_RUNNING` | 65 (MEDIUM) | 13 (NORMAL) | Yes |
| `SUSPICIOUS_LOITERING` | 75 (HIGH) | 15 (NORMAL) | Yes |
| `HIGH_CONFIDENCE_SUSPICIOUS` | 100 (CRITICAL) | 20 (NORMAL) | Yes |
| `POSSIBLE_FALL (safety)` | 50 (MEDIUM) | 50 (MEDIUM) | No (safety preserved) |

![SENTINEL AI Fusion Benchmark Chart](fusion_benchmark_chart.png)
