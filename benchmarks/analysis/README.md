# Benchmark Analysis Tools (`benchmarks/analysis/`)

This directory contains analysis utilities built on top of stored benchmark reports in `benchmarks/results/`.

## Runtime vs. Score & GPU Estimate (`runtime_vs_score.py` — Deliverable T3)

`benchmarks/analysis/runtime_vs_score.py` pairs each model's evaluation report (`<model>_<dataset>_evaluation_report.json`) with its runtime telemetry (`<model>_<dataset>_runtime.json`) and optional `benchmarks/results/run_all/run_all_status.json` log — without retraining any models — to produce:

1. **Runtime vs. Composite Score Table:** Mean composite score, median/mean wall-clock runtime, score-per-minute efficiency, peak RAM, and runtime tier (`fast < 60s`, `medium 60–600s`, `slow >= 600s`).
2. **Pareto Frontier:** Highlights non-dominated models on the `(runtime, score)` trade-off plane (fast statistical/tree models vs. slower neural/diffusion/LLM models).
3. **GPU Request Estimate:** Scales pending, failed, or timed-out cells (`GReaT`, `REaLTabFormer`, `TabSyn`, `TabDDPM`, etc.) from completed smaller datasets (or conservative family profiles when no smaller CPU run exists) to estimate total CPU hours, raw/buffered GPU hours, required VRAM (GB), and 2-hour protocol compliance.

### Usage (from repository root)

```bash
# Compact terminal summary
python benchmarks/analysis/runtime_vs_score.py

# Markdown tables ready for the benchmark report or GPU request
python benchmarks/analysis/runtime_vs_score.py --markdown

# Save Markdown report to disk
python benchmarks/analysis/runtime_vs_score.py --markdown --output benchmarks/analysis/runtime_vs_score_report.md

# Export cell-level CSV or structured JSON
python benchmarks/analysis/runtime_vs_score.py --csv
python benchmarks/analysis/runtime_vs_score.py --json
```
