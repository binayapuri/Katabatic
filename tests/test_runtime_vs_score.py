"""Unit tests for benchmarks/analysis/runtime_vs_score.py (Deliverable T3)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.analysis.runtime_vs_score import (
    estimate_gpu_requirements,
    format_csv_records,
    format_markdown_report,
    load_benchmark_records,
    main,
    pareto_frontier,
    summarize_by_model,
)


def _write_script(examples_dir: Path, model: str, dataset: str) -> None:
    model_dir = examples_dir / model
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / f"run_{model}_{dataset}.py").write_text("# stub\n", encoding="utf-8")


def _write_cell(
    results_dir: Path,
    model: str,
    dataset: str,
    *,
    score: float | None = None,
    total_seconds: float | None = None,
    status: str = "completed",
    peak_ram_gb: float | None = 1.2,
    gpu_memory_gb: float | None = None,
    accelerator: str = "CPU only",
) -> None:
    cell_dir = results_dir / dataset / model
    cell_dir.mkdir(parents=True, exist_ok=True)
    if score is not None:
        report = {"composite_score": score}
        (cell_dir / f"{model}_{dataset}_evaluation_report.json").write_text(
            json.dumps(report),
            encoding="utf-8",
        )
    if total_seconds is not None or status != "completed":
        runtime = {
            "model": model,
            "dataset": dataset,
            "status": status,
            "total_seconds": total_seconds,
            "preprocess_seconds": 0.5,
            "model_seconds": (total_seconds - 1.0)
            if total_seconds is not None and total_seconds >= 1.0
            else total_seconds,
            "evaluate_seconds": 0.5,
            "peak_ram_gb": peak_ram_gb,
            "gpu_memory_gb": gpu_memory_gb,
            "hardware": {"accelerator": accelerator},
        }
        (cell_dir / f"{model}_{dataset}_runtime.json").write_text(
            json.dumps(runtime),
            encoding="utf-8",
        )


def test_load_benchmark_records_pairs_scores_runtimes_and_timeouts(tmp_path: Path):
    examples_dir = tmp_path / "examples"
    results_dir = tmp_path / "results"

    _write_script(examples_dir, "kde", "car")
    _write_script(examples_dir, "great", "car")
    _write_script(examples_dir, "great", "adult")

    _write_cell(results_dir, "kde", "car", score=0.82, total_seconds=5.0)
    _write_cell(results_dir, "great", "car", score=0.88, total_seconds=900.0)

    run_all_dir = results_dir / "run_all"
    run_all_dir.mkdir(parents=True, exist_ok=True)
    # Match benchmarks/run_all.py's actual top-level list[dict] format
    (run_all_dir / "run_all_status.json").write_text(
        json.dumps(
            [
                {
                    "model": "great",
                    "dataset": "adult",
                    "status": "timeout",
                    "seconds": 7200.0,
                }
            ]
        ),
        encoding="utf-8",
    )

    records = load_benchmark_records(
        results_dir=results_dir,
        examples_dir=examples_dir,
        datasets=["car", "adult"],
    )
    by_key = {(r.model, r.dataset): r for r in records}

    assert by_key[("kde", "car")].status == "completed"
    assert by_key[("kde", "car")].composite_score == 0.82
    assert by_key[("kde", "car")].total_seconds == 5.0
    assert by_key[("kde", "car")].used_gpu is False

    assert by_key[("great", "car")].status == "completed"
    assert by_key[("great", "adult")].status == "timeout"
    assert by_key[("great", "adult")].total_seconds == 7200.0


def test_summarize_by_model_and_pareto_frontier_excludes_dominated_models(
    tmp_path: Path,
):
    examples_dir = tmp_path / "examples"
    results_dir = tmp_path / "results"

    for model in ("fast_good", "slow_best", "slow_worse"):
        _write_script(examples_dir, model, "car")
        _write_script(examples_dir, model, "nursery")

    # fast_good: 10s, score 0.80 -> Pareto optimal (fastest)
    _write_cell(results_dir, "fast_good", "car", score=0.80, total_seconds=10.0)
    _write_cell(results_dir, "fast_good", "nursery", score=0.80, total_seconds=10.0)

    # slow_best: 900s, score 0.92 -> Pareto optimal (highest score)
    _write_cell(results_dir, "slow_best", "car", score=0.92, total_seconds=900.0)
    _write_cell(results_dir, "slow_best", "nursery", score=0.92, total_seconds=900.0)

    # slow_worse: 120s, score 0.75 -> dominated by fast_good (slower AND lower score)
    _write_cell(results_dir, "slow_worse", "car", score=0.75, total_seconds=120.0)
    _write_cell(results_dir, "slow_worse", "nursery", score=0.75, total_seconds=120.0)

    records = load_benchmark_records(
        results_dir=results_dir,
        examples_dir=examples_dir,
        datasets=["car", "nursery"],
    )
    summaries = summarize_by_model(records)
    by_model = {s.model: s for s in summaries}

    assert by_model["fast_good"].runtime_tier == "fast"
    assert by_model["slow_worse"].runtime_tier == "medium"
    assert by_model["slow_best"].runtime_tier == "slow"

    frontier_names = [s.model for s in pareto_frontier(summaries)]
    assert frontier_names == ["fast_good", "slow_best"]
    assert by_model["fast_good"].pareto_optimal is True
    assert by_model["slow_best"].pareto_optimal is True
    assert by_model["slow_worse"].pareto_optimal is False
    assert by_model["fast_good"].score_per_minute == pytest.approx(4.8, abs=1e-3)


def test_gpu_estimate_scales_from_smaller_completed_cpu_dataset(tmp_path: Path):
    examples_dir = tmp_path / "examples"
    results_dir = tmp_path / "results"

    _write_script(examples_dir, "great", "car")
    _write_script(examples_dir, "great", "adult")
    _write_script(examples_dir, "ganblr", "adult")

    # great finished car (1,382 train rows) in 1,800 s on CPU; adult (26,048 rows) untested
    _write_cell(results_dir, "great", "car", score=0.86, total_seconds=1800.0)

    records = load_benchmark_records(
        results_dir=results_dir,
        examples_dir=examples_dir,
        datasets=["car", "adult"],
    )
    gpu_summary = estimate_gpu_requirements(records, safety_margin=1.25)

    assert gpu_summary.cells_estimated == 2
    assert gpu_summary.gpu_accelerated_cells == 1
    assert gpu_summary.cpu_only_cells == 1
    assert gpu_summary.recommended_vram_gb == 16
    assert "16 GB VRAM" in gpu_summary.recommended_gpu_spec

    great_est = next(c for c in gpu_summary.cell_estimates if c.model == "great")
    assert great_est.dataset == "adult"
    assert great_est.estimation_source.startswith("scaled_from_car")
    # 1800 * (26048 / 1382) / 3600 ~= 9.42 hours CPU -> / 12.0x ~= 0.79 hours GPU
    assert great_est.estimated_cpu_hours == pytest.approx(9.42, abs=0.05)
    assert great_est.estimated_gpu_hours == pytest.approx(0.79, abs=0.05)
    assert great_est.fits_two_hour_rule_on_gpu is True
    assert gpu_summary.total_estimated_gpu_hours_buffered == pytest.approx(
        round(gpu_summary.total_estimated_gpu_hours_raw * 1.25, 2),
        abs=0.01,
    )


def test_gpu_estimate_rejects_invalid_safety_margin():
    with pytest.raises(ValueError, match="safety_margin must be >= 1.0"):
        estimate_gpu_requirements([], safety_margin=0.9)


def test_empty_results_directory_returns_clean_report(tmp_path: Path):
    examples_dir = tmp_path / "examples"
    results_dir = tmp_path / "results"
    examples_dir.mkdir()
    results_dir.mkdir()

    records = load_benchmark_records(results_dir=results_dir, examples_dir=examples_dir)
    summaries = summarize_by_model(records)
    gpu_summary = estimate_gpu_requirements(records)

    assert records == []
    assert summaries == []
    assert gpu_summary.cells_estimated == 0
    assert gpu_summary.total_estimated_gpu_hours_buffered == 0.0
    assert "No GPU required" in gpu_summary.recommended_gpu_spec

    md = format_markdown_report(summaries, gpu_summary)
    assert "Benchmark Runtime vs. Score & GPU Estimate (T3)" in md
    csv_text = format_csv_records(records)
    assert "model,dataset,status,composite_score" in csv_text


def test_cli_markdown_csv_json_and_output_file(tmp_path: Path, capsys):
    examples_dir = tmp_path / "examples"
    results_dir = tmp_path / "results"

    _write_script(examples_dir, "histogram", "car")
    _write_script(examples_dir, "tabsyn", "adult")
    _write_cell(results_dir, "histogram", "car", score=0.71, total_seconds=2.5)

    # 1. Default plain text
    rc = main(["--results-dir", str(results_dir), "--examples-dir", str(examples_dir)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "histogram" in out
    assert "[PARETO]" in out
    assert "GPU Estimate" in out

    # 2. Markdown written to --output file
    md_path = tmp_path / "out" / "t3_report.md"
    rc = main(
        [
            "--results-dir",
            str(results_dir),
            "--examples-dir",
            str(examples_dir),
            "--markdown",
            "--output",
            str(md_path),
        ]
    )
    assert rc == 0
    md_content = md_path.read_text(encoding="utf-8")
    assert "| `histogram` |" in md_content
    assert "| `tabsyn` | `adult` |" in md_content

    # 3. JSON output
    rc = main(
        [
            "--results-dir",
            str(results_dir),
            "--examples-dir",
            str(examples_dir),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["model_summaries"]) == 2
    assert payload["gpu_estimate"]["gpu_accelerated_cells"] == 1

    # 4. CSV output
    rc = main(
        [
            "--results-dir",
            str(results_dir),
            "--examples-dir",
            str(examples_dir),
            "--csv",
        ]
    )
    assert rc == 0
    csv_out = capsys.readouterr().out
    assert "histogram,car,completed,0.71,2.5" in csv_out
