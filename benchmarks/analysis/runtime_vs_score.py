"""Analyse benchmark runtime against composite score and estimate GPU needs (T3).

Reads existing benchmark outputs written by ``benchmarks/runner.py``,
``benchmarks/runtime.py``, and ``benchmarks/run_all.py`` under
``benchmarks/results/`` without retraining any models:

* ``benchmarks/results/<dataset>/<model>/<model>_<dataset>_evaluation_report.json``
* ``benchmarks/results/<dataset>/<model>/<model>_<dataset>_runtime.json``
* ``benchmarks/results/run_all/run_all_status.json`` (optional timeout/failure log)

Produces:
1. Per-model Runtime vs. Composite Score summaries (median/mean runtime, mean
   score, score-per-minute efficiency, runtime tier, and peak memory).
2. The non-dominated Pareto frontier on the (runtime, score) trade-off plane.
3. A GPU compute and VRAM estimate for remaining slow/incomplete/timed-out
   cells to directly support the team's GPU access request.

Usage (from repository root):

    python benchmarks/analysis/runtime_vs_score.py
    python benchmarks/analysis/runtime_vs_score.py --markdown
    python benchmarks/analysis/runtime_vs_score.py --csv
    python benchmarks/analysis/runtime_vs_score.py --json
    python benchmarks/analysis/runtime_vs_score.py --markdown --output gpu_report.md
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import statistics
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

ANALYSIS_DIR = Path(__file__).resolve().parent
BENCHMARKS_DIR = ANALYSIS_DIR.parent
REPO_ROOT = BENCHMARKS_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.coverage import (  # noqa: E402
    DATASETS,
    EXAMPLES_DIR,
    RESULTS_DIR,
    get_composite_score,
    get_models,
    has_benchmark_script,
    read_json,
)
from benchmarks.protocol import DATASET_SIZE  # noqa: E402

TWO_HOUR_LIMIT_SECONDS = 7200.0
DEFAULT_SAFETY_MARGIN = 1.25  # 25% buffer for evaluation passes and retries

# Packaged training row counts (after 80/20 split and 50,000-row cap in protocol.py)
DATASET_TRAIN_ROWS: dict[str, int] = {
    "car": 1382,
    "nursery": 10368,
    "magic": 15216,
    "adult": 26048,
    "shuttle": 46400,
}


@dataclass(frozen=True)
class GpuModelProfile:
    """Expected GPU acceleration and VRAM profile for a benchmark model."""

    family: str
    gpu_accelerated: bool
    expected_gpu_speedup: float
    recommended_vram_gb: int
    cpu_fallback_hours_by_size: dict[str, float]


# Conservative CPU-to-GPU speedup and VRAM profiles for heavy/neural models.
# Fallback CPU hours are only used when a cell has neither a measured runtime
# nor a completed smaller dataset to scale from.
GPU_MODEL_PROFILES: dict[str, GpuModelProfile] = {
    "great": GpuModelProfile(
        family="LLM (GPT-2)",
        gpu_accelerated=True,
        expected_gpu_speedup=12.0,
        recommended_vram_gb=16,
        cpu_fallback_hours_by_size={"small": 1.5, "medium": 4.0, "large": 12.0},
    ),
    "realtabformer": GpuModelProfile(
        family="LLM (GPT-2)",
        gpu_accelerated=True,
        expected_gpu_speedup=12.0,
        recommended_vram_gb=16,
        cpu_fallback_hours_by_size={"small": 1.5, "medium": 4.5, "large": 10.0},
    ),
    "tabsyn": GpuModelProfile(
        family="Latent Diffusion",
        gpu_accelerated=True,
        expected_gpu_speedup=6.0,
        recommended_vram_gb=12,
        cpu_fallback_hours_by_size={"small": 0.5, "medium": 2.0, "large": 6.0},
    ),
    "tabddpm": GpuModelProfile(
        family="Diffusion",
        gpu_accelerated=True,
        expected_gpu_speedup=6.0,
        recommended_vram_gb=8,
        cpu_fallback_hours_by_size={"small": 0.4, "medium": 1.5, "large": 4.0},
    ),
    "fairtabdiffusion": GpuModelProfile(
        family="Diffusion",
        gpu_accelerated=True,
        expected_gpu_speedup=5.0,
        recommended_vram_gb=8,
        cpu_fallback_hours_by_size={"small": 0.4, "medium": 1.5, "large": 3.5},
    ),
    "codi": GpuModelProfile(
        family="Diffusion",
        gpu_accelerated=True,
        expected_gpu_speedup=5.0,
        recommended_vram_gb=8,
        cpu_fallback_hours_by_size={"small": 0.3, "medium": 1.2, "large": 3.0},
    ),
    "ctgan": GpuModelProfile(
        family="GAN",
        gpu_accelerated=True,
        expected_gpu_speedup=4.0,
        recommended_vram_gb=8,
        cpu_fallback_hours_by_size={"small": 0.2, "medium": 0.8, "large": 2.0},
    ),
    "tvaegan": GpuModelProfile(
        family="VAE/GAN",
        gpu_accelerated=True,
        expected_gpu_speedup=4.0,
        recommended_vram_gb=8,
        cpu_fallback_hours_by_size={"small": 0.2, "medium": 0.8, "large": 2.0},
    ),
    "medgan": GpuModelProfile(
        family="GAN",
        gpu_accelerated=True,
        expected_gpu_speedup=4.0,
        recommended_vram_gb=8,
        cpu_fallback_hours_by_size={"small": 0.2, "medium": 0.8, "large": 2.0},
    ),
    "pategan": GpuModelProfile(
        family="DP-GAN",
        gpu_accelerated=True,
        expected_gpu_speedup=3.0,
        recommended_vram_gb=8,
        cpu_fallback_hours_by_size={"small": 0.3, "medium": 1.0, "large": 2.5},
    ),
    "ganblr": GpuModelProfile(
        family="GAN / Bayesian (CPU-bound)",
        gpu_accelerated=False,
        expected_gpu_speedup=1.0,
        recommended_vram_gb=0,
        cpu_fallback_hours_by_size={"small": 0.2, "medium": 1.0, "large": 3.0},
    ),
}

DEFAULT_CPU_PROFILE = GpuModelProfile(
    family="Statistical / Tree / CPU",
    gpu_accelerated=False,
    expected_gpu_speedup=1.0,
    recommended_vram_gb=0,
    cpu_fallback_hours_by_size={"small": 0.1, "medium": 0.25, "large": 0.5},
)


@dataclass
class CellRecord:
    """Combined score and runtime record for a single (model, dataset) cell."""

    model: str
    dataset: str
    status: str  # "completed" | "timeout" | "failed" | "untested"
    composite_score: float | None
    total_seconds: float | None
    model_seconds: float | None
    preprocess_seconds: float | None
    evaluate_seconds: float | None
    peak_ram_gb: float | None
    gpu_memory_gb: float | None
    accelerator: str
    used_gpu: bool


@dataclass
class ModelSummary:
    """Aggregated runtime vs. score metrics for one model across datasets."""

    model: str
    family: str
    gpu_accelerated: bool
    n_completed: int
    n_failed_or_timeout: int
    n_untested: int
    mean_score: float | None
    median_runtime_s: float | None
    mean_runtime_s: float | None
    total_runtime_s: float | None
    max_ram_gb: float | None
    score_per_minute: float | None
    runtime_tier: str  # "fast" | "medium" | "slow" | "untested"
    pareto_optimal: bool = False


@dataclass
class GpuCellEstimate:
    """Estimated CPU vs. GPU wall-clock runtime for one pending or slow cell."""

    model: str
    dataset: str
    family: str
    current_status: str
    estimation_source: str
    gpu_accelerated: bool
    estimated_cpu_hours: float
    expected_gpu_speedup: float
    estimated_gpu_hours: float
    recommended_vram_gb: int
    fits_two_hour_rule_on_gpu: bool


@dataclass
class GpuRequestSummary:
    """Rolled-up GPU compute and VRAM estimate supporting the GPU request."""

    cells_estimated: int
    gpu_accelerated_cells: int
    cpu_only_cells: int
    total_estimated_cpu_hours: float
    total_estimated_gpu_hours_raw: float
    safety_margin: float
    total_estimated_gpu_hours_buffered: float
    recommended_vram_gb: int
    recommended_gpu_spec: str
    cells_fitting_two_hour_rule_on_gpu: int
    cell_estimates: list[GpuCellEstimate]


def _finite_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    fval = float(value)
    return fval if math.isfinite(fval) else None


def _classify_runtime_tier(median_seconds: float | None) -> str:
    if median_seconds is None:
        return "untested"
    if median_seconds < 60.0:
        return "fast"
    if median_seconds < 600.0:
        return "medium"
    return "slow"


def _load_run_all_index(results_dir: Path) -> dict[tuple[str, str], dict]:
    """Read optional ``run_all_status.json`` keyed by ``(model, dataset)``.

    ``benchmarks/run_all.py`` writes a top-level JSON list of job dicts; dict
    wrappers (``{"jobs": [...]}`` or ``{"results": [...]}``) are also accepted.
    """
    status_path = results_dir / "run_all" / "run_all_status.json"
    if not status_path.exists():
        return {}
    try:
        with status_path.open(encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return {}

    entries: list | None = None
    if isinstance(data, list):
        entries = data
    elif isinstance(data, dict):
        if isinstance(data.get("jobs"), list):
            entries = data["jobs"]
        elif isinstance(data.get("results"), list):
            entries = data["results"]
    if not entries:
        return {}

    index: dict[tuple[str, str], dict] = {}
    for item in entries:
        if not isinstance(item, dict):
            continue
        model = item.get("model")
        dataset = item.get("dataset")
        if isinstance(model, str) and isinstance(dataset, str):
            index[(model, dataset)] = item
    return index


def load_benchmark_records(
    results_dir: Path = RESULTS_DIR,
    examples_dir: Path = EXAMPLES_DIR,
    models: list[str] | None = None,
    datasets: list[str] | None = None,
) -> list[CellRecord]:
    """Load paired score and runtime records across supported benchmark cells."""
    run_all_index = _load_run_all_index(results_dir)
    selected_datasets = list(datasets) if datasets is not None else list(DATASETS)
    if models is not None:
        selected_models = list(models)
    else:
        discovered = set(get_models(examples_dir))
        if results_dir.is_dir():
            for ds in selected_datasets:
                ds_dir = results_dir / ds
                if ds_dir.is_dir():
                    for child in ds_dir.iterdir():
                        if child.is_dir():
                            discovered.add(child.name)
        for model_name, ds_name in run_all_index:
            if ds_name in selected_datasets:
                discovered.add(model_name)
        selected_models = sorted(discovered)

    records: list[CellRecord] = []

    for model in selected_models:
        for dataset in selected_datasets:
            cell_dir = results_dir / dataset / model
            report_path = cell_dir / f"{model}_{dataset}_evaluation_report.json"
            runtime_path = cell_dir / f"{model}_{dataset}_runtime.json"

            has_script = has_benchmark_script(model, dataset, examples_dir)
            has_files = report_path.exists() or runtime_path.exists()
            run_all_entry = run_all_index.get((model, dataset))

            if not has_script and not has_files and run_all_entry is None:
                continue

            score = get_composite_score(report_path) if report_path.exists() else None
            runtime = read_json(runtime_path) if runtime_path.exists() else None

            total_s = _finite_float((runtime or {}).get("total_seconds"))
            model_s = _finite_float((runtime or {}).get("model_seconds"))
            preprocess_s = _finite_float((runtime or {}).get("preprocess_seconds"))
            evaluate_s = _finite_float((runtime or {}).get("evaluate_seconds"))
            peak_ram = _finite_float((runtime or {}).get("peak_ram_gb"))
            gpu_mem = _finite_float((runtime or {}).get("gpu_memory_gb"))

            hw = (runtime or {}).get("hardware")
            accelerator = (
                str(hw.get("accelerator"))
                if isinstance(hw, dict) and hw.get("accelerator")
                else "unknown"
            )
            used_gpu = (
                accelerator.startswith(("CUDA", "Apple MPS"))
                or (gpu_mem is not None and gpu_mem > 0.0)
            )

            # Resolve cell status
            run_all_status = (
                str(run_all_entry.get("status", "")).lower() if run_all_entry else ""
            )
            rt_status = str((runtime or {}).get("status", "")).lower()

            if total_s is None and run_all_entry is not None:
                total_s = _finite_float(run_all_entry.get("seconds"))

            if score is not None and rt_status not in ("failed", "incomplete"):
                status = "completed"
            elif run_all_status == "timeout":
                status = "timeout"
            elif rt_status in ("failed", "incomplete") or run_all_status == "failed":
                status = "failed"
            elif report_path.exists() or runtime_path.exists():
                status = "failed"
            else:
                status = "untested"

            records.append(
                CellRecord(
                    model=model,
                    dataset=dataset,
                    status=status,
                    composite_score=score,
                    total_seconds=total_s,
                    model_seconds=model_s,
                    preprocess_seconds=preprocess_s,
                    evaluate_seconds=evaluate_s,
                    peak_ram_gb=peak_ram,
                    gpu_memory_gb=gpu_mem,
                    accelerator=accelerator,
                    used_gpu=used_gpu,
                )
            )

    return records


def pareto_frontier(summaries: list[ModelSummary]) -> list[ModelSummary]:
    """Return non-dominated models on the (mean_runtime_s, mean_score) plane.

    A model A dominates model B if A is at least as fast (``mean_runtime_s`` <=)
    and at least as accurate (``mean_score`` >=), with at least one strict
    improvement.
    """
    candidates = [
        s
        for s in summaries
        if s.mean_score is not None and s.mean_runtime_s is not None
    ]
    frontier: list[ModelSummary] = []
    for candidate in candidates:
        dominated = False
        for other in candidates:
            if other.model == candidate.model:
                continue
            faster_or_equal = other.mean_runtime_s <= candidate.mean_runtime_s
            better_or_equal = other.mean_score >= candidate.mean_score
            strictly_better = (
                other.mean_runtime_s < candidate.mean_runtime_s
                or other.mean_score > candidate.mean_score
            )
            if faster_or_equal and better_or_equal and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(candidate)

    frontier.sort(key=lambda s: (s.mean_runtime_s or 0.0, -(s.mean_score or 0.0)))
    return frontier


def summarize_by_model(records: list[CellRecord]) -> list[ModelSummary]:
    """Aggregate runtime and score statistics per model and mark Pareto models."""
    by_model: dict[str, list[CellRecord]] = {}
    for rec in records:
        by_model.setdefault(rec.model, []).append(rec)

    summaries: list[ModelSummary] = []
    for model, items in sorted(by_model.items()):
        profile = GPU_MODEL_PROFILES.get(model, DEFAULT_CPU_PROFILE)
        completed = [r for r in items if r.status == "completed"]
        failed_or_timeout = [r for r in items if r.status in ("failed", "timeout")]
        untested = [r for r in items if r.status == "untested"]

        scores = [r.composite_score for r in completed if r.composite_score is not None]
        runtimes = [r.total_seconds for r in completed if r.total_seconds is not None]
        rams = [r.peak_ram_gb for r in completed if r.peak_ram_gb is not None]

        mean_score = round(statistics.fmean(scores), 4) if scores else None
        median_rt = round(statistics.median(runtimes), 2) if runtimes else None
        mean_rt = round(statistics.fmean(runtimes), 2) if runtimes else None
        total_rt = round(sum(runtimes), 2) if runtimes else None
        max_ram = round(max(rams), 2) if rams else None

        score_per_min: float | None = None
        if mean_score is not None and mean_rt is not None and mean_rt > 0.0:
            score_per_min = round(mean_score / (mean_rt / 60.0), 4)

        summaries.append(
            ModelSummary(
                model=model,
                family=profile.family,
                gpu_accelerated=profile.gpu_accelerated,
                n_completed=len(completed),
                n_failed_or_timeout=len(failed_or_timeout),
                n_untested=len(untested),
                mean_score=mean_score,
                median_runtime_s=median_rt,
                mean_runtime_s=mean_rt,
                total_runtime_s=total_rt,
                max_ram_gb=max_ram,
                score_per_minute=score_per_min,
                runtime_tier=_classify_runtime_tier(median_rt),
            )
        )

    frontier_names = {s.model for s in pareto_frontier(summaries)}
    for summary in summaries:
        summary.pareto_optimal = summary.model in frontier_names

    summaries.sort(
        key=lambda s: (
            s.mean_score is None,
            -(s.mean_score or 0.0),
            s.mean_runtime_s if s.mean_runtime_s is not None else float("inf"),
        )
    )
    return summaries


def _estimate_cpu_hours_for_cell(
    record: CellRecord,
    completed_same_model: list[CellRecord],
    profile: GpuModelProfile,
) -> tuple[float, str]:
    """Estimate CPU wall-clock hours for a pending, timed-out, or slow cell."""
    # 1. If the model already completed at least one CPU run on another dataset,
    # scale linearly by training row count (same principle as great_timing.py).
    cpu_completed = [
        r
        for r in completed_same_model
        if not r.used_gpu
        and r.total_seconds is not None
        and r.total_seconds > 0.0
        and r.dataset in DATASET_TRAIN_ROWS
    ]
    target_rows = DATASET_TRAIN_ROWS.get(record.dataset)
    if cpu_completed and target_rows is not None:
        # Use the largest completed dataset as the most realistic reference point.
        ref = max(cpu_completed, key=lambda r: DATASET_TRAIN_ROWS[r.dataset])
        ref_rows = DATASET_TRAIN_ROWS[ref.dataset]
        scaled_seconds = float(ref.total_seconds) * (target_rows / ref_rows)
        # If the cell already timed out at >= recorded seconds, never estimate below it.
        if (
            record.status == "timeout"
            and record.total_seconds is not None
            and scaled_seconds < record.total_seconds
        ):
            scaled_seconds = float(record.total_seconds) * 1.5
            return round(scaled_seconds / 3600.0, 2), f"timeout_lower_bound({record.dataset})"
        return (
            round(scaled_seconds / 3600.0, 2),
            f"scaled_from_{ref.dataset}({ref.total_seconds:.0f}s)",
        )

    # 2. If the cell itself timed out with a recorded runtime, use 1.5x timeout
    # or the profile fallback, whichever is larger.
    size_group = DATASET_SIZE.get(record.dataset, "medium")
    fallback_hours = profile.cpu_fallback_hours_by_size.get(size_group, 1.0)
    if record.status == "timeout" and record.total_seconds is not None:
        lower_bound = (record.total_seconds / 3600.0) * 1.5
        return round(max(lower_bound, fallback_hours), 2), "timeout_plus_profile"

    # 3. If the cell completed slowly on CPU, use its actual measured time.
    if record.status == "completed" and record.total_seconds is not None:
        return round(record.total_seconds / 3600.0, 2), "measured_cpu"

    return round(fallback_hours, 2), f"profile_default({size_group})"


def estimate_gpu_requirements(
    records: list[CellRecord],
    *,
    safety_margin: float = DEFAULT_SAFETY_MARGIN,
    slow_threshold_seconds: float = TWO_HOUR_LIMIT_SECONDS,
    include_slow_completed: bool = False,
) -> GpuRequestSummary:
    """Estimate GPU hours and VRAM required to finish remaining benchmark cells."""
    if safety_margin < 1.0:
        raise ValueError("safety_margin must be >= 1.0")

    completed_by_model: dict[str, list[CellRecord]] = {}
    for rec in records:
        if rec.status == "completed":
            completed_by_model.setdefault(rec.model, []).append(rec)

    cell_estimates: list[GpuCellEstimate] = []
    for rec in records:
        is_pending = rec.status in ("timeout", "failed", "untested")
        is_slow_cpu = (
            include_slow_completed
            and rec.status == "completed"
            and not rec.used_gpu
            and rec.total_seconds is not None
            and rec.total_seconds >= slow_threshold_seconds
        )
        if not is_pending and not is_slow_cpu:
            continue

        profile = GPU_MODEL_PROFILES.get(rec.model, DEFAULT_CPU_PROFILE)
        cpu_hours, source = _estimate_cpu_hours_for_cell(
            rec,
            completed_by_model.get(rec.model, []),
            profile,
        )
        gpu_hours = round(cpu_hours / profile.expected_gpu_speedup, 2)
        fits_rule = gpu_hours <= (TWO_HOUR_LIMIT_SECONDS / 3600.0)

        cell_estimates.append(
            GpuCellEstimate(
                model=rec.model,
                dataset=rec.dataset,
                family=profile.family,
                current_status=rec.status,
                estimation_source=source,
                gpu_accelerated=profile.gpu_accelerated,
                estimated_cpu_hours=cpu_hours,
                expected_gpu_speedup=profile.expected_gpu_speedup,
                estimated_gpu_hours=gpu_hours,
                recommended_vram_gb=profile.recommended_vram_gb,
                fits_two_hour_rule_on_gpu=fits_rule,
            )
        )

    cell_estimates.sort(
        key=lambda c: (-c.estimated_cpu_hours, c.model, c.dataset)
    )

    gpu_cells = [c for c in cell_estimates if c.gpu_accelerated]
    cpu_cells = [c for c in cell_estimates if not c.gpu_accelerated]

    total_cpu_h = round(sum(c.estimated_cpu_hours for c in cell_estimates), 2)
    total_gpu_raw = round(sum(c.estimated_gpu_hours for c in gpu_cells), 2)
    total_gpu_buf = round(total_gpu_raw * safety_margin, 2)
    peak_vram = max((c.recommended_vram_gb for c in gpu_cells), default=0)

    if peak_vram >= 16:
        gpu_spec = "1x NVIDIA GPU with >= 16 GB VRAM (e.g., T4 / L4 / A10 / V100 / A100)"
    elif peak_vram > 0:
        gpu_spec = f"1x NVIDIA GPU with >= {peak_vram} GB VRAM (e.g., T4 / RTX 3060+)"
    else:
        gpu_spec = "No GPU required for remaining cells (CPU only)"

    return GpuRequestSummary(
        cells_estimated=len(cell_estimates),
        gpu_accelerated_cells=len(gpu_cells),
        cpu_only_cells=len(cpu_cells),
        total_estimated_cpu_hours=total_cpu_h,
        total_estimated_gpu_hours_raw=total_gpu_raw,
        safety_margin=safety_margin,
        total_estimated_gpu_hours_buffered=total_gpu_buf,
        recommended_vram_gb=peak_vram,
        recommended_gpu_spec=gpu_spec,
        cells_fitting_two_hour_rule_on_gpu=sum(
            1 for c in gpu_cells if c.fits_two_hour_rule_on_gpu
        ),
        cell_estimates=cell_estimates,
    )


def _fmt(val: float | None, decimals: int = 2, suffix: str = "") -> str:
    if val is None:
        return "-"
    return f"{val:.{decimals}f}{suffix}"


def format_markdown_report(
    summaries: list[ModelSummary],
    gpu_summary: GpuRequestSummary,
) -> str:
    """Render Runtime vs. Score, Pareto Frontier, and GPU Estimate in Markdown."""
    lines: list[str] = [
        "# Benchmark Runtime vs. Score & GPU Estimate (T3)",
        "",
        "## 1. Runtime vs. Composite Score by Model",
        "",
        "| Model | Family | Completed | Mean Score | Median Runtime (s) | Mean Runtime (s) | Score / Min | Peak RAM (GB) | Tier | Pareto |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for s in summaries:
        pareto_flag = "Yes" if s.pareto_optimal else ""
        lines.append(
            f"| `{s.model}` | {s.family} | {s.n_completed} | "
            f"{_fmt(s.mean_score, 4)} | {_fmt(s.median_runtime_s, 1)} | "
            f"{_fmt(s.mean_runtime_s, 1)} | {_fmt(s.score_per_minute, 3)} | "
            f"{_fmt(s.max_ram_gb, 2)} | {s.runtime_tier} | {pareto_flag} |"
        )

    frontier = [s for s in summaries if s.pareto_optimal]
    frontier.sort(key=lambda s: s.mean_runtime_s or 0.0)
    lines.extend(
        [
            "",
            "## 2. Pareto Frontier (Fastest Models per Quality Level)",
            "",
        ]
    )
    if frontier:
        for s in frontier:
            lines.append(
                f"- **`{s.model}`** ({s.family}): mean score **{_fmt(s.mean_score, 4)}** "
                f"in **{_fmt(s.mean_runtime_s, 1)} s** ({s.runtime_tier})"
            )
    else:
        lines.append("- *(No completed runs with both runtime and composite score found.)*")

    lines.extend(
        [
            "",
            "## 3. GPU Estimate for Remaining Benchmark Cells (Supports GPU Request)",
            "",
            f"- **Pending / Slow Cells Evaluated:** {gpu_summary.cells_estimated} "
            f"({gpu_summary.gpu_accelerated_cells} GPU-accelerated, {gpu_summary.cpu_only_cells} CPU-only)",
            f"- **Estimated CPU Wall-Clock Time:** {gpu_summary.total_estimated_cpu_hours:.2f} hours",
            f"- **Estimated GPU Wall-Clock Time (raw):** {gpu_summary.total_estimated_gpu_hours_raw:.2f} hours",
            f"- **Estimated GPU Budget (with {int((gpu_summary.safety_margin - 1.0) * 100)}% safety margin):** "
            f"**{gpu_summary.total_estimated_gpu_hours_buffered:.2f} GPU-hours**",
            f"- **Recommended GPU Specification:** {gpu_summary.recommended_gpu_spec}",
            f"- **GPU Cells Fitting 2-Hour Protocol Rule:** "
            f"{gpu_summary.cells_fitting_two_hour_rule_on_gpu}/{gpu_summary.gpu_accelerated_cells}",
            "",
        ]
    )

    if gpu_summary.cell_estimates:
        lines.extend(
            [
                "| Model | Dataset | Status | Est. CPU (h) | Speedup | Est. GPU (h) | VRAM (GB) | <= 2h on GPU | Source |",
                "| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
            ]
        )
        for c in gpu_summary.cell_estimates:
            fits = "Yes" if c.fits_two_hour_rule_on_gpu else "No"
            vram = str(c.recommended_vram_gb) if c.recommended_vram_gb > 0 else "CPU"
            lines.append(
                f"| `{c.model}` | `{c.dataset}` | {c.current_status} | "
                f"{c.estimated_cpu_hours:.2f} | {c.expected_gpu_speedup:.1f}x | "
                f"{c.estimated_gpu_hours:.2f} | {vram} | {fits} | {c.estimation_source} |"
            )

    return "\n".join(lines) + "\n"


def format_csv_records(records: list[CellRecord]) -> str:
    """Serialize cell-level runtime and score records as CSV."""
    buf = io.StringIO()
    fieldnames = [
        "model",
        "dataset",
        "status",
        "composite_score",
        "total_seconds",
        "model_seconds",
        "preprocess_seconds",
        "evaluate_seconds",
        "peak_ram_gb",
        "gpu_memory_gb",
        "accelerator",
        "used_gpu",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for rec in records:
        writer.writerow(asdict(rec))
    return buf.getvalue()


def format_text_summary(
    summaries: list[ModelSummary],
    gpu_summary: GpuRequestSummary,
) -> str:
    """Render a compact plain-text summary for terminal output."""
    lines = ["=== Runtime vs. Composite Score (T3) ==="]
    for s in summaries:
        tag = " [PARETO]" if s.pareto_optimal else ""
        lines.append(
            f"  {s.model:<18} done={s.n_completed}  score={_fmt(s.mean_score, 4):<6}  "
            f"median={_fmt(s.median_runtime_s, 1, 's'):<8}  tier={s.runtime_tier:<8}{tag}"
        )
    lines.extend(
        [
            "",
            "=== GPU Estimate (Supports GPU Request) ===",
            f"  Cells estimated       : {gpu_summary.cells_estimated} "
            f"(GPU={gpu_summary.gpu_accelerated_cells}, CPU={gpu_summary.cpu_only_cells})",
            f"  Estimated CPU hours   : {gpu_summary.total_estimated_cpu_hours:.2f} h",
            f"  Estimated GPU hours   : {gpu_summary.total_estimated_gpu_hours_raw:.2f} h "
            f"(buffered: {gpu_summary.total_estimated_gpu_hours_buffered:.2f} h)",
            f"  Recommended hardware  : {gpu_summary.recommended_gpu_spec}",
        ]
    )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Analyse Katabatic runtime vs. score and estimate GPU requirements (T3)."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=RESULTS_DIR,
        help="Path to benchmarks/results directory.",
    )
    parser.add_argument(
        "--examples-dir",
        type=Path,
        default=EXAMPLES_DIR,
        help="Path to benchmarks/examples directory.",
    )
    parser.add_argument(
        "--safety-margin",
        type=float,
        default=DEFAULT_SAFETY_MARGIN,
        help="Multiplier applied to raw GPU hours for evaluation/retries (default: 1.25).",
    )
    parser.add_argument(
        "--include-slow-completed",
        action="store_true",
        help="Also include completed CPU runs >= 2 hours in the GPU estimate.",
    )
    fmt = parser.add_mutually_exclusive_group()
    fmt.add_argument("--markdown", action="store_true", help="Output Markdown tables.")
    fmt.add_argument("--csv", action="store_true", help="Output cell-level CSV.")
    fmt.add_argument("--json", action="store_true", help="Output structured JSON.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional file path to write the rendered output.",
    )
    args = parser.parse_args(argv)

    records = load_benchmark_records(
        results_dir=args.results_dir,
        examples_dir=args.examples_dir,
    )
    summaries = summarize_by_model(records)
    gpu_summary = estimate_gpu_requirements(
        records,
        safety_margin=args.safety_margin,
        include_slow_completed=args.include_slow_completed,
    )

    if args.markdown:
        rendered = format_markdown_report(summaries, gpu_summary)
    elif args.csv:
        rendered = format_csv_records(records)
    elif args.json:
        payload = {
            "model_summaries": [asdict(s) for s in summaries],
            "gpu_estimate": asdict(gpu_summary),
            "cells": [asdict(r) for r in records],
        }
        rendered = json.dumps(payload, indent=2) + "\n"
    else:
        rendered = format_text_summary(summaries, gpu_summary)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")

    return 0


if __name__ == "__main__":
    sys.exit(main())
