"""Score a saved run: one status and category match per case, then run metrics.

Scoring is local, free and instant, so it is always recomputed from the raw
run file. The comparison step re-scores both runs with the current rules, which
guarantees they are judged the same way. The ``.scores.json`` file written here
is for people and reports to read (observability); nothing trusts it as input.

Correctness, speed and cost are kept as separate metrics. There is no blended
score: a blend can hide a trade-off such as lower accuracy for faster replies.
"""

from __future__ import annotations

import argparse
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from .models import Category, ClassifierError
from .runner import (
    DEFAULT_RUNS_DIR,
    CaseResult,
    ConfigManifest,
    RunResult,
    find_run,
    load_run,
    load_saved_run,
)

# Informational: records which rules produced a saved scores file.
SCORER_VERSION = "1"

# Cases at or above this difficulty count as hard. With the current dataset
# this splits the 18 edge cases from the 42 others.
HARD_DIFFICULTY = 0.5

CATEGORIES: tuple[Category, ...] = ("billing", "technical", "account", "general")

Status = Literal["scored", "prompt_failure", "excluded"]


class ScoredCase(BaseModel):
    case_id: str
    status: Status
    expected_category: Category
    predicted_category: Category | None
    category_match: bool | None  # None when excluded
    difficulty: float | None
    is_edge_case: bool
    error_kind: str | None
    latency_ms: float | None
    prompt_tokens: int | None
    completion_tokens: int | None


class AccuracyStats(BaseModel):
    correct: int
    counted: int
    prompt_failures: int
    accuracy: float | None  # None when nothing was counted


class LatencyStats(BaseModel):
    p50: float | None
    p95: float | None


class TokenStats(BaseModel):
    mean_prompt: float | None
    mean_completion: float | None
    total: int


class RunMetrics(BaseModel):
    total: int
    excluded: int
    counted: int
    coverage: float
    overall: AccuracyStats
    per_category: dict[str, AccuracyStats]
    confusion: dict[str, dict[str, int]]  # expected -> predicted -> count
    by_difficulty: dict[str, AccuracyStats]  # "hard", "easy"
    latency_ms: LatencyStats
    tokens: TokenStats


class ScoredRun(BaseModel):
    """Scores of one run. Like the run, it references its config by id only."""

    run_id: str
    config_id: str
    scorer_version: str
    scored_at: datetime
    cases: list[ScoredCase]
    metrics: RunMetrics


# --------------------------------------------------------------------------
# Per case
# --------------------------------------------------------------------------


def case_status(case: CaseResult) -> Status:
    """Decide whether a case counts, and how.

    Only failures caused by the prompt (blocked, no output, invalid JSON) count
    as wrong. Outages, rate limits, bad keys and unknown errors are excluded:
    they are not the prompt's fault and must never look like a regression.
    """
    if case.output is not None:
        return "scored"
    if case.error_kind in ClassifierError.PROMPT_KINDS:
        return "prompt_failure"
    return "excluded"


def score_case(case: CaseResult) -> ScoredCase:
    status = case_status(case)
    output = case.output
    predicted = output.category if output else None
    match = None if status == "excluded" else predicted == case.expected.category
    return ScoredCase(
        case_id=case.case_id,
        status=status,
        expected_category=case.expected.category,
        predicted_category=predicted,
        category_match=match,
        difficulty=case.expected_difficulty,
        is_edge_case=case.is_edge_case,
        error_kind=case.error_kind,
        latency_ms=output.latency_ms if output else None,
        prompt_tokens=output.prompt_tokens if output else None,
        completion_tokens=output.completion_tokens if output else None,
    )


# --------------------------------------------------------------------------
# Per run
# --------------------------------------------------------------------------


def percentile(values: list[float], p: float) -> float | None:
    """Nearest-rank percentile: always an observed value, no interpolation."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(p / 100 * len(ordered)))
    return ordered[rank - 1]


def accuracy_stats(cases: list[ScoredCase]) -> AccuracyStats:
    counted = [c for c in cases if c.status != "excluded"]
    correct = sum(1 for c in counted if c.category_match)
    return AccuracyStats(
        correct=correct,
        counted=len(counted),
        prompt_failures=sum(1 for c in counted if c.status == "prompt_failure"),
        accuracy=round(correct / len(counted), 4) if counted else None,
    )


def compute_metrics(cases: list[ScoredCase]) -> RunMetrics:
    total = len(cases)
    excluded = sum(1 for c in cases if c.status == "excluded")

    confusion = {e: {p: 0 for p in CATEGORIES} for e in CATEGORIES}
    for c in cases:
        if c.status == "scored" and c.predicted_category:
            confusion[c.expected_category][c.predicted_category] += 1

    with_difficulty = [c for c in cases if c.difficulty is not None]
    latencies = [c.latency_ms for c in cases if c.latency_ms is not None]
    prompt_tokens = [c.prompt_tokens for c in cases if c.prompt_tokens is not None]
    completion_tokens = [
        c.completion_tokens for c in cases if c.completion_tokens is not None
    ]

    def mean(values: list[int]) -> float | None:
        return round(sum(values) / len(values), 2) if values else None

    p50, p95 = percentile(latencies, 50), percentile(latencies, 95)
    return RunMetrics(
        total=total,
        excluded=excluded,
        counted=total - excluded,
        coverage=round((total - excluded) / total, 4) if total else 0.0,
        overall=accuracy_stats(cases),
        per_category={
            cat: accuracy_stats([c for c in cases if c.expected_category == cat])
            for cat in CATEGORIES
        },
        confusion=confusion,
        by_difficulty={
            "hard": accuracy_stats(
                [c for c in with_difficulty if c.difficulty >= HARD_DIFFICULTY]
            ),
            "easy": accuracy_stats(
                [c for c in with_difficulty if c.difficulty < HARD_DIFFICULTY]
            ),
        },
        latency_ms=LatencyStats(
            p50=round(p50, 1) if p50 is not None else None,
            p95=round(p95, 1) if p95 is not None else None,
        ),
        tokens=TokenStats(
            mean_prompt=mean(prompt_tokens),
            mean_completion=mean(completion_tokens),
            total=sum(prompt_tokens) + sum(completion_tokens),
        ),
    )


def score_run(run: RunResult) -> ScoredRun:
    cases = [score_case(case) for case in run.cases]
    return ScoredRun(
        run_id=run.run_id,
        config_id=run.config_id,
        scorer_version=SCORER_VERSION,
        scored_at=datetime.now(timezone.utc),
        cases=cases,
        metrics=compute_metrics(cases),
    )


# --------------------------------------------------------------------------
# Observability output
# --------------------------------------------------------------------------


def save_scores(scored: ScoredRun, run_path: str | Path) -> Path:
    """Write ``<run_id>.scores.json`` next to the run file, for people to read."""
    path = Path(run_path).with_name(f"{scored.run_id}.scores.json")
    path.write_text(scored.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _acc(stats: AccuracyStats) -> str:
    return f"{stats.correct}/{stats.counted} = {_pct(stats.accuracy)}"


def format_scorecard(scored: ScoredRun, manifest: ConfigManifest | None = None) -> str:
    """Readable summary. The manifest, when given, supplies the config labels."""
    m = scored.metrics
    config = (
        f"  prompt {manifest.prompt_version} · {manifest.model} · dataset {manifest.dataset_version}"
        if manifest
        else f"  config {scored.config_id[:12]}"
    )
    lines = [
        f"Run {scored.run_id}",
        config,
        f"  coverage   {m.counted}/{m.total} = {_pct(m.coverage)}"
        + (f" ({m.excluded} excluded)" if m.excluded else ""),
        f"  accuracy   {_acc(m.overall)}"
        + (f" ({m.overall.prompt_failures} prompt failures)" if m.overall.prompt_failures else ""),
    ]
    lines += [f"    {cat:<10} {_acc(stats)}" for cat, stats in m.per_category.items()]
    lines += [f"    {name:<10} {_acc(stats)}" for name, stats in m.by_difficulty.items()]
    lines.append(f"  latency    p50 {m.latency_ms.p50} ms · p95 {m.latency_ms.p95} ms")
    lines.append(
        f"  tokens     mean in {m.tokens.mean_prompt} · mean out "
        f"{m.tokens.mean_completion} · total {m.tokens.total}"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score a saved run.")
    parser.add_argument("run", help="A run_id from runs/index.jsonl, or a run file path.")
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    args = parser.parse_args(argv)

    try:
        candidate = Path(args.run)
        run_path = candidate if candidate.suffix == ".json" else find_run(args.run, args.runs_dir)
        # An unfinished run raises a clear "resume it first" error.
        run = load_run(run_path) if run_path.exists() else load_saved_run(args.run, args.runs_dir)
        scored = score_run(run)
        out = save_scores(scored, run_path)
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    manifest_path = Path(out).parent / "manifest.json"
    manifest = (
        ConfigManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else None
    )
    print(format_scorecard(scored, manifest))
    print(f"Saved to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
