"""Compare a candidate run with its baseline and give a verdict.

Both runs are re-scored with the current rules, then compared only on the
cases both of them answered: a case excluded in either run (outage, rate
limit, bad key) says nothing about the prompt. If too few cases are shared,
the verdict is ``inconclusive``: resume the run and compare again.

Verdicts and exit codes, for CI:

* 0: ``pass`` or ``warn`` (and, from the command line, ``unchanged`` or ``first``)
* 1: ``critical``: blocks the merge
* 2: ``inconclusive``: not judged yet; the run is kept, resume it and compare again
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from .models import Category
from .runner import DEFAULT_RUNS_DIR, ConfigManifest, RunResult, load_manifest, load_saved_run
from .scorer import CATEGORIES, ScoredCase, percentile, score_case
from .thresholds import DEFAULT_THRESHOLDS_FILE, Thresholds, load_thresholds

Level = Literal["ok", "warn", "critical"]
Verdict = Literal["pass", "warn", "critical", "inconclusive"]

EXIT_CODES: dict[str, int] = {
    "pass": 0, "warn": 0, "unchanged": 0, "first": 0, "critical": 1, "inconclusive": 2,
}


class Check(BaseModel):
    metric: str  # accuracy, accuracy.<category>, latency_p95, tokens_mean
    baseline: float | None
    candidate: float | None
    delta: float | None  # points for accuracy, percent for latency and tokens
    cases_delta: int | None  # net change in passing cases, for accuracy checks
    level: Level


class Flip(BaseModel):
    """A case whose pass/fail result changed. ``None`` predicted = prompt failure."""

    case_id: str
    expected: Category
    baseline_predicted: Category | None
    candidate_predicted: Category | None
    difficulty: float | None
    is_edge_case: bool


class Comparison(BaseModel):
    baseline_run_id: str
    candidate_run_id: str
    baseline_config_id: str
    candidate_config_id: str
    compared_at: datetime
    verdict: Verdict
    total_cases: int
    shared_cases: int
    shared_coverage: float
    excluded_case_ids: list[str]  # left out because excluded in either run
    checks: list[Check]
    regressions: list[Flip]  # passed in the baseline, fail now
    improvements: list[Flip]  # failed in the baseline, pass now
    thresholds: Thresholds  # the values used, so the verdict can be explained later


class DatasetMismatch(ValueError):
    """The runs used different datasets: the eval bar moved, so no comparison."""


# --------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------


def _accuracy_check(
    metric: str,
    base: list[ScoredCase],
    cand: list[ScoredCase],
    warn_points: float,
    critical_points: float,
    min_cases_warn: int = 1,
    min_cases_critical: int = 1,
) -> Check:
    if not base:
        return Check(metric=metric, baseline=None, candidate=None, delta=None,
                     cases_delta=None, level="ok")
    base_pass = sum(1 for c in base if c.category_match)
    cand_pass = sum(1 for c in cand if c.category_match)
    base_acc, cand_acc = base_pass / len(base), cand_pass / len(cand)
    drop = (base_acc - cand_acc) * 100
    lost = base_pass - cand_pass  # net regressed cases
    level: Level = "ok"
    if drop > critical_points and lost >= min_cases_critical:
        level = "critical"
    elif drop > warn_points and lost >= min_cases_warn:
        level = "warn"
    return Check(
        metric=metric,
        baseline=round(base_acc, 4),
        candidate=round(cand_acc, 4),
        delta=round((cand_acc - base_acc) * 100, 2) + 0.0,  # + 0.0 turns -0.0 into 0.0
        cases_delta=cand_pass - base_pass,
        level=level,
    )


def _percent_check(metric: str, base: float | None, cand: float | None, warn_percent: float) -> Check:
    if base is None or cand is None or base == 0:
        return Check(metric=metric, baseline=base, candidate=cand, delta=None,
                     cases_delta=None, level="ok")
    change = (cand - base) / base * 100
    return Check(
        metric=metric,
        baseline=round(base, 2),
        candidate=round(cand, 2),
        delta=round(change, 2),
        cases_delta=None,
        level="warn" if change > warn_percent else "ok",
    )


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


# --------------------------------------------------------------------------
# Comparison
# --------------------------------------------------------------------------


def compare_runs(
    baseline: RunResult,
    baseline_manifest: ConfigManifest,
    candidate: RunResult,
    candidate_manifest: ConfigManifest,
    thresholds: Thresholds,
) -> Comparison:
    """Re-score both runs and compare them on the cases both answered."""
    if baseline_manifest.dataset_sha256 != candidate_manifest.dataset_sha256:
        raise DatasetMismatch(
            f"The baseline used dataset {baseline_manifest.dataset_version} and the "
            f"candidate {candidate_manifest.dataset_version}: the eval bar changed. "
            "Re-run the live config on the new dataset and accept that run first."
        )

    base_cases = {c.case_id: score_case(c) for c in baseline.cases}
    cand_cases = {c.case_id: score_case(c) for c in candidate.cases}
    all_ids = [c.case_id for c in candidate.cases]
    shared_ids = [
        i for i in all_ids
        if i in base_cases
        and base_cases[i].status != "excluded"
        and cand_cases[i].status != "excluded"
    ]
    excluded_ids = [i for i in all_ids if i not in shared_ids]
    base = [base_cases[i] for i in shared_ids]
    cand = [cand_cases[i] for i in shared_ids]
    total = len(all_ids)
    coverage = len(shared_ids) / total if total else 0.0

    t = thresholds
    checks = [
        _accuracy_check("accuracy", base, cand, t.accuracy.warn_points, t.accuracy.critical_points)
    ]
    for cat in CATEGORIES:
        idx = [k for k, c in enumerate(base) if c.expected_category == cat]
        checks.append(
            _accuracy_check(
                f"accuracy.{cat}",
                [base[k] for k in idx],
                [cand[k] for k in idx],
                t.per_category_accuracy.warn_points,
                t.per_category_accuracy.critical_points,
                t.per_category_accuracy.min_cases_warn,
                t.per_category_accuracy.min_cases_critical,
            )
        )

    # Speed and cost on cases where both runs have an output.
    both = [(b, c) for b, c in zip(base, cand) if b.latency_ms is not None and c.latency_ms is not None]
    checks.append(
        _percent_check(
            "latency_p95",
            percentile([b.latency_ms for b, _ in both], 95),
            percentile([c.latency_ms for _, c in both], 95),
            t.latency_p95.warn_percent,
        )
    )
    checks.append(
        _percent_check(
            "tokens_mean",
            _mean([b.prompt_tokens + b.completion_tokens for b, _ in both]),
            _mean([c.prompt_tokens + c.completion_tokens for _, c in both]),
            t.tokens_mean.warn_percent,
        )
    )

    def flip(b: ScoredCase, c: ScoredCase) -> Flip:
        return Flip(
            case_id=c.case_id,
            expected=c.expected_category,
            baseline_predicted=b.predicted_category,
            candidate_predicted=c.predicted_category,
            difficulty=c.difficulty,
            is_edge_case=c.is_edge_case,
        )

    regressions = [flip(b, c) for b, c in zip(base, cand) if b.category_match and not c.category_match]
    improvements = [flip(b, c) for b, c in zip(base, cand) if not b.category_match and c.category_match]

    levels = {check.level for check in checks}
    verdict: Verdict
    if coverage < t.coverage.min_shared:
        verdict = "inconclusive"
    elif "critical" in levels:
        verdict = "critical"
    elif "warn" in levels:
        verdict = "warn"
    else:
        verdict = "pass"

    return Comparison(
        baseline_run_id=baseline.run_id,
        candidate_run_id=candidate.run_id,
        baseline_config_id=baseline.config_id,
        candidate_config_id=candidate.config_id,
        compared_at=datetime.now(timezone.utc),
        verdict=verdict,
        total_cases=total,
        shared_cases=len(shared_ids),
        shared_coverage=round(coverage, 4),
        excluded_case_ids=excluded_ids,
        checks=checks,
        regressions=regressions,
        improvements=improvements,
        thresholds=thresholds,
    )


def save_comparison(comparison: Comparison, runs_dir: str | Path = DEFAULT_RUNS_DIR) -> Path:
    """Write the comparison. Comparing again after a resume replaces the file."""
    out_dir = Path(runs_dir) / "comparisons"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{comparison.baseline_run_id}__vs__{comparison.candidate_run_id}.json"
    path.write_text(comparison.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------


def _fmt(check: Check) -> str:
    if check.delta is None:
        return f"  {check.metric:<20} n/a"
    if check.metric.startswith("accuracy"):
        values = f"{check.baseline * 100:5.1f}% -> {check.candidate * 100:5.1f}%"
        delta = f"{check.delta:+.1f} pts ({check.cases_delta:+d} cases)"
    else:
        values = f"{check.baseline:g} -> {check.candidate:g}"
        delta = f"{check.delta:+.1f}%"
    flag = "" if check.level == "ok" else f"  <- {check.level.upper()}"
    return f"  {check.metric:<20} {values}   {delta}{flag}"


def format_comparison(
    comparison: Comparison,
    baseline_manifest: ConfigManifest | None = None,
    candidate_manifest: ConfigManifest | None = None,
) -> str:
    def label(m: ConfigManifest | None, config_id: str) -> str:
        return f"{m.prompt_version} ({m.model})" if m else config_id[:12]

    c = comparison
    lines = [
        f"{c.verdict.upper()}: {label(candidate_manifest, c.candidate_config_id)} vs "
        f"baseline {label(baseline_manifest, c.baseline_config_id)}",
        f"  shared cases         {c.shared_cases}/{c.total_cases} = {c.shared_coverage * 100:.1f}%"
        + (f" (excluded: {', '.join(c.excluded_case_ids)})" if c.excluded_case_ids else ""),
    ]
    lines += [_fmt(check) for check in c.checks]
    lines.append(f"  regressions          {len(c.regressions)}")
    lines += [
        f"    {f.case_id} expected {f.expected}: {f.baseline_predicted} -> "
        f"{f.candidate_predicted or 'prompt failure'}"
        for f in c.regressions
    ]
    lines.append(f"  improvements         {len(c.improvements)}")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    from .history import DEFAULT_BASELINES_DIR, find_baseline, live_entry, load_accepted

    parser = argparse.ArgumentParser(description="Compare a run with its baseline.")
    parser.add_argument("candidate", help="run_id of the run to judge")
    parser.add_argument("--baseline", help="run_id to compare against (default: from the accepted history)")
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--baselines-dir", type=Path, default=DEFAULT_BASELINES_DIR)
    parser.add_argument("--thresholds", type=Path, default=DEFAULT_THRESHOLDS_FILE)
    args = parser.parse_args(argv)

    try:
        candidate = load_saved_run(args.candidate, args.runs_dir)
        candidate_manifest = load_manifest(candidate.config_id, args.runs_dir)
    except ValueError as exc:
        if "incomplete" in str(exc):
            print(f"INCONCLUSIVE: {exc} Then compare again.", file=sys.stderr)
            return EXIT_CODES["inconclusive"]
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    try:
        if args.baseline:
            baseline, baseline_manifest = load_accepted(args.baseline, args.baselines_dir, args.runs_dir)
        else:
            live = live_entry(args.baselines_dir)
            if live is not None and live.config_id == candidate.config_id:
                print("UNCHANGED: the candidate's config is already live. Nothing to evaluate.")
                return EXIT_CODES["unchanged"]
            entry = find_baseline(candidate.config_id, args.baselines_dir)
            if entry is None:
                print("FIRST: no accepted run yet. Accept this run to start the history:\n"
                      f"  python -m email_classifier.history accept {candidate.run_id}")
                return EXIT_CODES["first"]
            baseline, baseline_manifest = load_accepted(entry.run_id, args.baselines_dir, args.runs_dir)

        comparison = compare_runs(
            baseline, baseline_manifest, candidate, candidate_manifest,
            load_thresholds(args.thresholds),
        )
        path = save_comparison(comparison, args.runs_dir)
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(format_comparison(comparison, baseline_manifest, candidate_manifest))
    print(f"Saved to {path}")
    if comparison.verdict == "inconclusive":
        print(
            f"Too few shared cases (minimum {comparison.thresholds.coverage.min_shared:.0%}). "
            f"Resume the run, then compare again:\n"
            f"  python -m email_classifier.runner --prompt <same prompt> --resume {candidate.run_id}",
            file=sys.stderr,
        )
    return EXIT_CODES[comparison.verdict]


if __name__ == "__main__":
    raise SystemExit(main())
