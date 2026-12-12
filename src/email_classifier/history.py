"""The accepted history: which runs went live, in order.

``baselines/`` is committed to the repo, because CI machines start empty and
rewritten git history must not change what counts as live:

::

    baselines/
      history.jsonl              one line per accepted run, oldest first
      runs/<run_id>.json         the accepted run, for per-case comparisons
      configs/<config12>.json    its manifest

Rules:

* The **live** config is the last line's ``config_id``.
* The **baseline** for a candidate is the newest accepted run whose
  ``config_id`` differs from the candidate's: what is live, not the best run.
* Accepting compares the run with the live one first. A critical or
  inconclusive result is refused unless forced (an admin merge), and the
  forced verdict is recorded.
* A run on a new dataset can only be accepted if it is the live config re-run
  on that dataset (verdict ``new_dataset``): the bar moves before the prompt.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from .compare import DatasetMismatch, compare_runs
from .runner import (
    DEFAULT_RUNS_DIR,
    REPO_ROOT,
    SHORT_ID_LENGTH,
    ConfigFingerprint,
    ConfigManifest,
    RunResult,
    load_manifest,
    load_run,
    load_saved_run,
)
from .scorer import compute_metrics, score_case
from .thresholds import DEFAULT_THRESHOLDS_FILE, Thresholds, load_thresholds

DEFAULT_BASELINES_DIR = REPO_ROOT / "baselines"

HistoryVerdict = Literal["first", "pass", "warn", "critical", "inconclusive", "new_dataset"]


class HistoryEntry(BaseModel):
    run_id: str
    config_id: str
    prompt_version: str
    accepted_at: datetime
    verdict: HistoryVerdict  # against the run that was live before it
    forced: bool  # accepted despite a critical or inconclusive verdict
    accuracy: float | None  # read by the trend chart and the drift average
    coverage: float
    git_commit: str | None


class AcceptanceRefused(ValueError):
    pass


def _history_file(baselines_dir: Path) -> Path:
    return Path(baselines_dir) / "history.jsonl"


def load_history(baselines_dir: str | Path = DEFAULT_BASELINES_DIR) -> list[HistoryEntry]:
    path = _history_file(Path(baselines_dir))
    if not path.exists():
        return []
    return [
        HistoryEntry.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def live_entry(baselines_dir: str | Path = DEFAULT_BASELINES_DIR) -> HistoryEntry | None:
    history = load_history(baselines_dir)
    return history[-1] if history else None


def find_baseline(
    candidate_config_id: str, baselines_dir: str | Path = DEFAULT_BASELINES_DIR
) -> HistoryEntry | None:
    """The newest accepted run whose config differs from the candidate's."""
    for entry in reversed(load_history(baselines_dir)):
        if entry.config_id != candidate_config_id:
            return entry
    return None


def load_accepted(
    run_id: str,
    baselines_dir: str | Path = DEFAULT_BASELINES_DIR,
    runs_dir: str | Path = DEFAULT_RUNS_DIR,
) -> tuple[RunResult, ConfigManifest]:
    """Load a run and its manifest: from baselines/ if accepted, else from runs/."""
    baselines_dir = Path(baselines_dir)
    run_path = baselines_dir / "runs" / f"{run_id}.json"
    if run_path.exists():
        run = load_run(run_path)
        manifest_path = baselines_dir / "configs" / f"{run.config_id[:SHORT_ID_LENGTH]}.json"
        manifest = ConfigManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        return run, manifest
    run = load_saved_run(run_id, runs_dir)
    return run, load_manifest(run.config_id, runs_dir)


def _same_config_except_dataset(a: ConfigManifest, b: ConfigManifest) -> bool:
    keys = set(ConfigFingerprint.model_fields) - {"dataset_version", "dataset_sha256"}
    return a.model_dump(include=keys) == b.model_dump(include=keys)


def accept_run(
    run_id: str,
    runs_dir: str | Path = DEFAULT_RUNS_DIR,
    baselines_dir: str | Path = DEFAULT_BASELINES_DIR,
    thresholds: Thresholds | None = None,
    force: bool = False,
) -> HistoryEntry:
    """Make a finished run the live baseline. CI calls this when a PR merges."""
    baselines_dir = Path(baselines_dir)
    history = load_history(baselines_dir)
    if any(entry.run_id == run_id for entry in history):
        raise AcceptanceRefused(f"Run {run_id} is already in the accepted history.")

    run = load_saved_run(run_id, runs_dir)  # refuses an incomplete run
    manifest = load_manifest(run.config_id, runs_dir)
    live = history[-1] if history else None

    if live is None:
        verdict: HistoryVerdict = "first"
    elif live.config_id == run.config_id:
        raise AcceptanceRefused("This config is already live: there is nothing new to accept.")
    else:
        live_run, live_manifest = load_accepted(live.run_id, baselines_dir, runs_dir)
        try:
            comparison = compare_runs(
                live_run, live_manifest, run, manifest, thresholds or load_thresholds()
            )
            verdict = comparison.verdict
        except DatasetMismatch:
            if not _same_config_except_dataset(manifest, live_manifest):
                raise AcceptanceRefused(
                    "This run uses a new dataset and a new config at once. Re-run the live "
                    f"config (prompt {live.prompt_version}) on the new dataset and accept "
                    "that run first, so the bar moves before the prompt does."
                ) from None
            verdict = "new_dataset"
        if verdict in ("critical", "inconclusive") and not force:
            raise AcceptanceRefused(
                f"The run is {verdict} against the live run {live.run_id}. "
                "Fix it, or pass --force to record an admin override."
            )

    metrics = compute_metrics([score_case(case) for case in run.cases])
    entry = HistoryEntry(
        run_id=run.run_id,
        config_id=run.config_id,
        prompt_version=manifest.prompt_version,
        accepted_at=datetime.now(timezone.utc),
        verdict=verdict,
        forced=force and verdict in ("critical", "inconclusive"),
        accuracy=metrics.overall.accuracy,
        coverage=metrics.coverage,
        git_commit=run.git_commit,
    )

    (baselines_dir / "runs").mkdir(parents=True, exist_ok=True)
    (baselines_dir / "configs").mkdir(parents=True, exist_ok=True)
    (baselines_dir / "runs" / f"{run.run_id}.json").write_text(
        run.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    manifest_path = baselines_dir / "configs" / f"{run.config_id[:SHORT_ID_LENGTH]}.json"
    if not manifest_path.exists():
        manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    with _history_file(baselines_dir).open("a", encoding="utf-8") as handle:
        handle.write(entry.model_dump_json() + "\n")
    return entry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Manage the accepted history.")
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--baselines-dir", type=Path, default=DEFAULT_BASELINES_DIR)
    commands = parser.add_subparsers(dest="command", required=True)
    accept = commands.add_parser("accept", help="make a finished run the live baseline")
    accept.add_argument("run_id")
    accept.add_argument("--force", action="store_true",
                        help="accept despite a critical or inconclusive verdict (recorded)")
    accept.add_argument("--thresholds", type=Path, default=DEFAULT_THRESHOLDS_FILE)
    commands.add_parser("list", help="show the accepted history, oldest first")
    args = parser.parse_args(argv)

    if args.command == "list":
        history = load_history(args.baselines_dir)
        if not history:
            print("No accepted runs yet.")
        for e in history:
            acc = "n/a" if e.accuracy is None else f"{e.accuracy * 100:.1f}%"
            forced = " (forced)" if e.forced else ""
            print(f"{e.accepted_at:%Y-%m-%d %H:%M}  {e.prompt_version:<8} {acc:>6}  "
                  f"{e.verdict}{forced}  {e.run_id}")
        return 0

    try:
        entry = accept_run(
            args.run_id, args.runs_dir, args.baselines_dir,
            load_thresholds(args.thresholds), force=args.force,
        )
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Accepted {entry.run_id} (prompt {entry.prompt_version}, verdict {entry.verdict}). "
          "It is now the live baseline.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
