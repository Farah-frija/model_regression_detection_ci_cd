"""Run every golden case through the classifier and collect raw outputs.

This module only collects. Scoring (category match, LLM-as-judge, latency and
token stats) reads a saved run later, so the judge can be changed and re-run
without paying to classify the dataset again.

Identity
--------
* ``config_id``: a hash of everything that can change the outputs (prompt
  content, model, temperature, response schema, dataset content, and the
  version labels). Same inputs, same id.
* ``run_id``: one execution of a config. Gemini is not fully deterministic even
  at temperature 0, so a repeat run is a separate measurement and never
  overwrites an earlier one.

Keeping runs complete
---------------------
Two runs can only be compared on cases that succeeded in both, so the runner
works to leave as few failed cases as possible:

1. Each request is retried on rate limits and server errors.
2. After the first pass, cases that still failed with such an error are run
   again once, after a cooldown that lets the per-minute quota reset.
3. ``resume_run`` re-runs a saved run's remaining failures later under the
   same ``run_id``: after the daily quota resets, or after fixing a wrong API
   key. It covers every failure that is not the prompt's fault, including API
   errors such as an invalid key, which are not retried during the run because
   they will not fix themselves.

Errors caused by the prompt (blocked, no output, output not matching the
schema) are recorded and never retried or resumed: they are the answer.

A rejected API key stops the run at the first such error: every remaining case
would fail the same way. Cases not yet sent are marked ``not_run`` and can be
resumed once the key is fixed.

Storage
-------
::

    runs/
      index.jsonl                            one line per run, in time order
      <prompt>__<model>__<dataset>__<id12>/
        manifest.json                        the full config fingerprint
        <run_id>.partial.jsonl               while running: one line per finished case
        <run_id>.json                        when finished: the whole run

Each case is written to disk the moment it finishes, so a crash or Ctrl+C
loses at most the cases in flight. ``--resume`` rebuilds the run from the
partial file and only re-runs what is missing or failed.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import secrets
import subprocess
import sys
import time
import warnings
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable

from google import genai
from google.genai import errors
from pydantic import BaseModel, PrivateAttr

from .classifier import _load_api_key, classify_email
from .audit import AuditStore
from .dataset import ExpectedOutput, GoldenCase, GoldenDataset, load_dataset
from .models import (
    Category,
    ClassificationResult,
    ClassifierError,
    EmailClassification,
    PromptConfig,
)
from .prompt_loader import load_prompt

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNS_DIR = REPO_ROOT / "runs"
DEFAULT_DATASET = REPO_ROOT / "data" / "eval" / "dataset_v0.1.1.json"

# Free-tier friendly defaults. Raise both on a paid key.
DEFAULT_CONCURRENCY = 2
DEFAULT_REQUESTS_PER_MINUTE = 12
DEFAULT_MAX_ATTEMPTS = 4  # 1 try + 3 retries
DEFAULT_BASE_DELAY_S = 1.0  # retry waits: 1s, 2s, 4s
DEFAULT_COOLDOWN_S = 60.0  # before the second pass; lets the per-minute quota reset

SHORT_ID_LENGTH = 12
PARTIAL_SUFFIX = ".partial.jsonl"

Classify = Callable[..., Awaitable[ClassificationResult]]
Sleep = Callable[[float], Awaitable[None]]


# --------------------------------------------------------------------------
# Result models
# --------------------------------------------------------------------------


class CaseOutput(BaseModel):
    """What the model answered for one case, and what it cost.

    Prompt version and model are not repeated here: the run's ``config_id``
    already says which config produced every case.
    """

    category: Category
    summary: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int

    @classmethod
    def from_result(cls, result: ClassificationResult) -> "CaseOutput":
        return cls(
            category=result.category,
            summary=result.summary,
            latency_ms=result.latency_ms,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
        )


class CaseResult(BaseModel):
    """Raw outcome of one case. Exactly one of ``output`` and ``error`` is set.

    The expected answer and difficulty are copied from the dataset so a run
    can be scored on its own, even after the dataset file changes.
    """

    case_id: str
    expected: ExpectedOutput
    expected_difficulty: float | None
    is_edge_case: bool
    output: CaseOutput | None = None
    error: str | None = None
    # Why it failed: "transient" (rate limit, server error), "auth", "not_run",
    # or a ClassifierError.kind such as "blocked", "schema" or "api".
    error_kind: str | None = None
    attempts: int

    @property
    def is_transient(self) -> bool:
        """Failed on a rate limit or server error: the second pass re-runs it."""
        return self.error is not None and self.error_kind == "transient"

    @property
    def is_resumable(self) -> bool:
        """Failed for a reason other than the prompt, so a resume may recover it."""
        return self.error is not None and self.error_kind not in ClassifierError.PROMPT_KINDS


class ConfigFingerprint(BaseModel):
    """Everything hashed into ``config_id``: the inputs that can change outputs."""

    prompt_version: str
    model: str
    temperature: float
    system_prompt_sha256: str
    response_schema_sha256: str
    dataset_version: str
    dataset_sha256: str


class ConfigManifest(ConfigFingerprint):
    """The full description of a config, saved once as ``manifest.json``.

    Runs hold only ``config_id``; this is where to look up what it means. The
    extra fields explain the hash for people and are not part of it.
    """

    config_id: str
    system_prompt: str  # the exact text sent to the model, examples included
    prompt_file: str | None  # e.g. prompts/0.3.0.yaml
    dataset_file: str | None


class RunResult(BaseModel):
    """One execution. Its config is referenced by ``config_id`` only."""

    run_id: str
    config_id: str
    started_at: datetime
    duration_s: float
    # The commit checked out when the run started: a link to the change, for
    # people and PR comments. Never used to pick a baseline or reproduce a run.
    git_commit: str | None
    stopped_reason: str | None = None  # set when the run stopped early
    cases: list[CaseResult]

    @property
    def error_count(self) -> int:
        return sum(1 for case in self.cases if case.error is not None)

    @property
    def retryable_failures(self) -> list[str]:
        """Ids of cases that failed on transient errors: the second pass re-runs these."""
        return [case.case_id for case in self.cases if case.is_transient]

    @property
    def success_count(self) -> int:
        return sum(1 for case in self.cases if case.output is not None)

    @property
    def resumable_failures(self) -> list[str]:
        """Ids of every failure that is not the prompt's fault: resume re-runs these."""
        return [case.case_id for case in self.cases if case.is_resumable]

    # Carried in memory from run_eval to save_run, never written into the run file.
    _manifest: ConfigManifest | None = PrivateAttr(default=None)


# --------------------------------------------------------------------------
# Identity
# --------------------------------------------------------------------------


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_fingerprint(prompt: PromptConfig, dataset: GoldenDataset) -> ConfigFingerprint:
    """Describe the config. ``prompt.timestamp`` is left out: it changes nothing."""
    schema = json.dumps(EmailClassification.model_json_schema(), sort_keys=True)
    return ConfigFingerprint(
        prompt_version=prompt.version,
        model=prompt.model,
        temperature=prompt.temperature,
        system_prompt_sha256=_sha256(prompt.system_prompt),
        response_schema_sha256=_sha256(schema),
        dataset_version=dataset.dataset_version,
        dataset_sha256=dataset.content_hash(),
    )


def compute_config_id(fingerprint: ConfigFingerprint) -> str:
    """Hash only the fingerprint fields, also when given a full manifest."""
    fields = fingerprint.model_dump(include=set(ConfigFingerprint.model_fields))
    return _sha256(json.dumps(fields, sort_keys=True))


def build_manifest(prompt: PromptConfig, dataset: GoldenDataset) -> ConfigManifest:
    fingerprint = build_fingerprint(prompt, dataset)
    return ConfigManifest(
        **fingerprint.model_dump(),
        config_id=compute_config_id(fingerprint),
        system_prompt=prompt.system_prompt,
        prompt_file=prompt.source_file,
        dataset_file=dataset.source_file,
    )


def _git(*args: str) -> str | None:
    """Best-effort git lookup; metadata only, never part of the config hash."""
    try:
        completed = subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip() or None


# --------------------------------------------------------------------------
# Rate limiting and retries
# --------------------------------------------------------------------------


class RateLimiter:
    """Allow at most ``max_requests`` starts in any sliding ``period`` window.

    A semaphore alone caps requests in flight, not requests per minute: fast
    responses would still exceed the free tier's per-minute quota.
    """

    def __init__(
        self,
        max_requests: float,
        period_s: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        if max_requests < 1:
            raise ValueError("max_requests must be at least 1.")
        self._max = int(max_requests)
        self._period = period_s
        self._clock = clock
        self._sleep = sleep
        self._starts: deque[float] = deque()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        # Holding the lock while waiting keeps callers in arrival order.
        async with self._lock:
            while True:
                now = self._clock()
                while self._starts and now - self._starts[0] >= self._period:
                    self._starts.popleft()
                if len(self._starts) < self._max:
                    self._starts.append(now)
                    return
                await self._sleep(self._period - (now - self._starts[0]))


def is_retryable(error: ClassifierError) -> bool:
    """Retry only rate limits and server errors.

    Blocked prompts and schema mismatches are answers about the prompt, not
    transient faults: retrying them would hide real problems.
    """
    cause = error.__cause__
    if not isinstance(cause, errors.APIError):
        return False
    return cause.code == 429 or (cause.code is not None and cause.code >= 500)


def is_auth_error(error: ClassifierError) -> bool:
    """True when Gemini rejected the API key or its permissions.

    Gemini answers an invalid key with 400 INVALID_ARGUMENT and reason
    API_KEY_INVALID, and a key without access with 401 or 403.
    """
    cause = error.__cause__
    if not isinstance(cause, errors.APIError):
        return False
    if cause.code in (401, 403):
        return True
    text = str(cause)
    return cause.code == 400 and ("API_KEY_INVALID" in text or "API key not valid" in text)


# --------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------


class _Executor:
    """Runs cases with shared limits and retries, and stops on a rejected key."""

    def __init__(
        self,
        prompt: PromptConfig,
        client: Any,
        classify: Classify,
        concurrency: int,
        limiter: RateLimiter,
        max_attempts: int,
        base_delay_s: float,
        sleep: Sleep,
    ) -> None:
        if concurrency < 1:
            raise ValueError("concurrency must be at least 1.")
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1.")
        self.prompt = prompt
        self.client = client
        self.classify = classify
        self.semaphore = asyncio.Semaphore(concurrency)
        self.limiter = limiter
        self.max_attempts = max_attempts
        self.base_delay_s = base_delay_s
        self.sleep = sleep
        self.stopped_reason: str | None = None
        # Called with each case the moment it finishes: the journal writes it.
        self.on_case_done: Callable[[CaseResult], None] | None = None
        self.on_request_started: Callable[..., int] | None = None
        self.on_request_done: Callable[..., None] | None = None
        self.on_case_scored: Callable[[CaseResult], None] | None = None

    async def run(
        self,
        cases: list[GoldenCase],
        previous: dict[str, CaseResult] | None = None,
    ) -> list[CaseResult]:
        """Run ``cases``. With ``previous``, merge each new result into the old
        one (attempts accumulate) before reporting it, so what is written to
        disk is always the full state of the case."""

        async def one(case: GoldenCase) -> CaseResult:
            prior_attempts = previous[case.id].attempts if previous is not None else 0
            result = await self._run_case(case, prior_attempts=prior_attempts)
            new_attempts = result.attempts
            if previous is not None:
                old = previous[case.id]
                old.output = result.output
                old.error = result.error
                old.error_kind = result.error_kind
                old.attempts += result.attempts
                result = old
            if new_attempts and self.on_case_scored is not None:
                self.on_case_scored(result)
            if self.on_case_done is not None:
                self.on_case_done(result)
            return result

        return list(await asyncio.gather(*(one(case) for case in cases)))

    def _mark_not_run(self, result: CaseResult) -> CaseResult:
        result.error = f"Not run: {self.stopped_reason}"
        result.error_kind = "not_run"
        return result

    async def _run_case(self, case: GoldenCase, prior_attempts: int = 0) -> CaseResult:
        result = CaseResult(
            case_id=case.id,
            expected=case.expected_output,
            expected_difficulty=case.expected_difficulty,
            is_edge_case=case.is_edge_case,
            attempts=0,
        )
        for attempt in range(1, self.max_attempts + 1):
            async with self.semaphore:
                if self.stopped_reason:
                    return self._mark_not_run(result)
                await self.limiter.acquire()
                if self.stopped_reason:
                    return self._mark_not_run(result)
                result.attempts += 1
                request_started_at = datetime.now(timezone.utc)
                request_started = time.perf_counter()
                request_id = (
                    self.on_request_started(
                        case=case,
                        attempt_number=prior_attempts + result.attempts,
                        timestamp=request_started_at,
                    )
                    if self.on_request_started is not None
                    else None
                )
                answer: ClassificationResult | None = None
                try:
                    answer = await self.classify(
                        case.input, prompt=self.prompt, client=self.client
                    )
                    result.output = CaseOutput.from_result(answer)
                    result.error = None
                    result.error_kind = None
                except ClassifierError as exc:
                    result.error = str(exc)
                    if is_auth_error(exc):
                        result.error_kind = "auth"
                        self.stopped_reason = (
                            "the API key was rejected. Fix GEMINI_API_KEY in .env, "
                            "then resume the run."
                        )
                        return result
                    result.error_kind = "transient" if is_retryable(exc) else exc.kind
                finally:
                    if self.on_request_done is not None:
                        self.on_request_done(
                            request_id=request_id,
                            latency_ms=(
                                answer.latency_ms if answer is not None
                                else (time.perf_counter() - request_started) * 1000
                            ),
                            answer=answer,
                            outcome="success" if answer is not None else (result.error_kind or "unknown"),
                        )
                if answer is not None:
                    return result
                if result.error_kind == "auth":
                    return result
                if not result.is_transient or attempt == self.max_attempts:
                    return result
            # Back off outside the semaphore so other cases keep moving.
            await self.sleep(self.base_delay_s * 2 ** (attempt - 1))
        return result

    async def recover(
        self, results: list[CaseResult], dataset: GoldenDataset, transient_only: bool
    ) -> None:
        """Re-run failures in ``results`` in place; attempts accumulate.

        ``transient_only`` limits it to rate limits and server errors (the
        second pass); otherwise every failure that is not the prompt's fault
        is re-run (resume).
        """
        by_id = {case.id: case for case in dataset.cases}
        if transient_only:
            failed = [r for r in results if r.is_transient]
        else:
            failed = [r for r in results if r.is_resumable]
        if not failed:
            return
        await self.run(
            [by_id[r.case_id] for r in failed],
            previous={r.case_id: r for r in failed},
        )


def _attach_audit(executor: _Executor, store: AuditStore, run: RunResult, prompt: PromptConfig) -> None:
    prompt_hash = _sha256(prompt.system_prompt)

    def start_request(*, case: GoldenCase, attempt_number: int, timestamp: datetime) -> int:
        return store.start_request(
            timestamp=timestamp,
            run_id=run.run_id,
            case_id=case.id,
            attempt_number=attempt_number,
            prompt_hash=prompt_hash,
            complexity_tier=(
                "unknown" if case.expected_difficulty is None
                else "hard" if case.expected_difficulty >= 0.5
                else "easy"
            ),
            routed_model=prompt.model,
        )

    def finish_request(
        *,
        request_id: int | None,
        answer: ClassificationResult | None,
        latency_ms: float,
        outcome: str,
    ) -> None:
        if request_id is None:
            return
        store.finish_request(
            request_id,
            routed_model=prompt.model,
            prompt_tokens=answer.prompt_tokens if answer is not None else None,
            completion_tokens=answer.completion_tokens if answer is not None else None,
            latency_ms=latency_ms,
            outcome=outcome,
        )

    def record_quality(case_result: CaseResult) -> None:
        if case_result.output is not None:
            quality: float | None = float(
                case_result.output.category == case_result.expected.category
            )
        elif case_result.error_kind in ClassifierError.PROMPT_KINDS:
            quality = 0.0
        else:
            quality = None
        store.record_quality(run.run_id, case_result.case_id, quality)

    executor.on_request_started = start_request
    executor.on_request_done = finish_request
    executor.on_case_scored = record_quality


async def run_eval(
    prompt: PromptConfig,
    dataset: GoldenDataset,
    *,
    client: Any = None,
    concurrency: int = DEFAULT_CONCURRENCY,
    requests_per_minute: float = DEFAULT_REQUESTS_PER_MINUTE,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    base_delay_s: float = DEFAULT_BASE_DELAY_S,
    cooldown_s: float = DEFAULT_COOLDOWN_S,
    classify: Classify = classify_email,
    limiter: RateLimiter | None = None,
    sleep: Sleep = asyncio.sleep,
    journal_dir: str | Path | None = None,
    run_id: str | None = None,
    audit_db: str | Path | None = None,
) -> RunResult:
    """Classify every case in ``dataset`` with ``prompt`` and return raw outputs.

    A case that fails after its retries is recorded with its error; the run
    carries on. Retryable failures get one more pass after ``cooldown_s``
    (0 skips it). Cases come back in dataset order.

    With ``journal_dir``, each case is written to disk as soon as it finishes,
    so an interrupted run can be resumed. ``save_run`` then finalizes it.
    """
    if client is None:
        client = genai.Client(api_key=_load_api_key())
    executor = _Executor(
        prompt, client, classify, concurrency,
        limiter or RateLimiter(requests_per_minute, sleep=sleep),
        max_attempts, base_delay_s, sleep,
    )

    manifest = build_manifest(prompt, dataset)
    started_at = datetime.now(timezone.utc)
    run = RunResult(
        run_id=run_id or new_run_id(manifest.config_id, started_at),
        config_id=manifest.config_id,
        started_at=started_at,
        duration_s=0.0,
        git_commit=_git("rev-parse", "HEAD"),
        cases=[],
    )
    run._manifest = manifest
    audit_store = AuditStore(audit_db) if audit_db is not None else None
    if audit_store is not None:
        _attach_audit(executor, audit_store, run, prompt)
    if journal_dir is not None:
        executor.on_case_done = RunJournal.start(run, journal_dir).append

    started = time.perf_counter()
    results = await executor.run(dataset.cases)
    if (
        cooldown_s > 0
        and not executor.stopped_reason
        and any(r.is_transient for r in results)
    ):
        await sleep(cooldown_s)
        await executor.recover(results, dataset, transient_only=True)

    run.cases = results
    run.duration_s = round(time.perf_counter() - started, 3)
    run.stopped_reason = executor.stopped_reason
    return run


def new_run_id(config_id: str, started_at: datetime | None = None) -> str:
    started_at = started_at or datetime.now(timezone.utc)
    return f"{config_id[:SHORT_ID_LENGTH]}-{started_at:%Y%m%dT%H%M%SZ}-{secrets.token_hex(2)}"


async def resume_run(
    run: RunResult,
    prompt: PromptConfig,
    dataset: GoldenDataset,
    *,
    client: Any = None,
    concurrency: int = DEFAULT_CONCURRENCY,
    requests_per_minute: float = DEFAULT_REQUESTS_PER_MINUTE,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    base_delay_s: float = DEFAULT_BASE_DELAY_S,
    classify: Classify = classify_email,
    limiter: RateLimiter | None = None,
    sleep: Sleep = asyncio.sleep,
    journal_dir: str | Path | None = None,
    audit_db: str | Path | None = None,
) -> RunResult:
    """Re-run every failure of a saved run that is not the prompt's fault.

    That covers rate limits, outages and API errors such as an invalid key, so
    a run hit by a wrong key can be finished once the key is fixed.

    ``prompt`` and ``dataset`` must produce the run's ``config_id``: finishing
    a run with a different prompt would mix two configs in one result.
    """
    config_id = compute_config_id(build_fingerprint(prompt, dataset))
    if config_id != run.config_id:
        raise ValueError(
            f"Run {run.run_id} was made with config {run.config_id[:SHORT_ID_LENGTH]}, "
            f"but the given prompt and dataset give {config_id[:SHORT_ID_LENGTH]}."
        )

    updated = run.model_copy(deep=True)
    if not updated.resumable_failures:
        return updated
    if client is None:
        client = genai.Client(api_key=_load_api_key())
    executor = _Executor(
        prompt, client, classify, concurrency,
        limiter or RateLimiter(requests_per_minute, sleep=sleep),
        max_attempts, base_delay_s, sleep,
    )

    if journal_dir is not None:
        executor.on_case_done = RunJournal.start(updated, journal_dir).append
    if audit_db is not None:
        _attach_audit(executor, AuditStore(audit_db), updated, prompt)

    started = time.perf_counter()
    await executor.recover(updated.cases, dataset, transient_only=False)
    updated.duration_s = round(updated.duration_s + time.perf_counter() - started, 3)
    updated.stopped_reason = executor.stopped_reason
    return updated


# --------------------------------------------------------------------------
# Storage
# --------------------------------------------------------------------------


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text)


def config_dir_name(manifest: ConfigFingerprint, config_id: str) -> str:
    return "__".join(
        [
            _slug(manifest.prompt_version),
            _slug(manifest.model),
            _slug(manifest.dataset_version),
            config_id[:SHORT_ID_LENGTH],
        ]
    )


def find_config_dir(config_id: str, runs_dir: str | Path = DEFAULT_RUNS_DIR) -> Path | None:
    matches = [d for d in Path(runs_dir).glob(f"*__{config_id[:SHORT_ID_LENGTH]}") if d.is_dir()]
    return matches[0] if matches else None


def load_manifest(config_id: str, runs_dir: str | Path = DEFAULT_RUNS_DIR) -> ConfigManifest:
    """Look up what a ``config_id`` means."""
    config_dir = find_config_dir(config_id, runs_dir)
    if config_dir is None or not (config_dir / "manifest.json").exists():
        raise ValueError(f"No manifest for config {config_id[:SHORT_ID_LENGTH]} in {runs_dir}.")
    return ConfigManifest.model_validate_json(
        (config_dir / "manifest.json").read_text(encoding="utf-8")
    )


def _manifest_is_current(path: Path) -> bool:
    try:
        ConfigManifest.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return True


def _ensure_config_dir(run: RunResult, runs_dir: Path, warn: bool = True) -> Path:
    """Return the run's config folder, creating it and its manifest if needed.

    Warns when a folder with the same labels but a different hash exists:
    that means a prompt or dataset changed without its version being bumped.
    """
    manifest = run._manifest
    existing = find_config_dir(run.config_id, runs_dir)
    if existing is not None:
        # A folder made by an older version may hold a manifest without the
        # current fields. Same config_id, so it is safe to rewrite it in full.
        manifest_path = existing / "manifest.json"
        if manifest is not None and not _manifest_is_current(manifest_path):
            manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return existing
    if manifest is None:
        raise ValueError(
            f"Config {run.config_id[:SHORT_ID_LENGTH]} has no folder in {runs_dir} "
            "and the run carries no manifest to create one."
        )
    config_dir = runs_dir / config_dir_name(manifest, run.config_id)
    config_dir.mkdir(parents=True, exist_ok=True)

    if warn:
        labels = config_dir.name.rsplit("__", 1)[0]
        for sibling in runs_dir.glob(f"{labels}__*"):
            if sibling.is_dir() and sibling != config_dir:
                warnings.warn(
                    f"{sibling.name} has the same version labels as {config_dir.name} "
                    "but different content. Was a prompt or dataset edited without "
                    "bumping its version?",
                    stacklevel=3,
                )

    (config_dir / "manifest.json").write_text(
        manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return config_dir


def _index_entry(run: RunResult, runs_dir: Path, run_path: Path, status: str) -> dict:
    manifest = ConfigManifest.model_validate_json(
        (run_path.parent / "manifest.json").read_text(encoding="utf-8")
    )
    complete = status == "complete"
    return {
        "run_id": run.run_id,
        "status": status,  # "incomplete" while running or after a crash
        "config_id": run.config_id,
        "prompt_version": manifest.prompt_version,
        "model": manifest.model,
        "dataset_version": manifest.dataset_version,
        "started_at": run.started_at.isoformat(),
        "git_commit": run.git_commit,
        "cases": len(run.cases) if complete else None,
        "errors": run.error_count if complete else None,
        "path": run_path.relative_to(runs_dir).as_posix(),
    }


def _write_line(path: Path, record: dict, mode: str = "a") -> None:
    with path.open(mode, encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


class RunJournal:
    """Append-only record of a run in progress: a header, then one line per
    finished case. A case seen twice (second pass, resume) keeps its last line."""

    def __init__(self, path: Path) -> None:
        self.path = path

    @classmethod
    def start(cls, run: RunResult, runs_dir: str | Path) -> "RunJournal":
        """Open a journal for ``run``, holding the cases it already has."""
        runs_dir = Path(runs_dir)
        config_dir = _ensure_config_dir(run, runs_dir)
        journal = cls(config_dir / f"{run.run_id}{PARTIAL_SUFFIX}")
        header = {"type": "header", **run.model_dump(mode="json", exclude={"cases"})}
        _write_line(journal.path, header, mode="w")
        for case in run.cases:
            journal.append(case)
        final_path = config_dir / f"{run.run_id}.json"
        _upsert_index(runs_dir / "index.jsonl", _index_entry(run, runs_dir, final_path, "incomplete"))
        return journal

    def append(self, case: CaseResult) -> None:
        _write_line(self.path, {"type": "case", **case.model_dump(mode="json")})


def load_partial_run(path: str | Path, dataset: GoldenDataset) -> RunResult:
    """Rebuild an interrupted run from its journal.

    Cases that never finished come back as ``not_run``, so a resume runs them.
    A line cut short by the crash is skipped.
    """
    header: dict | None = None
    cases: dict[str, dict] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind = record.pop("type", None)
        if kind == "header":
            header = record
        elif kind == "case":
            cases[record["case_id"]] = record
    if header is None:
        raise ValueError(f"{path} has no header line.")

    results = []
    for case in dataset.cases:
        if case.id in cases:
            results.append(CaseResult.model_validate(cases[case.id]))
        else:
            results.append(
                CaseResult(
                    case_id=case.id,
                    expected=case.expected_output,
                    expected_difficulty=case.expected_difficulty,
                    is_edge_case=case.is_edge_case,
                    error="Not run: the run was interrupted before this case finished.",
                    error_kind="not_run",
                    attempts=0,
                )
            )
    header["cases"] = results
    header["stopped_reason"] = header.get("stopped_reason") or "the run was interrupted"
    return RunResult.model_validate(header)


def save_run(run: RunResult, runs_dir: str | Path = DEFAULT_RUNS_DIR) -> Path:
    """Write the finished run, mark it complete in the index, drop its journal."""
    runs_dir = Path(runs_dir)
    config_dir = _ensure_config_dir(run, runs_dir)
    partial = config_dir / f"{run.run_id}{PARTIAL_SUFFIX}"

    run_path = config_dir / f"{run.run_id}.json"
    run_path.write_text(run.model_dump_json(indent=2) + "\n", encoding="utf-8")
    _upsert_index(runs_dir / "index.jsonl", _index_entry(run, runs_dir, run_path, "complete"))
    partial.unlink(missing_ok=True)
    return run_path


def discard_run(run: RunResult, runs_dir: str | Path = DEFAULT_RUNS_DIR) -> None:
    """Remove every trace of a run that produced nothing usable."""
    runs_dir = Path(runs_dir)
    config_dir = find_config_dir(run.config_id, runs_dir) or runs_dir / "__missing__"
    (config_dir / f"{run.run_id}{PARTIAL_SUFFIX}").unlink(missing_ok=True)
    (config_dir / f"{run.run_id}.json").unlink(missing_ok=True)
    if config_dir.exists() and [p.name for p in config_dir.iterdir()] == ["manifest.json"]:
        (config_dir / "manifest.json").unlink()
        config_dir.rmdir()

    index_path = runs_dir / "index.jsonl"
    if index_path.exists():
        lines = [
            line for line in index_path.read_text(encoding="utf-8").splitlines()
            if line and json.loads(line).get("run_id") != run.run_id
        ]
        if lines:
            index_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        else:
            index_path.unlink()


def _upsert_index(index_path: Path, entry: dict) -> None:
    """Append ``entry``, or replace the line for the same run."""
    lines = []
    if index_path.exists():
        lines = [line for line in index_path.read_text(encoding="utf-8").splitlines() if line]
    replaced = False
    for i, line in enumerate(lines):
        if json.loads(line).get("run_id") == entry["run_id"]:
            lines[i] = json.dumps(entry)
            replaced = True
    if not replaced:
        lines.append(json.dumps(entry))
    index_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def find_run(run_id: str, runs_dir: str | Path = DEFAULT_RUNS_DIR) -> Path:
    """Return the final file path of ``run_id`` using the index.

    The file may not exist yet if the run is incomplete; see ``load_saved_run``.
    """
    runs_dir = Path(runs_dir)
    index_path = runs_dir / "index.jsonl"
    if index_path.exists():
        for line in index_path.read_text(encoding="utf-8").splitlines():
            if line and json.loads(line).get("run_id") == run_id:
                return runs_dir / json.loads(line)["path"]
    raise ValueError(f"Run {run_id!r} not found in {index_path}.")


def load_run(path: str | Path) -> RunResult:
    return RunResult.model_validate_json(Path(path).read_text(encoding="utf-8"))


def load_saved_run(
    run_id: str,
    runs_dir: str | Path = DEFAULT_RUNS_DIR,
    dataset: GoldenDataset | None = None,
) -> RunResult:
    """Load a finished run, or rebuild an interrupted one from its journal."""
    path = find_run(run_id, runs_dir)
    if path.exists():
        return load_run(path)
    partial = path.with_name(f"{run_id}{PARTIAL_SUFFIX}")
    if partial.exists():
        if dataset is None:
            raise ValueError(f"Run {run_id} is incomplete: resume it to finish it.")
        return load_partial_run(partial, dataset)
    raise ValueError(f"Run {run_id} is listed in the index but has no file.")


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the golden dataset through a prompt.")
    parser.add_argument("--prompt", type=Path, required=True, help="Prompt YAML file.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument(
        "--audit-db", type=Path,
        help="SQLite request audit database (default: <runs-dir>/requests.sqlite3).",
    )
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument("--rpm", type=float, default=DEFAULT_REQUESTS_PER_MINUTE,
                        help="Max requests per minute.")
    parser.add_argument("--cooldown", type=float, default=DEFAULT_COOLDOWN_S,
                        help="Seconds to wait before the second pass (0 skips it).")
    parser.add_argument("--resume", metavar="RUN_ID",
                        help="Re-run the failed cases of a saved run instead of starting a new one.")
    args = parser.parse_args(argv)
    audit_db = args.audit_db or args.runs_dir / "requests.sqlite3"

    run_id: str | None = None
    try:
        prompt = load_prompt(args.prompt)
        dataset = load_dataset(args.dataset)
        if args.resume:
            run_id = args.resume
            previous = load_saved_run(run_id, args.runs_dir, dataset)
            print(f"Resuming {run_id}: "
                  f"{len(previous.resumable_failures)} cases to re-run...")
            run = asyncio.run(
                resume_run(previous, prompt, dataset, concurrency=args.concurrency,
                           requests_per_minute=args.rpm, journal_dir=args.runs_dir,
                           audit_db=audit_db)
            )
        else:
            run_id = new_run_id(compute_config_id(build_fingerprint(prompt, dataset)))
            print(
                f"Run {run_id}: {len(dataset.cases)} cases with prompt {prompt.version} "
                f"({prompt.model}) at <= {args.rpm:g} req/min. Each case is saved as it finishes."
            )
            run = asyncio.run(
                run_eval(prompt, dataset, concurrency=args.concurrency,
                         requests_per_minute=args.rpm, cooldown_s=args.cooldown,
                         journal_dir=args.runs_dir, run_id=run_id,
                         audit_db=audit_db)
            )
            if run.stopped_reason and run.success_count == 0:
                # Nothing usable: keep it out of the run history entirely.
                discard_run(run, args.runs_dir)
                print(f"Error: run stopped, {run.stopped_reason.replace('then resume the run', 'then run again')}",
                      file=sys.stderr)
                return 1
        path = save_run(run, args.runs_dir)
    except KeyboardInterrupt:
        if run_id is None:
            print("\nInterrupted before the run started.", file=sys.stderr)
        else:
            print(f"\nInterrupted. Finished cases are saved. Continue with: "
                  f"--prompt {args.prompt} --resume {run_id}", file=sys.stderr)
        return 130
    except (ClassifierError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Run {run.run_id}: {len(run.cases)} cases, {run.error_count} errors, "
          f"{run.duration_s:.1f}s")
    print(f"Saved to {path}")

    from .scorer import format_scorecard, save_scores, score_run  # avoids an import cycle

    scored = score_run(run)
    save_scores(scored, path)
    print(format_scorecard(scored, load_manifest(run.config_id, args.runs_dir)))
    if run.stopped_reason:
        print(f"Run stopped early: {run.stopped_reason}", file=sys.stderr)
    if run.resumable_failures:
        print(f"{len(run.resumable_failures)} cases failed for reasons other than the prompt. "
              f"Finish later with: --resume {run.run_id}")
    return 1 if run.stopped_reason else 0


if __name__ == "__main__":
    raise SystemExit(main())
