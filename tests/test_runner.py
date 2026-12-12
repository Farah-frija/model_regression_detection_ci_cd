import asyncio
import json
import random

import pytest
from google.genai import errors

from email_classifier import ClassificationResult, ClassifierError, PromptConfig
from email_classifier.dataset import GoldenDataset, load_dataset
from email_classifier.runner import (
    DEFAULT_DATASET,
    RateLimiter,
    build_fingerprint,
    compute_config_id,
    find_run,
    load_manifest,
    load_partial_run,
    load_run,
    load_saved_run,
    resume_run,
    run_eval,
    save_run,
)

PROMPT = PromptConfig(version="1.0.0", system_prompt="classify", model="m", temperature=0.0)


def _dataset(n=5, version="v-test"):
    return GoldenDataset.model_validate(
        {
            "dataset_version": version,
            "total_cases": n,
            "cases": [
                {
                    "id": f"TC-{i:04d}",
                    "input": f"email {i}",
                    "expected_output": {"category": "billing", "one_line_summary": f"s{i}"},
                    "expected_difficulty": i / 10,
                    "is_edge_case": i == 0,
                }
                for i in range(n)
            ],
        }
    )


def _result(text, prompt):
    return ClassificationResult(
        prompt_version=prompt.version, model=prompt.model, category="billing",
        summary=f"summary of {text}", latency_ms=5.0, prompt_tokens=10, completion_tokens=3,
    )


def _api_error(code):
    try:
        raise errors.APIError(code, {"error": {"code": code, "message": f"err {code}"}})
    except errors.APIError as api:
        try:
            raise ClassifierError(f"Gemini API call failed: {api}") from api
        except ClassifierError as wrapped:
            return wrapped


class NoLimit(RateLimiter):
    def __init__(self):
        super().__init__(10_000)


async def no_sleep(_seconds):
    return None


def _run(**kwargs):
    kwargs.setdefault("client", object())
    kwargs.setdefault("limiter", NoLimit())
    kwargs.setdefault("sleep", no_sleep)
    return run_eval(PROMPT, kwargs.pop("dataset", _dataset()), **kwargs)


# ---------------------------------------------------------------- dataset


def test_dataset_maps_one_line_summary_to_summary():
    ds = _dataset(1)
    assert ds.cases[0].expected_output.summary == "s0"


def test_dataset_rejects_duplicate_ids():
    raw = _dataset(2).model_dump(by_alias=True)
    raw["cases"][1]["id"] = raw["cases"][0]["id"]
    with pytest.raises(ValueError, match="Duplicate"):
        GoldenDataset.model_validate(raw)


def test_dataset_rejects_wrong_total():
    raw = _dataset(2).model_dump(by_alias=True)
    raw["total_cases"] = 3
    with pytest.raises(ValueError, match="total_cases"):
        GoldenDataset.model_validate(raw)


def test_real_dataset_loads():
    ds = load_dataset(DEFAULT_DATASET)
    assert len(ds.cases) == ds.total_cases


def test_difficulty_does_not_change_dataset_hash():
    a = _dataset(3)
    b = _dataset(3)
    b.cases[0].expected_difficulty = 0.99
    assert a.content_hash() == b.content_hash()


# ---------------------------------------------------------------- config id


def test_config_id_is_stable_and_ignores_prompt_timestamp():
    ds = _dataset()
    later = PROMPT.model_copy(update={"timestamp": PROMPT.timestamp.replace(year=2000)})
    assert compute_config_id(build_fingerprint(PROMPT, ds)) == compute_config_id(
        build_fingerprint(later, ds)
    )


@pytest.mark.parametrize(
    "change",
    [
        {"system_prompt": "classify!"},
        {"model": "other"},
        {"temperature": 0.5},
        {"version": "1.0.1"},
    ],
)
def test_config_id_changes_with_prompt_content(change):
    ds = _dataset()
    base = compute_config_id(build_fingerprint(PROMPT, ds))
    changed = compute_config_id(build_fingerprint(PROMPT.model_copy(update=change), ds))
    assert base != changed


def test_config_id_changes_with_dataset_content():
    a, b = _dataset(), _dataset()
    b.cases[0].input = "different"
    assert compute_config_id(build_fingerprint(PROMPT, a)) != compute_config_id(
        build_fingerprint(PROMPT, b)
    )


# ---------------------------------------------------------------- runner


async def test_collects_outputs_in_dataset_order():
    async def classify(text, prompt, client):
        await asyncio.sleep(random.random() / 100)
        return _result(text, prompt)

    run = await _run(classify=classify, concurrency=3)

    assert [c.case_id for c in run.cases] == [f"TC-{i:04d}" for i in range(5)]
    assert [c.output.summary for c in run.cases] == [f"summary of email {i}" for i in range(5)]
    assert run.cases[0].is_edge_case and run.cases[0].expected_difficulty == 0.0
    assert run.error_count == 0
    assert run._manifest.prompt_version == "1.0.0"


async def test_concurrency_limit_is_respected():
    in_flight = peak = 0

    async def classify(text, prompt, client):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return _result(text, prompt)

    await _run(classify=classify, concurrency=2, dataset=_dataset(8))
    assert peak == 2


async def test_rate_limit_error_is_retried_with_backoff():
    calls = {}
    waits = []

    async def classify(text, prompt, client):
        calls[text] = calls.get(text, 0) + 1
        if text == "email 1" and calls[text] < 3:
            raise _api_error(429)
        return _result(text, prompt)

    async def record_sleep(seconds):
        waits.append(seconds)

    run = await _run(classify=classify, sleep=record_sleep, base_delay_s=1.0)

    case = run.cases[1]
    assert case.output is not None and case.error is None
    assert case.attempts == 3
    assert waits == [1.0, 2.0]


async def test_non_retryable_error_is_recorded_and_run_continues():
    async def classify(text, prompt, client):
        if text == "email 2":
            raise ClassifierError("Model output did not match the schema")
        return _result(text, prompt)

    run = await _run(classify=classify)

    assert run.cases[2].output is None
    assert "schema" in run.cases[2].error
    assert run.cases[2].attempts == 1
    assert run.error_count == 1
    assert all(c.output for i, c in enumerate(run.cases) if i != 2)


async def test_retries_stop_after_max_attempts():
    async def classify(text, prompt, client):
        raise _api_error(503)

    run = await _run(classify=classify, dataset=_dataset(1), max_attempts=3, cooldown_s=0)

    assert run.cases[0].attempts == 3
    assert "503" in run.cases[0].error
    assert run.cases[0].is_transient
    assert run.retryable_failures == ["TC-0000"]


async def test_rate_limiter_spaces_requests_over_the_window():
    now = [0.0]
    waits = []

    async def fake_sleep(seconds):
        waits.append(seconds)
        now[0] += seconds

    limiter = RateLimiter(2, period_s=60.0, clock=lambda: now[0], sleep=fake_sleep)
    for _ in range(5):
        await limiter.acquire()

    # 2 allowed at t=0, the 3rd waits for the window, and so on.
    assert waits == [60.0, 60.0]
    assert now[0] == 120.0


# ---------------------------------------------------------------- storage


async def test_save_run_writes_manifest_run_and_index(tmp_path):
    async def classify(text, prompt, client):
        return _result(text, prompt)

    first = await _run(classify=classify)
    second = await _run(classify=classify)
    p1 = save_run(first, tmp_path)
    p2 = save_run(second, tmp_path)

    assert p1.parent == p2.parent  # same config, same folder
    assert p1 != p2  # repeat runs never overwrite
    assert p1.parent.name.startswith("1.0.0__m__v-test__")
    manifest = json.loads((p1.parent / "manifest.json").read_text())
    assert manifest["config_id"] == first.config_id

    index = [json.loads(line) for line in (tmp_path / "index.jsonl").read_text().splitlines()]
    assert [e["run_id"] for e in index] == [first.run_id, second.run_id]
    assert load_run(p1).cases[0].output.summary == "summary of email 0"


async def test_save_run_warns_when_labels_match_but_content_differs(tmp_path):
    async def classify(text, prompt, client):
        return _result(text, prompt)

    save_run(await _run(classify=classify), tmp_path)
    edited = PROMPT.model_copy(update={"system_prompt": "edited without bump"})
    run = await run_eval(
        edited, _dataset(), client=object(), classify=classify,
        limiter=NoLimit(), sleep=no_sleep,
    )
    with pytest.warns(UserWarning, match="without"):
        save_run(run, tmp_path)


# ---------------------------------------------------------------- recovery


async def test_second_pass_recovers_cases_after_cooldown():
    calls = {}
    waits = []

    async def classify(text, prompt, client):
        calls[text] = calls.get(text, 0) + 1
        if text == "email 3" and calls[text] <= 4:  # fails the whole first pass
            raise _api_error(429)
        return _result(text, prompt)

    async def record_sleep(seconds):
        waits.append(seconds)

    run = await _run(classify=classify, sleep=record_sleep, cooldown_s=60.0)

    assert run.error_count == 0
    assert run.cases[3].attempts == 5
    assert waits == [1.0, 2.0, 4.0, 60.0]


async def test_no_second_pass_for_non_retryable_errors():
    waits = []

    async def classify(text, prompt, client):
        if text == "email 0":
            raise ClassifierError("Prompt was blocked: SAFETY")
        return _result(text, prompt)

    async def record_sleep(seconds):
        waits.append(seconds)

    run = await _run(classify=classify, sleep=record_sleep, cooldown_s=60.0)

    assert waits == []
    assert run.cases[0].attempts == 1
    assert not run.cases[0].is_transient
    assert run.retryable_failures == []


async def test_resume_finishes_failed_cases_under_the_same_run_id(tmp_path):
    outage = {"on": True}

    async def classify(text, prompt, client):
        if outage["on"] and text in {"email 1", "email 4"}:
            raise _api_error(429)
        return _result(text, prompt)

    run = await _run(classify=classify, cooldown_s=0)
    path = save_run(run, tmp_path)
    assert run.retryable_failures == ["TC-0001", "TC-0004"]

    outage["on"] = False
    resumed = await resume_run(
        load_run(find_run(run.run_id, tmp_path)), PROMPT, _dataset(),
        client=object(), classify=classify, limiter=NoLimit(), sleep=no_sleep,
    )
    assert resumed.run_id == run.run_id
    assert resumed.error_count == 0
    assert resumed.cases[1].attempts == run.cases[1].attempts + 1
    assert run.error_count == 2  # the original object is left untouched

    assert save_run(resumed, tmp_path) == path
    index = [json.loads(line) for line in (tmp_path / "index.jsonl").read_text().splitlines()]
    assert len(index) == 1 and index[0]["errors"] == 0


async def test_resume_rejects_a_different_prompt():
    async def classify(text, prompt, client):
        return _result(text, prompt)

    run = await _run(classify=classify)
    other = PROMPT.model_copy(update={"system_prompt": "different"})
    with pytest.raises(ValueError, match="config"):
        await resume_run(run, other, _dataset(), client=object(), classify=classify)


def test_find_run_reports_unknown_id(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        find_run("nope", tmp_path)


def _api_error_kind(code):
    wrapped = _api_error(code)
    wrapped.kind = "api"
    return wrapped


async def test_other_api_errors_are_not_retried_but_are_resumable():
    # e.g. 404 model not found: not transient, not the prompt's fault, not a bad key
    key = {"valid": False}
    calls = {"n": 0}
    waits = []

    async def classify(text, prompt, client):
        calls["n"] += 1
        if not key["valid"]:
            raise _api_error_kind(404)
        return _result(text, prompt)

    async def record_sleep(seconds):
        waits.append(seconds)

    run = await _run(classify=classify, sleep=record_sleep, cooldown_s=60.0)

    assert calls["n"] == 5  # one try per case: no retries, no second pass
    assert waits == []
    assert all(c.error_kind == "api" for c in run.cases)
    assert run.retryable_failures == []
    assert len(run.resumable_failures) == 5

    key["valid"] = True
    resumed = await resume_run(
        run, PROMPT, _dataset(), client=object(), classify=classify,
        limiter=NoLimit(), sleep=no_sleep,
    )
    assert resumed.error_count == 0
    assert resumed.resumable_failures == []


async def test_resume_never_reruns_prompt_failures():
    calls = []

    async def classify(text, prompt, client):
        calls.append(text)
        if text == "email 0":
            raise ClassifierError("Prompt was blocked: SAFETY", kind="blocked")
        return _result(text, prompt)

    run = await _run(classify=classify)
    assert run.resumable_failures == []

    calls.clear()
    resumed = await resume_run(
        run, PROMPT, _dataset(), client=object(), classify=classify,
        limiter=NoLimit(), sleep=no_sleep,
    )
    assert calls == []
    assert resumed.cases[0].error_kind == "blocked"


def _bad_key_error():
    try:
        raise errors.APIError(
            400,
            {"error": {"code": 400, "message": "API key not valid. Please pass a valid API key.",
                       "status": "INVALID_ARGUMENT",
                       "details": [{"reason": "API_KEY_INVALID"}]}},
        )
    except errors.APIError as api:
        try:
            raise ClassifierError(f"Gemini API call failed: {api}", kind="api") from api
        except ClassifierError as wrapped:
            return wrapped


async def test_rejected_key_stops_the_run_at_the_first_error():
    calls = []
    waits = []

    async def classify(text, prompt, client):
        calls.append(text)
        raise _bad_key_error()

    async def record_sleep(seconds):
        waits.append(seconds)

    run = await _run(classify=classify, concurrency=1, sleep=record_sleep,
                     dataset=_dataset(10), cooldown_s=60.0)

    assert calls == ["email 0"]  # one request, not ten
    assert waits == []  # no retry, no second pass
    assert run.stopped_reason and "API key" in run.stopped_reason
    assert run.cases[0].error_kind == "auth"
    assert all(c.error_kind == "not_run" and c.attempts == 0 for c in run.cases[1:])
    assert run.success_count == 0
    assert len(run.resumable_failures) == 10


async def test_resume_after_fixing_the_key_finishes_the_run():
    key = {"valid": True}

    async def classify(text, prompt, client):
        if not key["valid"]:
            raise _bad_key_error()
        if text == "email 2":
            key["valid"] = False  # key revoked mid-run
        return _result(text, prompt)

    run = await _run(classify=classify, concurrency=1)
    assert run.success_count == 3 and run.stopped_reason

    key["valid"] = True
    resumed = await resume_run(
        run, PROMPT, _dataset(), client=object(), classify=classify,
        limiter=NoLimit(), sleep=no_sleep,
    )
    assert resumed.error_count == 0
    assert resumed.stopped_reason is None


@pytest.mark.parametrize("code, auth", [(401, True), (403, True), (400, False), (429, False)])
def test_auth_error_detection(code, auth):
    from email_classifier.runner import is_auth_error

    assert is_auth_error(_api_error(code)) is auth


def test_cli_saves_nothing_when_the_key_is_rejected_on_every_case(tmp_path, monkeypatch, capsys):
    from email_classifier import runner

    async def fake_run_eval(prompt, dataset, **kwargs):
        async def classify(text, prompt, client):
            raise _bad_key_error()
        return await run_eval(prompt, dataset, client=object(), classify=classify,
                              limiter=NoLimit(), sleep=no_sleep, cooldown_s=0,
                              journal_dir=kwargs["journal_dir"], run_id=kwargs["run_id"])

    monkeypatch.setattr(runner, "run_eval", fake_run_eval)
    code = runner.main(["--prompt", "prompts/0.1.0.yaml", "--runs-dir", str(tmp_path)])

    assert code == 1
    assert "API key was rejected" in capsys.readouterr().err
    assert not any(tmp_path.iterdir())



# ---------------------------------------------------------------- saved as it goes


class Crash(Exception):
    """Stands in for a power cut or Ctrl+C in the middle of a run."""


def _index(tmp_path):
    return [json.loads(line) for line in (tmp_path / "index.jsonl").read_text().splitlines()]


async def test_each_case_is_on_disk_before_the_run_ends(tmp_path):
    seen_on_disk = []

    async def classify(text, prompt, client):
        partial = list(tmp_path.glob("*/*.partial.jsonl"))
        seen_on_disk.append(len(partial[0].read_text().splitlines()) - 1 if partial else None)
        return _result(text, prompt)

    run = await _run(classify=classify, concurrency=1, journal_dir=tmp_path)

    # When case n starts, the n cases before it are already written.
    assert seen_on_disk == [0, 1, 2, 3, 4]
    assert _index(tmp_path)[0]["status"] == "incomplete"

    path = save_run(run, tmp_path)
    assert path.exists()
    assert not list(tmp_path.glob("*/*.partial.jsonl"))
    assert _index(tmp_path)[0]["status"] == "complete"


async def test_crashed_run_resumes_without_redoing_finished_cases(tmp_path):
    calls = []
    crash = {"on": True}

    async def classify(text, prompt, client):
        if crash["on"] and text not in {"email 0", "email 1", "email 2"}:
            raise Crash()
        calls.append(text)
        return _result(text, prompt)

    with pytest.raises(Crash):
        await _run(classify=classify, concurrency=1, journal_dir=tmp_path, run_id="r-crash")

    restored = load_saved_run("r-crash", tmp_path, _dataset())
    assert restored.success_count == 3
    assert [c.error_kind for c in restored.cases[3:]] == ["not_run", "not_run"]
    assert restored.resumable_failures == ["TC-0003", "TC-0004"]

    crash["on"] = False
    calls.clear()
    resumed = await resume_run(
        restored, PROMPT, _dataset(), client=object(), classify=classify,
        limiter=NoLimit(), sleep=no_sleep, journal_dir=tmp_path,
    )
    assert calls == ["email 3", "email 4"]  # finished cases are not redone
    assert resumed.error_count == 0
    save_run(resumed, tmp_path)
    assert load_saved_run("r-crash", tmp_path).success_count == 5


async def test_crash_during_resume_keeps_resume_progress(tmp_path):
    async def failing(text, prompt, client):
        raise _api_error(503)

    run = await _run(classify=failing, journal_dir=tmp_path, run_id="r2", cooldown_s=0)
    save_run(run, tmp_path)

    async def flaky(text, prompt, client):
        if text == "email 4":
            raise Crash()
        return _result(text, prompt)

    with pytest.raises(Crash):
        await resume_run(run, PROMPT, _dataset(), client=object(), classify=flaky,
                         limiter=NoLimit(), sleep=no_sleep, concurrency=1,
                         journal_dir=tmp_path)

    journal = next(tmp_path.glob("*/r2.partial.jsonl"))
    assert load_partial_run(journal, _dataset()).success_count == 4


async def test_cut_off_last_line_is_ignored(tmp_path):
    async def classify(text, prompt, client):
        return _result(text, prompt)

    await _run(classify=classify, journal_dir=tmp_path, run_id="r3")
    journal = next(tmp_path.glob("*/r3.partial.jsonl"))
    with journal.open("a") as handle:
        handle.write('{"type": "case", "case_id": "TC-00')  # crash mid-write

    assert load_partial_run(journal, _dataset()).success_count == 5



# ---------------------------------------------------------------- manifest


async def test_manifest_holds_config_details_and_run_holds_only_the_id(tmp_path):
    from email_classifier import load_prompt

    prompt = load_prompt("prompts/0.3.0.yaml")
    dataset = load_dataset(DEFAULT_DATASET)
    small = GoldenDataset.model_validate(
        {**dataset.model_dump(by_alias=True), "total_cases": 2, "cases": dataset.model_dump(by_alias=True)["cases"][:2]}
    )
    small.source_file = dataset.source_file

    async def classify(text, prompt, client):
        return _result(text, prompt)

    run = await run_eval(prompt, small, client=object(), classify=classify,
                         limiter=NoLimit(), sleep=no_sleep)
    path = save_run(run, tmp_path)

    saved = json.loads(path.read_text())
    assert "config" not in saved
    assert saved["config_id"] == run.config_id
    assert set(saved) == {"run_id", "config_id", "started_at", "duration_s",
                          "git_commit", "stopped_reason", "cases"}
    assert set(saved["cases"][0]["output"]) == {
        "category", "summary", "latency_ms", "prompt_tokens", "completion_tokens"}

    manifest = load_manifest(run.config_id, tmp_path)
    assert manifest.config_id == run.config_id
    assert manifest.system_prompt == prompt.system_prompt
    assert manifest.prompt_file == "prompts/0.3.0.yaml"
    assert manifest.dataset_file == "data/eval/dataset_v0.1.1.json"
    assert manifest.model == "gemini-3.5-flash-lite"


def test_source_file_details_do_not_change_config_id():
    ds = _dataset()
    moved = PROMPT.model_copy(update={"source_file": "elsewhere.yaml"})
    assert compute_config_id(build_fingerprint(PROMPT, ds)) == compute_config_id(
        build_fingerprint(moved, ds)
    )


def test_load_manifest_reports_unknown_config(tmp_path):
    with pytest.raises(ValueError, match="No manifest"):
        load_manifest("f" * 64, tmp_path)


async def test_old_format_manifest_is_upgraded_not_fatal(tmp_path):
    async def classify(text, prompt, client):
        return _result(text, prompt)

    first = await _run(classify=classify)
    config_dir = tmp_path / "1.0.0__m__v-test__" f"{first.config_id[:12]}"
    config_dir.mkdir()
    (config_dir / "manifest.json").write_text(json.dumps({"config_id": first.config_id, "prompt_version": "1.0.0"}))

    run = await _run(classify=classify, journal_dir=tmp_path)
    save_run(run, tmp_path)

    assert load_manifest(run.config_id, tmp_path).system_prompt == "classify"
