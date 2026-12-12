from datetime import datetime, timezone

import pytest
from google.genai import errors

from email_classifier import ClassificationResult, ClassifierError, PromptConfig
from email_classifier.dataset import ExpectedOutput, GoldenDataset
from email_classifier.runner import (
    CaseResult,
    RateLimiter,
    RunResult,
    run_eval,
    save_run,
)
from email_classifier.scorer import (
    case_status,
    format_scorecard,
    percentile,
    save_scores,
    score_run,
)

PROMPT = PromptConfig(version="1.0.0", system_prompt="classify", model="m")


def _dataset(n=2):
    return GoldenDataset.model_validate(
        {
            "dataset_version": "v-test",
            "total_cases": n,
            "cases": [
                {"id": f"TC-{i}", "input": f"e{i}",
                 "expected_output": {"category": "billing", "one_line_summary": "s"}}
                for i in range(n)
            ],
        }
    )


def _output(category, latency=100.0, prompt_tokens=200, completion_tokens=20):
    return ClassificationResult(
        prompt_version="1.0.0", model="m", category=category, summary="s",
        latency_ms=latency, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
    )


def _case(i, expected, predicted=None, error_kind=None, difficulty=0.1, **out):
    return CaseResult(
        case_id=f"TC-{i:04d}",
        expected=ExpectedOutput(category=expected, summary="s"),
        expected_difficulty=difficulty,
        is_edge_case=difficulty is not None and difficulty >= 0.5,
        output=_output(predicted, **out) if predicted else None,
        error=None if predicted else f"failed: {error_kind}",
        error_kind=None if predicted else error_kind,
        retryable_error=error_kind == "transient",
        attempts=1,
    )


def _run(cases):
    return RunResult(
        run_id="r1", config_id="c" * 64,
        started_at=datetime.now(timezone.utc), duration_s=1.0, git_commit=None,
        git_branch=None, concurrency=1, requests_per_minute=12, cases=cases,
    )


# ---------------------------------------------------------------- status


@pytest.mark.parametrize(
    "error_kind, expected",
    [
        ("blocked", "prompt_failure"),
        ("no_output", "prompt_failure"),
        ("schema", "prompt_failure"),
        ("transient", "excluded"),
        ("api", "excluded"),  # e.g. invalid key: never the prompt's fault
        ("config", "excluded"),
        ("unknown", "excluded"),
        (None, "excluded"),
    ],
)
def test_failed_case_status_depends_on_whose_fault_it_is(error_kind, expected):
    assert case_status(_case(0, "billing", error_kind=error_kind)) == expected


def test_case_with_output_is_scored():
    assert case_status(_case(0, "billing", "technical")) == "scored"


# ---------------------------------------------------------------- metrics


def test_worked_example_from_the_explainer():
    # 60 cases: 2 excluded, 1 blocked, 52 correct, 5 wrong.
    cases = (
        [_case(i, "billing", "billing") for i in range(52)]
        + [_case(52 + i, "billing", "general") for i in range(5)]
        + [_case(57, "billing", error_kind="blocked")]
        + [_case(58 + i, "billing", error_kind="transient") for i in range(2)]
    )
    m = score_run(_run(cases)).metrics

    assert (m.total, m.excluded, m.counted) == (60, 2, 58)
    assert m.coverage == pytest.approx(0.9667, abs=1e-4)
    assert m.overall.correct == 52 and m.overall.counted == 58
    assert m.overall.accuracy == pytest.approx(0.8966, abs=1e-4)
    assert m.overall.prompt_failures == 1


def test_per_category_and_confusion_use_expected_category():
    cases = [
        _case(0, "billing", "billing"),
        _case(1, "billing", "account"),
        _case(2, "account", "account"),
        _case(3, "general", "technical"),
        _case(4, "general", error_kind="schema"),
    ]
    m = score_run(_run(cases)).metrics

    assert (m.per_category["billing"].correct, m.per_category["billing"].counted) == (1, 2)
    assert m.per_category["account"].accuracy == 1.0
    assert m.per_category["general"].accuracy == 0.0
    assert m.per_category["general"].prompt_failures == 1
    assert m.per_category["technical"].accuracy is None  # no expected-technical cases
    assert m.confusion["billing"]["account"] == 1
    assert m.confusion["general"]["technical"] == 1
    assert sum(m.confusion["general"].values()) == 1  # prompt failures are not in it


def test_hard_and_easy_split_at_half():
    cases = [
        _case(0, "billing", "billing", difficulty=0.9),
        _case(1, "billing", "general", difficulty=0.5),
        _case(2, "billing", "billing", difficulty=0.49),
        _case(3, "billing", "billing", difficulty=None),
    ]
    m = score_run(_run(cases)).metrics

    assert (m.by_difficulty["hard"].correct, m.by_difficulty["hard"].counted) == (1, 2)
    assert (m.by_difficulty["easy"].correct, m.by_difficulty["easy"].counted) == (1, 1)


def test_latency_and_tokens_only_from_cases_with_output():
    cases = [
        _case(i, "billing", "billing", latency=float(lat), prompt_tokens=100, completion_tokens=10)
        for i, lat in enumerate([100, 200, 300, 400])
    ] + [_case(9, "billing", error_kind="transient")]
    m = score_run(_run(cases)).metrics

    assert m.latency_ms.p50 == 200.0
    assert m.latency_ms.p95 == 400.0
    assert m.tokens.mean_prompt == 100
    assert m.tokens.mean_completion == 10
    assert m.tokens.total == 440


def test_percentile_is_nearest_rank():
    assert percentile([], 50) is None
    assert percentile([5.0], 95) == 5.0
    values = [float(v) for v in range(1, 21)]
    assert percentile(values, 50) == 10.0
    assert percentile(values, 95) == 19.0


def test_everything_excluded_gives_no_accuracy():
    m = score_run(_run([_case(0, "billing", error_kind="api")])).metrics
    assert m.coverage == 0.0
    assert m.overall.accuracy is None


# ---------------------------------------------------------------- end to end


async def test_runner_records_error_kind_and_scores_file_is_saved(tmp_path):
    async def classify(text, prompt, client):
        if text == "e0":
            raise ClassifierError("Prompt was blocked: SAFETY", kind="blocked")
        try:
            raise errors.APIError(404, {"error": {"code": 404, "message": "model not found"}})
        except errors.APIError as api:
            raise ClassifierError(f"Gemini API call failed: {api}", kind="api") from api

    async def no_sleep(_):
        return None

    run = await run_eval(
        PROMPT, _dataset(2), client=object(), classify=classify,
        limiter=RateLimiter(1000), sleep=no_sleep, cooldown_s=0,
    )
    assert [c.error_kind for c in run.cases] == ["blocked", "api"]

    scored = score_run(run)
    assert [c.status for c in scored.cases] == ["prompt_failure", "excluded"]

    out = save_scores(scored, save_run(run, tmp_path))
    assert out.name == f"{run.run_id}.scores.json"
    assert "coverage" in format_scorecard(scored)
