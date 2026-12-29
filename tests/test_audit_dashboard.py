import asyncio
import hashlib

from google.genai import errors

from email_classifier import ClassificationResult, ClassifierError, PromptConfig
from email_classifier.audit import read_requests
from email_classifier.dashboard import main as dashboard_main
from email_classifier.dashboard import render_dashboard, summarize_requests
from email_classifier.dataset import GoldenDataset
from email_classifier.runner import RateLimiter, resume_run, run_eval


PROMPT = PromptConfig(
    version="1.0.0",
    system_prompt="classify",
    model="gemini-3.5-flash-lite",
)


def _dataset():
    return GoldenDataset.model_validate(
        {
            "dataset_version": "v-test",
            "total_cases": 1,
            "cases": [
                {
                    "id": "case-1",
                    "input": "email",
                    "expected_output": {
                        "category": "billing",
                        "one_line_summary": "billing request",
                    },
                    "expected_difficulty": 0.8,
                }
            ],
        }
    )


async def _no_sleep(_seconds):
    return None


def _rate_limit_error():
    try:
        raise errors.APIError(429, {"error": {"code": 429, "message": "rate limited"}})
    except errors.APIError as api_error:
        try:
            raise ClassifierError("rate limited", kind="api") from api_error
        except ClassifierError as wrapped:
            return wrapped


def test_runner_audits_each_attempt_and_dashboard_compares_cost(tmp_path):
    calls = 0
    db_path = tmp_path / "requests.sqlite3"

    async def classify(text, prompt, client):
        nonlocal calls
        if calls == 0:
            [in_flight] = read_requests(db_path)
            assert in_flight["outcome"] == "started"
            assert in_flight["latency_ms"] is None
        calls += 1
        if calls == 1:
            raise _rate_limit_error()
        return ClassificationResult(
            prompt_version=prompt.version,
            model=prompt.model,
            category="billing",
            summary="classified",
            latency_ms=12.5,
            prompt_tokens=100,
            completion_tokens=20,
        )

    asyncio.run(
        run_eval(
            PROMPT,
            _dataset(),
            client=object(),
            classify=classify,
            limiter=RateLimiter(100),
            sleep=_no_sleep,
            cooldown_s=0,
            max_attempts=2,
            audit_db=db_path,
        )
    )

    rows = read_requests(db_path)
    assert len(rows) == 2
    assert [row["attempt_number"] for row in rows] == [1, 2]
    assert rows[0]["cost_usd"] is None
    assert rows[1]["cost_usd"] == 0.000018
    assert rows[1]["gpt4o_cost_usd"] == 0.00045
    assert rows[1]["prompt_hash"] == hashlib.sha256(b"classify").hexdigest()
    assert rows[1]["complexity_tier"] == "hard"
    assert rows[1]["routed_model"] == PROMPT.model
    assert rows[1]["quality_score"] == 1.0
    assert rows[1]["escalated"] == 0

    summary = summarize_requests(rows)
    assert summary["savings_percent"] == 96.0
    dashboard = render_dashboard(rows)
    assert "96.0%" in dashboard
    assert "gemini-3.5-flash-lite" in dashboard
    assert "Daily cost comparison" in dashboard
    assert "Weekly cost comparison" in dashboard
    assert "Escalation rate over time" in dashboard
    output_path = tmp_path / "dashboard.html"
    assert dashboard_main(["--db", str(db_path), "--output", str(output_path)]) == 0
    assert output_path.read_text(encoding="utf-8") == dashboard


def test_prompt_failure_gets_zero_quality_and_unknown_cost(tmp_path):
    async def classify(text, prompt, client):
        raise ClassifierError("blocked", kind="blocked")

    db_path = tmp_path / "requests.sqlite3"
    asyncio.run(
        run_eval(
            PROMPT,
            _dataset(),
            client=object(),
            classify=classify,
            limiter=RateLimiter(100),
            sleep=_no_sleep,
            cooldown_s=0,
            audit_db=db_path,
        )
    )

    [row] = read_requests(db_path)
    assert row["quality_score"] == 0.0
    assert row["cost_usd"] is None
    dashboard = render_dashboard([row])
    assert "Incorrect" in dashboard
    assert "n/a" in dashboard


def test_resume_appends_request_and_scores_new_attempt(tmp_path):
    async def unavailable(text, prompt, client):
        raise ClassifierError("provider unavailable", kind="api")

    async def recovered(text, prompt, client):
        return ClassificationResult(
            prompt_version=prompt.version,
            model=prompt.model,
            category="billing",
            summary="classified",
            latency_ms=8.0,
            prompt_tokens=50,
            completion_tokens=10,
        )

    dataset = _dataset()
    db_path = tmp_path / "requests.sqlite3"
    initial = asyncio.run(
        run_eval(
            PROMPT,
            dataset,
            client=object(),
            classify=unavailable,
            limiter=RateLimiter(100),
            sleep=_no_sleep,
            cooldown_s=0,
            audit_db=db_path,
        )
    )
    assert read_requests(db_path)[0]["quality_score"] is None

    asyncio.run(
        resume_run(
            initial,
            PROMPT,
            dataset,
            client=object(),
            classify=recovered,
            limiter=RateLimiter(100),
            sleep=_no_sleep,
            audit_db=db_path,
        )
    )
    rows = read_requests(db_path)
    assert [row["attempt_number"] for row in rows] == [1, 2]
    assert rows[-1]["quality_score"] == 1.0
