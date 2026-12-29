"""SQLite audit trail for classifier requests and cost-dashboard data."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

DEFAULT_PRICING_FILE = Path(__file__).resolve().parents[2] / "config" / "model_pricing.yaml"
GPT4O_MODEL = "gpt-4o"


def load_model_pricing(path: str | Path = DEFAULT_PRICING_FILE) -> dict[str, dict[str, float]]:
    """Load per-million-token list prices from the project pricing file."""
    raw: Any = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("models"), dict):
        raise ValueError(f"{path} must contain a 'models' mapping.")

    prices: dict[str, dict[str, float]] = {}
    for model, rates in raw["models"].items():
        if (
            not isinstance(model, str)
            or not isinstance(rates, dict)
            or not isinstance(rates.get("input_per_million_tokens"), (int, float))
            or not isinstance(rates.get("output_per_million_tokens"), (int, float))
        ):
            raise ValueError(f"Invalid pricing entry for model {model!r} in {path}.")
        input_rate = float(rates["input_per_million_tokens"])
        output_rate = float(rates["output_per_million_tokens"])
        if input_rate < 0 or output_rate < 0:
            raise ValueError(f"Pricing rates cannot be negative for model {model!r}.")
        prices[model] = {
            "input": input_rate,
            "output": output_rate,
        }
    if GPT4O_MODEL not in prices:
        raise ValueError(f"{path} must define the GPT-4o comparison price.")
    return prices


def _cost(
    model: str, prompt_tokens: int | None, completion_tokens: int | None,
    prices: dict[str, dict[str, float]],
) -> float | None:
    if prompt_tokens is None or completion_tokens is None or model not in prices:
        return None
    rate = prices[model]
    return round(
        prompt_tokens * rate["input"] / 1_000_000
        + completion_tokens * rate["output"] / 1_000_000,
        12,
    )


class AuditStore:
    """Append request attempts and annotate their final verifier score."""

    def __init__(
        self,
        path: str | Path,
        pricing_path: str | Path = DEFAULT_PRICING_FILE,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.prices = load_model_pricing(pricing_path)
        with sqlite3.connect(self.path) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS requests (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    case_id TEXT NOT NULL,
                    attempt_number INTEGER NOT NULL,
                    prompt_hash TEXT NOT NULL,
                    complexity_tier TEXT NOT NULL,
                    routed_model TEXT NOT NULL,
                    cost_usd REAL,
                    gpt4o_cost_usd REAL,
                    latency_ms REAL,
                    quality_score REAL,
                    escalated INTEGER NOT NULL,
                    outcome TEXT NOT NULL
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS requests_timestamp_idx ON requests(timestamp)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS requests_run_case_idx ON requests(run_id, case_id, id)"
            )

    def start_request(
        self,
        *,
        timestamp: datetime,
        run_id: str,
        case_id: str,
        attempt_number: int,
        prompt_hash: str,
        complexity_tier: str,
        routed_model: str,
        escalated: bool = False,
    ) -> int:
        with sqlite3.connect(self.path, timeout=30) as connection:
            cursor = connection.execute(
                """
                INSERT INTO requests (
                    timestamp, run_id, case_id, attempt_number, prompt_hash,
                    complexity_tier, routed_model, cost_usd, gpt4o_cost_usd,
                    latency_ms, escalated, outcome
                ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, ?, 'started')
                """,
                (
                    timestamp.isoformat(),
                    run_id,
                    case_id,
                    attempt_number,
                    prompt_hash,
                    complexity_tier,
                    routed_model,
                    int(escalated),
                ),
            )
            return cursor.lastrowid

    def finish_request(
        self,
        request_id: int,
        *,
        routed_model: str,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        latency_ms: float,
        outcome: str,
    ) -> None:
        current_cost = _cost(routed_model, prompt_tokens, completion_tokens, self.prices)
        baseline_cost = _cost(GPT4O_MODEL, prompt_tokens, completion_tokens, self.prices)
        with sqlite3.connect(self.path, timeout=30) as connection:
            connection.execute(
                """
                UPDATE requests
                SET cost_usd = ?, gpt4o_cost_usd = ?, latency_ms = ?, outcome = ?
                WHERE id = ?
                """,
                (current_cost, baseline_cost, latency_ms, outcome, request_id),
            )

    def record_quality(self, run_id: str, case_id: str, score: float | None) -> None:
        """Attach the verifier result to the last request made for a case."""
        with sqlite3.connect(self.path, timeout=30) as connection:
            connection.execute(
                """
                UPDATE requests
                SET quality_score = ?
                WHERE id = (
                    SELECT id FROM requests
                    WHERE run_id = ? AND case_id = ?
                    ORDER BY id DESC LIMIT 1
                )
                """,
                (score, run_id, case_id),
            )


def read_requests(path: str | Path) -> list[dict[str, Any]]:
    if not Path(path).exists():
        raise FileNotFoundError(f"Audit database not found: {path}")
    with sqlite3.connect(path) as connection:
        connection.row_factory = sqlite3.Row
        return [dict(row) for row in connection.execute(
            "SELECT * FROM requests ORDER BY timestamp, id"
        )]
