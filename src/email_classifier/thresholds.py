"""Load regression thresholds from config/thresholds.yaml, with env overrides.

The file is reviewed like code. Any value can be overridden for one run with an
environment variable named ``EVAL_<SECTION>_<KEY>``, such as
``EVAL_ACCURACY_CRITICAL_POINTS=10``; the container step relies on this.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping

import yaml
from pydantic import BaseModel, Field

DEFAULT_THRESHOLDS_FILE = Path(__file__).resolve().parents[2] / "config" / "thresholds.yaml"


class CoverageThresholds(BaseModel):
    min_shared: float = Field(0.95, ge=0, le=1)


class AccuracyThresholds(BaseModel):
    warn_points: float = Field(3, ge=0)
    critical_points: float = Field(8, ge=0)


class CategoryThresholds(AccuracyThresholds):
    min_cases_warn: int = Field(2, ge=1)
    min_cases_critical: int = Field(3, ge=1)


class WarnPercent(BaseModel):
    warn_percent: float = Field(ge=0)


class Thresholds(BaseModel):
    coverage: CoverageThresholds = CoverageThresholds()
    accuracy: AccuracyThresholds = AccuracyThresholds()
    per_category_accuracy: CategoryThresholds = CategoryThresholds()
    latency_p95: WarnPercent = WarnPercent(warn_percent=25)
    tokens_mean: WarnPercent = WarnPercent(warn_percent=15)


def load_thresholds(
    path: str | Path = DEFAULT_THRESHOLDS_FILE,
    environ: Mapping[str, str] | None = None,
) -> Thresholds:
    """Read the file, then apply ``EVAL_<SECTION>_<KEY>`` overrides."""
    environ = os.environ if environ is None else environ
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}
    data = data or {}

    for section, model in Thresholds.model_fields.items():
        for key in model.annotation.model_fields:
            name = f"EVAL_{section}_{key}".upper()
            if name in environ:
                data.setdefault(section, {})[key] = environ[name]
    return Thresholds.model_validate(data)
