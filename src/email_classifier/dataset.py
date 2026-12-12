"""Load and validate the golden evaluation dataset.

The dataset is validated before any API call, so a malformed case fails the run
for free instead of after paying for half of it.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .models import Category


class ExpectedOutput(BaseModel):
    """The answer key for one case.

    The dataset file calls the summary ``one_line_summary``; the classifier
    returns ``summary``. The alias maps one to the other here, in one place.
    """

    model_config = ConfigDict(populate_by_name=True)

    category: Category
    summary: str = Field(alias="one_line_summary")


class GoldenCase(BaseModel):
    """One labelled email. Unknown fields in the file are ignored."""

    id: str
    input: str
    expected_output: ExpectedOutput
    expected_difficulty: float | None = None
    raw_difficulty: float | None = None
    is_edge_case: bool = False
    edge_case_type: str | None = None
    notes: str | None = None


class GoldenDataset(BaseModel):
    dataset_version: str
    total_cases: int
    cases: list[GoldenCase]
    # Where it was loaded from, for the run manifest. Not part of the hash.
    source_file: str | None = None

    @model_validator(mode="after")
    def _check_cases(self) -> "GoldenDataset":
        if not self.cases:
            raise ValueError("Dataset contains no cases.")
        if self.total_cases != len(self.cases):
            raise ValueError(
                f"total_cases is {self.total_cases} but the file holds "
                f"{len(self.cases)} cases."
            )
        ids = [case.id for case in self.cases]
        duplicates = sorted({case_id for case_id in ids if ids.count(case_id) > 1})
        if duplicates:
            raise ValueError(f"Duplicate case ids: {', '.join(duplicates)}")
        return self

    def content_hash(self) -> str:
        """Hash only what can change the classifier's output or its grading.

        Inputs and expected answers are included. Difficulty scores and notes
        are not: they describe cases but never change what the model sees or
        what counts as correct, so rescoring difficulty does not invalidate
        saved runs.
        """
        canonical = [
            {
                "id": case.id,
                "input": case.input,
                "category": case.expected_output.category,
                "summary": case.expected_output.summary,
            }
            for case in self.cases
        ]
        payload = json.dumps(canonical, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_dataset(path: str | Path) -> GoldenDataset:
    """Read and validate a dataset JSON file."""
    from .prompt_loader import _display_path

    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    dataset = GoldenDataset.model_validate(raw)
    dataset.source_file = _display_path(Path(path))
    return dataset
