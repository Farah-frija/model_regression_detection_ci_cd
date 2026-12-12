"""Comparison, thresholds and accepted history. All offline."""

import json
from datetime import datetime, timezone

import pytest

from email_classifier.compare import (
    DatasetMismatch,
    compare_runs,
    main as compare_main,
    save_comparison,
)
from email_classifier.dataset import ExpectedOutput
from email_classifier.history import (
    AcceptanceRefused,
    accept_run,
    find_baseline,
    live_entry,
    load_history,
)
from email_classifier.runner import (
    CaseOutput,
    CaseResult,
    ConfigManifest,
    RunResult,
    _upsert_index,
    _index_entry,
)
from email_classifier.thresholds import Thresholds, load_thresholds

T = Thresholds()

# 60 cases like the real dataset: billing 16, technical 17, account 15, general 12.
LAYOUT = ["billing"] * 16 + ["technical"] * 17 + ["account"] * 15 + ["general"] * 12


def _manifest(config_id="a" * 64, prompt="1.0.0", dataset_sha="d" * 64, system="s" * 64):
    return ConfigManifest(
        config_id=config_id, prompt_version=prompt, model="m", temperature=0.0,
        system_prompt_sha256=system, response_schema_sha256="r" * 64,
        dataset_version="v-test", dataset_sha256=dataset_sha, system_prompt="p",
        prompt_file=None, dataset_file=None,
    )


def _run(run_id, config_id, wrong=(), excluded=(), failed=(), latency=500.0, tokens=(300, 30)):
    """A run where every case is right except the given indexes."""
    cases = []
    for i, cat in enumerate(LAYOUT):
        base = dict(
            case_id=f"TC-{i:04d}", expected=ExpectedOutput(category=cat, summary="s"),
            expected_difficulty=0.9 if i % 5 == 0 else 0.1, is_edge_case=i % 5 == 0, attempts=1,
        )
        if i in excluded:
            cases.append(CaseResult(**base, error="429", error_kind="transient"))
        elif i in failed:
            cases.append(CaseResult(**base, error="blocked", error_kind="blocked"))
        else:
            predicted = ("general" if cat != "general" else "billing") if i in wrong else cat
            cases.append(CaseResult(**base, output=CaseOutput(
                category=predicted, summary="s", latency_ms=latency,
                prompt_tokens=tokens[0], completion_tokens=tokens[1])))
    return RunResult(run_id=run_id, config_id=config_id, started_at=datetime.now(timezone.utc),
                     duration_s=1.0, git_commit="abc", cases=cases)


def _compare(base, cand, thresholds=T, **manifest_kw):
    return compare_runs(base, _manifest(base.config_id), cand,
                        _manifest(cand.config_id, **manifest_kw), thresholds)


def _check(comparison, metric):
    return next(c for c in comparison.checks if c.metric == metric)


# ---------------------------------------------------------------- verdicts


def test_identical_runs_pass_with_no_flips():
    c = _compare(_run("b", "a" * 64), _run("c", "b" * 64))
    assert c.verdict == "pass"
    assert c.shared_cases == 60 and c.regressions == [] and c.improvements == []
    assert _check(c, "accuracy").delta == 0.0


def test_overall_drop_of_two_cases_passes_three_warns_five_is_critical():
    # One case is 1.67 points of 60: 2 cases = 3.33 (warn), 5 cases = 8.33 (critical).
    spread = [0, 16, 33, 48, 1]  # one per category first, so no category hits 2 losses
    assert _compare(_run("b", "a" * 64), _run("c", "b" * 64, wrong=spread[:1])).verdict == "pass"
    assert _compare(_run("b", "a" * 64), _run("c", "b" * 64, wrong=spread[:2])).verdict == "warn"
    c = _compare(_run("b", "a" * 64), _run("c", "b" * 64, wrong=spread))
    assert c.verdict == "critical"
    assert _check(c, "accuracy").cases_delta == -5
    assert [f.case_id for f in c.regressions] == ["TC-0000", "TC-0001", "TC-0016", "TC-0033", "TC-0048"]


def test_one_flipped_case_in_a_small_category_is_not_flagged():
    # general has 12 cases: one flip is 8.3 points, above both thresholds,
    # but below the minimum number of regressed cases.
    c = _compare(_run("b", "a" * 64), _run("c", "b" * 64, wrong=[50]))
    assert _check(c, "accuracy.general").delta == pytest.approx(-8.33, abs=0.01)
    assert _check(c, "accuracy.general").level == "ok"
    assert c.verdict == "pass"


def test_category_drop_hidden_in_overall_is_caught():
    # billing loses 3, technical gains 2 (fixed from the baseline): overall -1 case.
    base = _run("b", "a" * 64, wrong=[16, 17])
    cand = _run("c", "b" * 64, wrong=[0, 1, 2])
    c = _compare(base, cand)
    assert _check(c, "accuracy").level == "ok"
    assert _check(c, "accuracy.billing").level == "critical"
    assert c.verdict == "critical"
    assert len(c.improvements) == 2 and len(c.regressions) == 3


def test_prompt_failure_counts_as_a_regression():
    c = _compare(_run("b", "a" * 64), _run("c", "b" * 64, failed=[0, 1, 2]))
    assert c.shared_cases == 60
    assert [f.candidate_predicted for f in c.regressions] == [None, None, None]


def test_cases_excluded_in_either_run_are_left_out():
    c = _compare(_run("b", "a" * 64, excluded=[0]), _run("c", "b" * 64, excluded=[1, 2]))
    assert c.shared_cases == 57
    assert c.excluded_case_ids == ["TC-0000", "TC-0001", "TC-0002"]


def test_coverage_boundary():
    ok = _compare(_run("b", "a" * 64), _run("c", "b" * 64, excluded=[0, 1, 2]))
    assert ok.shared_coverage == 0.95 and ok.verdict == "pass"
    low = _compare(_run("b", "a" * 64), _run("c", "b" * 64, excluded=[0, 1, 2, 3]))
    assert low.verdict == "inconclusive"


def test_latency_and_tokens_only_warn():
    c = _compare(_run("b", "a" * 64), _run("c", "b" * 64, latency=1000.0, tokens=(600, 60)))
    assert _check(c, "latency_p95").delta == 100.0 and _check(c, "latency_p95").level == "warn"
    assert _check(c, "tokens_mean").level == "warn"
    assert c.verdict == "warn"


def test_different_datasets_are_not_compared():
    with pytest.raises(DatasetMismatch, match="eval bar changed"):
        _compare(_run("b", "a" * 64), _run("c", "b" * 64), dataset_sha="e" * 64)


def test_thresholds_are_configurable():
    strict = Thresholds.model_validate({"accuracy": {"warn_points": 1, "critical_points": 2}})
    c = _compare(_run("b", "a" * 64), _run("c", "b" * 64, wrong=[0, 16]), thresholds=strict)
    assert c.verdict == "critical"
    assert c.thresholds.accuracy.critical_points == 2  # saved with the result


def test_threshold_file_and_env_override():
    t = load_thresholds(environ={"EVAL_ACCURACY_CRITICAL_POINTS": "10"})
    assert t.accuracy.warn_points == 3 and t.accuracy.critical_points == 10
    assert t.per_category_accuracy.min_cases_critical == 3
    assert t.latency_p95.warn_percent == 25


def test_comparing_again_after_resume_replaces_the_file(tmp_path):
    base = _run("b", "a" * 64)
    first = _compare(base, _run("c", "b" * 64, excluded=[0, 1, 2, 3]))
    path = save_comparison(first, tmp_path)
    second = _compare(base, _run("c", "b" * 64))
    assert save_comparison(second, tmp_path) == path
    assert json.loads(path.read_text())["verdict"] == "pass"


# ---------------------------------------------------------------- history


def _save(runs_dir, run, manifest):
    """Store a run the way the runner does, without the API."""
    config_dir = runs_dir / f"{manifest.prompt_version}__m__v-test__{run.config_id[:12]}"
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "manifest.json").write_text(manifest.model_dump_json())
    path = config_dir / f"{run.run_id}.json"
    path.write_text(run.model_dump_json())
    _upsert_index(runs_dir / "index.jsonl", _index_entry(run, runs_dir, path, "complete"))


@pytest.fixture
def dirs(tmp_path):
    return tmp_path / "runs", tmp_path / "baselines"


def test_first_accepted_run_starts_the_history(dirs):
    runs, baselines = dirs
    _save(runs, _run("r1", "a" * 64, wrong=[0]), _manifest("a" * 64, "0.3.0"))

    entry = accept_run("r1", runs, baselines, T)

    assert entry.verdict == "first" and not entry.forced
    assert entry.accuracy == pytest.approx(59 / 60, abs=1e-4)
    assert (baselines / "runs" / "r1.json").exists()
    assert (baselines / "configs" / f"{'a' * 12}.json").exists()
    assert live_entry(baselines).run_id == "r1"


def test_baseline_is_newest_accepted_run_with_a_different_config(dirs):
    runs, baselines = dirs
    _save(runs, _run("r1", "a" * 64), _manifest("a" * 64, "0.3.0", system="1" * 64))
    _save(runs, _run("r2", "b" * 64), _manifest("b" * 64, "0.4.0", system="2" * 64))
    accept_run("r1", runs, baselines, T)
    accept_run("r2", runs, baselines, T)

    assert find_baseline("c" * 64, baselines).run_id == "r2"  # a new config: live one
    assert find_baseline("b" * 64, baselines).run_id == "r1"  # the live config itself: skip it


def test_critical_run_is_refused_unless_forced(dirs):
    runs, baselines = dirs
    _save(runs, _run("r1", "a" * 64), _manifest("a" * 64, "0.3.0", system="1" * 64))
    _save(runs, _run("r2", "b" * 64, wrong=list(range(10))), _manifest("b" * 64, "0.4.0", system="2" * 64))
    accept_run("r1", runs, baselines, T)

    with pytest.raises(AcceptanceRefused, match="critical"):
        accept_run("r2", runs, baselines, T)
    assert len(load_history(baselines)) == 1

    entry = accept_run("r2", runs, baselines, T, force=True)
    assert entry.verdict == "critical" and entry.forced


def test_accepting_the_live_config_again_or_twice_is_refused(dirs):
    runs, baselines = dirs
    _save(runs, _run("r1", "a" * 64), _manifest("a" * 64))
    _save(runs, _run("r1b", "a" * 64), _manifest("a" * 64))
    accept_run("r1", runs, baselines, T)
    with pytest.raises(AcceptanceRefused, match="already in"):
        accept_run("r1", runs, baselines, T)
    with pytest.raises(AcceptanceRefused, match="already live"):
        accept_run("r1b", runs, baselines, T)


def test_new_dataset_must_be_the_live_config_first(dirs):
    runs, baselines = dirs
    _save(runs, _run("r1", "a" * 64), _manifest("a" * 64, "0.3.0", system="1" * 64))
    # same prompt on a new dataset: accepted as the new bar
    _save(runs, _run("r2", "b" * 64), _manifest("b" * 64, "0.3.0", dataset_sha="e" * 64, system="1" * 64))
    # different prompt on the new dataset at the same time: refused
    _save(runs, _run("r3", "c" * 64), _manifest("c" * 64, "0.4.0", dataset_sha="f" * 64, system="2" * 64))
    accept_run("r1", runs, baselines, T)

    with pytest.raises(AcceptanceRefused, match="new dataset and a new config"):
        accept_run("r3", runs, baselines, T)
    assert accept_run("r2", runs, baselines, T).verdict == "new_dataset"


# ---------------------------------------------------------------- command line


def test_cli_exit_codes(dirs, capsys):
    runs, baselines = dirs
    _save(runs, _run("live", "a" * 64), _manifest("a" * 64, "0.3.0", system="1" * 64))
    _save(runs, _run("good", "b" * 64), _manifest("b" * 64, "0.4.0", system="2" * 64))
    _save(runs, _run("bad", "c" * 64, wrong=list(range(10))), _manifest("c" * 64, "0.5.0", system="3" * 64))
    _save(runs, _run("gaps", "d" * 64, excluded=list(range(10))), _manifest("d" * 64, "0.6.0", system="4" * 64))
    common = ["--runs-dir", str(runs), "--baselines-dir", str(baselines)]

    assert compare_main(["live", *common]) == 0
    assert "FIRST" in capsys.readouterr().out
    accept_run("live", runs, baselines, T)

    assert compare_main(["live", *common]) == 0
    assert "UNCHANGED" in capsys.readouterr().out
    assert compare_main(["good", *common]) == 0
    assert compare_main(["bad", *common]) == 1
    assert compare_main(["gaps", *common]) == 2
    assert "--resume gaps" in capsys.readouterr().err


def test_cli_incomplete_candidate_is_inconclusive(dirs, capsys):
    runs, baselines = dirs
    run = _run("half", "a" * 64)
    config_dir = runs / f"1.0.0__m__v-test__{'a' * 12}"
    config_dir.mkdir(parents=True)
    (config_dir / "manifest.json").write_text(_manifest().model_dump_json())
    _upsert_index(runs / "index.jsonl", _index_entry(run, runs, config_dir / "half.json", "incomplete"))
    (config_dir / "half.partial.jsonl").write_text('{"type": "header"}\n')

    assert compare_main(["half", "--runs-dir", str(runs), "--baselines-dir", str(baselines)]) == 2
    assert "resume" in capsys.readouterr().err
