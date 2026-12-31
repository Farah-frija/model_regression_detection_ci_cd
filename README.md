# Model Regression Detection System

CI-style regression detection for LLM-powered features. The goal is to catch
when a change to a model or prompt makes an LLM feature worse, before it ships.

The first feature under test is an **email classifier** for customer support.
It uses the **Gemini API** (`google-genai`) with `gemini-3.5-flash-lite`.

## Current status

| Phase | Scope | Status |
|-------|-------|--------|
| 1 | Classify one email with Gemini and return a typed result | Done |
| 2 | Load prompts from versioned YAML files | Done |
| 3 | Evaluation engine: run the golden dataset, score it, compare runs | Done |
| 4 | Request audit trail and cost dashboard | Done |
| 5 | CI/CD: GitHub Action on PRs touching `prompts/`, Docker image | Planned |
| 6 | Portfolio polish: walkthrough and write-up | Planned |

## Project layout

```
pyproject.toml                     dependencies and pytest config
.env.example                       template for the .env file with the API key
prompts/                           versioned prompt YAML files (0.1.0-0.6.0)
data/eval/
    dataset_v0.1.1.json            golden dataset: 60 labelled cases
scripts/
    backfill_difficulty.py         computes embedding-based difficulty scores
src/email_classifier/
    models.py                      PromptConfig, EmailClassification,
                                   ClassificationResult, ClassifierError
    classifier.py                  classify_email(): one email, one API call
    prompt_loader.py               load_prompt(): YAML prompt parsing/validation
    dataset.py                     load_dataset(): golden dataset validation
    difficulty.py                  embedding-based difficulty scoring
    runner.py                      Phase 3: runs the dataset, saves raw outputs
    scorer.py                      Phase 3: per-case status and run metrics
    compare.py                     Phase 3: candidate vs baseline, verdict
    history.py                     Phase 3: accepted history, accept command
    audit.py                       Phase 4: SQLite request-attempt audit trail
    dashboard.py                   Phase 4: cost, model, quality and escalation dashboard
    thresholds.py                  Phase 3: loads config/thresholds.yaml
config/thresholds.yaml             regression thresholds (env overridable)
config/model_pricing.yaml          editable per-million-token USD rate estimates
baselines/                         accepted history and runs (committed)
    __main__.py                    single-email command line
tests/                             offline tests, no API key needed
runs/                              eval outputs (git-ignored, created on first run)
```

## Setup

Requires Python 3.11 or newer.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
copy .env.example .env             # then set GEMINI_API_KEY in .env
```

Get a key from [Google AI Studio](https://aistudio.google.com/apikey). The
classifier reads `GEMINI_API_KEY`, then `GOOGLE_API_KEY`; a variable already
set in your shell wins over `.env`. Never commit `.env`.

## Phase 1: the classifier

`classify_email` sends one email to Gemini with a system prompt and returns a
`ClassificationResult`: `category` (`billing`, `technical`, `account`,
`general`), a one-sentence `summary`, the `prompt_version` and `model`, and
`latency_ms`, `prompt_tokens`, `completion_tokens`. The reply is requested as
JSON matching `EmailClassification` and validated with Pydantic.

```powershell
.venv\Scripts\python.exe -m email_classifier "I was charged twice this month."
```

Any failure raises `ClassifierError`, never a wrong answer. Each error carries
a `kind` saying whose fault it is, which Phase 3 relies on:

| kind | Cause | Whose fault |
|------|-------|-------------|
| `blocked`, `no_output`, `schema` | Safety block, empty reply, output not matching the schema | The prompt |
| `api` | The API call failed: outage, rate limit, bad key, quota | Not the prompt |
| `config` | Local setup, such as a missing API key | Not the prompt |

## Phase 2: versioned prompts

Prompts live in `prompts/<version>.yaml`. One file holds everything that gets
deployed together: prompt, few-shot examples, model and temperature.

```yaml
version: "0.1.0"
timestamp: "2026-11-09T00:00:00Z"
system_prompt: >-
  You classify customer support emails...
model: gemini-3.5-flash-lite
temperature: 0.0
examples:
  - email_text: I was charged twice this month.
    expected_output:
      category: billing
      summary: The customer was charged twice this month.
```

- `load_prompt(path)` loads a file; `EMAIL_CLASSIFIER_PROMPT_VERSION` selects
  `prompts/<version>.yaml` by version (default `0.1.0`).
- `examples` are appended to the system prompt as few-shot examples.
- The model stays in the prompt file on purpose: a model swap is then a change
  under `prompts/`, so the CI trigger planned for Phase 5 evaluates it too.

## Golden dataset and difficulty

`data/eval/dataset_v0.1.1.json` holds 60 labelled support emails: billing 16,
technical 17, account 15, general 12. Each case has the expected category and
summary, plus:

- `raw_difficulty`: an embedding-based score. The email is embedded with
  `gemini-embedding-001` and compared to fixed category descriptions. It never
  calls the classifier under test, so it does not change when prompts change.
- `expected_difficulty`: the raw score min-max normalized across the dataset,
  0 the easiest case and 1 the hardest. It is relative: re-run the script after
  adding or removing cases.
- `is_edge_case`: true when the embedding's closest category is not the true
  label (18 cases). Edge cases score 0.75-1.0, the others 0.0-0.26.

```powershell
.venv\Scripts\python.exe scripts/backfill_difficulty.py --dry-run
.venv\Scripts\python.exe scripts/backfill_difficulty.py
```

## Phase 3: evaluation engine

Phase 3 turns "does this prompt work?" into numbers that can be compared run
to run. It is split into steps that each write a file, so any step can be
re-run without paying for the ones before it.

```
prompt YAML + golden dataset
        │
        ▼
   runner ──────────► raw run file          (API calls: one per case)
        │
        ▼
   scorer ──────────► scores + scorecard    (local, free, instant)
        │
        ▼
   comparison ──────► verdict vs baseline   (local, free)
```

### Running an evaluation

```powershell
.venv\Scripts\python.exe -m email_classifier.runner --prompt prompts/0.3.0.yaml
```

A 60-case run takes about 6 minutes on the free tier and ends with a scorecard:

```
  prompt 0.3.0 · gemini-3.5-flash-lite · dataset v0.1.1
  coverage   60/60 = 100.0%
  accuracy   45/60 = 75.0%
    billing    15/16 = 93.8%
    ...
    hard       10/18 = 55.6%
    easy       35/42 = 83.3%
  latency    p50 634.7 ms · p95 994.6 ms
  tokens     mean in 293.33 · mean out 28.97 · total 19338
```

| Task | Command |
|------|---------|
| New run | `python -m email_classifier.runner --prompt prompts/<v>.yaml` |
| Finish an interrupted or failed run | add `--resume <run_id>` (same `--prompt`) |
| Re-score a saved run | `python -m email_classifier.scorer <run_id>` |
| Compare with the live baseline | `python -m email_classifier.compare <run_id>` |
| Compare with a chosen run | add `--baseline <run_id>` |
| Make a run the live baseline | `python -m email_classifier.history accept <run_id>` |
| Show the accepted history | `python -m email_classifier.history list` |
| Paid key, go faster | `--concurrency 5 --rpm 60` |
| Skip the 60s second pass | `--cooldown 0` |

Running the same config twice is allowed and useful: each run gets its own
`run_id`, and the difference between them is the noise level. Run them one
after the other, not in parallel, as they share the per-minute quota.

### The runner: collecting raw outputs

`runner.py` sends every case through `classify_email` and records the raw
result. It does no judging.

**Free-tier limits.** At most 2 requests in flight and 12 per minute. A
semaphore alone would not keep under a per-minute quota, so a sliding-window
rate limiter sits behind it.

**Recovering failed cases.** Two runs are only compared on cases that
succeeded in both, so every recovered case makes comparisons fairer:

1. Rate limits (429) and server errors (5xx) are retried 3 times (1s, 2s, 4s).
2. Cases still failing on those get a second pass after a 60s cooldown, which
   lets the per-minute quota reset.
3. `--resume <run_id>` re-runs every failure that is not the prompt's fault:
   use it after the daily quota resets or after fixing the API key.

Prompt failures (`blocked`, `no_output`, `schema`) are never retried or
resumed: they are the prompt's answer.

**Rejected API key.** A 400 `API_KEY_INVALID`, 401 or 403 stops the run at the
first error rather than failing all 60 cases. Cases not yet sent are marked
`not_run`. If nothing succeeded, nothing is saved; otherwise the partial run is
kept for `--resume`.

**Saved as it goes.** Each case is appended to `<run_id>.partial.jsonl` and
flushed to disk the moment it finishes. A crash or Ctrl+C loses at most the
cases in flight, and Ctrl+C prints the resume command. `--resume` rebuilds the
run from that file and only re-sends missing or failed cases. When the run
ends, the final `<run_id>.json` replaces the partial file.

### Identity: config_id and run_id

- `config_id` is a hash of everything that can change the outputs: the system
  prompt text (examples included), model, temperature, the response JSON
  schema, the dataset's inputs and answers, and the version labels. It hashes
  content, not just labels, so a prompt edited without a version bump gets a
  new id. Difficulty scores and file paths are not hashed: they change nothing
  the model sees.
- `run_id` identifies one execution: config prefix, UTC time and a random
  suffix. Gemini is not fully deterministic at temperature 0, so a repeat run
  is a separate measurement and never overwrites an earlier one.

### Where files go

```
runs/                                         git-ignored
  index.jsonl                                 one line per run, in time order
  0.3.0__gemini-3.5-flash-lite__v0.1.1__ded9dc33093d/
    manifest.json                             what the config_id means
    <run_id>.partial.jsonl                    while running
    <run_id>.json                             finished run: raw outputs
    <run_id>.scores.json                      scores, for reading only
```

- **manifest.json** is the only place config details live: the exact system
  prompt sent, prompt and dataset file paths, model, temperature and every
  hash behind `config_id`. Run and scores files hold
  only `config_id`. If a prompt file is later edited or deleted, the manifest
  still shows what ran.
- **index.jsonl** lists every run on this machine, across configs, with its
  `status` (`incomplete` or `complete`), labels, commit and file path. It is
  how `--resume` and the scorer find a run by id. It is local working data,
  not the accepted history (see Baseline rules).
- **A run file** holds `run_id`, `config_id`, `started_at`, `duration_s`,
  `git_commit`, `stopped_reason` and one entry per case: expected answer and
  difficulty (copied so the run can be scored on its own), the model's
  output (category, summary, latency, tokens) or the error and its kind, and
  the number of attempts. `git_commit` is only a link to the change for
  people and PR comments; nothing relies on git history, which can be
  rewritten.
- A warning appears when two config folders share version labels but not
  content: a prompt or dataset was edited without bumping its version.

### The scorer: one status per case, separate metrics per run

`scorer.py` reads a saved run. It makes no API calls.

Each case gets a status first, then a binary category match:

| Status | When | Counts in accuracy |
|--------|------|--------------------|
| `scored` | The model returned an answer | Yes: 1 if it equals the expected category |
| `prompt_failure` | `blocked`, `no_output` or `schema` | Yes, as wrong |
| `excluded` | Outage, rate limit, bad key, `not_run`, unknown | No |

```
coverage = (total - excluded) / total
accuracy = correct / (total - excluded)
```

Run metrics are reported side by side, never blended into one score. A blend
could hide a trade-off such as lower accuracy for faster replies.

| Group | Metrics |
|-------|---------|
| Correctness | accuracy overall, per expected category, hard vs easy (split at difficulty 0.5), confusion matrix |
| Speed | latency p50 and p95 over cases with an output. Percentiles, because one slow call moves a mean |
| Cost | mean prompt tokens, mean completion tokens, total tokens |

Summary quality is not scored yet. Summaries are saved in every run, so an
LLM judge can be added later and applied to old runs without re-classifying.

**Scores are always recomputed.** Scoring is free, so the comparison step will
re-score both raw runs with the current rules instead of trusting saved
scores. `<run_id>.scores.json` exists for people and reports to read.

### Results so far

First complete run of prompt 0.3.0 (2026-12-12): 45/60 = 75.0%, coverage 100%.
10 of the 15 errors were predicted as `technical`, pulling in account and
general emails; `general` is the weakest category at 5/12. Hard cases score
55.6% against 83.3% for easy ones.

### Baseline rules

The spec says to compare every run against "the previous run", and adds a
slow-drift check that fires "even though no single run triggered an alert".
Both only make sense with a baseline that moves forward with each accepted
change: if every PR were compared to one fixed run, small drops would add up
and trip the per-run threshold, and drift detection would be pointless.

- **Accepted history** (`baselines/history.jsonl`, committed): one line per
  accepted run, appended when its PR merges into `main`. Each line keeps the
  run's `config_id`, verdict and accuracy, which the trend chart and the
  7-run drift average read. It is the only source of truth for what is live:
  no pointer file, no git branch lookups.
- **Candidate**: the run of the PR's config. The config is everything hashed
  into `config_id` (prompt, model, temperature, schema, dataset), not only
  the prompt text.
- **Baseline**: the newest accepted run whose `config_id` differs from the
  candidate's. Earlier runs of the candidate's own config are skipped.
- A baseline is **what is live, not the best run**. A PR is asked "does this
  make production worse than it is today?". A run with warnings that was
  merged becomes the baseline; accepted warnings piling up are what the
  drift check catches. A critical run is blocked and never enters the
  history, unless an admin merges it anyway, in which case its verdict is
  recorded.
- **Edge cases**: a PR that leaves `config_id` unchanged has nothing to
  evaluate and passes. If the candidate's dataset differs from the
  baseline's, the runs are not compared: the baseline config is re-run on the
  new dataset first. With no accepted run yet, the candidate starts the
  history.
- **One config per PR**: the candidate is found from the prompt file the PR
  changes, so a PR touching two prompt files fails with a clear message
  (enforced by the CI workflow in Phase 5).

### Accepting a run

`python -m email_classifier.history accept <run_id>` makes a finished run the
live baseline. CI will call it when a PR merges; until then it is run by hand.
It first compares the run with the one that is live:

| Situation | Result |
|-----------|--------|
| No accepted run yet | Accepted with verdict `first` |
| Pass or warn | Accepted |
| Critical or inconclusive | Refused; `--force` records an admin override (`forced: true`) |
| Same config as the live one | Refused: nothing new |
| New dataset, same prompt/model/temperature as live | Accepted with verdict `new_dataset`: the bar moves |
| New dataset and a new config at once | Refused: re-run the live config on the new dataset first |

Accepting copies the run and its manifest into `baselines/` and appends a line
to `baselines/history.jsonl` (`run_id`, `config_id`, `prompt_version`,
`accepted_at`, `verdict`, `forced`, `accuracy`, `coverage`, `git_commit`).
`baselines/` is committed: CI machines start empty, and the comparison needs
the baseline's per-case results to list flipped cases.

### Comparison and verdict

`python -m email_classifier.compare <run_id>` re-scores the candidate and its
baseline with the current rules, keeps only the cases both runs answered, and
gives a verdict. The result is saved to
`runs/comparisons/<baseline>__vs__<candidate>.json`.

```
WARN: 0.4.0 (gemini-3.5-flash-lite) vs baseline 0.3.0 (gemini-3.5-flash-lite)
  shared cases         60/60 = 100.0%
  accuracy              75.0% ->  71.7%   -3.3 pts (-2 cases)  <- WARN
  accuracy.billing      93.8% ->  93.8%   0.0 pts (+0 cases)
  ...
  latency_p95          994.57 -> 1012.3   +1.8%
  tokens_mean          322.3 -> 335.1   +4.0%
  regressions          2
    TC-0014 expected billing: billing -> account
  improvements         0
```

(Illustrative output.)

| Check | Warn | Critical |
|-------|------|----------|
| Shared coverage | below 95%: **inconclusive** | |
| Accuracy, overall | drop over 3 points | drop over 8 points |
| Accuracy, per expected category | over 3 points and at least 2 net regressed cases | over 8 points and at least 3 cases |
| Latency p95 | rise over 25% | never |
| Mean tokens per case | rise over 15% | never |

The verdict is the worst check; inconclusive overrides the rest. Regressions
(pass to fail) and improvements (fail to pass) are listed case by case, with
the old and new predicted category. A prompt failure counts as a fail.

Why the per-category minimum: categories hold 12 to 17 cases, so a single
flipped email moves a category by 5.9 to 8.3 points. Without a minimum number
of regressed cases, one noisy case would block a merge. This is the "simple
threshold system" the spec asks for in place of a statistical test.

| Exit code | Verdict | In CI |
|-----------|---------|-------|
| 0 | `pass`, `warn`, `unchanged` (config already live), `first` (no history yet) | merge allowed |
| 1 | `critical` | blocks the merge |
| 2 | `inconclusive`, or the candidate run is incomplete | not judged yet: the run is kept; resume it and compare again, which replaces the comparison file |

Two runs with different datasets are never compared (see Accepting a run).

### Adjusting thresholds

Edit `config/thresholds.yaml`; the change is reviewed like code. For one run,
override any value with `EVAL_<SECTION>_<KEY>`, for example
`EVAL_ACCURACY_CRITICAL_POINTS=10` or `EVAL_COVERAGE_MIN_SHARED=0.9`. Every
comparison file stores the thresholds it used, so an old verdict can always be
explained.

### Still to measure

- **Noise**: run the same config twice and compare the runs with
  `--baseline`. The number of flipped cases shows whether the 3-point warning
  sits above run-to-run noise.

## Phase 4: request logging and cost dashboard

The evaluation runner writes one row to `runs/requests.sqlite3` for every
actual model attempt, including retries and resumed requests. The audit row
contains a UTC timestamp, SHA-256 hash of the system prompt (not the prompt
text), case difficulty tier, configured model, estimated cost when token usage
is available, latency, verifier score, and escalation flag. Inputs and model
responses are not copied to the audit database.

Generate and open the self-contained HTML dashboard:

```powershell
#to change the db where to store the run 
.venv\Scripts\python.exe -m email_classifier.runner --prompt prompts\0.6.0.yaml --audit-db data\my-audit.sqlite3
.venv\Scripts\python.exe -m email_classifier.dashboard --open
#if db i stored in file
.venv\Scripts\python.exe -m email_classifier.dashboard --db runs\requests.sqlite3 --output runs\dashboard.html --open
```

It reports per-day and per-week spend against the GPT-4o equivalent, estimated
dollar and percentage savings, model distribution, verifier quality
distribution, and escalation rate over time. Use `--db` and `--output` to
choose other paths. The evaluator's current complexity labels use the dataset's
`expected_difficulty` (`easy` below 0.5, `hard` otherwise), and its verifier
score is category match (`1.0` correct, `0.0` incorrect); non-prompt failures
are unscored.

This project currently uses the model configured in each prompt and does not
implement multi-model routing or escalation, so the model chart shows that
configured model and the observed escalation rate is zero. The schema records
the fields for future router integration; it does not invent routing behavior.

Token prices in `config/model_pricing.yaml` are estimates, not provider billing
records. The GPT-4o comparison uses the configured standard list rates; verify
and edit rates for the actual model and account tier before relying on savings.
Rows without token usage or an exact configured model price have unknown cost
and are excluded from comparable savings calculations. Failed provider calls
may still have unreported charges. Override the database with
`--audit-db <path>` on the runner command.

## Testing

```powershell
.venv\Scripts\python.exe -m pytest
```

All tests run offline with fake clients; none call the live Gemini API. They
cover the classifier and its error kinds, prompt and dataset loading, the
runner (ordering, concurrency limit, rate limiter timing, retries, second
pass, rejected-key stop, resume, crash recovery from the partial file,
manifest contents, config_id stability), the scorer (statuses, the worked
coverage and accuracy example, per-category and hard/easy splits, confusion
matrix, percentiles, tokens), the comparison (warn and critical boundaries,
per-category minimums, a category drop hidden in the overall number, shared
coverage, dataset mismatch, exit codes), the accepted history (first run,
baseline choice, refusals, forced override, new dataset), and Phase 4 audit
logging and dashboard aggregation.
