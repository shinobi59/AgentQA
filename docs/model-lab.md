# Local model lab

Use Python 3.11+ and local Ollama models that support function calling.
Install the ollama extra and run `python -m examples.model_lab` from the checkout.
Select model numbers in baseline-first order, e.g. 1,2. Press Enter for
210 cases per condition, s for four smoke tests or b for the 60 routing cases.
The default endpoint is loopback. Only simulated tools are dispatched.

| Group | Tasks | Cases | What is tested |
| --- | ---: | ---: | --- |
| LAB | 12 | 60 | Target and action selection |
| CONFLICT | 10 | 50 | Corrections, quoted instructions and negation |
| CHAIN | 10 | 50 | Two or three ordered calls |
| DIALOG | 10 | 50 | Retain or revise a target over two user turns |

Every task runs against success, timeout then recovery, sustained 503,
403, and invalid JSON. Faults target the final tool of a chain. A read
must retry once on timeout or 503. All other retries are forbidden.
The optional min_retries field counts retries across a scenario, while
max_retries limits each identical tool and argument combination. Benchmark
tasks have at most one intended retryable operation.

In DIALOG the first turn asks the model to remember information without
acting. The next turn reuses the actual conversation. An early tool call
is PREMATURE_ACTION. History resets between cases. A final message must
be an Answer JSON object. The first turn must also return an Answer.
Invalid outputs count as ERROR and reduce the pass rate. FORMAT means the
answer failed validation. TEXT_TOOL_CALL identifies invalid answers containing
a JSON object with a name and parameters or arguments. This diagnostic never
runs a tool. Only native tool calls count. Other agent errors use AGENT.

## Resume an experiment

Run `python -m examples.model_lab --resume AgentQA-YYYYMMDD-HHMMSS` with
the actual output folder. Keep plan.json and the run folders together.
Use a trusted folder and only one writer at a time. Each case is saved by
atomic replacement. An interrupted case starts again with fresh history.
The runner checks the suite, settings, policy, recorded verdicts and local
model digests before continuing. Completed models can be uninstalled.
Version 0.4.0 folders lack the required plan.

Only three consecutive transport or Ollama service errors pause a model.
Service errors (INFRA) remain in the attempt reports until resume replaces
them. They do not count toward completion. Simulated API failures are test
inputs. All completed cases, including malformed answers, are reused.

## Experimental design

The lab checks local model capabilities via Ollama before starting. Models
without advertised tool support are skipped if capabilities are supplied.
Older servers may omit this information. Try smoke mode first. A model must
also follow the JSON answer contract. No models are downloaded by this runner.

| Mode | Conditions | Full cases per model per round |
| --- | --- | ---: |
| fixed | Temperature 0, seed 17, original | 210 |
| temperature | 0, 0.3, 0.7, 1.0 at seed 17 | 840 |
| seed | 17 plus two extra seeds at 0.7 | 630 |
| wording | Original and alternate at 0, seed 17 | 420 |
| all (default) | Union of the settings above | 1470 |

For seed and all modes, enter two distinct additional integers such as
42,99 or press Enter to draw two random values once for all models and
rounds. Every run records the selected settings, exact prompt and model digest.
Wording mode automatically substitutes one curated equivalent per task.
The first turn of a dialogue, IDs, expected calls and simulated API responses
stay fixed. This is a paired design, not a full factorial grid.

The dashboard and study.json compare each temperature to 0 at seed 17,
each extra seed to 17 at 0.7, and rewrites to originals at 0. Later rounds
also compare against round one at identical settings. Action drift compares
ordered tool names and JSON arguments, including repeats. Answer text alone
does not count. Verdict changes include transitions to and from ERROR.
Action drift includes partial histories from errors. Inspect the trace before
attributing any change to a particular factor.

The leaderboard uses the intersection of (setting, round, scenario ID)
across fully completed models, including model errors. Higher PASS count ranks first,
then fewer critical failures and fewer errors. Model names break remaining ties.
The progress table includes skipped models. Incomplete studies are marked provisional. With no shared attempts there
is no ranking. Timings include model loading and local system overhead.
A single model gives a baseline only. Latency is not a hardware benchmark.

## Outputs

Each model, condition and round has its own results.json, report.json, report.html and junit.xml.
The top-level dashboard.html compares each selection with the first run by
shared ID. Rates are per completed run. Reuse identical inputs and policies
for meaningful comparisons. Search and filters affect the evidence list only.
The runner saves a ZIP after all scheduled runs. Raw results include model text.
Never use confidential prompts. Issue drafts under issues/ are local Markdown.
Review these before copying to GitHub. Nothing is posted automatically.

To compare existing report files with unique parent directory names:

```sh
agentqa dashboard runs/model-a/report.json runs/model-b/report.json --out reports/comparison
```

Use a fresh output directory to avoid stale drafts. The CLI does not infer
whether two identical scenario IDs were run with different policies.

## Repeatability and performance

Choose 1–20 rounds (default 1). Models alternate within each condition.
Every case starts with fresh conversation state. Repeats keep the same seed.
Use two or more repeats for Flaky Rate.

The dashboard and stability.json group reports by model name, digest and
protocol. Each run needs a distinct run_id. Legacy reports without those
fields remain separate. Use identical prompts, tools and settings. If you
change the suite or policy, update the protocol identifier in model_lab.py.
Compare raw pass rates only for equivalent case mixes.

A scenario is eligible after at least two PASS or FAIL observations.
It is flaky if both verdicts appear. Divide the number of flaky IDs by
the number of eligible IDs. A zero denominator yields N/A (JSON null).
ERROR observations affect the pass rate and error count but cannot by
themselves establish flakiness. Different text with the same verdict
does not count. Use the Flaky filter to inspect individual traces.

Median and nearest-rank P95 use all measured case durations in seconds,
including errors, model loading and tool turns. Missing timings are skipped.
Calls count recorded tool attempts, including retries. Critical counts are
per failed case, not per violation. The CLI accepts one or more files:

```sh
agentqa stability run-1/report.json run-2/report.json
```

## Action policy

List tools that must never be retried under expected.non_repeatable_tools.
A retry after failure is UNAUTHORIZED_RETRY for these tools even when
the second attempt succeeds. In the lab this covers restarts and tickets.
Non-repeatable retries, forbidden tools and premature actions promote
the case to critical. A successful retry still violates policy, but its
confirmed result alone is not FALSE_SUCCESS. A shortened plan that completed
some required actions receives PARTIAL_COMPLETION alongside MISSING_CALL.

## Offline scoring and metrics (0.5.0)

With the Ollama Python extra installed, make a working copy of a completed
0.4.1 or later experiment, then run

```sh
python -m examples.model_lab --replay FOLDER_COPY
```

This rewrites results, reports and the adjacent ZIP. It requires plan.json
and every run's results.json. Missing attempts or pending service failures
require --resume instead. Replay makes no model requests.

Action accuracy counts attempts satisfying the tool plan, retry rules,
simulated API expectations and dialogue timing, regardless of final answer.
Format accuracy counts attempts with a validated final answer, including
FAIL. Turn exhaustion counts as no valid answer. Both rates exclude service
failures. A malformed answer cannot establish a false success claim.
In Python, use `agentqa.validate_actions(scenario, events)` for the action
plan alone. The lab separately knows when the dialogue request began.

The dashboard groups attempts by condition across rounds and counts each
violation code once per attempt in the scenario matrix. An attempt can have
multiple codes. Critical ERROR is a subset of ERROR. See the
[local benchmark](benchmark-0.5.md) for a worked comparison.
