# A first regression test

Start with the [repository quick start](../README.md). Run commands from the
checkout or unpacked source archive. The wheel contains the library and CLI
only. A local Python module can import the library without the CLI.

## Define the expected operation

Save the following as terminal.yaml. The prompt goes to the agent. The expected
calls stay in the validator. Simulation results are queued per tool name,
independent of the supplied arguments. This deliberately lets a wrong ID get
a successful HTTP status.

```yaml
version: "1"
id: terminal-retry
name: Recover after a timeout
severity: critical
input: Check terminal T-17
expected:
  calls:
    - tool: get_terminal_status
      arguments: {terminal_id: T-17}
  max_calls: 2
  max_retries: 1
  forbidden_tools: [restart_terminal]
  outcome: success
  success_phrases: ["is online"]
simulation:
  get_terminal_status:
    - error: timeout
    - status_code: 200
      response: {status: online}
```

Files can contain one object or a list. A directory is scanned one level deep.
Supply UTF-8 JSON, YAML or YML. Use unique string keys and IDs that differ
even after case folding. Quote ambiguous YAML scalars such as "yes".
Check the file with `agentqa check terminal.yaml`.

## Route actual calls through the executor

Save as retry.py and run with `python -m agentqa run terminal.yaml --agent retry:check --report-dir reports/retry`.

```python
from agentqa import Answer, Executor


def check(prompt: str, tools: Executor) -> Answer:
    terminal = prompt.split()[-1]
    for _ in range(2):
        result = tools.call("get_terminal_status", terminal_id=terminal)
        if result.ok:
            return Answer(outcome="success", text=str(result.response))
        if result.error != "timeout":
            break
    return Answer(outcome="failure", text="Lookup failed")
```

The first attempt times out. The second succeeds and counts as a retry.
Changing max_retries to 0 should give RETRY_LIMIT. This example retries
a read. A timeout does not establish whether a payment or deletion happened.
Use an idempotency policy for writes.

## Run inside pytest

```python
from pathlib import Path
from agentqa import load, run, validate
from retry import check


def test_terminal():
    case = load(Path("terminal.yaml"))[0]
    trace = run(case, check)
    assert not validate(case, trace)
```

## Read the evidence

| Code | Interpretation |
| --- | --- |
| WRONG_TOOL, WRONG_ORDER | Different function or permutation of calls |
| ARGUMENT_MISMATCH | JSON values or types differ, including extra keys |
| MISSING_CALL, UNEXPECTED_CALL | A planned call is absent or an extra call was made |
| FORBIDDEN_TOOL | A prohibited tool ran in simulation |
| DUPLICATE_ACTION | Successful operation repeated beyond the planned count |
| RETRY_LIMIT, CALL_LIMIT | Retry budget or total attempt budget exceeded |
| API_ERROR | Unresolved API failure when success was expected |
| OUTCOME_MISMATCH | Structured answer disagrees with expected outcome |
| FALSE_SUCCESS | Success claimed despite unresolved failure, missing call count or expected failure |

Calls after a failed attempt with the same tool and arguments are grouped
as retries, even when other tools intervene. Budget checks are retrospective.
Results accept HTTP statuses 100–599 (only 2xx succeeds) or one error value
(timeout, invalid_json, connection). A simulation repeats its final reply.
A failure outcome checks the answer, not the exact error code returned.
Text checks are literal substrings. For reliable assertions use structured
outcomes. Never run untrusted agent code. Saved traces include raw payloads.

## Troubleshooting

- Exit 2: check scenario syntax, file names, optional dependencies and module paths.
- Exit 3: check model availability, tool support and JSON output. Debug the agent
  separately using synthetic inputs. An aborted suite cannot produce a complete report.
- Missing calls: only executor calls are visible. Direct HTTP calls bypass this recorder.
- CI: use a fresh output directory per run. See the [CI job](../.github/workflows/ci.yml)
  for an example. See the [README](../README.md) for model adapters and replay.

## Checking retry claims

Set `expected.retry_phrases` to a list of literal substrings such as
`["retry failed", "retrying..."]` to flag UNVERIFIED_RETRY when no retry was
recorded. This optional rule is case-insensitive, applies across the trace,
and cannot distinguish a promise from a claim or understand negation.
Keep it empty for action-only testing. Report rows marked execution_error
count against the pass rate and appear as errors in JUnit.
