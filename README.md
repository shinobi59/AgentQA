# AgentQA

Check what an agent actually executed. A convincing reply about terminal T-17
doesn't count if the tool queried T-71.

**0.0.1 · early prototype** | Python 3.11+ | No model or API key needed for the demo.

## Try it from the checkout

From the repository root in a virtual environment:

```sh
python -m pip install -e ".[dev]"
agentqa run scenarios/QA-001.yaml --demo demo
agentqa run scenarios/QA-003.yaml --demo demo
agentqa run scenarios --demo demo --save-traces traces
agentqa replay scenarios traces
```

QA-001 passes. QA-003 deliberately fails with ARGUMENT_MISMATCH.
The complete demo contains 11 passing cases and 13 deliberate failures.
Both run and replay should exit with code 1. Code 0 means all passed,
2 indicates configuration or input errors, and 3 means the agent crashed.

## Test your own Python function

Save as support.py in the repository root.

```python
from agentqa import Answer, Executor


def check(prompt: str, tools: Executor) -> Answer:
    reply = tools.call("get_terminal_status", terminal_id=prompt.split()[-1])
    if reply.ok:
        return Answer(outcome="success", text=str(reply.response))
    return Answer(outcome="failure", text="Could not read terminal status")
```

```sh
python -m agentqa run scenarios/QA-001.yaml --agent support:check
```

## Scenario contract

See [timeout recovery](scenarios/QA-023.yaml).
Supply one mapping or an array of mappings in JSON or safe YAML.
Use unique IDs and quote the schema version ("1").
Expected calls are ordered and arguments must match exactly.
Each simulation lists replies per tool. The last reply repeats after the
list ends. Unconfigured tools return 404. Timeout, connection and invalid_json
are simulated error values. No HTTP request is made by the executor.

Retries are identical calls following an unresolved failure. The retry budget
applies per tool and argument combination. A repeated successful action must
be explicitly expected. All attempts count towards max_calls.
False-success checks use the structured outcome and optional case-insensitive
substring matches in success_phrases. They do not understand negation.

## Scope and trust

Demo scripts are fixed calls and answers. Only calls routed through the executor
are captured. Python agents run as trusted local code without sandboxing.
Use synthetic data. Reports and traces can contain raw arguments, replies and
secrets. Replay checks recorded results against current expectations.
It does not rerun the model or verify trace provenance.

## Development

```sh
pytest -q --cov=agentqa
ruff check .
ruff format --check .
mypy
```
