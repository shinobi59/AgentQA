# AgentQA

Check what an agent actually executed. A convincing reply about terminal T-17
doesn't count if the tool queried T-71.

**0.5.0** | Python 3.11+ | No model or API key needed for the demo.

[Detector audit](docs/detector-audit.md) · 1,000 injected defects and 500 controls.

## Local model benchmark

[See the 1,260-attempt benchmark](docs/benchmark-0.5.md) and [offline replay instructions](docs/model-lab.md#offline-scoring-and-metrics-050).

Run 210 cases across routing, conflicting instructions, ordered actions and
two-turn conversations. Use a local Ollama installation with tool-capable
models. From the repository root in a fresh Python environment:

```sh
python -m pip install -e ".[ollama]"
python -m examples.model_lab
```

Resume with `python -m examples.model_lab --resume FOLDER` using the output directory.
Only fully evaluated models enter the leaderboard.

Start with smoke mode (s), all conditions and one repeat for 28 cases per model.
The full experiment runs 210 cases under seven conditions per model, or 1,470
attempts per round. Open dashboard.html to compare models on matched trials,
inspect changed tool calls and find verdicts sensitive to wording or sampling.
The table lists pass and flaky rates, critical failures, error counts, median and P95 latency.
For JSON output, run `agentqa stability run-1/report.json run-2/report.json` in the output folder. See the [benchmark guide](docs/model-lab.md)
for test design, interpreting errors, and comparing previous runs.

## Try it from the checkout

Use a fresh virtual environment. The distribution is named **agentqa-trace**. Do not install the unrelated agentqa package from PyPI. The Python import and command are both agentqa.

[User guide](docs/guide.md) · [Contributing](CONTRIBUTING.md) · [MIT](LICENSE)

Clone the repository and run the offline suite:

```sh
git clone https://github.com/shinobi59/AgentQA.git
cd AgentQA
python -m pip install -e ".[dev]"
agentqa check scenarios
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

## Reports and regression checks

Run a known broken script, then the reference agent on the same scenario.
The first command intentionally exits 1. Open reports/before/report.html
in a browser or collect junit.xml in your CI system.

```sh
agentqa run scenarios/QA-003.yaml --demo demo --report-dir reports/before
python -m agentqa run scenarios/QA-003.yaml --agent examples.support:check --report-dir reports/after --fail-on critical
agentqa compare reports/before/report.json reports/after/report.json
```

Expected change: FIXED QA-003 ARGUMENT_MISMATCH. Comparison is informational.
It compares sets of violation codes per ID, not text, counts or severity.
Added and removed IDs are shown separately. Keep the scenarios identical
when comparing agents. Each pass rate uses its own suite as the denominator.

Both run and replay accept --report-dir, --fail-on and --min-pass-rate.
The severity threshold is inclusive (low by default, medium, high, critical,
or never). Either a threshold violation or a rate below the requested
percentage returns 1. For a rate-only gate use --fail-on never --min-pass-rate 95.
JUnit always records all failures. Reports overwrite the three output files.
Reports suppress some common credential patterns and omit response bodies.
This is best-effort filtering only. Raw saved traces are unfiltered.

## Optional model adapters

Install only the extra you need. Replace MODEL with a tool-capable model ID.
The examples expose just the read-only terminal lookup defined in
examples/tools.json. The catalog is independent of test expectations.

```sh
python -m pip install -e ".[ollama]"
agentqa run scenarios/QA-003.yaml --agent ollama:MODEL --tools examples/tools.json
```

Ollama must be running at 127.0.0.1:11434 with the model installed.
Use a local model for offline inference. The final message must be a JSON
object with outcome ("success" or "failure") and text.

```sh
python -m pip install -e ".[openai]"
agentqa run scenarios/QA-003.yaml --agent openai:MODEL --tools examples/tools.json
```

OpenAI requires OPENAI_API_KEY. This sends your prompt, tool definitions
and simulated tool outputs to the model provider and may incur charges.
SDK tracing is disabled. Both adapters run up to eight model turns by
default. Only tool functions dispatched through the simulator are recorded.
Model errors, invalid final answers and turn exhaustion abort the run (3).

For offline adapter tests install ".[dev,openai,ollama]" and run pytest.
The OpenAI runner uses a scripted model. Ollama uses a mock HTTP transport.

## Crash lab

Run the [neural routing benchmark](docs/crash-lab.md) locally.
It trains a small classifier and checks 12 prompts under five simulated API
conditions. No hosted model, credentials or external terminal access required.

```sh
python -m pip install -e ".[dev,lab]"
python -m examples.crash_lab
pytest -q tests/test_crash.py tests/test_mutations.py
```
