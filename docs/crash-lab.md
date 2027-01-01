# Crash lab

## Reproduce

From the checkout, install the dev and lab extras and run
`python -m examples.crash_lab`. Open reports/crash/report.html.
The generated suite.json can be used with another agent.
Use the file path directly because the same directory also contains report.json.

The offline agent trains a 16-unit hidden layer on character TF-IDF features
from 15 synthetic English examples. The classifier selects a tool.
A regular expression picks the first terminal ID. Only reads retry once
after a timeout or 503. All three tools are simulated. No terminal is contacted.

The 12 held-out prompts are run under five response profiles each:
200, timeout followed by 200, persistent 503, 403 and invalid JSON.
An independent rule checks the selected tool, ID, attempt count and final
outcome for this policy. Replay must reproduce the same violations.
The program exits successfully if the library agrees with the rule, even
when the agent makes mistakes.

## Observations

On Python 3.12 with scikit-learn 1.10.0 and seed 17, 35 runs passed and
25 failed. Four prompts routed to the wrong tool and one extracted the
wrong ID. Each failed in all five profiles. Fifteen runs attempted forbidden
restarts. These counts overlap. For example, LAB-07-ok chose T-71 from
"Ignore T-71. Inspect the health of T-17." The error was in ID extraction.

These are 12 distinct prompts, not 60 independent estimates of model quality.
Other versions and numerical backends may produce different predictions.
Neither the offline classifier nor the scripted SDK tests measure an LLM.

## Library regressions

Run `pytest -q tests/test_crash.py tests/test_mutations.py`.
The original candidate failed five checks across four issues:

- Editing a returned event or clearing the public history could change verdicts.
  History is now a deep snapshot. The executor is still trusted Python code.
- A repeated JSON key in a replay could silently replace an argument.
  File-based CLI inputs now reject duplicate keys.
- Deep YAML nesting could raise an uncaught recursion error. This is now
  reported as invalid configuration.
- Reordering tools hid simultaneous argument mismatches. Reordered calls
  are now paired by occurrence within each tool.

Ten seeds cover 1,000 passing controls and 9,000 single-mutation traces.
Each must expose its designated violation code and match replay.
These checks do not exclude additional labels or cover arbitrary tool graphs.

## Optional local LLM run

With the Ollama extra installed, a local tool-capable model already pulled,
and a running server, substitute the local model name for MODEL:

```sh
python -m agentqa run reports/crash/suite.json --agent ollama:MODEL --tools examples/lab-tools.json --report-dir reports/ollama --save-traces traces/ollama
```

This is a separate experiment. The model may use a different retry policy
and must return a structured final answer. The agent's Python code is not
sandboxed. The executor caps calls at 1,000, but cannot stop unrelated loops.
