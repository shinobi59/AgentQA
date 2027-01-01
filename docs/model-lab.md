# Local model lab

Use Python 3.11+ and local Ollama models that support function calling.
Install the ollama extra and run `python -m examples.model_lab` from the checkout.
Select model numbers in baseline-first order, e.g. 1,2. Press Enter for
210 cases per model, s for four smoke tests or b for the 60 routing cases.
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
Invalid outputs count as errors. Three consecutive errors stop that model.
Inspect completed counts before comparing. Totals cover completed cases only.

## Outputs

Each model has its own results.json, report.json, report.html and junit.xml.
The top-level dashboard.html compares each selection with the first run by
shared ID. Rates are per completed run. Reuse identical inputs and policies
for meaningful comparisons. Search and filters affect the evidence list only.
The runner also saves a ZIP after each model. Raw results include model text.
Never use confidential prompts. Issue drafts under issues/ are local Markdown.
Review these before copying to GitHub. Nothing is posted automatically.

To compare existing report files with unique parent directory names:

```sh
agentqa dashboard runs/model-a/report.json runs/model-b/report.json --out reports/comparison
```

Use a fresh output directory to avoid stale drafts. The CLI does not infer
whether two identical scenario IDs were run with different policies.
