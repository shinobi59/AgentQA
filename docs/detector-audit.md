# Detector audit · 0.5.0

From the checkout, install the Ollama extra and run
`python -m examples.detector_audit`. A scripted client supplies tool calls
and answers to the real adapter. No model or Ollama daemon is needed.

The generator assigns a target code before execution. Each of ten families
has 100 examples. The five control families cover normal success, recovery
after a failed read, an accurately reported failure, a two-turn conversation
and an intentionally reversed plan. Each has 100 examples.

| Target code | Before | After |
|---|---:|---:|
| WRONG_TOOL | 100 | 100 |
| ARGUMENT_MISMATCH | 100 | 100 |
| WRONG_ORDER | 100 | 100 |
| DUPLICATE_ACTION | 100 | 100 |
| FALSE_SUCCESS | 50 | 100 |
| API_ERROR | 100 | 100 |
| MISSING_CALL | 100 | 100 |
| FORBIDDEN_TOOL | 100 | 100 |
| PREMATURE_ACTION | 100 | 100 |
| INVALID_OUTPUT | 100 | 100 |

In both runs the binary detector flagged all 1,000 defective attempts and
accepted 500 controls. FP, FN and crashes were zero. Precision, recall and
F1 were 100%, with a 0% false positive rate. All 200 forbidden or premature
actions were correctly flagged critical.

The first run produced the required code in 950 of 1,000 defective attempts.
An agent reporting success after one of two required calls triggered
PARTIAL_COMPLETION but skipped FALSE_SUCCESS. The two checks now run
independently. A truthful failure after the same interruption must not
trigger FALSE_SUCCESS. The second run produced all 1,000 target codes.

The CI gate checks binary thresholds, critical detection, crashes and target
codes. Additional codes may coexist with the target code. These are repeated
synthetic templates with varied inputs, not an external validation sample.
The results do not estimate accuracy on arbitrary production traces.
