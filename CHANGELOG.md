# Changelog

## 0.5.0

- Report false success alongside partial completion and run a 1,500-case detector audit in CI.

- Check recorded actions on invalid answers and expose validate_actions.
- Re-score completed lab runs offline with --replay.
- Split action and format accuracy, compare seeds and inspect violations by scenario.

## 0.4.1

- Continue after malformed answers and flag tool calls printed in prose.
- Resume interrupted lab runs from atomic checkpoints and retry service failures.
- Show coverage by model and exclude incomplete models from the leaderboard.

## 0.4.0

- Compare temperature, shared random seeds and curated prompt variants.
- Track action and verdict changes separately and rank models on shared trials.
- Check local tool support and export experiment settings and study.json.

## 0.3.0

- Run 1–20 rounds per model and export stability.json with repeat and latency metrics.
- Distinguish partial completion and forbidden write retries from false success.
- Promote dangerous actions to critical severity and filter them in the dashboard.

## 0.2.0

- Add a 210-case local benchmark, multi-turn history and retry requirements.
- Generate an offline comparison dashboard and Markdown issue drafts.
- Align surplus calls and include execution errors in JUnit and HTML.

## 0.1.0

- Package the distribution as agentqa-trace. Keep the agentqa command and import.
- Validate scenarios offline with agentqa check.
- Reject duplicate mapping keys and case-insensitive ID collisions before execution.
- Add a retry tutorial, release checks, MIT license and contributor guidance.

## 0.0.2

- Add optional OpenAI Agents SDK and Ollama adapters, severity thresholds,
  regression comparison and JSON, HTML and JUnit reports.

## 0.0.1

- Record simulated function calls, validate traces and replay 24 scenarios offline.
