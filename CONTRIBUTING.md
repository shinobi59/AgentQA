# Contributing

Create a fresh Python 3.11+ environment and install the checkout with
`python -m pip install -e ".[dev,openai,ollama]"`. No API key is needed.
Use a topic branch and include a minimal failing example with fixes.

```sh
agentqa check scenarios
ruff check .
ruff format --check .
mypy
pytest -q --cov=agentqa --cov-fail-under=90
```

Keep model tests offline. Use synthetic data, remove credentials and avoid
attaching raw traces. For a new validator include both a passing case and a
failure with the expected code. Describe compatibility changes in the pull request.
