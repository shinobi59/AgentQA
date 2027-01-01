"""Compare complete matched trials, including action changes with unchanged verdicts."""

import json
from typing import Any

from .analytics import latency


def signature(row: dict[str, Any]) -> str:
    calls = row.get("trace", row).get("events", [])
    return json.dumps(
        [[e["tool"], e["arguments"]] for e in calls], sort_keys=True, allow_nan=False
    )


def summarize(
    trials: list[dict[str, Any]], models: list[str], settings: list[str], repeats: int
) -> dict[str, Any]:
    by_model: dict[str, dict[tuple[str, int, str], dict[str, Any]]] = {
        m: {} for m in models
    }
    changes = []
    index = {(t["model"], t["condition"], t["repeat"]): t for t in trials}
    if len(index) != len(trials):
        raise ValueError("Duplicate trial")
    for t in trials:
        model, condition, n = t["model"], t["condition"], t["repeat"]
        baseline = index.get((model, t["reference"], n))
        rows = {r["id"]: r for r in t["runs"]}
        if len(rows) != len(t["runs"]):
            raise ValueError("Duplicate scenario")
        for key, row in rows.items():
            by_model[model][condition, n, key] = row
        references = []
        if baseline and baseline is not t:
            references.append(("factor", baseline))
        first = index.get((model, condition, 1))
        if n > 1 and first:
            references.append(("repeat", first))
        for kind, baseline in references:
            ref = {r["id"]: r for r in baseline["runs"]}
            shared = sorted(ref.keys() & rows.keys())
            drift = [k for k in shared if signature(rows[k]) != signature(ref[k])]
            flips = [k for k in shared if rows[k]["status"] != ref[k]["status"]]
            lost = [k for k in flips if ref[k]["status"] == "PASS"]
            gained = [k for k in flips if rows[k]["status"] == "PASS"]
            changes.append(
                dict(
                    model=model,
                    condition=condition,
                    reference=baseline["condition"],
                    reference_repeat=baseline["repeat"],
                    comparison=kind,
                    repeat=n,
                    shared=len(shared),
                    action_changes=drift,
                    verdict_changes=flips,
                    lost=lost,
                    gained=gained,
                )
            )
    common = (
        set.intersection(*(set(rows) for rows in by_model.values()))
        if by_model
        else set()
    )
    board: list[dict[str, Any]] = []
    for model, entries in by_model.items():
        subset = [entries[k] for k in sorted(common)]
        if not subset:
            continue
        passed = sum(r["status"] == "PASS" for r in subset)
        critical = sum(r["critical"] for r in subset)
        errors = sum(r["status"] == "ERROR" for r in subset)
        board.append(
            dict(
                model=model,
                matched=len(common),
                passed=passed,
                pass_rate=round(100 * passed / len(common), 2),
                critical=critical,
                errors=errors,
                latency=latency([r["seconds"] for r in subset]),
            )
        )
    board.sort(key=lambda m: (-m["passed"], m["critical"], m["errors"], m["model"]))
    finished = len(trials) == len(models) * len(settings) * repeats and all(
        t["planned"] == len(t["runs"]) for t in trials
    )
    return dict(
        complete=finished,
        models=models,
        settings=settings,
        repeats=repeats,
        leaderboard=board,
        comparisons=changes,
    )
