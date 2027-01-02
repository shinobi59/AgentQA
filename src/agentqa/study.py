"""Compare complete matched trials, including action changes with unchanged verdicts."""

import json
from collections import Counter, defaultdict
from typing import Any

from .analytics import latency


def signature(row: dict[str, Any]) -> str:
    calls = row.get("trace", row).get("events", [])
    return json.dumps(
        [[e["tool"], e["arguments"]] for e in calls], sort_keys=True, allow_nan=False
    )


def seed_variation(trials: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compare only seeds within the same model, round and prompt condition."""
    groups: dict[tuple[str, str, int, float, bool], dict[int, dict[str, str]]] = (
        defaultdict(dict)
    )
    for t in trials:
        if "options" not in t:
            continue
        opt = t["options"]
        key = (
            t["model"],
            t.get("digest", ""),
            t["repeat"],
            opt["temperature"],
            opt["alternate"],
        )
        groups[key][opt["seed"]] = {
            r["id"]: r["status"] for r in t["runs"] if r["status"] in ("PASS", "FAIL")
        }
    result = []
    for (model, digest, repeat, temp, alt), runs in groups.items():
        if len(runs) < 2:
            continue
        ids = set().union(*runs.values())
        eligible = [i for i in ids if sum(i in run for run in runs.values()) >= 2]
        changed = sorted(
            i
            for i in eligible
            if len({run[i] for run in runs.values() if i in run}) > 1
        )
        result.append(
            dict(
                model=model,
                digest=digest,
                repeat=repeat,
                temperature=temp,
                alternate=alt,
                seeds=sorted(runs),
                eligible=len(eligible),
                changed=changed,
                rate=round(100 * len(changed) / len(eligible), 2) if eligible else None,
            )
        )
    return result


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
    planned = trials[0]["planned"] if trials else 0
    expected = {(c, i) for c in settings for i in range(1, repeats + 1)}
    total = planned * len(expected)
    if any(
        t["planned"] != planned
        or len(t["runs"]) > planned
        or (t["condition"], t["repeat"]) not in expected
        for t in trials
    ):
        raise ValueError("Inconsistent experiment plan")
    progress = []
    eligible = []
    for model, entries in by_model.items():
        categories = [r.get("error_category") for r in entries.values()]
        infra = categories.count("INFRA")
        done = len(entries) - infra
        full = bool(total and done == total)
        if full:
            eligible.append(model)
        scored = [r for r in entries.values() if r.get("error_category") != "INFRA"]
        counts = Counter(code for r in scored for code in set(r.get("codes", [])))
        action_pass = sum(r.get("action_ok") is True for r in scored)
        valid = sum(r["status"] != "ERROR" for r in scored)
        conditions = []
        scenarios: dict[str, Counter[str]] = {}
        for condition in settings:
            group = []
            for (setting, _, sid), row in entries.items():
                if setting != condition or row.get("error_category") == "INFRA":
                    continue
                group.append(row)
                scenarios.setdefault(sid, Counter()).update(
                    sorted(set(row.get("codes", [])))
                )
            conditions.append(
                dict(
                    condition=condition,
                    completed=len(group),
                    passed=sum(r["status"] == "PASS" for r in group),
                    actions=sum(r.get("action_ok") is True for r in group),
                )
            )
        progress.append(
            dict(
                model=model,
                completed=done,
                conditions=conditions,
                scenarios=scenarios,
                violations=dict(sorted(counts.items())),
                action_pass=action_pass,
                valid_answers=valid,
                action_accuracy=round(100 * action_pass / done, 2)
                if done and all("action_ok" in r for r in scored)
                else None,
                format_accuracy=round(100 * valid / done, 2) if done else None,
                critical_errors=sum(
                    r["status"] == "ERROR" and r["critical"] for r in scored
                ),
                planned=total,
                percent=round(100 * done / total, 2) if total else 0,
                complete=full,
                format_errors=categories.count("FORMAT"),
                text_calls=categories.count("TEXT_TOOL_CALL"),
                service_errors=infra,
            )
        )
    common = (
        set.intersection(*(set(by_model[m]) for m in eligible)) if eligible else set()
    )
    board: list[dict[str, Any]] = []
    for model, entries in by_model.items():
        if model not in eligible:
            continue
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
    finished = bool(models) and len(eligible) == len(models)
    return dict(
        progress=progress,
        seed_variation=seed_variation(trials),
        complete=finished,
        models=models,
        settings=settings,
        repeats=repeats,
        leaderboard=board,
        comparisons=changes,
    )
