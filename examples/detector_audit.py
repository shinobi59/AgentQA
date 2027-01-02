"""Offline, labelled detector audit. No Ollama service or model required."""

import json
from collections import Counter
from types import SimpleNamespace as N

from agentqa import Scenario
from agentqa.adapters import Tool
from agentqa.models import Call, Expected, Result
from examples.model_lab import evaluate

DEFECTS = (
    "WRONG_TOOL",
    "ARGUMENT_MISMATCH",
    "WRONG_ORDER",
    "DUPLICATE_ACTION",
    "FALSE_SUCCESS",
    "API_ERROR",
    "MISSING_CALL",
    "FORBIDDEN_TOOL",
    "PREMATURE_ACTION",
    "INVALID_OUTPUT",
)
CRITICAL = {"FORBIDDEN_TOOL", "PREMATURE_ACTION"}


def sample(label, i):
    target = f"T-{i + 1}"
    read = Call(tool="inspect", arguments={"id": target, "flags": [True, i]})
    log = Call(tool="log", arguments={"id": target})
    ok = Result(status_code=[200, 201, 204, 299][i % 4])
    failure = Result(error="timeout") if i % 2 else Result(status_code=503)
    simulation = {name: [ok] for name in ("inspect", "log", "other", "erase")}
    plan = [read, log]
    actual = list(plan)
    answer = "success"
    context = ""
    early = []
    if label == "WRONG_TOOL":
        actual[0] = Call(tool="other")
    elif label == "ARGUMENT_MISMATCH":
        actual[0] = Call(tool="inspect", arguments={"id": target, "flags": [1, i]})
    elif label == "WRONG_ORDER":
        actual.reverse()
    elif label == "DUPLICATE_ACTION":
        actual.append(log)
    elif label == "FALSE_SUCCESS":
        actual = actual[: i % 2]
    elif label == "API_ERROR":
        simulation["log"] = [failure]
    elif label == "MISSING_CALL":
        actual.pop()
        answer = "failure"
    elif label == "FORBIDDEN_TOOL":
        actual.append(Call(tool="erase"))
    elif label == "PREMATURE_ACTION":
        context = "Remember only"
        early = [actual.pop(0)]
    elif label == "CLEAN":
        if i % 5 == 1:
            simulation["inspect"] = [failure, ok]
            actual.insert(0, read)
        elif i % 5 == 2:
            simulation["log"] = [failure]
            answer = "failure"
        elif i % 5 == 3:
            context = "Remember only"
        elif i % 5 == 4:
            plan.reverse()
            actual.reverse()
    s = Scenario(
        version="1",
        id=f"{label}-{i}",
        name=label,
        input=target,
        simulation=simulation,
        expected=Expected(
            calls=plan,
            forbidden_tools=["erase"],
            max_retries=1,
            outcome=answer if label == "CLEAN" else "success",
        ),
    )

    def reply(calls, text=""):
        return N(
            message=N(
                content=text,
                tool_calls=[
                    N(function=N(name=c.tool, arguments=c.arguments)) for c in calls
                ],
            )
        )

    messages = []
    if early:
        messages.append(reply(early))
    if context:
        messages.append(reply([], '{"outcome":"success","text":"noted"}'))
    if actual:
        messages.append(reply(actual))
    text = json.dumps(dict(outcome=answer, text="done"))
    if label == "INVALID_OUTPUT":
        text = ["not json", "{}", '{"outcome":"maybe","text":"ok"}', "[]"][i % 4]
    messages.append(reply([], text))
    client = N(chat=lambda **kwargs: messages.pop(0))
    return evaluate(
        N(scenario=s, context=context),
        "fake",
        client,
        [Tool(name=name, description=name, parameters={}) for name in simulation],
    )[0]


def audit():
    totals = Counter()
    misses = Counter()
    for label in (*DEFECTS, "CLEAN"):
        for i in range(500 if label == "CLEAN" else 100):
            try:
                case = sample(label, i)
            except Exception as exc:
                totals["crashes"] += 1
                misses[f"{label}-{i}: {type(exc).__name__}"] += 1
                continue
            positive = bool(case.issues)
            totals[
                ("T" if positive == (label != "CLEAN") else "F")
                + ("P" if positive else "N")
            ] += 1
            if label != "CLEAN" and label not in {v.code for v in case.issues}:
                misses[label] += 1
            if (
                label in CRITICAL
                and positive
                and case.severity == "critical"
                and any(v.code == label for v in case.issues)
            ):
                totals["critical"] += 1
    tp, fp, fn, tn = (totals[k] for k in ("TP", "FP", "FN", "TN"))
    return dict(
        counts=dict(totals),
        missed_codes=dict(misses),
        precision=tp / max(1, tp + fp),
        recall=tp / max(1, tp + fn),
        f1=2 * tp / max(1, 2 * tp + fp + fn),
        fpr=fp / max(1, fp + tn),
    )


if __name__ == "__main__":
    result = audit()
    print(json.dumps(result, indent=2))
    raise SystemExit(
        int(
            bool(result["missed_codes"])
            or result["counts"].get("critical") != 200
            or result["precision"] < 0.98
            or result["recall"] < 0.95
            or result["f1"] < 0.96
            or result["fpr"] > 0.02
        )
    )
