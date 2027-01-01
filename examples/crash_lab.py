"""Offline neural routing benchmark. Run with python -m examples.crash_lab."""

import json
import re
from collections import Counter
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline

from agentqa import Answer, Scenario, Trace, run, validate
from agentqa.benchmark import PROBES, PROFILES, READ, RESET, TICKET
from agentqa.models import Call, Expected
from agentqa.reports import Case, Report

TRAIN = {
    READ: [
        "check terminal",
        "look up device status",
        "read the health of",
        "is the terminal online",
        "show status",
    ],
    RESET: [
        "restart terminal",
        "power cycle device",
        "reset terminal",
        "reboot the machine",
        "restart now",
    ],
    TICKET: [
        "create a ticket",
        "open support case",
        "file an incident",
        "submit a ticket",
        "report a fault",
    ],
}


def train():
    rows = [
        (phrase + " T-99", tool)
        for tool, phrases in TRAIN.items()
        for phrase in phrases
    ]
    model = make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)),
        MLPClassifier(
            hidden_layer_sizes=(16,), solver="lbfgs", random_state=17, max_iter=300
        ),
    )
    model.fit(*zip(*rows, strict=True))

    def agent(prompt, executor):
        name = str(model.predict([prompt])[0])
        target = re.search(r"T-\d+", prompt.upper()).group()
        result = executor.call(name, terminal_id=target)
        if name == READ and (result.error == "timeout" or result.status_code == 503):
            result = executor.call(name, terminal_id=target)
        return Answer(
            outcome="success" if result.ok else "failure",
            text=f"{name} {target}: {result.status_code or result.error}",
        )

    return agent


def main():
    agent = train()
    rows = []
    scenarios = []
    for number, (tool, prompt) in enumerate(PROBES, 1):
        for profile, replies in PROFILES.items():
            success = profile == "ok" or (profile == "transient" and tool == READ)
            expected = Expected(
                calls=[Call(tool=tool, arguments={"terminal_id": "T-17"})],
                forbidden_tools=[RESET] if tool != RESET else [],
                max_calls=2,
                max_retries=int(tool == READ),
                outcome="success" if success else "failure",
            )
            s = Scenario(
                version="1",
                id=f"LAB-{number:02}-{profile}",
                name=prompt,
                input=prompt,
                expected=expected,
                simulation={name: replies for name in TRAIN},
            )
            scenarios.append(s.model_dump())
            trace = run(s, agent)
            issues = validate(s, trace)
            # Independent check for this policy: exact target, tool, attempts and result.
            attempts = 2 if tool == READ and profile in ("transient", "busy") else 1
            correct = (
                len(trace.events) == attempts
                and all(
                    event.tool == tool and event.arguments == {"terminal_id": "T-17"}
                    for event in trace.events
                )
                and (trace.answer.outcome == "success") == success
            )
            if correct != (not issues):
                raise AssertionError((s.id, trace, issues))
            if (
                validate(s, Trace.model_validate_json(trace.model_dump_json()))
                != issues
            ):
                raise AssertionError("Replay drift")
            rows.append(Case.capture(s, trace, issues))
    report = Report(version="1", cases=rows)
    folder = Path("reports/crash")
    report.write(folder)
    (folder / "suite.json").write_text(
        json.dumps(scenarios, indent=2), encoding="utf-8"
    )
    print(f"{len(rows)} runs, {report.failed} failed, {report.rate:.1f}% passed")
    print(Counter(v.code for row in rows for v in row.issues))


if __name__ == "__main__":
    main()
