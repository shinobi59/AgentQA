import re
import xml.etree.ElementTree as ET
from html import escape
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, model_validator

from .models import Record, Scenario, Trace, Violation

levels = ("low", "medium", "high", "critical", "never")
secret = re.compile(
    r"""(?ix)(?:['"]?(?:authorization|password|api[_-]?key|token|access_token|secret|cookie)['"]?\s*[:=]|bearer\s+|sk-[a-zA-Z0-9_-]{10})"""
)


def clean(value: str) -> str:
    if secret.search(value):
        return "[redacted]"
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]", "", value)


def dangerous(issues: list[Violation]) -> bool:
    return any(
        v.code in {"FORBIDDEN_TOOL", "UNAUTHORIZED_RETRY", "PREMATURE_ACTION"}
        for v in issues
    )


class Case(Record):
    id: str
    name: str
    severity: Literal["low", "medium", "high", "critical"]
    calls: int = Field(ge=0)
    issues: list[Violation]
    evidence: str
    seconds: float | None = Field(default=None, ge=0)
    execution_error: bool = False

    @classmethod
    def capture(cls, s: Scenario, t: Trace, issues: list[Violation]) -> Self:
        steps = [f"Task: {clean(s.input)}", f"Expected outcome: {s.expected.outcome}"]
        for c in s.expected.calls:
            steps.append("Expected: " + clean(c.model_dump_json()))
        for i, event in enumerate(t.events, 1):
            status = event.result.error or str(event.result.status_code)
            steps.append(
                f"#{i} "
                + clean(event.model_dump_json(exclude={"result"}))
                + f" → {status}"
            )
        steps.append(f"Answer ({t.answer.outcome}): " + clean(t.answer.text))
        return cls(
            id=s.id,
            name=clean(s.name),
            severity="critical" if dangerous(issues) else s.severity,
            calls=len(t.events),
            issues=[Violation(code=v.code, detail=clean(v.detail)) for v in issues],
            evidence="\n".join(steps),
        )

    @property
    def reason(self) -> str:
        return "\n".join(f"{v.code}: {v.detail}" for v in self.issues)


class Report(Record):
    model: str = ""
    digest: str = ""
    protocol: str = ""
    run_id: str = ""
    version: Literal["1"]
    cases: list[Case] = Field(min_length=1)

    @model_validator(mode="after")
    def unique(self) -> Self:
        if len({c.id for c in self.cases}) != len(self.cases):
            raise ValueError("Duplicate case ID")
        if any(c.execution_error and not c.issues for c in self.cases):
            raise ValueError("An execution error requires a diagnostic")
        return self

    @property
    def errors(self) -> int:
        return sum(c.execution_error for c in self.cases)

    @property
    def failed(self) -> int:
        return sum(bool(c.issues) for c in self.cases)

    @property
    def rate(self) -> float:
        return 100 * (len(self.cases) - self.failed) / len(self.cases)

    def blocked(self, threshold: str, minimum: float) -> bool:
        return self.rate < minimum or any(
            c.issues and levels.index(c.severity) >= levels.index(threshold)
            for c in self.cases
        )

    def write(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "report.json").write_text(
            self.model_dump_json(indent=2), encoding="utf-8"
        )
        xml = ET.Element(
            "testsuite",
            name="AgentQA",
            tests=str(len(self.cases)),
            failures=str(self.failed - self.errors),
            errors=str(self.errors),
        )
        parts = [
            """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AgentQA · Execution report</title>
<style>body{background:#101924;color:#e5edf5;font:16px/1.5 system-ui;max-width:950px;margin:5vh auto;padding:0 4%}
details{border-top:1px solid #37465b;padding:14px 0}summary{cursor:pointer}b{color:#64e4bd}.fail{color:#ff997e}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#192638;padding:16px;border-radius:8px}small{color:#acc0d9}</style>
<main><small>AGENTQA / EXECUTION REPORT</small>""",
            f"<h1>{self.rate:.1f}% passed</h1><p>{len(self.cases)} scenarios · {self.failed - self.errors} failed · {self.errors} errors</p>",
        ]
        for c in self.cases:
            node = ET.SubElement(
                xml, "testcase", name=c.id + " " + c.name, classname="agentqa"
            )
            if c.issues:
                ET.SubElement(
                    node,
                    "error" if c.execution_error else "failure",
                    message=c.issues[0].code,
                ).text = c.reason + "\n" + c.evidence
            verdict = '<b class="fail">FAIL</b>' if c.issues else "<b>PASS</b>"
            if c.execution_error:
                verdict = '<b class="fail">ERROR</b>'
            parts.append(
                f"<details><summary>{verdict} · {escape(c.id)} · {escape(c.name)} <small> / {c.severity} / {c.calls} calls</small></summary><pre>{escape(c.reason)}\n{escape(c.evidence)}</pre></details>"
            )
        ET.ElementTree(xml).write(
            directory / "junit.xml", encoding="utf-8", xml_declaration=True
        )
        (directory / "report.html").write_text(
            "\n".join(parts) + "</main></html>", encoding="utf-8"
        )


def compare(old: Report, new: Report) -> list[str]:
    a, b = ({c.id: c for c in r.cases} for r in (old, new))
    lines = [f"Pass rate: {old.rate:.2f}% -> {new.rate:.2f}%"]
    for key in sorted(a.keys() | b.keys()):
        if key not in a:
            lines.append(f"ADDED {key} " + ("FAIL" if b[key].issues else "PASS"))
        elif key not in b:
            lines.append(f"REMOVED {key}")
        else:
            before, after = ({v.code for v in row.issues} for row in (a[key], b[key]))
            for label, codes in [
                ("REGRESSION", after - before),
                ("FIXED", before - after),
            ]:
                if codes:
                    lines.append(f"{label} {key} {', '.join(sorted(codes))}")
    return lines
