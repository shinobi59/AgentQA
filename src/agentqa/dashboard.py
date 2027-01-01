"""Generate offline evidence views and local GitHub issue drafts."""

import json
from pathlib import Path

from .reports import Case, Report, clean


def verdict(case: Case) -> str:
    return "ERROR" if case.execution_error else "FAIL" if case.issues else "PASS"


def issue_text(label: str, case: Case) -> str:
    evidence = clean(case.evidence + "\n" + case.reason)
    block = "\n".join("    " + line for line in evidence.splitlines())
    return f"""# [{verdict(case)}] {case.id} — {clean(case.name)}

## Reproduction

1. Select model or run {clean(label)}.
2. Run scenario {case.id} with the same simulated responses.
3. Compare the recorded tool sequence and answer against the expectations below.

## Evidence

{block}

Severity: {case.severity}. Review and remove sensitive information before posting.
"""


def dashboard(reports: dict[str, Report], out: Path) -> None:
    if not reports:
        raise ValueError("Provide at least one report")
    out.mkdir(exist_ok=True, parents=True)
    data = []
    for n, (label, report) in enumerate(reports.items(), 1):
        rows = []
        for i, c in enumerate(report.cases, 1):
            draft = ""
            if c.issues:
                draft = f"issues/run-{n}/case-{i:04}.md"
                path = out / draft
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_text(issue_text(label, c), encoding="utf-8")
            rows.append(
                dict(
                    id=c.id,
                    name=c.name,
                    status=verdict(c),
                    codes=[v.code for v in c.issues],
                    detail=c.reason,
                    evidence=c.evidence,
                    draft=draft,
                )
            )
        data.append(dict(label=label, rows=rows))
    payload = (
        json.dumps(data, ensure_ascii=True)
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("&", r"\u0026")
    )
    page = Path(__file__).with_name("dashboard.html").read_text(encoding="utf-8")
    (out / "dashboard.html").write_text(
        page.replace("/*DATA*/", payload), encoding="utf-8"
    )
