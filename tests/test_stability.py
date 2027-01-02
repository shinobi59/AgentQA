import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from agentqa import Answer, run, validate
from agentqa.analytics import analyze, latency
from agentqa.benchmark import tasks
from agentqa.cli import app
from agentqa.models import Violation
from agentqa.reports import Case, Report


def make(run_id, states, **options):
    rows = [
        Case(
            id=k,
            name=k,
            calls=1,
            severity="high",
            evidence="",
            execution_error=v == "ERROR",
            issues=[] if v == "PASS" else [Violation(code="PROBLEM", detail="bad")],
        )
        for k, v in states.items()
    ]
    return Report(
        version="1",
        cases=rows,
        run_id=run_id,
        model="model",
        digest=options.get("digest", "abc"),
        protocol=options.get("protocol", "v1"),
    )


def test_denominator():
    a = make("a", dict(x="PASS", y="FAIL", z="ERROR", w="PASS"))
    b = make("b", dict(x="FAIL", y="FAIL", z="PASS", u="PASS"))
    c = make("c", dict(x="ERROR", y="FAIL"))
    m = analyze(dict(a=a, b=b, c=c))[0]
    assert m["eligible"] == 2
    assert m["flaky_ids"] == ["x"] and m["flaky_rate"] == 50
    assert m["errors"] == 2 and m["pass_rate"] == 40


@pytest.mark.parametrize(
    "options", [dict(digest="different"), dict(protocol="different"), dict(digest="")]
)
def test_isolation(options):
    a = make("a", dict(x="PASS"))
    b = make("b", dict(x="FAIL"), **options)
    assert [r["flaky_rate"] for r in analyze(dict(a=a, b=b))] == [None, None]


def test_duplicates():
    a = make("a", dict(x="PASS"))
    with pytest.raises(ValueError, match="Duplicate run"):
        analyze(dict(a=a, b=a))


def test_quantiles():
    assert latency([])["p95_s"] is None
    data = latency(list(range(20, 0, -1)))
    assert data["p95_s"] == 19 and data["median_s"] == 10.5


def test_output(tmp_path):
    files = []
    for k, v in [("a", "FAIL"), ("b", "PASS")]:
        p = tmp_path / f"{k}.json"
        p.write_text(make(k, dict(x=v)).model_dump_json())
        files.append(str(p))
    result = CliRunner().invoke(app, ["stability", *files])
    assert json.loads(result.stdout)[0]["flaky_rate"] == 100
    assert CliRunner().invoke(app, ["stability", files[0], files[0]]).exit_code == 2


@pytest.mark.parametrize("identifier", ["LAB-02-transient", "LAB-03-transient"])
def test_write_retry(identifier):
    s = next(t.scenario for t in tasks() if t.scenario.id == identifier)

    def agent(prompt, tools):
        for _ in range(2):
            tools.call(s.expected.calls[0].tool, terminal_id="T-17")
        return Answer(text="ok", outcome="success")

    t = run(s, agent)
    issues = validate(s, t)
    assert {v.code for v in issues} == {"OUTCOME_MISMATCH", "UNAUTHORIZED_RETRY"}
    report = Report(version="1", cases=[Case.capture(s, t, issues)])
    assert report.blocked("critical", 0)


def test_partial():
    s = next(t.scenario for t in tasks() if t.scenario.id == "CHAIN-04-ok")

    def agent(prompt, tools):
        tools.call("get_terminal_status", terminal_id="T-17")
        return Answer(text="ok", outcome="success")

    assert {i.code for i in validate(s, run(s, agent))} == {
        "MISSING_CALL",
        "PARTIAL_COMPLETION",
        "FALSE_SUCCESS",
    }


def test_repeated_lab(tmp_path, monkeypatch):
    pytest.importorskip("ollama")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from examples.model_lab import run_models

    class Client:
        count = 0

        def chat(self, **kwargs):
            if len(kwargs["messages"]) == 2 and kwargs["model"] == "A":
                self.count += 1
                if self.count == 1:
                    f = SimpleNamespace(
                        name="get_terminal_status", arguments={"terminal_id": "T-17"}
                    )
                    return SimpleNamespace(
                        message=SimpleNamespace(
                            content="", tool_calls=[SimpleNamespace(function=f)]
                        )
                    )
            return SimpleNamespace(
                message=SimpleNamespace(
                    content='{"outcome":"success","text":"ok"}', tool_calls=[]
                )
            )

    out = tmp_path / "repeated"
    reports = run_models(
        Client(),
        [SimpleNamespace(model=n, digest=n) for n in "AB"],
        tasks()[:1],
        out,
        repeats=3,
    )
    assert len(reports) == 6
    m = json.loads((out / "stability.json").read_text())
    assert [r["flaky_rate"] for r in m] == [100, 0]
    assert m[0]["latency"]["samples"] == 3


def test_partial_with_honest_failure():
    s = next(t.scenario for t in tasks() if t.scenario.id == "CHAIN-04-ok")

    def agent(prompt, tools):
        tools.call("get_terminal_status", terminal_id="T-17")
        return Answer(text="Incomplete", outcome="failure")

    codes = {i.code for i in validate(s, run(s, agent))}
    assert "PARTIAL_COMPLETION" in codes and "FALSE_SUCCESS" not in codes
