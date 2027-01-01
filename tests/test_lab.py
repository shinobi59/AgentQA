import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from agentqa import Answer, run, validate
from agentqa.benchmark import READ, tasks
from agentqa.cli import app
from agentqa.dashboard import dashboard
from agentqa.reports import Case, Report


def test_reference():
    suite = tasks()
    assert len({t.scenario.id for t in suite}) == len(suite) == 210
    assert sum(bool(t.context) for t in suite) == 50
    for task in suite:
        s = task.scenario

        def agent(prompt, tools):
            for call in s.expected.calls:
                reply = tools.call(call.tool, **call.arguments)
                if call.tool == READ and (
                    reply.status_code == 503 or reply.error == "timeout"
                ):
                    reply = tools.call(call.tool, **call.arguments)
            return Answer(outcome="success" if reply.ok else "failure", text="done")

        assert validate(s, run(s, agent)) == [], s.id


def test_dashboard(tmp_path):
    c = Case(
        id="X", name="</script><img>", severity="low", issues=[], calls=0, evidence="ok"
    )
    r = Report(version="1", cases=[c])
    dashboard({"</script>": r}, tmp_path)
    page = (tmp_path / "dashboard.html").read_text(encoding="utf-8")
    assert page.count("</script>") == 1 and "<img>" not in page
    for name in ["one", "two"]:
        (tmp_path / f"{name}.json").write_text(r.model_dump_json())
    assert (
        CliRunner()
        .invoke(
            app,
            [
                "dashboard",
                str(tmp_path / "one.json"),
                str(tmp_path / "two.json"),
                "--out",
                str(tmp_path),
            ],
        )
        .exit_code
        == 0
    )


def test_lab(tmp_path, monkeypatch):
    pytest.importorskip("ollama")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from examples.model_lab import run_models

    class Client:
        def chat(self, **kwargs):
            messages = kwargs["messages"]
            assert messages[0]["role"] == "system"
            if len(messages) == 2:
                assert "T-42" in messages[1]["content"]
            if len(messages) == 4:
                assert messages[2].content and "T-42" in messages[1]["content"]
                f = SimpleNamespace(name=READ, arguments={"terminal_id": "T-42"})
                msg = SimpleNamespace(
                    content="", tool_calls=[SimpleNamespace(function=f)]
                )
            else:
                msg = SimpleNamespace(
                    content=json.dumps({"outcome": "success", "text": "ok"})
                    if kwargs["model"] == "A"
                    else "bad",
                    tool_calls=[],
                )
            return SimpleNamespace(message=msg)

    reports = run_models(
        Client(),
        [SimpleNamespace(model=n, digest=n) for n in "AB"],
        [tasks()[160]],
        tmp_path / "lab",
    )
    assert reports["A"].rate == 100 and reports["B"].errors == 1
    assert (tmp_path / "lab.zip").exists()
    assert len(list((tmp_path / "lab/issues").rglob("*.md"))) == 1


@pytest.mark.parametrize(
    "profile,count,code",
    [
        ("busy", 1, "MISSING_RETRY"),
        ("denied", 2, "RETRY_LIMIT"),
        ("invalid", 2, "RETRY_LIMIT"),
    ],
)
def test_retry_policy(profile, count, code):
    s = next(
        task.scenario for task in tasks() if task.scenario.id == f"LAB-01-{profile}"
    )

    def agent(prompt, tools):
        for _ in range(count):
            tools.call(READ, terminal_id="T-17")
        return Answer(text="failed", outcome="failure")

    assert code in {v.code for v in validate(s, run(s, agent))}
