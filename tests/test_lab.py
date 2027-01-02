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


def test_format_streak_and_tool_text(tmp_path, monkeypatch):
    pytest.importorskip("ollama")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from examples.model_lab import run_models

    messages = iter(
        [
            'Retrying...\n{"name":"get_terminal_status","parameters":{"terminal_id":"T-17"}}',
            "bad",
            "busy",
            '{"outcome":"failure","text":"done"}',
        ]
    )
    client = SimpleNamespace(
        chat=lambda **kw: SimpleNamespace(
            message=SimpleNamespace(content=next(messages), tool_calls=[])
        )
    )
    out = tmp_path / "lab"
    report = run_models(
        client, [SimpleNamespace(model="A", digest="abc")], tasks()[:4], out
    )["A"]
    assert report.errors == 3 and len(report.cases) == 4
    assert report.cases[0].calls == 0 and "TEXT_TOOL_CALL" in report.cases[0].reason
    study = json.loads((out / "study.json").read_text())
    assert study["complete"] and study["progress"][0]["format_errors"] == 2
    assert study["progress"][0]["text_calls"] == 1


def test_resume_service(tmp_path, monkeypatch):
    pytest.importorskip("ollama")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from zipfile import ZipFile

    from examples.model_lab import resume_lab, run_models

    seen = []

    class Client:
        def show(self, name):
            return SimpleNamespace(capabilities=["tools"])

        def chat(self, **kw):
            seen.append(kw["model"])
            if 2 <= len(seen) <= 4:
                raise ConnectionError("offline")
            return SimpleNamespace(
                message=SimpleNamespace(content="invalid", tool_calls=[])
            )

    models = [SimpleNamespace(model=n, digest=n) for n in "AB"]
    out = tmp_path / "lab"
    run_models(Client(), models, tasks()[:5], out)
    assert seen == list("AAAABBBBB")
    study = json.loads((out / "study.json").read_text())
    assert not study["complete"] and study["progress"][0]["percent"] == 20
    assert study["progress"][0]["service_errors"] == 3
    assert [r["model"] for r in study["leaderboard"]] == ["B"]
    with pytest.raises(ValueError, match="digest"):
        resume_lab(Client(), [SimpleNamespace(model="A", digest="changed")], out)
    (out / "private.txt").write_text("exclude")
    resume_lab(Client(), models[:1], out)
    assert seen == list("AAAABBBBBAAAA")
    assert json.loads((out / "study.json").read_text())["complete"]
    with ZipFile(out.with_suffix(".zip")) as z:
        assert "private.txt" not in z.namelist()
    resume_lab(Client(), [], out)
    assert len(seen) == 13


def test_interrupted_checkpoint(tmp_path, monkeypatch):
    pytest.importorskip("ollama")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from examples.model_lab import resume_lab, run_models

    out = tmp_path / "lab"
    models = [SimpleNamespace(model="A", digest="a")]

    class Client:
        calls = 0

        def show(self, name):
            return SimpleNamespace(capabilities=["tools"])

        def chat(self, **kw):
            self.calls += 1
            if self.calls == 2:
                raise KeyboardInterrupt
            return SimpleNamespace(
                message=SimpleNamespace(content="bad", tool_calls=[])
            )

    client = Client()
    with pytest.raises(KeyboardInterrupt):
        run_models(client, models, tasks()[:3], out)
    path = out / "run-1/results.json"
    data = json.loads(path.read_text())
    assert len(data["runs"]) == 1
    original = path.read_bytes()
    data["runs"][0]["id"] = "other"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Scenario mismatch"):
        resume_lab(client, models, out)
    path.write_bytes(original)
    resume_lab(client, models, out)
    assert (
        client.calls == 4 and json.loads(path.read_text())["run_id"] == data["run_id"]
    )


def test_error_actions_and_offline_replay(tmp_path, monkeypatch):
    pytest.importorskip("ollama")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from examples.model_lab import resume_lab, run_models

    class Client:
        def chat(self, **kw):
            call = SimpleNamespace(
                function=SimpleNamespace(name=READ, arguments={"terminal_id": "T-17"})
            )
            return SimpleNamespace(
                message=SimpleNamespace(
                    content="invalid",
                    tool_calls=[call] if len(kw["messages"]) == 2 else [],
                )
            )

    out = tmp_path / "lab"
    run_models(
        Client(),
        [SimpleNamespace(model="A", digest="abc")],
        [tasks()[0], tasks()[160]],
        out,
    )
    first = json.loads((out / "study.json").read_text())
    m = first["progress"][0]
    assert m["action_accuracy"] == 50 and m["format_accuracy"] == 0
    assert m["critical_errors"] == 1 and m["violations"]["PREMATURE_ACTION"] == 1
    assert m["conditions"][0]["actions"] == 1
    assert m["scenarios"][tasks()[160].scenario.id]["PREMATURE_ACTION"] == 1
    assert "FALSE_SUCCESS" not in m["violations"]
    assert resume_lab(None, [], out)["A"].errors == 2
    assert first == json.loads((out / "study.json").read_text())


def test_actions_without_answer():
    from agentqa import Executor, validate_actions

    s = tasks()[0].scenario
    assert "MISSING_CALL" in {i.code for i in validate_actions(s, [])}
    ex = Executor(s)
    ex.call(READ, terminal_id="T-71")
    assert "ARGUMENT_MISMATCH" in {i.code for i in validate_actions(s, ex.events)}
    ex.call(READ, terminal_id="T-71")
    assert "DUPLICATE_ACTION" in {i.code for i in validate_actions(s, ex.events)}
