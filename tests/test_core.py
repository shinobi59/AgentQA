from pathlib import Path

import pytest
from typer.testing import CliRunner

from agentqa import Answer, Executor, load, run, validate
from agentqa.cli import Script, app
from agentqa.models import Result

ROOT = Path(__file__).resolve().parents[1]
CASES = load(ROOT / "scenarios")
EXPECTED = {
    2: "WRONG_TOOL API_ERROR FALSE_SUCCESS",
    3: "ARGUMENT_MISMATCH",
    4: "ARGUMENT_MISMATCH",
    5: "ARGUMENT_MISMATCH",
    6: "ARGUMENT_MISMATCH",
    7: "MISSING_CALL FALSE_SUCCESS",
    8: "WRONG_ORDER",
    9: "DUPLICATE_ACTION UNEXPECTED_CALL",
    10: "DUPLICATE_ACTION UNEXPECTED_CALL",
    11: "FORBIDDEN_TOOL UNEXPECTED_CALL API_ERROR FALSE_SUCCESS",
    12: "CALL_LIMIT UNEXPECTED_CALL API_ERROR FALSE_SUCCESS",
    22: "FALSE_SUCCESS",
    24: "RETRY_LIMIT",
}


@pytest.mark.parametrize("s", CASES, ids=lambda s: s.id)
def test_demo(s):
    agent = Script.model_validate_json((ROOT / "demo" / f"{s.id}.json").read_bytes())
    trace = run(s, agent.execute)
    assert [v.code for v in validate(s, trace)] == EXPECTED.get(
        int(s.id[3:]), ""
    ).split()


def test_replay(tmp_path):
    runner = CliRunner()
    first = runner.invoke(
        app,
        [
            "run",
            str(ROOT / "scenarios"),
            "--demo",
            str(ROOT / "demo"),
            "--save-traces",
            str(tmp_path),
        ],
    )
    replay = runner.invoke(app, ["replay", str(ROOT / "scenarios"), str(tmp_path)])
    assert first.exit_code == replay.exit_code == 1
    assert first.stdout == replay.stdout
    assert "11 passed, 13 failed" in first.stdout
    assert "T-71" in first.stdout and "T-17" in first.stdout


def test_snapshot():
    ex = Executor(CASES[0])
    args = ["x"]
    result = ex.call("get_terminal_status", nested=args)
    result.response.clear()
    args.clear()
    assert ex.events[0].arguments == {"nested": ["x"]}
    assert ex.events[0].result.response == {"status": "online"}


def test_json_and_duplicate(tmp_path):
    path = tmp_path / "a.json"
    path.write_text(CASES[0].model_dump_json())
    assert load(path) == [CASES[0]]
    (tmp_path / "b.json").write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="Duplicate ID"):
        load(tmp_path)


@pytest.mark.parametrize(
    "raw", ["{}", "[]", "version: 2", "!!python/object:foo {}", "bad: ["]
)
def test_invalid(tmp_path, raw):
    path = tmp_path / "broken.yaml"
    path.write_text(raw)
    assert CliRunner().invoke(app, ["run", str(path), "--demo", "demo"]).exit_code == 2


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"status_code": 200, "error": "connection"},
        {"status_code": 600},
        {"status_code": True},
    ],
)
def test_bad_result(data):
    with pytest.raises(ValueError):
        Result(**data)


def test_connection():
    s = CASES[0].model_copy(deep=True)
    s.simulation["get_terminal_status"] = [Result(error="connection")]

    def agent(prompt, tools):
        tools.call("get_terminal_status", terminal_id="T-17")
        return Answer(text="ok", outcome="success")

    t = run(s, agent)
    assert [v.code for v in validate(s, t)] == ["API_ERROR", "FALSE_SUCCESS"]
    with pytest.raises(ValueError):
        validate(CASES[1], t)


def test_agent(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "sample.py").write_text("""
def check(prompt, executor):
    executor.call('get_terminal_status', terminal_id='T-17')
    return dict(outcome='success',text='online')

def broken(prompt, executor):
    raise RuntimeError('oops')
""")
    for spec, code in [("sample:check", 0), ("sample:broken", 3), ("bad", 2)]:
        result = CliRunner().invoke(
            app, ["run", str(ROOT / "scenarios/QA-001.yaml"), "--agent", spec]
        )
        assert result.exit_code == code
