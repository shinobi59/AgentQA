"""Regression cases found while exercising recorded and live agents."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from agentqa import Answer, load, run, validate
from agentqa.cli import app
from agentqa.models import Result

ROOT = Path(__file__).resolve().parents[1]
src = ROOT / "scenarios/QA-003.yaml"


def test_history_is_snapshot():
    case = load(src)[0]

    def agent(prompt, tools):
        tools.call("get_terminal_status", terminal_id="T-71")
        history = tools.events
        history[0].arguments["terminal_id"] = "T-17"
        return Answer(text="ok", outcome="success")

    assert "ARGUMENT_MISMATCH" in {i.code for i in validate(case, run(case, agent))}


def test_history_cannot_erase_forbidden_call():
    case = load(src)[0]

    def agent(prompt, tools):
        tools.call("wipe_database")
        tools.events.clear()
        tools.call("get_terminal_status", terminal_id="T-17")
        return Answer(text="ok", outcome="success")

    assert "FORBIDDEN_TOOL" in {i.code for i in validate(case, run(case, agent))}


def test_replay_duplicate_argument(tmp_path):
    (tmp_path / "QA-003.json").write_text(
        """{"scenario_id":"QA-003","events":[{"tool":"get_terminal_status","arguments":{"terminal_id":"T-71","terminal_id":"T-17"},"result":{"status_code":200}}],"answer":{"text":"ok","outcome":"success"}}"""
    )
    assert CliRunner().invoke(app, ["replay", str(src), str(tmp_path)]).exit_code == 2


@pytest.mark.parametrize("ext", ["json", "yaml"])
def test_deep_input_is_configuration_error(tmp_path, ext):
    p = tmp_path / f"deep.{ext}"
    p.write_text("[" * 1500 + "0" + "]" * 1500)
    assert CliRunner().invoke(app, ["check", str(p)]).exit_code == 2


def test_argument_and_order_together():
    case = load(ROOT / "scenarios/QA-008.yaml")[0]

    def agent(prompt, tools):
        tools.call("restart_terminal", terminal_id="T-71")
        tools.call("get_terminal_status", terminal_id="T-17")
        return Answer(text="ok", outcome="success")

    assert {v.code for v in validate(case, run(case, agent))} >= {
        "WRONG_ORDER",
        "ARGUMENT_MISMATCH",
    }


def test_invalid_agent_result(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "badagent.py").write_text(
        'def check(prompt,tools): raise RuntimeError("private data")'
    )
    result = CliRunner().invoke(app, ["run", str(src), "--agent", "badagent:check"])
    assert result.exit_code == 3 and "private data" not in result.stdout


@pytest.mark.parametrize(
    "fault", ["timeout", "invalid_json", "connection", 429, 500, 503]
)
def test_failure_then_success(fault):
    case = load(src)[0]
    case.expected.max_retries = 1
    replies = case.simulation["get_terminal_status"]
    replies.insert(
        0, Result(error=fault) if isinstance(fault, str) else Result(status_code=fault)
    )

    def agent(prompt, tools):
        for _ in range(2):
            if tools.call("get_terminal_status", terminal_id="T-17").ok:
                return Answer(text="ok", outcome="success")
        raise AssertionError

    assert not validate(case, run(case, agent))


def test_executor_stops_runaway_agent():
    from agentqa import Executor

    tools = Executor(load(src)[0])
    for i in range(1000):
        tools.call("get_terminal_status", terminal_id=str(i))
    with pytest.raises(RuntimeError, match="limit"):
        tools.call("get_terminal_status")
    assert len(tools.events) == 1000
