import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agentqa import Answer, Scenario, load, run, validate
from agentqa.cli import app
from agentqa.models import Result

ROOT = Path(__file__).resolve().parents[1]
CASE = load(ROOT / "scenarios/QA-001.yaml")[0]


@pytest.mark.parametrize(
    "status,expected",
    [
        (100, False),
        (199, False),
        (200, True),
        (204, True),
        (299, True),
        (300, False),
        (304, False),
        (429, False),
        (599, False),
    ],
)
def test_http_boundaries(status, expected):
    assert Result(status_code=status).ok is expected


@pytest.mark.parametrize(
    "field,value",
    [
        ("id", "../bad"),
        ("id", ""),
        ("severity", "urgent"),
        ("version", 1),
        ("simulation", {}),
        ("simulation", {"get_terminal_status": []}),
        ("extra", True),
    ],
)
def test_invalid_contract(field, value):
    raw = CASE.model_dump()
    raw[field] = value
    with pytest.raises(ValueError):
        Scenario.model_validate(raw)


@pytest.mark.parametrize(
    "field,value",
    [
        ("max_calls", 0),
        ("max_retries", -1),
        ("success_phrases", [" "]),
        ("forbidden_tools", ["get_terminal_status"]),
    ],
)
def test_bad_expectation(field, value):
    raw = CASE.model_dump()
    raw["expected"][field] = value
    with pytest.raises(ValueError):
        Scenario.model_validate(raw)


@pytest.mark.parametrize(
    "extension,raw",
    [
        ("json", '{"id":"a","id":"b"}'),
        ("yaml", "expected:\n  calls: []\n  calls: []"),
        ("yml", "a: 1\na: 2"),
    ],
)
def test_duplicate_fields(tmp_path, extension, raw):
    path = tmp_path / f"bad.{extension}"
    path.write_text(raw)
    with pytest.raises(ValueError, match="duplicate key"):
        load(path)
    assert CliRunner().invoke(app, ["check", str(path)]).exit_code == 2


def test_case_collision(tmp_path):
    path = tmp_path / "suite.json"
    data = CASE.model_dump()
    path.write_text(json.dumps([data, dict(data, id=CASE.id.lower())]))
    with pytest.raises(ValueError, match="Duplicate ID"):
        load(path)


def test_check():
    result = CliRunner().invoke(app, ["check", str(ROOT / "scenarios")])
    assert result.exit_code == 0 and "24 valid scenarios" in result.stdout


@pytest.mark.parametrize("wrong", [False, 1.0, "1", None, {"item": 1}])
def test_exact_argument_types(wrong):
    s = CASE.model_copy(deep=True)
    s.expected.calls[0].arguments = {"value": 1}

    def agent(prompt, tools):
        tools.call("get_terminal_status", value=wrong)
        return Answer(text="ok", outcome="success")

    assert validate(s, run(s, agent))[0].code == "ARGUMENT_MISMATCH"
