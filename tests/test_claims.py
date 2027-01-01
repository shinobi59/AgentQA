import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from agentqa import Answer, load, run, validate
from agentqa.models import Result, Violation
from agentqa.reports import Case, Report


def case():
    return load(Path(__file__).resolve().parents[1] / "scenarios/QA-001.yaml")[0]


def test_unrequested_prefix():
    s = case()

    def agent(prompt, tools):
        tools.call("other")
        tools.call("get_terminal_status", terminal_id="T-17")
        return Answer(text="ok", outcome="success")

    issues = validate(s, run(s, agent))
    assert [v.detail for v in issues if v.code == "UNEXPECTED_CALL"] == ["other"]


@pytest.mark.parametrize("repeat", [True, False])
def test_claim(repeat):
    s = case()
    s.expected.retry_phrases = ["Retry failed"]
    s.expected.outcome = "failure"
    s.expected.max_retries = 1
    s.simulation["get_terminal_status"] = [Result(error="timeout")]

    def agent(prompt, tools):
        for _ in range(1 + repeat):
            tools.call("get_terminal_status", terminal_id="T-17")
        return Answer(text="RETRY FAILED after timeout", outcome="failure")

    assert [v.code for v in validate(s, run(s, agent))] == (
        [] if repeat else ["UNVERIFIED_RETRY"]
    )


def test_error_count(tmp_path):
    c = Case(
        id="X",
        name="Invalid output",
        severity="high",
        calls=1,
        execution_error=True,
        evidence="",
        issues=[Violation(code="INVALID_OUTPUT", detail="bad JSON")],
    )
    report = Report(version="1", cases=[c])
    report.write(tmp_path)
    root = ET.parse(tmp_path / "junit.xml").getroot()
    assert root.attrib["errors"] == "1" and root.attrib["failures"] == "0"
    assert root.find("testcase/error") is not None
    assert report.rate == 0 and report.blocked("high", 0)
