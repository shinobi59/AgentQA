import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agentqa.cli import app
from agentqa.reports import Report, clean

ROOT = Path(__file__).resolve().parents[1]


def demo(path, *options):
    return CliRunner().invoke(
        app, ["run", str(ROOT / path), "--demo", str(ROOT / "demo"), *options]
    )


@pytest.mark.parametrize(
    ("level", "rate", "code"),
    [
        ("critical", 0, 1),
        ("never", 45, 0),
        ("never", 46, 1),
        ("low", 0, 1),
        ("bad", 0, 2),
        ("never", 101, 2),
    ],
)
def test_thresholds(level, rate, code):
    assert (
        demo("scenarios", "--fail-on", level, "--min-pass-rate", str(rate)).exit_code
        == code
    )


def test_output(tmp_path):
    assert (
        demo(
            "scenarios",
            "--report-dir",
            str(tmp_path),
            "--save-traces",
            str(tmp_path / "raw"),
        ).exit_code
        == 1
    )
    xml = ET.parse(tmp_path / "junit.xml")
    assert len(xml.findall("testcase")) == 24
    assert len(xml.findall("testcase/failure")) == 13
    baseline = tmp_path / "report.json"
    assert Report.model_validate_json(baseline.read_bytes()).failed == 13
    f = tmp_path / "raw/QA-003.json"
    f.write_text(
        f.read_text(encoding="utf-8").replace("T-71", "T-17"), encoding="utf-8"
    )
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "replay",
            str(ROOT / "scenarios"),
            str(tmp_path / "raw"),
            "--report-dir",
            str(tmp_path / "new"),
            "--fail-on",
            "never",
        ],
    )
    assert result.exit_code == 0
    current = tmp_path / "new/report.json"
    for first, last, label in [
        (baseline, current, "FIXED"),
        (current, baseline, "REGRESSION"),
    ]:
        result = runner.invoke(app, ["compare", str(first), str(last)])
        assert f"{label} QA-003 ARGUMENT_MISMATCH" in result.stdout


@pytest.mark.parametrize(
    "value",
    [
        "api_key: abc",
        "Authorization: Bearer abc",
        "{'password': 'abc'}",
        '{"token":"abc"}',
    ],
)
def test_clean(value):
    assert "abc" not in clean(value)


def test_escape(tmp_path):
    data = (
        (ROOT / "scenarios/QA-001.yaml")
        .read_text()
        .replace("Correct terminal", "<script>alert(1)</script>")
    )
    path = tmp_path / "test.yaml"
    path.write_text(data)
    assert demo(path, "--report-dir", str(tmp_path)).exit_code == 0
    assert "<script>" not in (tmp_path / "report.html").read_text(encoding="utf-8")


@pytest.mark.parametrize("spec", ["invalid:x", "ollama:", "ollama:model"])
def test_config(tmp_path, spec):
    tools = tmp_path / "tools.json"
    tools.write_text("[]")
    assert (
        CliRunner()
        .invoke(
            app,
            ["run", str(ROOT / "scenarios"), "--tools", str(tools), "--agent", spec],
        )
        .exit_code
        == 2
    )
    assert CliRunner().invoke(app, ["compare", "absent", "absent"]).exit_code == 2


@pytest.mark.parametrize("provider", ["openai", "ollama"])
def test_cli_model(monkeypatch, provider):
    from agentqa import Answer

    def factory(model, definitions):
        assert model == "model:v1"

        def run(prompt, executor):
            executor.call(definitions[0].name, terminal_id="T-17")
            return Answer(text="ok", outcome="success")

        return run

    monkeypatch.setattr("agentqa.cli." + provider + "_agent", factory)
    result = CliRunner().invoke(
        app,
        [
            "run",
            str(ROOT / "scenarios/QA-003.yaml"),
            "--tools",
            str(ROOT / "examples/tools.json"),
            "--agent",
            provider + ":model:v1",
        ],
    )
    assert result.exit_code == 0


def test_threshold_noncritical():
    result = demo("scenarios/QA-002.yaml", "--fail-on", "critical")
    assert result.exit_code == 0 and "FAIL" in result.stdout
