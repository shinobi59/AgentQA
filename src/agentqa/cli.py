import importlib
from pathlib import Path

import typer
from rich.console import Console

from . import Trace, load, run, validate
from .adapters import catalog, ollama_agent, openai_agent
from .loader import read_json
from .models import Answer, Call, Record
from .reports import Case, Report, compare, levels
from .runner import Agent, Executor

app = typer.Typer(no_args_is_help=True)
console = Console(markup=False, highlight=False)


class Script(Record):
    calls: list[Call]
    answer: Answer

    def execute(self, prompt: str, executor: Executor) -> Answer:
        for c in self.calls:
            executor.call(c.tool, **c.arguments)
        return self.answer


def resolve(spec: str) -> Agent:
    module, sep, name = spec.partition(":")
    if not sep:
        raise ValueError("Use module:function")
    fn = getattr(importlib.import_module(module), name)
    if not callable(fn):
        raise ValueError("Agent is not callable")

    def invoke(prompt: str, executor: Executor) -> Answer:
        return Answer.model_validate(fn(prompt, executor))

    return invoke


def suite(
    path: Path,
    agent: str | None = None,
    demo: Path | None = None,
    save: Path | None = None,
    replay: Path | None = None,
    report_dir: Path | None = None,
    fail_on: str = "low",
    min_pass_rate: float = 0,
    tools: Path | None = None,
) -> None:
    rows: list[Case] = []
    try:
        cases = load(path)
        if fail_on not in levels or not 0 <= min_pass_rate <= 100:
            raise ValueError(
                "Use low, medium, high, critical or never and a rate from 0 to 100"
            )
        fn = None
        if tools:
            provider, _, model = (agent or "").partition(":")
            if provider not in ("openai", "ollama") or not model:
                raise ValueError(
                    "Use --agent openai:MODEL or ollama:MODEL with --tools"
                )
            definitions = catalog.validate_python(read_json(tools))
            if not definitions or len({d.name for d in definitions}) != len(
                definitions
            ):
                raise ValueError("Provide unique tool definitions")
            fn = (openai_agent if provider == "openai" else ollama_agent)(
                model, definitions
            )
        elif agent:
            fn = resolve(agent)
        if save:
            save.mkdir(parents=True, exist_ok=True)
        for s in cases:
            filename = s.id + ".json"
            if replay:
                trace = Trace.model_validate(read_json(replay / filename))
            else:
                current = fn
                if demo:
                    current = Script.model_validate(read_json(demo / filename)).execute
                if current is None:
                    raise ValueError("Provide --agent or --demo")
                try:
                    trace = run(s, current)
                except Exception as exc:
                    console.print(f"Agent error in {s.id}: {type(exc).__name__}")
                    raise typer.Exit(3) from exc
            issues = validate(s, trace)
            if save:
                (save / filename).write_text(
                    trace.model_dump_json(indent=2), encoding="utf-8"
                )
            row = Case.capture(s, trace, issues)
            rows.append(row)
            console.print(
                f"{'FAIL' if issues else 'PASS'} {s.id} [{s.severity}] {row.name}"
            )
            for item in row.issues:
                console.print(f"  {item.code}: {item.detail}")
        report = Report(version="1", cases=rows)
        if report_dir:
            report.write(report_dir)
    except (OSError, ValueError, ImportError, AttributeError) as exc:
        console.print(f"Configuration error: {exc}")
        raise typer.Exit(2) from exc
    failed = report.failed
    console.print(f"{len(cases) - failed} passed, {failed} failed")
    if report.blocked(fail_on, min_pass_rate):
        raise typer.Exit(1)


@app.command("run")
def execute(
    path: Path,
    agent: str | None = None,
    demo: Path | None = None,
    save_traces: Path | None = None,
    report_dir: Path | None = None,
    fail_on: str = "low",
    min_pass_rate: float = 0,
    tools: Path | None = None,
) -> None:
    """Execute a Python agent or scripted demo."""
    if bool(agent) == bool(demo):
        raise typer.BadParameter("Choose exactly one of --agent and --demo")
    suite(
        path,
        agent,
        demo,
        save_traces,
        report_dir=report_dir,
        fail_on=fail_on,
        min_pass_rate=min_pass_rate,
        tools=tools,
    )


@app.command()
def replay(
    path: Path,
    traces: Path,
    report_dir: Path | None = None,
    fail_on: str = "low",
    min_pass_rate: float = 0,
) -> None:
    """Validate recorded events without running an agent."""
    suite(
        path,
        replay=traces,
        report_dir=report_dir,
        fail_on=fail_on,
        min_pass_rate=min_pass_rate,
    )


@app.command("compare")
def diff(baseline: Path, current: Path) -> None:
    """Compare two report.json files by scenario ID and violation code."""
    try:
        for line in compare(
            Report.model_validate(read_json(baseline)),
            Report.model_validate(read_json(current)),
        ):
            console.print(line)
    except (OSError, ValueError) as exc:
        console.print(f"Invalid report: {exc}")
        raise typer.Exit(2) from exc


@app.command()
def check(path: Path) -> None:
    """Check all scenario files without invoking an agent."""
    try:
        cases = load(path)
    except (ValueError, OSError) as exc:
        console.print(f"Invalid scenarios: {exc}")
        raise typer.Exit(2) from exc
    console.print(f"{len(cases)} valid scenarios")


@app.command()
def dashboard(reports: list[Path], out: Path = Path("reports/dashboard")) -> None:
    """Compare report.json files. Parent folder names identify runs."""
    from .dashboard import dashboard as write_dashboard

    try:
        runs: dict[str, Report] = {}
        for path in reports:
            label = (
                path.resolve().parent.name if path.name == "report.json" else path.stem
            )
            if label in runs:
                raise ValueError("Use distinct folder names for reports")
            runs[label] = Report.model_validate(read_json(path))
        write_dashboard(runs, out)
        console.print(str(out / "dashboard.html"))
    except (ValueError, OSError) as exc:
        console.print(f"Dashboard error: {exc}")
        raise typer.Exit(2) from exc


@app.command()
def stability(reports: list[Path]) -> None:
    """Summarize repeated report.json files as JSON on stdout."""
    import json

    from .analytics import analyze

    try:
        batch = {
            f"{i} {p.parent.name}": Report.model_validate(read_json(p))
            for i, p in enumerate(reports, 1)
        }
        typer.echo(json.dumps(analyze(batch), indent=2))
    except (ValueError, OSError) as exc:
        typer.echo(f"Invalid report: {exc}", err=True)
        raise typer.Exit(2) from exc
