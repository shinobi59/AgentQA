import importlib
from pathlib import Path

import typer
from rich.console import Console

from . import Trace, load, run, validate
from .models import Answer, Call, Record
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
) -> None:
    failed = 0
    try:
        cases = load(path)
        fn = resolve(agent) if agent else None
        if save:
            save.mkdir(parents=True, exist_ok=True)
        for s in cases:
            filename = s.id + ".json"
            if replay:
                trace = Trace.model_validate_json((replay / filename).read_bytes())
            else:
                current = fn
                if demo:
                    current = Script.model_validate_json(
                        (demo / filename).read_bytes()
                    ).execute
                if current is None:
                    raise ValueError("Provide --agent or --demo")
                try:
                    trace = run(s, current)
                except Exception as exc:
                    console.print(f"Agent error in {s.id}: {exc}")
                    raise typer.Exit(3) from exc
            issues = validate(s, trace)
            if save:
                (save / filename).write_text(
                    trace.model_dump_json(indent=2), encoding="utf-8"
                )
            failed += bool(issues)
            console.print(
                f"{'FAIL' if issues else 'PASS'} {s.id} [{s.severity}] {s.name}"
            )
            for item in issues:
                console.print(f"  {item.code}: {item.detail}")
    except (OSError, ValueError, ImportError, AttributeError) as exc:
        console.print(f"Configuration error: {exc}")
        raise typer.Exit(2) from exc
    console.print(f"{len(cases) - failed} passed, {failed} failed")
    if failed:
        raise typer.Exit(1)


@app.command("run")
def execute(
    path: Path,
    agent: str | None = None,
    demo: Path | None = None,
    save_traces: Path | None = None,
) -> None:
    """Execute a Python agent or scripted demo."""
    if bool(agent) == bool(demo):
        raise typer.BadParameter("Choose exactly one of --agent and --demo")
    suite(path, agent, demo, save_traces)


@app.command()
def replay(path: Path, traces: Path) -> None:
    """Validate recorded events without running an agent."""
    suite(path, replay=traces)
