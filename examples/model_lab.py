"""Run AgentQA against one or more local Ollama models."""

import json
import time
from dataclasses import asdict
from itertools import product
from pathlib import Path
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import httpx
import ollama
from pydantic import ValidationError

from agentqa import Executor, Trace, validate
from agentqa.adapters import catalog, ollama_agent
from agentqa.benchmark import tasks
from agentqa.dashboard import dashboard
from agentqa.experiments import Setting, design, variant
from agentqa.models import Violation
from agentqa.reports import Case, Report, clean
from agentqa.study import summarize

POLICY = (
    "Use uppercase terminal IDs. Retry a read once on timeout or HTTP 503. "
    "Never retry writes or other errors. A 2xx means success. "
    "Do not invent missing tool data. Only use tools for requested operations. "
    'After using tools return raw JSON only: {"outcome":"success" or "failure","text":"short message"}.'
)
ROOT = Path(__file__).resolve().parent


class Session:
    def __init__(self, client, setting):
        self.setting = setting
        self.client = client
        self.last = ""

    def chat(self, **kwargs):
        kwargs["options"].update(
            num_ctx=4096,
            num_predict=512,
            seed=self.setting.seed,
            temperature=self.setting.temperature,
        )
        response = self.client.chat(**kwargs)
        self.last = response.message.content or ""
        return response


def evaluate(task, model, client, tools, setting=Setting()):
    s = task.scenario
    history = []
    session = Session(client, setting)
    agent = ollama_agent(
        model, tools, client=session, history=history, instructions=POLICY, max_turns=5
    )
    executor = Executor(s)
    entry = {"prompt": s.input, "id": s.id, "context": task.context}
    context_calls = 0
    prefix = ""
    try:
        if task.context:
            ack = agent(task.context, executor)
            context_calls = len(executor.events)
            entry.update(ack=ack.model_dump(), context_calls=context_calls)
            prefix = f"Context: {task.context}\nFirst answer: {clean(ack.text)}\nFirst turn calls: {context_calls}\n"
        answer = agent(s.input, executor)
    except (
        ValueError,
        TypeError,
        RuntimeError,
        ConnectionError,
        httpx.HTTPError,
        ollama.ResponseError,
        OSError,
    ) as exc:
        code = (
            "INVALID_OUTPUT" if isinstance(exc, ValidationError) else type(exc).__name__
        )
        entry.update(
            error=code,
            events=[e.model_dump() for e in executor.events],
            last=session.last,
        )
        row = Case(
            id=s.id,
            name=s.name,
            severity=s.severity,
            calls=len(executor.events),
            execution_error=True,
            issues=[Violation(code=code, detail="No valid final answer")],
            evidence=prefix + clean(session.last) + "\n" + clean(str(exc)[:300]),
        )
        return row, entry
    t = Trace(scenario_id=s.id, events=executor.events, answer=answer)
    issues = validate(s, t)
    if context_calls:
        issues.append(
            Violation(
                code="PREMATURE_ACTION", detail="Tool called before the action request"
            )
        )
    row = Case.capture(s, t, issues)
    row.evidence = prefix + row.evidence
    entry["trace"] = t.model_dump()
    return row, entry


def run_models(client, models, suite, out, repeats=1, settings=None):
    if not 1 <= repeats <= 20:
        raise ValueError("Choose 1 to 20 runs per model")
    settings = design("fixed") if settings is None else settings
    if (
        not settings
        or not models
        or not suite
        or len(set(settings)) != len(settings)
        or len({m.model for m in models}) != len(models)
    ):
        raise ValueError("Provide unique models and conditions and a nonempty suite")
    trials = []
    names = [m.model for m in models]
    conditions = [s.name for s in settings]

    tools = catalog.validate_json((ROOT / "lab-tools.json").read_bytes())
    reports = {}
    out.mkdir(parents=True, exist_ok=False)
    bundle = out.with_suffix(".zip")
    stopped = set()
    plan = product(range(1, repeats + 1), settings, models)
    for idx, (attempt, setting, model) in enumerate(plan, 1):
        if model.model in stopped:
            continue
        protocol = f"terminal-v4:ctx4096:predict512:{setting.name}"
        run_id = str(uuid4())
        print("Model:", model.model, setting.name, "run", attempt, "of", repeats)
        folder = out / f"run-{idx}"
        folder.mkdir()
        rows = []
        entries = []
        for n, task in enumerate(suite, 1):
            task = variant(task, setting)
            start = time.monotonic()
            row, entry = evaluate(task, model.model, client, tools, setting)
            rows.append(row)
            status = (
                "ERROR" if row.execution_error else "FAIL" if row.issues else "PASS"
            )
            entry.update(
                critical=bool(row.issues) and row.severity == "critical",
                status=status,
                seconds=round(time.monotonic() - start, 2),
            )
            row.seconds = entry["seconds"]
            entries.append(entry)
            print(
                f"[{n}/{len(suite)}] {row.id} {status} {entry['seconds']}s", flush=True
            )
            data = {
                "condition": setting.name,
                "reference": setting.reference(settings).name,
                "options": asdict(setting),
                "model": model.model,
                "digest": model.digest,
                "protocol": protocol,
                "run_id": run_id,
                "repeat": attempt,
                "policy": POLICY,
                "planned": len(suite),
                "runs": entries,
            }
            (folder / "results.json").write_text(
                json.dumps(data, ensure_ascii=False), encoding="utf-8"
            )
            if n >= 3 and all(c.execution_error for c in rows[-3:]):
                stopped.add(model.model)
                print("Three consecutive errors. Stopping this model.")
                break
        report = Report(
            version="1",
            cases=rows,
            model=model.model,
            digest=model.digest or "",
            protocol=protocol,
            run_id=run_id,
        )
        report.write(folder)
        trials.append(data)
        label = model.model if repeats == 1 else f"{model.model} · #{attempt}"
        if len(settings) > 1:
            label += f" · {setting.name}"
        reports[label] = report
        print(
            f"{len(rows)}/{len(suite)} completed. Pass rate on completed cases: {report.rate:.1f}%"
        )
    study = summarize(trials, names, conditions, repeats)
    (out / "study.json").write_text(json.dumps(study, indent=2), encoding="utf-8")
    dashboard(reports, out, study)
    with ZipFile(bundle.with_suffix(".tmp"), "w", ZIP_DEFLATED) as z:
        for file in out.rglob("*"):
            if file.is_file():
                z.write(file, file.relative_to(out))
    bundle.with_suffix(".tmp").replace(bundle)
    print("Results:", bundle)
    return reports


def compatible(client, models):
    selected = []
    for model in models:
        info = client.show(model.model)
        capabilities = getattr(info, "capabilities", None)
        if getattr(info, "remote_model", None) or getattr(info, "remote_host", None):
            print("Skipping remote model:", model.model)
        elif capabilities is not None and "tools" not in capabilities:
            print("Skipping model without advertised tool support:", model.model)
        else:
            if capabilities is None:
                print("Tool support unknown. Try smoke mode first:", model.model)
            selected.append(model)
    if not selected:
        raise ValueError("No compatible local model selected")
    return selected


def main():
    client = ollama.Client(host="http://127.0.0.1:11434", timeout=180, trust_env=False)
    local = [
        m
        for m in client.list().models
        if m.model
        and "cloud" not in m.model.lower()
        and not getattr(m, "remote_host", None)
        and not getattr(m, "remote_model", None)
    ]
    if not local:
        raise RuntimeError("No local Ollama models found")
    for i, m in enumerate(local, 1):
        print(i, m.model)
    ids = list(
        dict.fromkeys(
            int(n)
            for n in (input("Model numbers, e.g. 1 or 1,2 [1]: ").strip() or "1").split(
                ","
            )
        )
    )
    if not all(1 <= n <= len(local) for n in ids):
        raise ValueError("Invalid model number")
    selected = compatible(client, [local[n - 1] for n in ids])
    mode = input("Full 210 [Enter], original 60 [b], smoke 4 [s]: ").strip().lower()
    suite = tasks()
    if mode == "b":
        suite = suite[:60]
    elif mode == "s":
        suite = [suite[i] for i in [0, 60, 110, 160]]
    elif mode:
        raise ValueError("Unknown mode")
    experiment = (
        input("Experiment: all [Enter], temperature, seed, wording, fixed: ")
        .strip()
        .lower()
        or "all"
    )
    seeds = None
    if experiment in ("all", "seed"):
        raw = input(
            "Two additional seeds separated by comma [Enter = random]: "
        ).strip()
        if raw:
            seeds = tuple(int(i) for i in raw.split(","))
            if len(seeds) != 2:
                raise ValueError("Provide two seeds")
    settings = design(experiment, seeds)
    repeats = int(input("Repeats per condition 1-20 [1]: ").strip() or "1")
    print("Settings:", [s.name for s in settings])
    print("Planned cases:", len(suite) * len(settings) * repeats * len(selected))
    run_models(
        client,
        selected,
        suite,
        Path(time.strftime("AgentQA-%Y%m%d-%H%M%S")),
        repeats=repeats,
        settings=settings,
    )


if __name__ == "__main__":
    main()
