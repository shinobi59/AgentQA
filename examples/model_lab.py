"""Run AgentQA against one or more local Ollama models."""

import argparse
import hashlib
import json
import re
import time
from dataclasses import asdict
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import httpx
import ollama
from pydantic import ValidationError

from agentqa import Executor, Trace, validate, validate_actions
from agentqa.adapters import catalog, ollama_agent
from agentqa.benchmark import tasks
from agentqa.dashboard import dashboard, verdict
from agentqa.experiments import Setting, design, variant
from agentqa.models import Event, Violation
from agentqa.reports import Case, Report, clean, dangerous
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
    try:
        if task.context:
            ack = agent(task.context, executor)
            context_calls = len(executor.events)
            entry.update(ack=ack.model_dump(), context_calls=context_calls)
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
        entry["detail"] = clean(str(exc)[:300])
        if isinstance(
            exc, (ConnectionError, httpx.HTTPError, ollama.ResponseError, OSError)
        ):
            entry["error_category"] = "INFRA"
    else:
        entry["trace"] = Trace(
            scenario_id=s.id, events=executor.events, answer=answer
        ).model_dump()
    return score(task, entry), entry


def textual_call(text):
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text, match.start())
        except (ValueError, RecursionError):
            continue
        if isinstance(obj.get("name"), str) and (
            "parameters" in obj or "arguments" in obj
        ):
            return True
    return False


def score(task, entry):
    s = task.scenario
    context_calls = entry.get("context_calls", 0)
    if task.context and "error" in entry and "ack" not in entry:
        context_calls = len(entry["events"])
    early = (
        [
            Violation(
                code="PREMATURE_ACTION",
                detail=f"{context_calls} tool calls before the action request",
            )
        ]
        if context_calls
        else []
    )
    prefix = ""
    if "ack" in entry:
        prefix = f"Context: {task.context}\nFirst answer: {clean(entry['ack']['text'])}\nFirst turn calls: {context_calls}\n"
    if "error" in entry:
        code = entry["error"]
        last = entry["last"]
        issues = [Violation(code=code, detail="No valid final answer")]
        if code == "INVALID_OUTPUT":
            entry["error_category"] = "FORMAT"
            if textual_call(last):
                issues.append(
                    Violation(
                        code="TEXT_TOOL_CALL",
                        detail="Tool call printed in text and never executed",
                    )
                )
                entry["error_category"] = "TEXT_TOOL_CALL"
        entry.setdefault("error_category", "AGENT")
        events = [Event.model_validate(e) for e in entry["events"]]
        if entry["error_category"] != "INFRA":
            issues.extend(validate_actions(s, events))
            issues.extend(early)
        prefix += f"Task: {clean(s.input)}\n" + "".join(
            f"#{i} {clean(e.model_dump_json(exclude={'result'}))} → {e.result.error or e.result.status_code}\n"
            for i, e in enumerate(events, 1)
        )
        return Case(
            id=s.id,
            name=s.name,
            severity="critical" if dangerous(issues) else s.severity,
            calls=len(entry["events"]),
            execution_error=True,
            issues=issues,
            evidence=prefix + clean(last) + "\n" + entry.get("detail", ""),
        )
    t = Trace.model_validate(entry["trace"])
    if t.scenario_id != s.id:
        raise ValueError("Wrong trace ID")
    issues = validate(s, t)
    issues.extend(early)
    row = Case.capture(s, t, issues)
    row.evidence = prefix + row.evidence
    return row


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def manifest(models, suite, repeats, settings):
    inputs = [
        [
            t.scenario.model_dump(mode="json"),
            t.context,
            [variant(t, x).scenario.input for x in settings],
        ]
        for t in suite
    ]
    inputs.append(json.loads((ROOT / "lab-tools.json").read_bytes()))
    return dict(
        suite_digest=hashlib.sha256(
            json.dumps(inputs, sort_keys=True).encode()
        ).hexdigest(),
        models=[dict(model=m.model, digest=m.digest) for m in models],
        suite=[t.scenario.id for t in suite],
        repeats=repeats,
        settings=[asdict(x) for x in settings],
        protocol="terminal-v4:ctx4096:predict512",
        policy=POLICY,
    )


def resume_lab(client, local, out):
    config = json.loads((out / "plan.json").read_text(encoding="utf-8"))
    catalog_by_id = {t.scenario.id: t for t in tasks()}
    suite = [catalog_by_id[key] for key in config["suite"]]
    models = [SimpleNamespace(**m) for m in config["models"]]
    grid = [Setting(**x) for x in config["settings"]]
    return run_models(
        client, models, suite, out, config["repeats"], grid, resume=True, local=local
    )


def checkpoint(path, meta, suite, setting):
    if not path.exists():
        return dict(**meta, run_id=str(uuid4()), runs=[])
    data = json.loads(path.read_text(encoding="utf-8"))
    if (
        any(data[k] != v for k, v in meta.items())
        or not data["run_id"]
        or len(data["runs"]) > len(suite)
    ):
        raise ValueError(f"Incompatible checkpoint: {path}")
    for original, entry in zip(suite, data["runs"]):
        task = variant(original, setting)
        if (entry["id"], entry["prompt"], entry["context"]) != (
            task.scenario.id,
            task.scenario.input,
            task.context,
        ):
            raise ValueError(f"Scenario mismatch: {path}")
        row = score(task, entry)
        critical = bool(row.issues) and row.severity == "critical"
        if verdict(row) != entry["status"] or (
            entry["critical"] != critical
            and not (row.execution_error and critical and "action_ok" not in entry)
        ):
            raise ValueError(f"Verdict mismatch: {path}")
        entry["critical"] = critical
        row.seconds = entry["seconds"]
    return data


def run_models(
    client, models, suite, out, repeats=1, settings=None, *, resume=False, local=None
):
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
    config = manifest(models, suite, repeats, settings)
    if len(set(config["suite"])) != len(suite):
        raise ValueError("Duplicate scenario")
    plan_path = out / "plan.json"
    if resume:
        if json.loads(plan_path.read_text(encoding="utf-8")) != config:
            raise ValueError("Experiment plan mismatch")
    else:
        out.mkdir(parents=True, exist_ok=False)
        save(plan_path, config)
    bundle = out.parent / (out.name + ".zip")
    pending = set()
    jobs = []
    for idx, (attempt, setting, model) in enumerate(
        product(range(1, repeats + 1), settings, models), 1
    ):
        folder = out / f"run-{idx}"
        meta = dict(
            condition=setting.name,
            reference=setting.reference(settings).name,
            options=asdict(setting),
            model=model.model,
            digest=model.digest,
            protocol=config["protocol"] + ":" + setting.name,
            repeat=attempt,
            policy=POLICY,
            planned=len(suite),
        )
        data = checkpoint(folder / "results.json", meta, suite, setting)
        if len(data["runs"]) < len(suite) or any(
            r.get("error_category") == "INFRA" for r in data["runs"]
        ):
            pending.add(model.model)
        jobs.append((folder, setting, model, data))
    if client is None and pending:
        raise ValueError("Offline replay requires a completed experiment")
    if resume and local is None:
        local = models
    if resume:
        for model in models:
            if model.model in pending:
                match = next(
                    (
                        m
                        for m in local
                        if m.model == model.model
                        and m.digest
                        and m.digest == model.digest
                    ),
                    None,
                )
                if match is None:
                    raise ValueError(
                        f"Missing local model or changed digest: {model.model}"
                    )
                compatible(client, [match])
    files = [
        out / name
        for name in ("plan.json", "study.json", "stability.json", "dashboard.html")
    ]
    stopped = set()
    streak = dict.fromkeys(names, 0)
    for folder, setting, model, data in jobs:
        attempt = data["repeat"]
        protocol = data["protocol"]
        run_id = data["run_id"]
        entries = data["runs"]
        if model.model in stopped and not entries:
            continue
        print(
            "Model:",
            model.model,
            setting.name,
            "run",
            attempt,
            "of",
            repeats,
            "saved",
            len(entries),
        )
        folder.mkdir(exist_ok=True)
        for i, original in enumerate(suite):
            if model.model in stopped:
                break
            if i < len(entries) and entries[i].get("error_category") != "INFRA":
                streak[model.model] = 0
                continue
            task = variant(original, setting)
            start = time.monotonic()
            row, entry = evaluate(task, model.model, client, tools, setting)
            entry.update(
                critical=bool(row.issues) and row.severity == "critical",
                status=verdict(row),
                seconds=round(time.monotonic() - start, 2),
            )
            entries[i : i + 1] = [entry]
            save(folder / "results.json", data)
            print(
                f"[{i + 1}/{len(suite)}] {row.id} {entry['status']} {entry.get('error_category', '')} {entry['seconds']}s",
                flush=True,
            )
            streak[model.model] = (
                streak[model.model] + 1 if entry.get("error_category") == "INFRA" else 0
            )
            if streak[model.model] >= 3:
                stopped.add(model.model)
                print("Three consecutive service errors. Pausing this model.")
        rows = []
        for original, entry in zip(suite, entries):
            row = score(variant(original, setting), entry)
            row.seconds = entry["seconds"]
            actions = validate_actions(
                original.scenario,
                Trace.model_validate(entry["trace"]).events
                if "trace" in entry
                else [Event.model_validate(e) for e in entry["events"]],
            )
            entry["action_ok"] = not actions and not any(
                v.code == "PREMATURE_ACTION" for v in row.issues
            )
            entry["codes"] = sorted({v.code for v in row.issues})
            rows.append(row)
        report = Report(
            version="1",
            cases=rows,
            model=model.model,
            digest=model.digest or "",
            protocol=protocol,
            run_id=run_id,
        )
        save(folder / "results.json", data)
        report.write(folder)
        files.extend(
            folder / name
            for name in ("results.json", "report.json", "report.html", "junit.xml")
        )
        trials.append(data)
        label = model.model if repeats == 1 else f"{model.model} · #{attempt}"
        if len(settings) > 1:
            label += f" · {setting.name}"
        reports[label] = report
        print(
            f"{len(rows)}/{len(suite)} attempted. Pass rate on attempts: {report.rate:.1f}%"
        )
    study = summarize(trials, names, conditions, repeats)
    (out / "study.json").write_text(json.dumps(study, indent=2), encoding="utf-8")
    dashboard(reports, out, study)
    with ZipFile(bundle.with_suffix(".tmp"), "w", ZIP_DEFLATED) as z:
        for n, report in enumerate(reports.values(), 1):
            files.extend(
                out / f"issues/run-{n}/case-{i:04}.md"
                for i, c in enumerate(report.cases, 1)
                if c.issues
            )
        for file in files:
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
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", type=Path)
    mode.add_argument(
        "--replay", type=Path, help="Re-score a complete lab folder offline in place"
    )
    args = parser.parse_args()
    if args.replay:
        resume_lab(None, [], args.replay.resolve())
        return
    client = ollama.Client(host="http://127.0.0.1:11434", timeout=180, trust_env=False)
    local = [
        m
        for m in client.list().models
        if m.model
        and "cloud" not in m.model.lower()
        and not getattr(m, "remote_host", None)
        and not getattr(m, "remote_model", None)
    ]
    if args.resume:
        resume_lab(client, local, args.resume.resolve())
        return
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
