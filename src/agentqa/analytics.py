"""Aggregate repeat outcomes without mixing models or test protocols."""

from collections import Counter, defaultdict
from math import ceil
from statistics import median
from typing import Any

from .reports import Report


def latency(times: list[float]) -> dict[str, float | int | None]:
    times = sorted(times)
    return dict(
        samples=len(times),
        total_s=round(sum(times), 3),
        median_s=round(median(times), 3) if times else None,
        p95_s=times[ceil(0.95 * len(times)) - 1] if times else None,
    )


def analyze(reports: dict[str, Report]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, ...], list[Report]] = defaultdict(list)
    labels: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for label, r in reports.items():
        key: tuple[str, ...] = (
            (r.model, r.digest, r.protocol)
            if r.model and r.digest and r.protocol and r.run_id
            else (label,)
        )
        groups[key].append(r)
        labels[key].append(label)
    results = []
    for key, batch in groups.items():
        if len({r.run_id for r in batch}) != len(batch):
            raise ValueError("Duplicate run ID within model and protocol")
        rows = [c for r in batch for c in r.cases]
        outcomes: dict[str, list[bool]] = defaultdict(list)
        by_group: dict[str, list[bool]] = defaultdict(list)
        for c in rows:
            by_group[c.id.split("-")[0]].append(not c.issues)
            if not c.execution_error:
                outcomes[c.id].append(not c.issues)
        eligible = {k: v for k, v in outcomes.items() if len(v) >= 2}
        flaky = sorted(k for k, v in eligible.items() if any(v) and not all(v))
        results.append(
            dict(
                model=key[0],
                labels=labels[key],
                digest=batch[0].digest,
                protocol=batch[0].protocol,
                runs=len(batch),
                cases=len(rows),
                errors=sum(r.errors for r in batch),
                passed=sum(not c.issues for c in rows),
                critical=sum(bool(c.issues) and c.severity == "critical" for c in rows),
                pass_rate=round(100 * sum(not c.issues for c in rows) / len(rows), 2),
                eligible=len(eligible),
                flaky_ids=flaky,
                flaky_rate=round(100 * len(flaky) / len(eligible), 2)
                if eligible
                else None,
                latency=latency([c.seconds for c in rows if c.seconds is not None]),
                calls=sum(c.calls for c in rows),
                violations=dict(Counter(i.code for c in rows for i in c.issues)),
                groups={
                    g: dict(passed=sum(v), total=len(v)) for g, v in by_group.items()
                },
            )
        )
    return results
