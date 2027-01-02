import json
import re
from pathlib import Path
from types import SimpleNamespace as N

import pytest

from agentqa.benchmark import tasks
from agentqa.experiments import Setting, design, variant
from agentqa.study import summarize


@pytest.mark.parametrize(
    "mode,n",
    [("all", 7), ("wording", 2), ("temperature", 4), ("seed", 3), ("fixed", 1)],
)
def test_paired_grid(mode, n):
    grid = design(mode, (42, 99))
    assert len(set(grid)) == n
    for setting in grid:
        base = setting.reference(grid)
        assert base in grid
        assert (
            sum(a != b for a, b in zip(vars(setting).values(), vars(base).values()))
            <= 1
        )


@pytest.mark.parametrize("seeds", [(17, 2), (4, 4), (-1, 4), (1, 2**31)])
def test_invalid_seeds(seeds):
    with pytest.raises(ValueError):
        design("all", seeds)


def test_variants():
    for t in tasks():
        v = variant(t, Setting(alternate=True))
        assert v.scenario.input != t.scenario.input
        assert v.context == t.context
        assert v.scenario.expected == t.scenario.expected
        assert v.scenario.simulation == t.scenario.simulation
        assert sorted(re.findall(r"[Tt]-\d+", v.scenario.input)) == sorted(
            re.findall(r"[Tt]-\d+", t.scenario.input)
        )
    assert len(design("all")) == 7


def trial(name, condition, values):
    return dict(
        model=name,
        condition=condition,
        repeat=1,
        reference="a",
        planned=2,
        runs=[
            dict(
                id=str(i),
                critical=False,
                status=status,
                seconds=1.0,
                trace={"events": [dict(tool=tool, arguments={})]},
            )
            for i, (status, tool) in enumerate(values)
        ],
    )


def test_matching():
    runs = [
        trial("A", "a", [("PASS", "a"), ("PASS", "a")]),
        trial("A", "b", [("PASS", "b"), ("FAIL", "a")]),
        trial("B", "a", [("FAIL", "a")]),
        trial("B", "b", [("PASS", "a")]),
    ]
    result = summarize(runs, ["A", "B"], ["a", "b"], 1)
    assert not result["complete"]
    assert result["leaderboard"][0]["model"] == "A"
    assert result["leaderboard"][0]["matched"] == 4
    assert len(result["leaderboard"]) == 1
    assert result["progress"][1]["percent"] == 50
    assert summarize(runs[2:], ["B"], ["a", "b"], 1)["leaderboard"] == []
    assert result["comparisons"][0]["action_changes"] == ["0"]
    assert result["comparisons"][0]["lost"] == ["1"]
    assert result["comparisons"][1]["gained"] == ["0"]
    with pytest.raises(ValueError):
        summarize(runs + runs, ["A", "B"], ["a", "b"], 1)


def test_full_options(tmp_path, monkeypatch):
    pytest.importorskip("ollama")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from examples.model_lab import run_models

    seen = []

    class Client:
        def chat(self, **kwargs):
            options = kwargs["options"]
            seen.append(
                (
                    options["temperature"],
                    options["seed"],
                    kwargs["messages"][1]["content"],
                )
            )
            return N(
                message=N(content='{"outcome":"success","text":"ok"}', tool_calls=[])
            )

    grid = design("all", (42, 99))
    suite = tasks()[:1]
    out = tmp_path / "test"
    run_models(
        Client(),
        [N(model="A", digest="abc"), N(model="B", digest="def")],
        suite,
        out,
        settings=grid,
    )
    assert seen == [
        (s.temperature, s.seed, variant(suite[0], s).scenario.input)
        for s in grid
        for _ in range(2)
    ]
    study = json.loads((out / "study.json").read_text())
    assert study["complete"] and len(study["comparisons"]) == 12
    assert len(json.loads((out / "stability.json").read_text())) == 14


def test_same_settings_repeated():
    first = trial("A", "a", [("PASS", "a"), ("PASS", "a")])
    second = trial("A", "a", [("PASS", "b"), ("PASS", "a")])
    second["repeat"] = 2
    data = summarize([first, second], ["A"], ["a"], 2)
    assert data["comparisons"][0]["comparison"] == "repeat"
    assert data["comparisons"][0]["action_changes"] == ["0"]
    assert data["comparisons"][0]["verdict_changes"] == []


def test_capabilities(monkeypatch):
    pytest.importorskip("ollama")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from examples.model_lab import compatible

    info = dict(
        a=N(capabilities=["tools"]),
        b=N(capabilities=["vision"]),
        c=N(remote_model="remote"),
        d=N(),
    )
    client = N(show=info.get)
    models = [N(model=name) for name in info]
    assert compatible(client, models) == [models[0], models[3]]
    with pytest.raises(ValueError):
        compatible(client, models[1:3])


def test_seed_variation_excludes_errors_and_other_settings():
    from agentqa.study import seed_variation

    runs = []
    for seed, temp, status in [(17, 0.7, "PASS"), (42, 0.7, "FAIL"), (99, 0.0, "PASS")]:
        t = trial(
            "A", str(seed), [(status, "x"), ("ERROR" if seed == 17 else "PASS", "y")]
        )
        t["options"] = dict(seed=seed, temperature=temp, alternate=False)
        runs.append(t)
    (group,) = seed_variation(runs)
    assert group["eligible"] == 1 and group["changed"] == ["0"] and group["rate"] == 100
    assert seed_variation(runs[:1]) == []
