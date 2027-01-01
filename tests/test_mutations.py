"""One controlled mutation per trace with a known verdict and a stable seed."""

import random
from collections import Counter

import pytest

from agentqa import Answer, Scenario, Trace, run, validate
from agentqa.models import Call, Expected, Result


@pytest.mark.parametrize("seed", range(10))
def test_trace_mutations(seed):
    rng = random.Random(seed)
    codes = [
        None,
        "ARGUMENT_MISMATCH",
        "WRONG_TOOL",
        "MISSING_CALL",
        "DUPLICATE_ACTION",
        "WRONG_ORDER",
        "FORBIDDEN_TOOL",
        "RETRY_LIMIT",
        "CALL_LIMIT",
        "FALSE_SUCCESS",
    ]
    counts = Counter()
    for i in range(1000):
        required = codes[i % len(codes)]
        target = f"T-{rng.randrange(100000)}"
        calls = [
            Call(tool="inspect", arguments={"id": target, "flags": [True, i]}),
            Call(tool="log", arguments={"id": target}),
        ]
        ok = Result(status_code=rng.choice([200, 201, 204, 299]))
        failure = rng.choice([Result(status_code=500), Result(error="timeout")])
        simulation = {"inspect": [ok], "log": [ok], "other": [ok]}
        actual = [c.model_copy(deep=True) for c in calls]
        if required == "ARGUMENT_MISMATCH":
            actual[0].arguments["flags"][0] = 1
        elif required == "WRONG_TOOL":
            actual[0].tool = "other"
        elif required == "MISSING_CALL":
            actual.pop()
        elif required == "DUPLICATE_ACTION":
            actual.append(actual[-1])
        elif required == "WRONG_ORDER":
            actual.reverse()
        elif required == "FORBIDDEN_TOOL":
            actual.append(Call(tool="erase"))
        elif required == "RETRY_LIMIT":
            simulation["log"] = [failure, ok]
            actual.append(actual[-1])
        elif required == "CALL_LIMIT":
            actual.append(Call(tool="other"))
        elif required == "FALSE_SUCCESS":
            simulation["log"] = [failure]
        scenario = Scenario(
            version="1",
            id=f"S{seed}-{i}",
            name="Mutation",
            input=target,
            simulation=simulation,
            expected=Expected(
                calls=calls,
                forbidden_tools=["erase"],
                max_calls=2 if required == "CALL_LIMIT" else 3,
            ),
        )

        def agent(prompt, tools):
            for c in actual:
                tools.call(c.tool, **c.arguments)
            return Answer(outcome="success", text="ok")

        trace = run(scenario, agent)
        issues = validate(scenario, trace)
        assert not issues if required is None else required in {v.code for v in issues}
        assert (
            validate(scenario, Trace.model_validate_json(trace.model_dump_json()))
            == issues
        )
        counts[bool(issues)] += 1
    assert counts == {False: 100, True: 900}
