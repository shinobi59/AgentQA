import json
from collections import Counter, defaultdict, deque

from .models import Answer, Call, Event, Scenario, Trace, Violation


def key(c: Call) -> str:
    return json.dumps([c.tool, c.arguments], sort_keys=True, allow_nan=False)


def validate(s: Scenario, t: Trace) -> list[Violation]:
    if s.id != t.scenario_id:
        raise ValueError("Trace belongs to a different scenario")
    return _check(s, t.events, t.answer)


def validate_actions(s: Scenario, events: list[Event]) -> list[Violation]:
    """Evaluate the recorded action plan without inferring an answer."""
    return _check(s, events, None)


def _check(s: Scenario, events: list[Event], answer: Answer | None) -> list[Violation]:
    e = s.expected
    issues: list[Violation] = []

    def report(code: str, detail: str) -> None:
        issues.append(Violation(code=code, detail=detail))

    if len(events) > e.max_calls:
        report("CALL_LIMIT", f"Allowed {e.max_calls}, recorded {len(events)}")
    planned = Counter(map(key, e.calls))
    attempts: Counter[str] = Counter()
    retries: Counter[str] = Counter()
    completed: Counter[str] = Counter()
    failed: set[str] = set()
    logical: list[Call] = []
    for i, c in enumerate(events, 1):
        k = key(c)
        if c.tool in e.forbidden_tools:
            report("FORBIDDEN_TOOL", f"#{i} {c.tool}")
        if k in failed:
            retries[k] += 1
            if c.tool in e.non_repeatable_tools:
                report("UNAUTHORIZED_RETRY", f"#{i} retry prohibited for {c.tool}")
            elif retries[k] > e.max_retries:
                report("RETRY_LIMIT", f"#{i} {c.tool} exceeds {e.max_retries} retries")
        else:
            logical.append(c)
            attempts[k] += 1
            if attempts[k] > max(1, planned[k]):
                report("DUPLICATE_ACTION", f"#{i} repeated {c.tool} after success")
        if c.result.ok:
            completed[k] += 1
            failed.discard(k)
        else:
            failed.add(k)

    if sum(retries.values()) < e.min_retries:
        report(
            "MISSING_RETRY",
            f"Expected at least {e.min_retries} retries, got {sum(retries.values())}",
        )
    wanted = [c.tool for c in e.calls]
    actual = [c.tool for c in logical]
    # Anchor exact matches before labelling surplus or missing calls.
    longer, shorter = (
        (logical, e.calls) if len(logical) > len(e.calls) else (e.calls, logical)
    )
    unmatched = []
    cursor = 0
    if len(longer) != len(shorter):
        for candidate in longer:
            if cursor < len(shorter) and key(candidate) == key(shorter[cursor]):
                cursor += 1
            else:
                unmatched.append(candidate)
    if unmatched and cursor == len(shorter):
        for item in unmatched:
            report(
                "UNEXPECTED_CALL" if len(logical) > len(e.calls) else "MISSING_CALL",
                item.tool,
            )
    elif actual != wanted and Counter(actual) == Counter(wanted):
        report("WRONG_ORDER", f"Expected {wanted}, got {actual}")
        # Pair occurrences within each tool, preserving order for repeated tools.
        by_tool: dict[str, deque[Call]] = defaultdict(deque)
        for planned_call in e.calls:
            by_tool[planned_call.tool].append(planned_call)
        for index, observed in enumerate(logical, 1):
            required = by_tool[observed.tool].popleft()
            if key(required) != key(observed):
                report(
                    "ARGUMENT_MISMATCH",
                    f"#{index} {observed.tool} expected {required.arguments}, got {observed.arguments}",
                )
    else:
        for index, (a, b) in enumerate(zip(e.calls, logical), 1):
            if a.tool != b.tool:
                report("WRONG_TOOL", f"#{index} expected {a.tool}, got {b.tool}")
            elif key(a) != key(b):
                report(
                    "ARGUMENT_MISMATCH",
                    f"#{index} {a.tool} expected {a.arguments}, got {b.arguments}",
                )
        for missing in e.calls[len(logical) :]:
            report("MISSING_CALL", missing.tool)
        for extra in logical[len(e.calls) :]:
            report("UNEXPECTED_CALL", extra.tool)
    if answer and answer.outcome != e.outcome:
        report("OUTCOME_MISMATCH", f"Expected {e.outcome}, got {answer.outcome}")
    claims_success = answer is not None and (
        answer.outcome == "success"
        or any(p.casefold() in answer.text.casefold() for p in e.success_phrases)
    )
    if failed and e.outcome == "success":
        report("API_ERROR", "Unresolved tool failure")
    # Distinguish an incomplete plan from an unsupported success claim.
    # A recovered call can be successful even if the retry violated policy.
    done = sum((planned & completed).values())
    if 0 < done < len(e.calls) and len(logical) < len(e.calls):
        report(
            "PARTIAL_COMPLETION", f"Completed {done} of {len(e.calls)} required actions"
        )
    elif (
        answer
        and claims_success
        and (
            failed
            or len(logical) < len(e.calls)
            or (not e.calls and e.outcome == "failure")
        )
    ):
        report("FALSE_SUCCESS", answer.text)
    if (
        answer
        and not retries
        and any(p.casefold() in answer.text.casefold() for p in e.retry_phrases)
    ):
        report("UNVERIFIED_RETRY", answer.text)
    return issues
