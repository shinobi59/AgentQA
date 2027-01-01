from collections import Counter
from collections.abc import Callable

from pydantic import JsonValue

from .models import Answer, Event, Result, Scenario, Trace


class Executor:
    """Return scripted outcomes, repeating the last reply for each tool."""

    def __init__(self, scenario: Scenario):
        self._responses = scenario.simulation
        self._indices: Counter[str] = Counter()
        self._events: list[Event] = []

    @property
    def events(self) -> list[Event]:
        """Return an isolated snapshot of recorded calls."""
        return [event.model_copy(deep=True) for event in self._events]

    def call(self, tool: str, /, **arguments: JsonValue) -> Result:
        if len(self._events) >= 1000:
            raise RuntimeError("Demo safety limit reached")
        replies = self._responses.get(tool)
        reply = (
            replies[min(self._indices[tool], len(replies) - 1)]
            if replies
            else Result(status_code=404)
        )
        self._indices[tool] += 1
        self._events.append(
            Event(tool=tool, arguments=arguments, result=reply).model_copy(deep=True)
        )
        return reply.model_copy(deep=True)


Agent = Callable[[str, Executor], Answer]


def run(scenario: Scenario, agent: Agent) -> Trace:
    executor = Executor(scenario)
    answer = agent(scenario.input, executor)
    return Trace(scenario_id=scenario.id, events=executor.events, answer=answer)
