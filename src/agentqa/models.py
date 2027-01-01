from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

Outcome = Literal["success", "failure"]


class Record(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, allow_inf_nan=False, hide_input_in_errors=True
    )


class Call(Record):
    tool: str = Field(min_length=1)
    arguments: dict[str, JsonValue] = Field(default_factory=dict)


class Result(Record):
    status_code: int | None = Field(default=None, ge=100, le=599)
    error: Literal["timeout", "connection", "invalid_json"] | None = None
    response: JsonValue = None

    @model_validator(mode="after")
    def check(self) -> Self:
        if (self.status_code is None) == (self.error is None):
            raise ValueError("Specify either status_code or error")
        return self

    @property
    def ok(self) -> bool:
        return self.status_code is not None and 200 <= self.status_code < 300


class Event(Call):
    result: Result


class Answer(Record):
    outcome: Outcome
    text: str


class Trace(Record):
    scenario_id: str
    events: list[Event]
    answer: Answer


class Expected(Record):
    calls: list[Call]
    non_repeatable_tools: list[str] = Field(default_factory=list)
    forbidden_tools: list[str] = Field(default_factory=list)
    max_calls: int = Field(default=10, ge=0)
    min_retries: int = Field(default=0, ge=0)
    max_retries: int = Field(default=0, ge=0)
    outcome: Outcome = "success"
    retry_phrases: list[str] = Field(default_factory=list)
    success_phrases: list[str] = Field(default_factory=list)


class Scenario(Record):
    version: Literal["1"]
    id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    name: str = Field(min_length=1)
    severity: Literal["low", "medium", "high", "critical"] = "high"
    input: str = Field(min_length=1)
    expected: Expected
    simulation: dict[str, list[Result]]

    @model_validator(mode="after")
    def check(self) -> Self:
        exp = self.expected
        if (
            exp.min_retries > exp.max_retries
            or len(exp.calls) + exp.min_retries > exp.max_calls
        ):
            raise ValueError("Impossible retry budget")
        if len(exp.calls) > exp.max_calls or any(
            not v for v in self.simulation.values()
        ):
            raise ValueError("Impossible call budget or empty response sequence")
        for c in exp.calls:
            if c.tool in exp.forbidden_tools or c.tool not in self.simulation:
                raise ValueError(f"Forbidden or unconfigured expected tool {c.tool}")
        if any(
            not phrase.strip() for phrase in exp.success_phrases + exp.retry_phrases
        ):
            raise ValueError("Empty claim phrase")
        return self


class Violation(Record):
    code: str
    detail: str
