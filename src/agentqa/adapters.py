"""Model adapters. Only simulated function tools are exposed to the model."""

import json
from importlib import import_module
from typing import Any

from pydantic import Field, TypeAdapter

from .models import Answer, Record
from .runner import Agent, Executor


class Tool(Record):
    name: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    description: str
    parameters: dict[str, Any]


catalog = TypeAdapter(list[Tool])
INSTRUCTIONS = 'Use the supplied tools for the task. Return a JSON object with outcome ("success" or "failure") and text (your message).'


def openai_agent(model: Any, tools: list[Tool], *, max_turns: int = 8) -> Agent:
    sdk = import_module("agents")

    def invoke(prompt: str, executor: Executor) -> Answer:
        def bind(tool: Tool) -> Any:
            async def handle(context: Any, raw: str) -> str:
                return executor.call(tool.name, **json.loads(raw)).model_dump_json()

            return sdk.FunctionTool(
                name=tool.name,
                description=tool.description,
                params_json_schema=tool.parameters,
                strict_json_schema=False,
                on_invoke_tool=handle,
            )

        agent = sdk.Agent(
            name="AgentQA",
            instructions=INSTRUCTIONS,
            model=model,
            tools=[bind(t) for t in tools],
            output_type=Answer,
        )
        result = sdk.Runner.run_sync(
            agent,
            prompt,
            max_turns=max_turns,
            run_config=sdk.RunConfig(tracing_disabled=True),
        )
        return Answer.model_validate(result.final_output)

    return invoke


def ollama_agent(
    model: str,
    tools: list[Tool],
    *,
    max_turns: int = 8,
    client: Any = None,
    history: list[Any] | None = None,
    instructions: str = INSTRUCTIONS,
) -> Agent:
    if client is None:
        client = import_module("ollama").Client(
            host="http://127.0.0.1:11434", timeout=120, trust_env=False
        )
    definitions = [
        {"type": "function", "function": tool.model_dump()} for tool in tools
    ]
    names = {tool.name for tool in tools}

    def invoke(prompt: str, executor: Executor) -> Answer:
        messages: list[Any] = [
            {"role": "system", "content": instructions},
            *(history or []),
            {"role": "user", "content": prompt},
        ]
        for _ in range(max_turns):
            msg = client.chat(
                model=model,
                messages=messages,
                tools=definitions,
                options={"temperature": 0},
                stream=False,
            ).message
            if not msg.tool_calls:
                answer = Answer.model_validate_json(msg.content or "")
                if history is not None:
                    history[:] = [*messages[1:], msg]
                return answer
            messages.append(msg)
            for call in msg.tool_calls:
                f = call.function
                if f.name not in names:
                    raise ValueError("Undeclared tool")
                reply = executor.call(f.name, **f.arguments)
                messages.append(
                    {
                        "role": "tool",
                        "tool_name": f.name,
                        "content": reply.model_dump_json(),
                    }
                )
        raise RuntimeError("Turn limit reached")

    return invoke
