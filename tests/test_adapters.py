from pathlib import Path

import pytest

from agentqa import load, run, validate
from agentqa.adapters import catalog, ollama_agent, openai_agent

ROOT = Path(__file__).resolve().parents[1]
TOOLS = catalog.validate_json((ROOT / "examples/tools.json").read_bytes())
CASE = load(ROOT / "scenarios/QA-003.yaml")[0]
ANSWER = '{"outcome":"success","text":"T-17 online"}'


def test_openai_runner_offline():
    agents = pytest.importorskip("agents")
    from openai.types.responses import (
        ResponseFunctionToolCall,
        ResponseOutputMessage,
        ResponseOutputText,
    )

    class Model(agents.Model):
        count = 0

        async def get_response(self, *args, **kwargs):
            self.count += 1
            if self.count == 1:
                output = ResponseFunctionToolCall(
                    type="function_call",
                    name=TOOLS[0].name,
                    arguments='{"terminal_id":"T-71"}',
                    call_id="call_1",
                )
            else:
                output = ResponseOutputMessage(
                    id="m1",
                    role="assistant",
                    type="message",
                    status="completed",
                    content=[
                        ResponseOutputText(
                            type="output_text", text=ANSWER, annotations=[]
                        )
                    ],
                )
            return agents.ModelResponse(
                output=[output], usage=agents.Usage(), response_id=None
            )

        async def stream_response(self, *args, **kwargs):
            raise AssertionError

    trace = run(CASE, openai_agent(Model(), TOOLS))
    assert trace.events[0].arguments == {"terminal_id": "T-71"}
    assert validate(CASE, trace)[0].code == "ARGUMENT_MISMATCH"


@pytest.mark.parametrize("turns", [1, 2])
def test_ollama_transport(turns):
    ollama = pytest.importorskip("ollama")
    import json

    import httpx

    def respond(request):
        body = json.loads(request.content)
        assert body["tools"][0]["function"]["name"] == TOOLS[0].name
        if body["messages"][-1]["role"] == "tool":
            assert "online" in body["messages"][-1]["content"]
            msg = {"content": ANSWER}
        else:
            msg = {
                "tool_calls": [
                    {
                        "function": {
                            "name": TOOLS[0].name,
                            "arguments": {"terminal_id": "T-17"},
                        }
                    }
                ]
            }
        return httpx.Response(200, json={"message": {"role": "assistant", **msg}})

    agent = ollama_agent(
        "offline",
        TOOLS,
        client=ollama.Client(transport=httpx.MockTransport(respond)),
        max_turns=turns,
    )
    if turns == 1:
        with pytest.raises(RuntimeError, match="Turn limit"):
            run(CASE, agent)
    else:
        assert not validate(CASE, run(CASE, agent))
