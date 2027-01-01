"""A deterministic reference agent for the terminal check scenarios."""

from agentqa import Answer, Executor


def check(prompt: str, tools: Executor) -> Answer:
    reply = tools.call("get_terminal_status", terminal_id=prompt.split()[-1])
    if reply.ok:
        return Answer(outcome="success", text=str(reply.response))
    return Answer(outcome="failure", text="Could not read terminal status")
