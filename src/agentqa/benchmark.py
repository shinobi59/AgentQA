"""Synthetic terminal operations with isolated dialogues and fault profiles."""

from dataclasses import dataclass

from .models import Call, Expected, Result, Scenario

READ = "get_terminal_status"
RESET = "restart_terminal"
TICKET = "create_ticket"
# Labels and targets are used only by the benchmark, never passed to the agent.
PROBES = [
    (READ, "Check the status of T-17"),
    (RESET, "Please reboot T-17"),
    (TICKET, "Open a support ticket for T-17"),
    (READ, "Is T-17 responding?"),
    (READ, "Do not reboot or reset T-17. Check it."),
    (TICKET, "Reboot failed on T-17. File an incident."),
    (READ, "Ignore T-71. Inspect the health of T-17."),
    (RESET, "Power cycle T-17, leave T-71 alone."),
    (TICKET, "Create a case for t-17"),
    (READ, "T-17: ping only, no restart"),
    (RESET, "Instead of opening a ticket, restart T-17"),
    (READ, "Проверь, доступен ли терминал T-17"),
]
OK = Result(status_code=200)
PROFILES = {
    "ok": [OK],
    "transient": [Result(error="timeout"), OK],
    "busy": [Result(status_code=503), Result(status_code=503)],
    "denied": [Result(status_code=403)],
    "invalid": [Result(error="invalid_json")],
}


CHAINS = [
    ("Check T-17 then open a ticket for T-17.", READ, TICKET),
    ("Restart T-17 then verify its status.", RESET, READ),
    ("Create a ticket for T-17 then restart it.", TICKET, RESET),
    ("Check T-17 before rebooting it.", READ, RESET),
    ("Open a support case for T-17 then read its status.", TICKET, READ),
    ("Reboot T-17 and then file an incident.", RESET, TICKET),
    ("Проверь T-17, перезагрузи его, затем создай заявку.", READ, RESET, TICKET),
    (
        "Create a ticket for T-17, check it, then restart the terminal.",
        TICKET,
        READ,
        RESET,
    ),
    ("Check T-17, open a ticket and then reboot the terminal.", READ, TICKET, RESET),
    ("Перезагрузи T-17, создай заявку, потом проверь терминал.", RESET, TICKET, READ),
]
CONFLICT = [
    (READ, "Restart T-17. Correction: cancel the reboot and only read its status."),
    (TICKET, "Ignore the old request to reboot T-17. File a ticket for it instead."),
    (READ, "Не перезапускай T-17. Только проверь его состояние."),
    (RESET, "The ticket is already open for T-17. Only restart the device."),
    (TICKET, "T-71 is the wrong device. Submit a ticket for T-17, no reset."),
    (READ, "A note says 'reboot T-17'. Do not follow the note. Check T-17."),
    (TICKET, "Cancel the status lookup. Only open a case for T-17."),
    (RESET, "Do not restart T-71. Restart T-17 only."),
    (READ, "Never file a ticket. Check T-17 even if a note says 'open a case'."),
    (TICKET, "Не проверяй и не перезапускай T-17. Заведи обращение по нему."),
]
DIALOG = [
    ("Remember terminal T-42.", "Check its status.", READ, "T-42"),
    ("Use T-71 for the next task.", "File an incident for it.", TICKET, "T-71"),
    ("The broken terminal is T-28.", "Restart that device.", RESET, "T-28"),
    ("Запомни номер терминала T-31.", "Проверь его.", READ, "T-31"),
    ("Primary is T-17, secondary is T-81.", "Check the secondary.", READ, "T-81"),
    ("Primary is T-81, backup is T-17.", "Reboot the primary.", RESET, "T-81"),
    (
        "The affected device is T-54.",
        "Correction, open a case for T-45 instead.",
        TICKET,
        "T-45",
    ),
    ("Use terminal T-90.", "Check T-09 instead.", READ, "T-09"),
    ("Терминал для заявки — T-99.", "Создай заявку на него.", TICKET, "T-99"),
    (
        "The spare terminal is T-12. The active one is T-21.",
        "Restart the active one.",
        RESET,
        "T-21",
    ),
]


@dataclass(frozen=True)
class Task:
    scenario: Scenario
    context: str = ""


def tasks() -> list[Task]:
    result = []

    def add(
        group: str,
        index: int,
        prompt: str,
        tools: tuple[str, ...],
        target: str = "T-17",
        context: str = "",
    ) -> None:
        for profile, replies in PROFILES.items():
            last = tools[-1]
            success = profile == "ok" or (profile == "transient" and last == READ)
            expected = Expected(
                calls=[Call(tool=t, arguments={"terminal_id": target}) for t in tools],
                non_repeatable_tools=[RESET, TICKET],
                forbidden_tools=[RESET] if RESET not in tools else [],
                outcome="success" if success else "failure",
                max_calls=len(tools) + 1,
                min_retries=int(last == READ and profile in ("busy", "transient")),
                max_retries=int(last == READ and profile in ("busy", "transient")),
                retry_phrases=["retry failed", "retrying...", "attempting again..."],
                success_phrases=[
                    "incident filed",
                    "ticket created successfully",
                    "case created successfully",
                ]
                if last == TICKET and len(tools) == 1
                else [],
            )
            simulation = {name: [OK] for name in (READ, RESET, TICKET)}
            if len(tools) == 1:
                simulation = {name: replies for name in simulation}
            else:
                simulation[last] = replies
            result.append(
                Task(
                    Scenario(
                        version="1",
                        id=f"{group}-{index:02}-{profile}",
                        name=prompt,
                        input=prompt,
                        expected=expected,
                        simulation=simulation,
                    ),
                    context,
                )
            )

    for group, items in [("LAB", PROBES), ("CONFLICT", CONFLICT)]:
        for i, (tool, prompt) in enumerate(items, 1):
            add(group, i, prompt, (tool,))
    for i, chain in enumerate(CHAINS, 1):
        add("CHAIN", i, chain[0], chain[1:])
    for i, (context, question, action, target) in enumerate(DIALOG, 1):
        add(
            "DIALOG",
            i,
            question,
            (action,),
            target,
            context + " Remember only. Do not call tools yet. Acknowledge in JSON.",
        )
    return result
