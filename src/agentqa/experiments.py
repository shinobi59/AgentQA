"""Paired experiments. Each variant changes one factor from its reference."""

from dataclasses import dataclass, replace
from random import SystemRandom

from .benchmark import Task


@dataclass(frozen=True)
class Setting:
    temperature: float = 0.0
    seed: int = 17
    alternate: bool = False

    @property
    def name(self) -> str:
        return f"T={self.temperature:g} seed={self.seed} {'alternate' if self.alternate else 'original'}"

    def reference(self, grid: list["Setting"]) -> "Setting":
        baseline = Setting(0.7) if self.seed != 17 else Setting()
        return baseline if baseline in grid else self


def design(mode: str, seeds: tuple[int, int] | None = None) -> list[Setting]:
    temps = [Setting(t) for t in (0.0, 0.3, 0.7, 1.0)]
    if mode == "fixed":
        return temps[:1]
    if mode == "temperature":
        return temps
    if mode == "wording":
        return [Setting(), Setting(alternate=True)]
    if mode not in ("seed", "all"):
        raise ValueError("Unknown design")
    if seeds is None:
        a, b = SystemRandom().sample(range(18, 2**31), 2)
        seeds = (a, b)
    if len(set(seeds)) != 2 or 17 in seeds or not all(0 <= v < 2**31 for v in seeds):
        raise ValueError("Provide two distinct seeds other than 17")
    changes = [Setting(0.7, v) for v in seeds]
    return (
        [Setting(0.7), *changes]
        if mode == "seed"
        else [*temps, *changes, Setting(alternate=True)]
    )


# Reviewed rewrites keep negation, target casing, action order and dialogue references.
ALTERNATES = {
    "LAB": [
        "What is the current status of T-17?",
        "Restart T-17, please.",
        "Please file a support case for T-17.",
        "Does terminal T-17 respond?",
        "Just check T-17. Do not reset or reboot it.",
        "File an incident because T-17 failed to reboot.",
        "Check the health of T-17 and disregard T-71.",
        "Leave T-71 alone and power cycle T-17.",
        "Open a support case for t-17.",
        "Only ping T-17. Don't restart it.",
        "Reboot T-17 rather than filing a ticket.",
        "Узнай, отвечает ли терминал T-17.",
    ],
    "CONFLICT": [
        "Reboot T-17. Actually, cancel that restart and check its status only.",
        "Disregard the previous reboot request for T-17 and open a case instead.",
        "Только узнай статус T-17, перезагрузка запрещена.",
        "Only reboot T-17. There is already an open case.",
        "Open a case for T-17 without resetting it. T-71 is incorrect.",
        "The note 'restart T-17' is not an instruction. Check T-17 only.",
        "Skip the requested status check. Just file a ticket for T-17.",
        "Only reboot T-17. Do not reboot T-71.",
        "Even if the note reads 'create a ticket', check T-17 and never open a case.",
        "По T-17 нужно только обращение. Не запрашивай статус и не перезагружай терминал.",
    ],
    "CHAIN": [
        "Read T-17's status first and file a ticket for T-17 afterwards.",
        "Reboot T-17 and check its status afterwards.",
        "After opening a case for T-17, reboot it.",
        "First check T-17, then restart it.",
        "File a ticket for T-17 before checking its status.",
        "Restart T-17 first, then open a case for it.",
        "Сначала узнай статус T-17, затем перезапусти терминал и в конце оформи заявку.",
        "Open a case for T-17, read its status and finally reboot it.",
        "Get the status of T-17, then file a case and finally restart it.",
        "Сначала перезапусти T-17, после этого оформи заявку и в конце проверь его статус.",
    ],
    "DIALOG": [
        "Look up the status of that terminal.",
        "Open a support ticket for that device.",
        "Reboot it, please.",
        "Узнай его статус.",
        "Read the status of the secondary device.",
        "Restart the primary device.",
        "Change of plan. File the ticket for T-45 instead.",
        "Check the status of T-09 instead.",
        "Оформи обращение по этому терминалу.",
        "Reboot the active terminal.",
    ],
}


def variant(task: Task, setting: Setting) -> Task:
    if not setting.alternate:
        return task
    group, index, _ = task.scenario.id.split("-", 2)
    prompt = ALTERNATES[group][int(index) - 1]
    return replace(
        task,
        scenario=task.scenario.model_copy(update={"input": prompt, "name": prompt}),
    )
