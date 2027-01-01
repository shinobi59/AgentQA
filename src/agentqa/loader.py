import json
from pathlib import Path
from typing import Any

import yaml

from .models import Scenario


def unique(pairs: list[tuple[str, Any]]) -> dict[Any, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if not isinstance(key, str) or key in result:
            raise ValueError(f"Invalid or duplicate key: {key}")
        result[key] = value
    return result


class ScenarioLoader(yaml.SafeLoader):
    def construct_mapping(
        self, node: yaml.MappingNode, deep: bool = False
    ) -> dict[Any, Any]:
        return unique(self.construct_pairs(node, deep=deep))


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
    except RecursionError as exc:
        raise ValueError(f"{path}: excessive nesting") from exc


def load(path: Path) -> list[Scenario]:
    files = sorted(path.iterdir()) if path.is_dir() else [path]
    scenarios: dict[str, Scenario] = {}
    for file in files:
        if file.suffix.lower() not in {".yaml", ".yml", ".json"}:
            continue

        try:
            raw = (
                read_json(file)
                if file.suffix.lower() == ".json"
                else yaml.load(file.read_text(encoding="utf-8"), Loader=ScenarioLoader)
            )
            for item in raw if isinstance(raw, list) else [raw]:
                s = Scenario.model_validate(item)
                if s.id.casefold() in scenarios:
                    raise ValueError(f"Duplicate ID {s.id}")
                scenarios[s.id.casefold()] = s
        except (ValueError, yaml.YAMLError, RecursionError) as exc:
            raise ValueError(f"{file}: {exc}") from exc
    if not scenarios:
        raise ValueError("No scenarios found")
    return list(scenarios.values())
