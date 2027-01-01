import json
from pathlib import Path

import yaml

from .models import Scenario


def load(path: Path) -> list[Scenario]:
    files = sorted(path.iterdir()) if path.is_dir() else [path]
    scenarios: dict[str, Scenario] = {}
    for file in files:
        if file.suffix.lower() not in {".yaml", ".yml", ".json"}:
            continue
        parse = json.loads if file.suffix.lower() == ".json" else yaml.safe_load
        try:
            raw = parse(file.read_text(encoding="utf-8"))
            for item in raw if isinstance(raw, list) else [raw]:
                s = Scenario.model_validate(item)
                if s.id in scenarios:
                    raise ValueError(f"Duplicate ID {s.id}")
                scenarios[s.id] = s
        except (ValueError, yaml.YAMLError) as exc:
            raise ValueError(f"{file}: {exc}") from exc
    if not scenarios:
        raise ValueError("No scenarios found")
    return list(scenarios.values())
