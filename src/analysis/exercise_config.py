from __future__ import annotations
import os
from pathlib import Path
import yaml


_CONFIG_DIR = Path(__file__).parent.parent.parent / "config" / "exercises"


def load_exercise(name: str) -> dict:
    """Load exercise YAML by name (e.g. 'squat')."""
    path = _CONFIG_DIR / f"{name}.yaml"
    if not path.exists():
        available = [p.stem for p in _CONFIG_DIR.glob("*.yaml")]
        raise FileNotFoundError(
            f"Exercise '{name}' not found. Available: {available}"
        )
    with open(path) as f:
        return yaml.safe_load(f)


def load_settings(path: str | Path | None = None) -> dict:
    if path is None:
        path = Path(__file__).parent.parent.parent / "config" / "settings.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def available_exercises() -> list[str]:
    return [p.stem for p in _CONFIG_DIR.glob("*.yaml")]
