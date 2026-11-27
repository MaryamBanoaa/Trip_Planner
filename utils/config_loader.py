import copy
from functools import lru_cache
from pathlib import Path

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "config.yaml"


@lru_cache(maxsize=4)
def _read(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_config(config_path: str | Path | None = None) -> dict:
    """Load the YAML config. The path is resolved from the repo root, not the CWD."""
    return copy.deepcopy(_read(str(config_path or DEFAULT_CONFIG_PATH)))
