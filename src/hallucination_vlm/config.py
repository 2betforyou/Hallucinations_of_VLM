from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Load YAML and resolve all project-relative paths deterministically."""
    path = Path(path).resolve()
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    root = Path(config["project_root"]).resolve()
    config["project_root"] = str(root)
    config["model"]["cache_dir"] = str(root / config["model"]["cache_dir"])
    return config

