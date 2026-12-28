from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
SETTINGS_PATH = ROOT / "src" / "configs" / "settings.yaml"


def load_settings() -> dict:
    with SETTINGS_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)
