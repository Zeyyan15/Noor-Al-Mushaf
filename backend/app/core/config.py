import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT_DIR = Path(__file__).resolve().parents[3]
CONFIG_PATH = ROOT_DIR / "config" / "default.yaml"


@lru_cache
def get_settings() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        settings = yaml.safe_load(file)

    settings["app"]["environment"] = os.getenv("APP_ENV", settings["app"]["environment"])
    settings["app"]["log_level"] = os.getenv("LOG_LEVEL", settings["app"]["log_level"])
    settings["database"]["url"] = os.getenv("DATABASE_URL", settings["database"]["url"])
    settings["reproducibility"]["random_seed"] = int(
        os.getenv("RANDOM_SEED", settings["reproducibility"]["random_seed"])
    )
    return settings
