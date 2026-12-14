from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path):
    with open(ROOT / path, encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
