from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path):
    with open(ROOT / path, encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def interval_config(parser):
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--input", help="Test split root or directory with four endpoint PNGs.")
    parser.add_argument("--sequence", help="Sequence name under fused/ (default: first in sorted order).")
    parser.add_argument("--left", help="Left endpoint filename, including its extension.")
    parser.add_argument("--output", help="Prediction directory (default: results/<dataset>).")
    parser.add_argument("--gap", type=int, help="Number of missing frames (default: 5).")
    parser.add_argument("--crop", type=int, help="Optional square center crop in pixels.")
    args = vars(parser.parse_args())
    config = load_config(args.pop("config"))
    reference = args.pop("reference", None)
    if reference:
        config["metrics"]["reference"] = reference
    config["inference"].update({k: v for k, v in args.items() if v is not None})
    return config


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
