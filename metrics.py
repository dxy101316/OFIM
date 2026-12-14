import argparse
import csv
import math

import torch

from ofim import ROOT, device, load_config
from ofim.data import interval_paths, read_image
from ofim.metrics import evaluate, motion_mask


def measure(config):
    settings, params = config["inference"], config["metrics"]
    endpoints, targets = interval_paths(settings)
    folder = ROOT / settings["output"]
    reference = ROOT / (params["reference"] or (settings["input"] if targets else "datasets/reference"))
    crop = settings["crop"]
    dev = device()

    def read(path, mode="L", size=crop, normalize=False):
        frame = torch.from_numpy(read_image(path, size, mode))
        if normalize:
            frame = frame.float() / 255
        frame = frame.to(dev)
        if frame.ndim == 2:
            return frame[None, None]
        return frame.permute(2, 0, 1)[None]

    left, right = [read(path, normalize=True) for path in endpoints[:2]]
    mask = motion_mask(left, right, params["motion_quantile"])
    files = sorted(folder.glob("*.png"))
    if not files or [f.name for f in files] != [f"{i:04d}.png" for i in range(1, len(files) + 1)]:
        raise ValueError(f"Expected consecutive predictions starting at {folder}/0001.png")
    if targets is None:
        targets = [path.name for path in files]
    if len(targets) != len(files):
        raise ValueError("Prediction count does not match K. Use the same gap as for inference.")
    rows = []
    for path, target in zip(files, targets):
        result = evaluate(read(path, size=None), read(reference / "fused" / target, normalize=True),
                          read(reference / "infrared" / target),
                          read(reference / "visible" / target, "RGB"), mask, params["psnr_epsilon"])
        rows.append({key: values[0] for key, values in result.items()})
    average = {k: math.fsum(row[k] for row in rows) / len(rows) for k in rows[0]}
    with (folder / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["frame", *average])
        writer.writeheader()
        for path, row in zip(files, rows):
            writer.writerow(dict(frame=path.name, **row))
        writer.writerow(dict(frame="mean", **average))
    print(" ".join(f"{k}={value:.6f}" for k, value in average.items()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate interpolated luminance frames.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--input")
    parser.add_argument("--sequence")
    parser.add_argument("--left")
    parser.add_argument("--gap", type=int)
    parser.add_argument("--output")
    parser.add_argument("--reference", help="Reference root containing fused/, infrared/ and visible/. "
                        "Defaults to the test split or datasets/reference in endpoint mode.")
    parser.add_argument("--crop", type=int)
    args = vars(parser.parse_args())
    config = load_config(args.pop("config"))
    reference = args.pop("reference")
    if reference:
        config["metrics"]["reference"] = reference
    config["inference"].update({k: v for k, v in args.items() if v is not None})
    measure(config)
