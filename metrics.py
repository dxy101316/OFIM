import argparse
import csv
import math

import torch

from ofim import ROOT, device, interval_config
from ofim.data import interval_paths, modality_dir, prediction_paths, read_image
from ofim.metrics import evaluate, motion_mask


def measure(config):
    settings, params = config["inference"], config["metrics"]
    sources = config.get("sources", {})
    endpoints, targets = interval_paths(settings, sources)
    files = prediction_paths(settings, endpoints, targets)
    folder = files[0].parent
    reference = ROOT / (params["reference"] or (settings["input"] if targets else "datasets/reference"))
    ref_sources = {} if params["reference"] or targets is None else sources
    infrared = modality_dir(reference, "infrared", ref_sources)
    visible = modality_dir(reference, "visible", ref_sources)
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
    if (settings["output"] or targets is None) and sorted(folder.glob("*.png")) != files:
        raise ValueError(f"Expected {len(files)} predictions starting at {folder}/0001.png")
    if targets is None:
        targets = [path.name for path in files]
    rows = []
    for path, target in zip(files, targets):
        result = evaluate(read(path, size=None), read(reference / "fused" / target, normalize=True),
                          read(infrared / target),
                          read(visible / target, "RGB"), mask, params["psnr_epsilon"])
        rows.append({key: values[0] for key, values in result.items()})
    return files, rows


def save_metrics(files, rows):
    average = {k: math.fsum(row[k] for row in rows) / len(rows) for k in rows[0]}
    name = "metrics.csv" if files[0].name == "0001.png" else f"{files[0].stem}_metrics.csv"
    with files[0].with_name(name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["frame", *average])
        writer.writeheader()
        for path, row in zip(files, rows):
            writer.writerow(dict(frame=path.name, **row))
        writer.writerow(dict(frame="mean", **average))
    print(" ".join(f"{k}={value:.6f}" for k, value in average.items()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate interpolated luminance frames.")
    parser.add_argument("--reference", help="Reference root containing fused/, infrared/ and visible/. "
                        "Defaults to the test split or datasets/reference in endpoint mode.")
    save_metrics(*measure(interval_config(parser)))
