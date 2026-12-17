import argparse
import math
import random

import numpy as np

from ofim import ROOT, load_config
from ofim.data import frame_names, modality_dir


def sequences_at(root, sources):
    fused = root / "fused"
    infrared = modality_dir(root, "infrared", sources)
    if not fused.is_dir() or not infrared.is_dir():
        raise FileNotFoundError(f"Expected {fused}/<sequence> and {infrared}/<sequence>")
    sequences = []
    for path in sorted(fused.iterdir()):
        if not path.is_dir():
            continue
        frames = frame_names(path)
        if not frames or frames != frame_names(infrared / path.name):
            raise ValueError(f"{path.name}: missing or mismatched fused and infrared frames")
        sequences.append((path.name, frames))
    if not sequences:
        raise ValueError(f"No training sequences in {root}")
    return sequences


def build_rows(sequences, cfg):
    parts = []
    for gap in sorted(cfg["gap_weights"]):
        if not isinstance(gap, int) or gap < 1:
            raise ValueError("Gaps must be positive integers")
        span = gap + 1
        for i, (_, frames) in enumerate(sequences):
            count = len(frames) - 3 * span
            if count <= 0:
                continue
            part = np.empty((count * gap, 5), dtype=np.int32)
            part[:, 0] = i
            part[:, 1] = np.repeat(np.arange(span, span + count), gap)
            part[:, 2] = part[:, 1] + span
            part[:, 3] = gap
            part[:, 4] = np.tile(np.arange(1, span), count)
            parts.append(part)
    if not parts:
        raise ValueError("No intervals. Each gap K requires at least 3*(K+1)+1 frames.")
    return np.concatenate(parts)


def training_order(rows, cfg):
    weights = cfg["gap_weights"]
    size = cfg["epoch_samples"]
    total = sum(weights.values())
    if size <= 0 or not weights or min(weights.values()) <= 0 or not math.isclose(total, 1):
        raise ValueError("Expected a positive epoch size and positive gap weights summing to 1")
    exact = {k: size * (v / total) for k, v in weights.items()}
    quotas = {k: math.floor(v) for k, v in exact.items()}
    priority = sorted(weights, key=lambda k: (exact[k] - quotas[k], weights[k], -k), reverse=True)
    for k in priority[:size - sum(quotas.values())]:
        quotas[k] += 1
    seed = (cfg["seed"] + 1) * 1_000_003
    count = cfg["steps"] * cfg["batch_size"]
    epochs = math.ceil(count / size)
    selected = np.empty((epochs, size), dtype=np.int64)
    offset = 0
    for k in sorted(weights):
        pool = np.flatnonzero(rows[:, 3] == k).tolist()
        if not pool:
            raise ValueError(f"K={k} requires a training sequence with at least {3*(k+1)+1} frames")
        quota = quotas[k]
        stream = []
        for cycle in range(math.ceil(epochs * quota / len(pool))):
            perm = pool.copy()
            random.Random(seed + k * 10_007 + cycle * 1_000_000_007).shuffle(perm)
            stream.extend(perm[:epochs * quota - len(stream)])
        selected[:, offset:offset + quota] = np.asarray(stream).reshape(epochs, quota)
        offset += quota
    for epoch, values in enumerate(selected, start=1):
        random.Random(seed + epoch * 1_000_033 + 97).shuffle(values)
    return selected.ravel()[:count]


def prepare(cfg, sources):
    root = ROOT / cfg["root"]
    sequences = sequences_at(root, sources)
    rows = build_rows(sequences, cfg)
    order = training_order(rows, cfg)
    return sequences, rows[order]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Export sampled training intervals to TSV. Optional: train.py samples them directly."
    )
    parser.add_argument("--config", default="config.yaml")
    config = load_config(parser.parse_args().config)
    cfg = config["train"]
    sequences, rows = prepare(cfg, config.get("sources", {}))
    output = ROOT / cfg["output"] / "intervals.tsv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for i, left, right, k, pos in rows:
            sequence, names = sequences[i]
            print(sequence, names[left], names[right], k, pos, sep="\t", file=stream)
    print(f"{len(rows)} samples: {output}")
