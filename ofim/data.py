from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from ofim import ROOT


def frame_names(folder):
    return sorted(p.name for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"})


def modality_dir(root, kind, sources):
    source = (sources or {}).get(root.parent.name)
    if kind == "fused" or not source:
        return root / kind
    return ROOT / source / root.name / f"{kind}_Enhance"


def interval_paths(settings, sources):
    root = ROOT / settings["input"]
    sequence, left, gap = settings["sequence"], settings["left"], settings["gap"]
    if not isinstance(gap, int) or gap < 1:
        raise ValueError("K must be a positive integer")
    if sequence is None and left is None and (root / "fused_left.png").is_file():
        paths = [root / f"{kind}_{side}.png" for kind in ("fused", "infrared") for side in ("left", "right")]
        return paths, None
    if not (root / "fused").is_dir():
        raise FileNotFoundError(f"Expected {root}/fused/<sequence> or four endpoint images in {root}")
    if sequence is None:
        choices = sorted(p.name for p in (root / "fused").iterdir() if p.is_dir())
        if not choices:
            raise ValueError(f"No test videos under {root}/fused")
        sequence = choices[0]
    sequence = str(sequence)
    if sequence in ("", ".", "..") or Path(sequence).name != sequence:
        raise ValueError("Sequence must be a single directory name")
    folder = root / "fused" / sequence
    names = frame_names(folder)
    if left is not None and left not in names:
        raise ValueError(f"Left frame {left!r} not found in {folder}")
    start = names.index(left) if left is not None else 0
    end = start + gap + 1
    if end >= len(names):
        raise ValueError(f"Need {gap + 2} consecutive frames starting at {left or 'the first frame'}")
    paths = [modality_dir(root, kind, sources) / sequence / names[i]
             for kind in ("fused", "infrared") for i in (start, end)]
    targets = [Path(sequence) / name for name in names[start + 1:end]]
    return paths, targets


def prediction_paths(settings, endpoints, targets):
    if settings["output"] or targets is None:
        folder = ROOT / (settings["output"] or "results/input")
        return [folder / f"{i:04d}.png" for i in range(1, settings["gap"] + 1)]
    folder = ROOT / "results" / Path(settings["input"]).parent.name
    prefix = f"{targets[0].parent.name}_K{settings['gap']}_{endpoints[0].stem}"
    return [folder / f"{prefix}_{target.stem}.png" for target in targets]


def read_image(path, crop=None, mode="L"):
    with Image.open(path) as image:
        image = image.convert(mode)
        if crop is not None:
            if crop <= 0 or min(image.size) < crop:
                raise ValueError(f"{path}: cannot center-crop {image.size} to {crop}")
            x, y = (image.width - crop) // 2, (image.height - crop) // 2
            image = image.crop((x, y, x + crop, y + crop))
        return np.array(image)


def dis_pair(left, right, parameters):
    if left.shape != right.shape or left.ndim != 2 or min(left.shape) < 12:
        raise ValueError("DIS requires matching grayscale frames of at least 12x12")
    estimator = cv2.DISOpticalFlow_create(cv2.DISOpticalFlow_PRESET_MEDIUM)
    for name, value in parameters.items():
        getattr(estimator, "set" + name)(value)
    pair = np.stack([estimator.calc(a, b, None) for a, b in ((left, right), (right, left))])
    if not np.isfinite(pair).all():
        raise ValueError("DIS returned non-finite displacements")
    return torch.from_numpy(pair).permute(0, 3, 1, 2).contiguous()


class TrainingPairs(Dataset):
    def __init__(self, root, sequences, rows, crop, dis, sources):
        self.folders = (root / "fused", modality_dir(root, "infrared", sources))
        self.sequences = sequences
        self.rows = rows
        self.crop = crop
        self.dis = dis

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        seq, left, right, gap, position = map(int, self.rows[index])
        name, frames = self.sequences[seq]
        images = [read_image(folder / name / frames[i], self.crop)
                  for folder in self.folders for i in (left, right)]
        forward, backward = dis_pair(*images[:2], self.dis)
        y0, y1, ir0, ir1 = torch.from_numpy(np.stack(images)).unsqueeze(1).float().div_(255)
        return dict(y_prev=y0, y_next=y1, ir_prev=ir0, ir_next=ir1,
                    tau=torch.tensor(position / (gap + 1), dtype=torch.float32),
                    temporal_span=torch.tensor(gap + 1, dtype=torch.float32),
                    base_flow_prev_to_next=forward, base_flow_next_to_prev=backward)
