import argparse
import math
import random

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from ofim import ROOT, device, load_config
from ofim.data import TrainingPairs
from ofim.loss import OFIMLoss
from ofim.model import OFIM
from split import prepare


def learning_rate(step, cfg):
    peak, floor = cfg["peak_lr"], cfg["floor_lr"]
    warmup, decay = cfg["warmup"], cfg["decay"]
    if step <= warmup:
        return peak * step / warmup
    if step >= decay:
        return floor
    ratio = (step - warmup) / (decay - warmup)
    return floor + (peak - floor) * (1.0 + math.cos(math.pi * ratio)) / 2.0


def save(state, path):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def train(config, resume=False):
    cfg, flow = config["train"], config["flow"]
    output = ROOT / cfg["output"]
    last = output / "last.pt"
    if not resume and last.exists():
        raise FileExistsError(f"{last} already exists. Use --resume or change train.output.")
    dev = device()
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    sources = config.get("sources", {})
    sequences, rows = prepare(cfg, sources)
    output.mkdir(parents=True, exist_ok=True)
    model = OFIM(**config["model"], align_corners=flow["align_corners"]).to(dev).train()
    criterion = OFIMLoss(**config["loss"], projection_iterations=flow["projection_iterations"],
                         align_corners=flow["align_corners"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["floor_lr"],
                                  betas=tuple(cfg["betas"]), eps=cfg["epsilon"],
                                  weight_decay=cfg["weight_decay"])
    scaler = torch.cuda.amp.GradScaler(init_scale=1024, enabled=dev.type == "cuda")
    start = 0
    if resume:
        state = torch.load(last, map_location="cpu", weights_only=True)
        if any(state[k] != config[k] for k in ("train", "flow", "loss")):
            raise ValueError("Checkpoint configuration does not match")
        if state["architecture"] != config["model"]:
            raise ValueError("Model configuration does not match")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start = state["step"]
    dataset = TrainingPairs(ROOT / cfg["root"], sequences, rows[start * cfg["batch_size"]:],
                            cfg["crop"], flow["dis"], sources)
    batches = DataLoader(dataset, batch_size=cfg["batch_size"], num_workers=cfg["workers"],
                         pin_memory=dev.type == "cuda")
    for step, batch in enumerate(batches, start + 1):
        lr = learning_rate(step, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr
        batch = {key: value.to(dev, non_blocking=True) for key, value in batch.items()}
        for _ in range(8):
            optimizer.zero_grad(set_to_none=True)
            loss, logs = criterion(model, batch)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step}")
            scaler.scale(loss).backward()
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale:
                break
        else:
            raise FloatingPointError(f"Non-finite gradients at step {step}")
        if step == start + 1 or step % cfg["log_interval"] == 0:
            print(f"{step}/{cfg['steps']} lr={lr:.9g}", *(f"{k}={float(v):.12g}" for k, v in logs.items()), flush=True)
        if step % cfg["checkpoint_interval"] == 0 or step == cfg["steps"]:
            save(dict(step=step, train=cfg, flow=flow, loss=config["loss"], architecture=config["model"],
                      model=model.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict()), last)
    save(model.state_dict(), output / "ofim.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train OFIM on all paired sequences under train.root. No validation split is made.",
        epilog="Use fused/<sequence>/ under train.root and matching infrared frames under "
               "the configured source root or in infrared/<sequence>/ alongside fused/. "
               "Defaults require 256x256 or larger images and at least one sequence of 34 frames. "
               "The final weights are saved to outputs/train/ofim.pt.",
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    train(load_config(args.config), args.resume)
