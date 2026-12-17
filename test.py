import argparse

import cv2
import numpy as np
import torch
from PIL import Image

from ofim import ROOT, device, interval_config
from ofim.data import dis_pair, interval_paths, prediction_paths, read_image
from ofim.flow import endpoint_flows_to_target_backward
from ofim.model import OFIM


@torch.inference_mode()
def interpolate(model, images, gap, flow, dev):
    left, right = images[:2]
    pair = dis_pair(left, right, flow["dis"]).to(dev)
    tau = torch.arange(1, gap + 1, dtype=torch.float32).div_(gap + 1).to(dev)
    span = torch.full_like(tau, gap + 1)

    def repeat(x):
        return x.expand(gap, -1, -1, -1)

    base = endpoint_flows_to_target_backward(
        repeat(pair[0]), repeat(pair[1]), tau, iterations=flow["projection_iterations"],
        align_corners=flow["align_corners"],
    )
    y0, y1, ir0, ir1 = torch.from_numpy(np.stack(images)).float().div_(255).to(dev).view(4, 1, 1, *left.shape)
    features = repeat(model.ir_stem(ir0)), repeat(model.ir_stem(ir1))
    result = model(repeat(y0), repeat(y1), repeat(ir0), repeat(ir1), tau, span, *base, ir_features=features)
    return result[:, 0].clamp(0, 1).mul(255).round().byte().cpu().numpy()


def load_model(config, dev):
    settings = config["inference"]
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = OFIM(**config["model"], align_corners=config["flow"]["align_corners"])
    weights = torch.load(ROOT / settings["checkpoint"], map_location="cpu", weights_only=True)
    model.load_state_dict(weights.get("model", weights), strict=True)
    return model.to(dev).eval()


def infer(config, model, dev):
    settings = config["inference"]
    gap, crop = settings["gap"], settings["crop"]
    paths, targets = interval_paths(settings, config.get("sources", {}))
    files = prediction_paths(settings, paths, targets)
    output = files[0].parent
    if settings["output"] and output.exists() and any(output.iterdir()):
        raise FileExistsError(f"{output} is not empty. Choose another --output.")
    if any(p.exists() or (output / "color" / p.name).exists() for p in files):
        raise FileExistsError(f"Results for {paths[0]} already exist. Choose another --output.")
    images = [read_image(p, crop) for p in paths]
    if len({im.shape for im in images}) != 1:
        raise ValueError("All boundary images must have the same dimensions")
    result = interpolate(model, images, gap, config["flow"], dev)
    output.mkdir(parents=True, exist_ok=True)
    if settings["color"]:
        (output / "color").mkdir(exist_ok=True)
        a, b = [read_image(p, crop, "YCbCr")[..., 1:].astype(np.float32) for p in paths[:2]]
    for i, (path, y) in enumerate(zip(files, result), 1):
        Image.fromarray(y).save(path)
        if settings["color"]:
            t = i / (gap + 1)
            chroma = ((1 - t) * a + t * b).clip(0, 255).astype(np.uint8)
            rgb = Image.fromarray(np.dstack((y, chroma)), mode="YCbCr").convert("RGB")
            rgb.save(output / "color" / path.name)
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Interpolate a gap between fused and infrared boundaries.")
    parser.add_argument("--checkpoint", help="Use outputs/train/ofim.pt for your own model "
                        "or the bundled weights/ofim.pt by default.")
    config = interval_config(parser)
    dev = device()
    frames = infer(config, load_model(config, dev), dev)
    print(f"{len(frames)} frames: {frames[0].parent} ({frames[0].name} to {frames[-1].name})")
