import argparse

import cv2
import numpy as np
import torch
from PIL import Image

from ofim import ROOT, device, load_config
from ofim.data import dis_pair, interval_paths, read_image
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


def infer(config):
    settings = config["inference"]
    gap, crop = settings["gap"], settings["crop"]
    output = ROOT / settings["output"]
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"{output} is not empty. Choose another --output.")
    paths, _ = interval_paths(settings)
    images = [read_image(p, crop) for p in paths]
    if len({im.shape for im in images}) != 1:
        raise ValueError("All boundary images must have the same dimensions")
    dev = device()
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = OFIM(**config["model"], align_corners=config["flow"]["align_corners"])
    weights = torch.load(ROOT / settings["checkpoint"], map_location="cpu", weights_only=True)
    model.load_state_dict(weights.get("model", weights), strict=True)
    result = interpolate(model.to(dev).eval(), images, gap, config["flow"], dev)
    output.mkdir(parents=True, exist_ok=True)
    if settings["color"]:
        (output / "color").mkdir(exist_ok=True)
        a, b = [read_image(p, crop, "YCbCr")[..., 1:].astype(np.float32) for p in paths[:2]]
    for i, y in enumerate(result, 1):
        name = f"{i:04d}.png"
        Image.fromarray(y).save(output / name)
        if settings["color"]:
            t = i / (gap + 1)
            chroma = ((1 - t) * a + t * b).clip(0, 255).astype(np.uint8)
            rgb = Image.fromarray(np.dstack((y, chroma)), mode="YCbCr").convert("RGB")
            rgb.save(output / "color" / name)
    print(f"{gap} frames: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Interpolate a gap between fused and infrared boundaries.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--input", help="Test split root or directory with four endpoint PNGs.")
    parser.add_argument("--sequence", help="Sequence directory name under fused/ and infrared/.")
    parser.add_argument("--left", help="Left endpoint filename, including its extension.")
    parser.add_argument("--output", help="Empty output directory (default: outputs/predictions).")
    parser.add_argument("--checkpoint", help="Use outputs/train/ofim.pt for your own model "
                        "or the bundled weights/ofim.pt by default.")
    parser.add_argument("--gap", type=int, help="Number of missing frames (default: 5).")
    parser.add_argument("--crop", type=int, help="Optional square center crop in pixels.")
    args = vars(parser.parse_args())
    config = load_config(args.pop("config"))
    config["inference"].update({k: v for k, v in args.items() if v is not None})
    infer(config)
