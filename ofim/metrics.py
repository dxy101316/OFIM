from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.nn import functional as F


def stable_ssim(pred, target):
    assert pred.shape == target.shape and pred.ndim == 4 and pred.shape[1] == 1
    x, y = pred.double(), target.double()
    coords = torch.arange(11, dtype=torch.float64, device=x.device) - 5
    g = torch.exp(-coords.square() / (2 * 1.5 ** 2))
    g /= g.sum()

    def blur(value):
        return F.conv2d(F.conv2d(value, g.view(1, 1, 1, 11)), g.view(1, 1, 11, 1))

    ux, uy = blur(x), blur(y)
    vx = blur(x.square()) - ux.square()
    vy = blur(y.square()) - uy.square()
    cov = blur(x * y) - ux * uy
    score = ((2 * ux * uy + 0.01 ** 2) * (2 * cov + 0.03 ** 2)) / (
        (ux.square() + uy.square() + 0.01 ** 2) * (vx + vy + 0.03 ** 2))
    return float(score.mean())


def batch_metrics(
    prediction: Tensor,
    target: Tensor,
    motion: Tensor,
    *,
    psnr_epsilon: float,
) -> dict[str, list[float]]:
    error = prediction - target
    mse = error.square().flatten(start_dim=1).mean(dim=1)
    psnr = -10.0 * torch.log10(mse + psnr_epsilon)
    expanded = motion.expand_as(error)
    denominator = expanded.flatten(start_dim=1).sum(dim=1).clamp_min(1)
    dynamic_mae = (
        error.abs() * expanded.to(dtype=error.dtype)
    ).flatten(start_dim=1).sum(dim=1) / denominator
    dynamic_mse = (
        error.square() * expanded.to(dtype=error.dtype)
    ).flatten(start_dim=1).sum(dim=1) / denominator
    dynamic_psnr = -10.0 * torch.log10(dynamic_mse + psnr_epsilon)
    return {
        "PSNR": [float(value) for value in psnr.cpu().tolist()],
        "SSIM": [
            stable_ssim(prediction[index : index + 1], target[index : index + 1])
            for index in range(prediction.shape[0])
        ],
        "D-PSNR": [float(value) for value in dynamic_psnr.cpu().tolist()],
        "D-MAE": [float(value) for value in dynamic_mae.cpu().tolist()],
    }


def motion_mask(y_previous: Tensor, y_following: Tensor, quantile: float) -> Tensor:
    difference = (y_following - y_previous).abs()
    threshold = torch.quantile(
        difference.flatten(start_dim=1), quantile, dim=1
    ).view(-1, 1, 1, 1)
    mask = difference > threshold
    empty = ~mask.flatten(start_dim=1).any(dim=1)
    if bool(empty.any()):
        mask[empty] = difference[empty] >= threshold[empty]
    return mask


def _vif(reference, prediction):
    eps = 1e-10
    num = torch.zeros(reference.shape[:2], device=reference.device)
    den = torch.zeros_like(num)
    for size in (17, 9, 5, 3):
        coords = torch.arange(-(size // 2), size // 2 + 1, dtype=torch.float64)
        x, y = torch.meshgrid(coords, coords, indexing="ij")
        kernel = torch.exp(-(x.square() + y.square()) / (2 * (size / 5) ** 2))
        window = (kernel / kernel.sum()).to(reference.device).repeat(3, 1, 1, 1)

        def blur(value):
            return F.conv2d(value, window, groups=3)

        if size != 17:
            reference = blur(reference)[:, :, ::2, ::2]
            prediction = blur(prediction)[:, :, ::2, ::2]
        a, b = blur(reference), blur(prediction)
        va = (blur(reference.square()) - a.square()).clamp_min(0)
        vb = (blur(prediction.square()) - b.square()).clamp_min(0)
        cov = blur(reference * prediction) - a * b
        gain = cov / (va + eps)
        invalid = (va < eps) | (gain < 0)
        noise = torch.where(invalid, vb, vb - gain * cov)
        noise = torch.where(vb < eps, 0, noise).clamp_min(eps)
        gain = torch.where(invalid | (vb < eps), 0, gain)
        va = torch.where(va < eps, 0, va)
        num += torch.log10(1 + gain * gain * va / (noise + 2.0)).sum((2, 3))
        den += torch.log10(1 + va / 2.0).sum((2, 3))
    return torch.nanmean(num / den, 1).nan_to_num()


def _edge_quality(prediction, infrared, visible):
    sx = prediction.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]).repeat(3, 1, 1, 1)
    sy = -sx.transpose(2, 3).contiguous()

    def edges(image):
        x = F.conv2d(image, sx, padding=1, groups=3)
        y = F.conv2d(image, sy, padding=1, groups=3)
        return (x.square() + y.square()).sqrt(), torch.where(x == 0, torch.pi / 2, torch.atan(y / x))

    magnitude, angle = edges(prediction)

    def transfer(image):
        strength, direction = edges(image)
        ratio = torch.where(strength > magnitude, magnitude / strength,
                            torch.where(strength < magnitude, strength / magnitude, magnitude))
        alignment = 1 - (direction - angle).abs() / (torch.pi / 2)
        qg = 0.9994 / (1 + torch.exp(-15 * (ratio - 0.5)))
        qa = 0.9879 / (1 + torch.exp(-22 * (alignment - 0.8)))
        return qg * qa * strength, strength

    a, ga = transfer(infrared)
    b, gb = transfer(visible)
    return ((a + b).sum((2, 3)) / (ga + gb).sum((2, 3)).clamp_min(1e-12)).mean(1)


def stable_qy(a, b, pred):
    n = 49
    c = 2e-16 * n*n
    kernel = a.new_ones(1, 1, 7, 7)

    def stats(x):
        sx = F.conv2d(x, kernel)
        v = n * F.conv2d(x.square(), kernel) - sx.square()
        return x, sx, v

    def sim(u, v):
        x, sx, vx = u
        y, sy, vy = v
        cov = n * F.conv2d(x*y, kernel) - sx*sy
        luma = (2*sx*sy+c) / (sx.square()+sy.square()+c)
        return luma * ((2*cov+c) / (vx+vy+c))

    left, right, fused = map(stats, (a, b, pred))
    w = left[2] / (left[2]+right[2]).clamp_min(1)
    lf, rf = sim(left, fused), sim(right, fused)
    score = torch.where(sim(left, right)>=.75, w*lf+(1-w)*rf, torch.maximum(lf,rf))
    return score.mean((1,2,3))


def chen_blum_qcb(source_a: torch.Tensor, source_b: torch.Tensor, fused: torch.Tensor) -> torch.Tensor:
    source_a, source_b, fused = _coerce_metric_inputs(source_a, source_b, fused, min_size=31)
    source_a = _normalize_chen_blum(source_a)
    source_b = _normalize_chen_blum(source_b)
    fused = _normalize_chen_blum(fused)

    height, width = source_a.shape[-2:]
    fy = 2.0 * torch.fft.fftshift(torch.fft.fftfreq(height, device=fused.device, dtype=fused.dtype))
    fx = 2.0 * torch.fft.fftshift(torch.fft.fftfreq(width, device=fused.device, dtype=fused.dtype))
    grid_y, grid_x = torch.meshgrid(fy, fx, indexing="ij")
    radius = torch.sqrt(((width / 30.0) * grid_x).square() + ((height / 30.0) * grid_y).square())
    sensitivity = torch.exp(-((radius / 15.3870) ** 2)) - 0.7622 * torch.exp(-((radius / 1.3456) ** 2))

    filtered_a = _frequency_filter(source_a, sensitivity)
    filtered_b = _frequency_filter(source_b, sensitivity)
    filtered_f = _frequency_filter(fused, sensitivity)
    contrast_a = _chen_blum_contrast(filtered_a)
    contrast_b = _chen_blum_contrast(filtered_b)
    contrast_f = _chen_blum_contrast(filtered_f)
    perceived_a = contrast_a.pow(3.0) / (contrast_a.pow(2.0) + 1e-4)
    perceived_b = contrast_b.pow(3.0) / (contrast_b.pow(2.0) + 1e-4)
    perceived_f = contrast_f.pow(3.0) / (contrast_f.pow(2.0) + 1e-4)

    quality_af = _symmetric_ratio(perceived_a, perceived_f)
    quality_bf = _symmetric_ratio(perceived_b, perceived_f)
    saliency_denominator = perceived_a.square() + perceived_b.square()
    saliency_a = torch.where(
        saliency_denominator > 1e-12,
        perceived_a.square() / saliency_denominator.clamp_min(1e-12),
        torch.full_like(saliency_denominator, 0.5),
    )
    quality = saliency_a * quality_af + (1.0 - saliency_a) * quality_bf
    return quality.mean(dim=(1, 2, 3))


def _visible_luma(visible: torch.Tensor) -> torch.Tensor:
    if visible.shape[1] == 1:
        return visible
    red, green, blue = visible[:, 0:1], visible[:, 1:2], visible[:, 2:3]
    return torch.round(0.299 * red + 0.587 * green + 0.114 * blue)


def _as_single_channel(image: torch.Tensor) -> torch.Tensor:
    if not torch.is_tensor(image) or image.ndim != 4 or image.shape[1] != 1:
        raise ValueError("image must be a single-channel BCHW tensor")
    return image.to(dtype=torch.float64)


def _coerce_metric_inputs(
    source_a: torch.Tensor,
    source_b: torch.Tensor,
    fused: torch.Tensor,
    *,
    min_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    values = tuple(_as_single_channel(value) for value in (source_a, source_b, fused))
    shape = values[0].shape
    if any(value.shape != shape for value in values[1:]):
        raise ValueError("source and fused images must have identical BCHW shapes")
    if shape[-2] < min_size or shape[-1] < min_size:
        raise ValueError(f"metric requires images at least {min_size}x{min_size}")
    return values


def _normalize_chen_blum(image: torch.Tensor) -> torch.Tensor:
    minimum = image.amin(dim=(1, 2, 3), keepdim=True)
    maximum = image.amax(dim=(1, 2, 3), keepdim=True)
    span = maximum - minimum
    scaled = torch.floor(((image - minimum) / span.clamp_min(1e-12)) * 255.0 + 0.5)
    return torch.where(span > 1e-12, scaled, image)


def _frequency_filter(image: torch.Tensor, sensitivity: torch.Tensor) -> torch.Tensor:
    spectrum = torch.fft.fftshift(torch.fft.fft2(image), dim=(-2, -1))
    filtered = torch.fft.ifft2(torch.fft.ifftshift(spectrum * sensitivity, dim=(-2, -1)))
    return filtered.real


def _gaussian_filter_same(image: torch.Tensor, sigma: float) -> torch.Tensor:
    coordinates = torch.arange(-15, 16, device=image.device, dtype=image.dtype)
    kernel = torch.exp(-(coordinates.square()) / (2.0 * sigma * sigma)) / (math.sqrt(2.0 * math.pi) * sigma)
    horizontal = kernel.reshape(1, 1, 1, -1)
    vertical = kernel.reshape(1, 1, -1, 1)
    return F.conv2d(F.conv2d(image, horizontal, padding=(0, 15)), vertical, padding=(15, 0))


def _chen_blum_contrast(image: torch.Tensor) -> torch.Tensor:
    narrow = _gaussian_filter_same(image, sigma=2.0)
    broad = _gaussian_filter_same(image, sigma=4.0)
    ratio = torch.where(broad.abs() > 1e-12, narrow / broad, torch.ones_like(narrow))
    return (ratio - 1.0).abs()


def _symmetric_ratio(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    minimum = torch.minimum(first, second)
    maximum = torch.maximum(first, second)
    return torch.where(maximum > 1e-12, minimum / maximum.clamp_min(1e-12), torch.ones_like(maximum))


@torch.inference_mode()
def evaluate(pred, target, infrared, visible, motion, psnr_epsilon):
    if pred.shape != target.shape or infrared.shape != pred.shape or motion.shape != pred.shape:
        raise ValueError("Mismatched prediction, fused reference, infrared or motion mask")
    if min(pred.shape[-2:]) < 41 or visible.shape != (len(pred), 3, *pred.shape[-2:]):
        raise ValueError("All frames must match and be at least 41x41 for four-scale VIF")
    scores = batch_metrics(pred.float() / 255, target, motion, psnr_epsilon=psnr_epsilon)
    a, b, c = infrared.double(), visible.double(), pred.double()
    ir, fused = a.repeat(1, 3, 1, 1), c.repeat(1, 3, 1, 1)
    y = _visible_luma(b)
    scores.update({
        "VIF": ((_vif(ir, fused) + _vif(b, fused)) / 2).tolist(),
        "Qabf": _edge_quality(fused, ir, b).tolist(),
        "QY": stable_qy(a, y, c).tolist(),
        "QCB": chen_blum_qcb(a, y, c).tolist(),
    })
    return scores
