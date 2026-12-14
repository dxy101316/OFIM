from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F


def backwarp(image: Tensor, flow: Tensor, *, align_corners: bool, mode: str = "bilinear") -> Tensor:
    if image.ndim != 4 or flow.ndim != 4:
        raise ValueError("image and flow must be BCHW tensors")
    if flow.shape[1] != 2:
        raise ValueError(f"flow must have 2 channels, got {flow.shape[1]}")
    if image.shape[0] != flow.shape[0] or image.shape[-2:] != flow.shape[-2:]:
        raise ValueError("image and flow batch/spatial shapes must match")
    batch, _, height, width = image.shape
    yy, xx = torch.meshgrid(
        torch.arange(height, device=image.device, dtype=image.dtype),
        torch.arange(width, device=image.device, dtype=image.dtype),
        indexing="ij",
    )
    grid_x = xx.unsqueeze(0).expand(batch, -1, -1) + flow[:, 0]
    grid_y = yy.unsqueeze(0).expand(batch, -1, -1) + flow[:, 1]
    if align_corners:
        norm_x = 2.0 * grid_x / max(width - 1, 1) - 1.0
        norm_y = 2.0 * grid_y / max(height - 1, 1) - 1.0
    else:
        norm_x = 2.0 * (grid_x + 0.5) / max(width, 1) - 1.0
        norm_y = 2.0 * (grid_y + 0.5) / max(height, 1) - 1.0
    grid = torch.stack((norm_x, norm_y), dim=-1)
    return F.grid_sample(
        image,
        grid,
        mode=mode,
        padding_mode="border",
        align_corners=align_corners,
    )


def flow_sampling_valid_mask(flow: Tensor) -> Tensor:
    if flow.ndim != 4 or flow.shape[1] != 2:
        raise ValueError("flow must have shape [B,2,H,W]")
    batch, _, height, width = flow.shape
    yy, xx = torch.meshgrid(
        torch.arange(height, device=flow.device, dtype=flow.dtype),
        torch.arange(width, device=flow.device, dtype=flow.dtype),
        indexing="ij",
    )
    sample_x = xx.unsqueeze(0).expand(batch, -1, -1) + flow[:, 0]
    sample_y = yy.unsqueeze(0).expand(batch, -1, -1) + flow[:, 1]
    return (
        (sample_x >= 0.0)
        & (sample_x <= float(width - 1))
        & (sample_y >= 0.0)
        & (sample_y <= float(height - 1))
    ).unsqueeze(1)


def endpoint_flows_to_target_backward(
    flow_left_to_right: Tensor,
    flow_right_to_left: Tensor,
    tau: Tensor | float,
    *,
    iterations: int,
    align_corners: bool,
) -> tuple[Tensor, Tensor]:
    _validate_endpoint_flows(flow_left_to_right, flow_right_to_left)
    if iterations < 0:
        raise ValueError("iterations must be non-negative")

    tau_map = _tau_map(flow_left_to_right, tau)
    one_minus_tau = 1.0 - tau_map
    target_to_left = -tau_map * flow_left_to_right
    target_to_right = -one_minus_tau * flow_right_to_left

    for _ in range(iterations):
        sampled_left_to_right = backwarp(
            flow_left_to_right,
            target_to_left,
            align_corners=align_corners,
        )
        sampled_right_to_left = backwarp(
            flow_right_to_left,
            target_to_right,
            align_corners=align_corners,
        )
        target_to_left = -tau_map * sampled_left_to_right
        target_to_right = -one_minus_tau * sampled_right_to_left
    return target_to_left, target_to_right


def _validate_endpoint_flows(flow_left_to_right: Tensor, flow_right_to_left: Tensor) -> None:
    if flow_left_to_right.ndim != 4 or flow_left_to_right.shape[1] != 2:
        raise ValueError("endpoint flows must have shape [B,2,H,W]")
    if flow_left_to_right.shape != flow_right_to_left.shape:
        raise ValueError("endpoint flows must have matching shapes")
    if flow_left_to_right.device != flow_right_to_left.device:
        raise ValueError("endpoint flows must be on the same device")
    if flow_left_to_right.dtype != flow_right_to_left.dtype:
        raise ValueError("endpoint flows must have the same dtype")


def _tau_map(reference: Tensor, tau: Tensor | float) -> Tensor:
    value = torch.as_tensor(tau, device=reference.device, dtype=reference.dtype)
    batch = reference.shape[0]
    if value.ndim == 0:
        value = value.repeat(batch)
    if value.ndim == 1:
        if value.numel() == 1 and batch != 1:
            value = value.expand(batch)
        if value.numel() != batch:
            raise ValueError(f"tau must contain one value per batch item, got {value.numel()} for batch {batch}")
        value = value.view(batch, 1, 1, 1)
    elif value.ndim == 2 and value.shape == (batch, 1):
        value = value.view(batch, 1, 1, 1)
    elif value.ndim == 4 and value.shape[0] == batch and value.shape[1] == 1:
        pass
    else:
        raise ValueError("tau must be scalar, [B], [B,1], or [B,1,H,W]")
    if value.shape[-2:] != reference.shape[-2:]:
        value = value.expand(batch, 1, reference.shape[-2], reference.shape[-1])
    if torch.any((value < 0.0) | (value > 1.0)):
        raise ValueError("tau must lie in [0, 1]")
    return value
