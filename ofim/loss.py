from __future__ import annotations

import torch
from torch import Tensor, nn

from ofim.flow import (
    backwarp,
    endpoint_flows_to_target_backward,
    flow_sampling_valid_mask,
)


def charbonnier(value: Tensor, eps: float) -> Tensor:
    return torch.sqrt(value * value + eps * eps)


class OFIMLoss(nn.Module):
    def __init__(
        self,
        *,
        endpoint_reconstruction: float,
        inverse_iterations: int,
        align_corners: bool = False,
        charbonnier_epsilon: float = 1e-3,
        normalization_epsilon: float = 1e-6,
        candidate_weight_prior: float,
        projection_iterations: int,
        validity_threshold: float = 0.999,
        repair_mask_threshold: float = 0.5,
    ) -> None:
        super().__init__()
        if min(endpoint_reconstruction, candidate_weight_prior) < 0.0:
            raise ValueError("loss weights must be non-negative")
        if endpoint_reconstruction + candidate_weight_prior <= 0.0:
            raise ValueError("at least one loss weight must be positive")
        if inverse_iterations <= 0 or projection_iterations < 0:
            raise ValueError("invalid flow iteration count")
        if min(charbonnier_epsilon, normalization_epsilon) <= 0.0:
            raise ValueError("loss epsilon values must be positive")
        if not 0.0 <= validity_threshold < 1.0:
            raise ValueError("validity_threshold must lie in [0, 1)")
        if not 0.0 <= repair_mask_threshold < 1.0:
            raise ValueError("repair_mask_threshold must lie in [0, 1)")
        self.endpoint_reconstruction = float(endpoint_reconstruction)
        self.candidate_weight_prior = float(candidate_weight_prior)
        self.inverse_iterations = int(inverse_iterations)
        self.projection_iterations = int(projection_iterations)
        self.align_corners = bool(align_corners)
        self.charbonnier_epsilon = float(charbonnier_epsilon)
        self.normalization_epsilon = float(normalization_epsilon)
        self.validity_threshold = float(validity_threshold)
        self.repair_mask_threshold = float(repair_mask_threshold)

    def forward(
        self,
        model: nn.Module,
        batch: dict[str, Tensor],
    ) -> tuple[Tensor, dict[str, Tensor]]:
        tau = batch["tau"]
        if not torch.is_tensor(tau):
            raise ValueError("endpoint-only batch must contain tau")
        tau = tau.reshape(-1).to(
            device=batch["y_prev"].device,
            dtype=batch["y_prev"].dtype,
        )
        output = _forward_model(
            model,
            batch,
            tau,
            projection_iterations=self.projection_iterations,
            align_corners=self.align_corners,
        )
        repair_mask = (
            output["repair_support_mask"].detach() > self.repair_mask_threshold
        ).to(dtype=batch["y_prev"].dtype)
        prior = _candidate_weight_prior_loss(
            output,
            tau,
            repair_mask,
            charbonnier_epsilon=self.charbonnier_epsilon,
            normalization_epsilon=self.normalization_epsilon,
        )
        reconstruction = _endpoint_reconstruction_loss(
            {k: output[k].double() for k in ("flow_t_to_prev", "flow_t_to_next", "warp_y_prev", "warp_y_next")},
            batch["y_prev"].double(),
            batch["y_next"].double(),
            inverse_iterations=self.inverse_iterations,
            repair_mask=repair_mask.double(),
            charbonnier_epsilon=self.charbonnier_epsilon,
            normalization_epsilon=self.normalization_epsilon,
            align_corners=self.align_corners,
            validity_threshold=self.validity_threshold,
            repair_mask_threshold=self.repair_mask_threshold,
        ).float()
        loss = (
            self.candidate_weight_prior * prior
            + self.endpoint_reconstruction * reconstruction
        )
        logs = {
            "loss": loss.detach(),
            "loss_candidate_weight_prior": prior.detach(),
            "loss_endpoint_reconstruction": reconstruction.detach(),
        }
        return loss, logs


def _forward_model(
    model: nn.Module,
    batch: dict[str, Tensor],
    tau: Tensor,
    *,
    projection_iterations: int,
    align_corners: bool,
) -> dict[str, Tensor]:
    flow_t_to_prev, flow_t_to_next = endpoint_flows_to_target_backward(
        batch["base_flow_prev_to_next"],
        batch["base_flow_next_to_prev"],
        tau,
        iterations=projection_iterations,
        align_corners=align_corners,
    )
    return model(
        batch["y_prev"],
        batch["y_next"],
        batch["ir_prev"],
        batch["ir_next"],
        tau=tau,
        temporal_span=batch["temporal_span"],
        base_flow_t_to_prev=flow_t_to_prev,
        base_flow_t_to_next=flow_t_to_next,
    )


def _candidate_weight_prior_loss(
    output: dict[str, Tensor],
    tau: Tensor,
    mask: Tensor,
    *,
    charbonnier_epsilon: float,
    normalization_epsilon: float,
) -> Tensor:
    predicted_prev = output["reliability_prev"]
    tau_map = tau.reshape(-1, 1, 1, 1).to(
        device=predicted_prev.device,
        dtype=predicted_prev.dtype,
    )
    disagreement = (
        output["warp_y_prev"].detach() - output["warp_y_next"].detach()
    ).abs()
    if disagreement.shape[1] != predicted_prev.shape[1]:
        disagreement = disagreement.mean(dim=1, keepdim=True)
    spatial_weight = (
        mask.detach().to(dtype=predicted_prev.dtype) * disagreement.clamp(0.0, 1.0)
    )
    return _masked_charbonnier(
        predicted_prev - (1.0 - tau_map),
        spatial_weight,
        charbonnier_epsilon=charbonnier_epsilon,
        normalization_epsilon=normalization_epsilon,
    )


def _endpoint_reconstruction_loss(
    output: dict[str, Tensor],
    y_prev: Tensor,
    y_next: Tensor,
    *,
    inverse_iterations: int,
    repair_mask: Tensor,
    charbonnier_epsilon: float,
    normalization_epsilon: float,
    align_corners: bool,
    validity_threshold: float = 0.999,
    repair_mask_threshold: float = 0.5,
) -> Tensor:
    target_to_prev = output["flow_t_to_prev"]
    target_to_next = output["flow_t_to_next"]
    prev_to_target = _invert_backward_flow(
        target_to_prev, iterations=inverse_iterations, align_corners=align_corners
    )
    next_to_target = _invert_backward_flow(
        target_to_next, iterations=inverse_iterations, align_corners=align_corners
    )
    recon_prev = backwarp(
        output["warp_y_next"], prev_to_target, align_corners=align_corners
    )
    recon_next = backwarp(
        output["warp_y_prev"], next_to_target, align_corners=align_corners
    )
    valid_prev = _composed_flow_valid_mask(
        prev_to_target, target_to_next,
        align_corners=align_corners, threshold=validity_threshold,
    ) & _finite_mask(recon_prev, prev_to_target, target_to_next)
    valid_next = _composed_flow_valid_mask(
        next_to_target, target_to_prev,
        align_corners=align_corners, threshold=validity_threshold,
    ) & _finite_mask(recon_next, next_to_target, target_to_prev)
    detached_repair = repair_mask.detach().to(dtype=y_prev.dtype)
    valid_prev = valid_prev & (
        backwarp(detached_repair, prev_to_target, align_corners=align_corners)
        > repair_mask_threshold
    )
    valid_next = valid_next & (
        backwarp(detached_repair, next_to_target, align_corners=align_corners)
        > repair_mask_threshold
    )
    prev_charbonnier = _masked_charbonnier(
        recon_prev - y_prev, valid_prev,
        charbonnier_epsilon=charbonnier_epsilon,
        normalization_epsilon=normalization_epsilon,
    )
    next_charbonnier = _masked_charbonnier(
        recon_next - y_next, valid_next,
        charbonnier_epsilon=charbonnier_epsilon,
        normalization_epsilon=normalization_epsilon,
    )
    return 0.5 * (prev_charbonnier + next_charbonnier)


def _invert_backward_flow(
    flow: Tensor, *, iterations: int, align_corners: bool
) -> Tensor:
    if flow.ndim != 4 or flow.shape[1] != 2:
        raise ValueError("flow must have shape [B,2,H,W]")
    inverse = -flow
    for _ in range(iterations):
        inverse = -backwarp(flow, inverse, align_corners=align_corners)
    return inverse


def _masked_charbonnier(
    value: Tensor,
    mask: Tensor,
    *,
    charbonnier_epsilon: float,
    normalization_epsilon: float,
) -> Tensor:
    weight = mask.to(dtype=value.dtype).expand_as(value)
    return (weight * charbonnier(value, charbonnier_epsilon)).sum() / (
        weight.sum() + normalization_epsilon
    )


def _finite_mask(image: Tensor, *flows: Tensor) -> Tensor:
    valid = torch.isfinite(image).all(dim=1, keepdim=True)
    for flow in flows:
        valid = valid & torch.isfinite(flow).all(dim=1, keepdim=True)
    return valid


def _composed_flow_valid_mask(
    first: Tensor,
    second: Tensor,
    *,
    align_corners: bool,
    threshold: float,
) -> Tensor:
    first_valid = flow_sampling_valid_mask(first)
    second_valid = flow_sampling_valid_mask(second).to(dtype=first.dtype)
    sampled_second_valid = backwarp(
        second_valid, first, align_corners=align_corners
    ) > threshold
    return first_valid & sampled_second_valid
