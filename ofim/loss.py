from __future__ import annotations

import torch
from torch import Tensor, nn

from ofim.flow import (
    backwarp,
    endpoint_flows_to_target_backward,
    flow_sampling_valid_mask,
)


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
        y_prev, y_next = batch["y_prev"], batch["y_next"]
        if not torch.is_tensor(batch["tau"]):
            raise ValueError("tau must be a tensor")
        tau = batch["tau"].reshape(-1).to(y_prev)
        base_prev, base_next = endpoint_flows_to_target_backward(
            batch["base_flow_prev_to_next"], batch["base_flow_next_to_prev"], tau,
            iterations=self.projection_iterations, align_corners=self.align_corners,
        )
        output = model(
            y_prev, y_next, batch["ir_prev"], batch["ir_next"],
            tau=tau, temporal_span=batch["temporal_span"],
            base_flow_t_to_prev=base_prev, base_flow_t_to_next=base_next,
        )
        mask = (output["repair_support_mask"] > self.repair_mask_threshold).to(y_prev)
        candidate_prev, candidate_next = output["warp_y_prev"], output["warp_y_next"]
        disagreement = (candidate_prev.detach() - candidate_next.detach()).abs()
        weight = output["reliability_prev"]
        prior = self._masked_charbonnier(
            weight - (1.0 - tau.view(-1, 1, 1, 1).to(weight)),
            mask * disagreement.clamp(0.0, 1.0),
        )

        flow_prev = output["flow_t_to_prev"].double()
        flow_next = output["flow_t_to_next"].double()
        mask = mask.double()
        loss_prev = self._cross_loss(y_prev.double(), flow_prev, flow_next, candidate_next.double(), mask)
        loss_next = self._cross_loss(y_next.double(), flow_next, flow_prev, candidate_prev.double(), mask)
        reconstruction = (0.5 * (loss_prev + loss_next)).float()
        loss = self.candidate_weight_prior * prior + self.endpoint_reconstruction * reconstruction
        return loss, {
            "loss": loss.detach(),
            "loss_candidate_weight_prior": prior.detach(),
            "loss_endpoint_reconstruction": reconstruction.detach(),
        }

    def _cross_loss(
        self,
        endpoint: Tensor,
        flow: Tensor,
        opposite_flow: Tensor,
        opposite_candidate: Tensor,
        mask: Tensor,
    ) -> Tensor:
        inverse = -flow
        for _ in range(self.inverse_iterations):
            inverse = -backwarp(flow, inverse, align_corners=self.align_corners)

        reconstructed = backwarp(opposite_candidate, inverse, align_corners=self.align_corners)
        opposite_valid = flow_sampling_valid_mask(opposite_flow).to(inverse)
        valid = flow_sampling_valid_mask(inverse)
        valid &= backwarp(opposite_valid, inverse, align_corners=self.align_corners) > self.validity_threshold
        for value in (reconstructed, opposite_flow):
            valid &= torch.isfinite(value).all(dim=1, keepdim=True)
        valid &= backwarp(mask, inverse, align_corners=self.align_corners) > self.repair_mask_threshold
        return self._masked_charbonnier(reconstructed - endpoint, valid)

    def _masked_charbonnier(self, value: Tensor, mask: Tensor) -> Tensor:
        weight = mask.to(value).expand_as(value)
        eps = self.charbonnier_epsilon
        error = torch.sqrt(value * value + eps * eps)
        return (weight * error).sum() / (weight.sum() + self.normalization_epsilon)
