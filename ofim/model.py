from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ofim.flow import backwarp, flow_sampling_valid_mask
from ofim.mamba import SpatialMambaFlowHead


class OFIM(nn.Module):
    def __init__(
        self,
        *,
        stem_channels: int,
        decoder_channels: int,
        feature_guidance_channels: int,
        mamba_downsample: int,
        mamba_d_state: int,
        mamba_d_conv: int,
        mamba_expand: int,
        mamba_depth: int,
        max_temporal_span: float,
        flow_corr_short_px: float,
        flow_corr_long_px: float,
        train_threshold: int,
        inference_threshold: int,
        blend: dict,
        static_erode_radius: int,
        align_corners: bool,
        blend_prior_epsilon: float = 1e-4,
    ) -> None:
        super().__init__()
        if min(stem_channels, decoder_channels, feature_guidance_channels) <= 0:
            raise ValueError("feature dimensions must be positive")
        if max_temporal_span <= 2.0:
            raise ValueError("max_temporal_span must be greater than two")
        if not 0.0 <= flow_corr_short_px <= flow_corr_long_px:
            raise ValueError("flow correction limits must satisfy 0 <= short <= long")
        if static_erode_radius < 0:
            raise ValueError("static_erode_radius must be non-negative")
        if any(blend[k] <= 0 or blend[k] % 2 == 0 for k in ("kernel", "window")):
            raise ValueError("blend kernels must be positive odd integers")

        if not 0.0 < blend_prior_epsilon < 0.5:
            raise ValueError("blend_prior_epsilon must lie in (0, 0.5)")

        self.blend_prior_epsilon = float(blend_prior_epsilon)
        self.fused_channels = 1
        self.max_temporal_span = float(max_temporal_span)
        self.flow_corr_short_px = float(flow_corr_short_px)
        self.flow_corr_long_px = float(flow_corr_long_px)
        self.train_threshold = train_threshold / 255
        self.inference_threshold = inference_threshold / 255
        self.static_erode_radius = int(static_erode_radius)
        self.blend = blend
        self.align_corners = bool(align_corners)

        self.ir_stem = _ModalityStem(1, stem_channels)
        self.feature_guidance_proj = nn.Sequential(
            nn.Conv2d(stem_channels * 2, feature_guidance_channels, 1),
            nn.GroupNorm(_num_groups(feature_guidance_channels), feature_guidance_channels),
            nn.SiLU(inplace=True),
        )
        evidence_channels = self.fused_channels * 2 + 6
        self.span_base_evidence_proj = nn.Conv2d(5, evidence_channels, 1)
        nn.init.zeros_(self.span_base_evidence_proj.weight)
        nn.init.zeros_(self.span_base_evidence_proj.bias)
        self.mamba_flow_head = SpatialMambaFlowHead(
            in_channels=evidence_channels + feature_guidance_channels,
            channels=decoder_channels,
            out_channels=6,
            downsample=mamba_downsample,
            d_state=mamba_d_state,
            d_conv=mamba_d_conv,
            expand=mamba_expand,
            depth=mamba_depth,
        )

    def forward(
        self,
        y_prev: Tensor,
        y_next: Tensor,
        ir_prev: Tensor,
        ir_next: Tensor,
        tau: Tensor,
        temporal_span: Tensor,
        base_flow_t_to_prev: Tensor,
        base_flow_t_to_next: Tensor,
        ir_features: tuple[Tensor, Tensor] | None = None,
    ) -> dict[str, Tensor] | Tensor:
        _validate_inputs(y_prev, y_next, ir_prev, ir_next, self.fused_channels)
        base_flow_t_to_prev, base_flow_t_to_next = _prepare_flow_pair(
            y_prev, base_flow_t_to_prev, base_flow_t_to_next, "target"
        )
        tau_map = _prepare_tau(y_prev, tau)
        span = _prepare_temporal_span(y_prev, temporal_span)
        condition = _temporal_condition(
            tau_map[:, 0, 0, 0],
            span,
            height=y_prev.shape[-2],
            width=y_prev.shape[-1],
            max_span=self.max_temporal_span,
        )

        base_candidate_prev = backwarp(
            y_prev, base_flow_t_to_prev, align_corners=self.align_corners, mode="bicubic"
        )
        base_candidate_next = backwarp(
            y_next, base_flow_t_to_next, align_corners=self.align_corners, mode="bicubic"
        )
        static_mask = _static_mask(
            y_prev,
            y_next,
            base_flow_t_to_prev,
            base_flow_t_to_next,
            max_difference=self.train_threshold if self.training else self.inference_threshold,
            erode_radius=self.static_erode_radius,
        )
        repair_support = 1.0 - static_mask
        if ir_features is None:
            ir_features = self.ir_stem(ir_prev), self.ir_stem(ir_next)
        ir_feature_prev, ir_feature_next = ir_features
        feature_guidance = self.feature_guidance_proj(
            torch.cat(
                (
                    backwarp(
                        ir_feature_prev,
                        base_flow_t_to_prev,
                        align_corners=self.align_corners,
                    ),
                    backwarp(
                        ir_feature_next,
                        base_flow_t_to_next,
                        align_corners=self.align_corners,
                    ),
                ),
                dim=1,
            )
        )
        evidence = torch.cat(
            (
                base_candidate_prev,
                base_candidate_next,
                base_flow_t_to_prev,
                base_flow_t_to_next,
                tau_map,
                1.0 - tau_map,
            ),
            dim=1,
        )
        evidence = evidence + self.span_base_evidence_proj(condition)
        raw = self.mamba_flow_head(torch.cat((evidence, feature_guidance), dim=1))

        learned_gate = torch.sigmoid(raw[:, 5:6])
        repair_gate = (repair_support * learned_gate).clamp(0.0, 1.0)
        correction_limit = _correction_limit(
            span,
            short_px=self.flow_corr_short_px,
            long_px=self.flow_corr_long_px,
            max_span=self.max_temporal_span,
        ).to(device=y_prev.device, dtype=y_prev.dtype)
        flow_corr_prev = correction_limit * torch.tanh(raw[:, 0:2]) * repair_gate
        flow_corr_next = correction_limit * torch.tanh(raw[:, 2:4]) * repair_gate
        flow_t_to_prev = base_flow_t_to_prev + flow_corr_prev
        flow_t_to_next = base_flow_t_to_next + flow_corr_next

        candidate_prev = backwarp(
            y_prev, flow_t_to_prev, align_corners=self.align_corners, mode="bicubic"
        )
        candidate_next = backwarp(
            y_next, flow_t_to_next, align_corners=self.align_corners, mode="bicubic"
        )
        temporal_prior_prev = (1.0 - tau_map).clamp(
            self.blend_prior_epsilon, 1.0 - self.blend_prior_epsilon
        )
        weight_prev = torch.sigmoid(torch.logit(temporal_prior_prev) + raw[:, 4:5])
        if self.training:
            return {
                "repair_support_mask": repair_support,
                "reliability_prev": weight_prev,
                "flow_t_to_prev": flow_t_to_prev,
                "flow_t_to_next": flow_t_to_next,
                "warp_y_prev": candidate_prev,
                "warp_y_next": candidate_next,
            }
        weight_next = 1.0 - weight_prev
        corrected_anchor = (
            weight_prev * candidate_prev + weight_next * candidate_next
        ).clamp(0.0, 1.0)
        base_anchor = (
            (1.0 - tau_map) * base_candidate_prev
            + (1.0 - (1.0 - tau_map)) * base_candidate_next
        ).clamp(0.0, 1.0)
        time_average = ((1.0 - tau_map) * y_prev + tau_map * y_next).clamp(
            0.0, 1.0
        )
        motion_output = (
            base_anchor + repair_gate * (corrected_anchor - base_anchor)
        ).clamp(0.0, 1.0)
        motion = static_mask * time_average + repair_support * motion_output
        valid = flow_sampling_valid_mask(flow_t_to_prev) & flow_sampling_valid_mask(flow_t_to_next)
        valid &= flow_sampling_valid_mask(base_flow_t_to_prev) & flow_sampling_valid_mask(base_flow_t_to_next)
        displacement = torch.maximum(_norm(flow_t_to_prev), _norm(flow_t_to_next))
        raw = (y_prev - y_next).abs()
        aligned = (candidate_prev - candidate_next).abs()
        weight = _static_weight(static_mask, valid, raw, aligned, displacement, **self.blend)
        return weight * time_average + (1 - weight) * motion


def _norm(flow):
    return flow.square().sum(1, keepdim=True).sqrt()


def _static_weight(hard, valid, raw, aligned, displacement, *,
                   kernel, window, floor, strength, minimum, ramp, support):
    def pool(x, size):
        return F.avg_pool2d(x, size, 1, size // 2, count_include_pad=False)

    original = torch.maximum(hard, pool(hard, kernel))
    band = (original > 0) & (hard == 0)
    a = pool(raw * valid, window)
    b = pool(aligned * valid, window)
    gain = (strength * (a - b) / (a + floor / 255)).clamp(0, 1)
    discount = torch.where(
        band & valid & (pool(valid.float(), window) >= support),
        gain * ((displacement - minimum) / ramp).clamp(0, 1), 0.0,
    )
    return original * (1 - discount)


class _ModalityStem(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(_num_groups(out_channels), out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(_num_groups(out_channels), out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, value: Tensor) -> Tensor:
        return self.net(value)


def _temporal_condition(
    tau: Tensor,
    temporal_span: Tensor,
    *,
    height: int,
    width: int,
    max_span: float,
) -> Tensor:
    tau = tau.reshape(-1)
    temporal_span = temporal_span.reshape(-1).to(device=tau.device, dtype=tau.dtype)
    tau_map = tau.view(-1, 1, 1, 1).expand(-1, 1, height, width)
    span_map = (
        (temporal_span / max_span)
        .clamp(0.0, 1.0)
        .view(-1, 1, 1, 1)
        .expand_as(tau_map)
    )
    return torch.cat(
        (
            tau_map,
            1.0 - tau_map,
            span_map,
            tau_map * span_map,
            (1.0 - tau_map) * span_map,
        ),
        dim=1,
    )


def _correction_limit(
    temporal_span: Tensor,
    *,
    short_px: float,
    long_px: float,
    max_span: float,
) -> Tensor:
    alpha = ((temporal_span.reshape(-1) - 2.0) / (max_span - 2.0)).clamp(
        0.0, 1.0
    )
    return (short_px + alpha * (long_px - short_px)).view(-1, 1, 1, 1)


def _static_mask(
    y_prev: Tensor,
    y_next: Tensor,
    flow_t_to_prev: Tensor,
    flow_t_to_next: Tensor,
    *,
    max_difference: float,
    erode_radius: int,
) -> Tensor:
    valid = flow_sampling_valid_mask(flow_t_to_prev) & flow_sampling_valid_mask(
        flow_t_to_next
    )
    support = ((y_next - y_prev).abs() <= max_difference) & valid
    if erode_radius > 0:
        kernel = 2 * erode_radius + 1
        rejected = F.max_pool2d(
            (~support).float(),
            kernel_size=kernel,
            stride=1,
            padding=erode_radius,
        )
        support = rejected <= 0.0
    return support.to(dtype=y_prev.dtype)


def _prepare_tau(reference: Tensor, tau: Tensor) -> Tensor:
    tau = tau.to(device=reference.device, dtype=reference.dtype)
    if tau.ndim == 0:
        tau = tau.view(1, 1, 1, 1)
    elif tau.ndim == 1:
        tau = tau.view(-1, 1, 1, 1)
    elif tau.ndim == 2:
        tau = tau.view(tau.shape[0], tau.shape[1], 1, 1)
    elif tau.ndim != 4:
        raise ValueError("tau must be scalar, [B], [B,1], or [B,1,H,W]")
    tau = tau.expand(-1, 1, reference.shape[-2], reference.shape[-1])
    if tau.shape[0] == 1 and reference.shape[0] > 1:
        tau = tau.expand(reference.shape[0], -1, -1, -1)
    expected = (
        reference.shape[0],
        1,
        reference.shape[-2],
        reference.shape[-1],
    )
    if tuple(tau.shape) != expected:
        raise ValueError("tau does not match the batch shape")
    return tau.clamp(0.0, 1.0)


def _prepare_temporal_span(
    reference: Tensor, temporal_span: Tensor
) -> Tensor:
    span = temporal_span.to(
        device=reference.device, dtype=reference.dtype
    ).reshape(-1)
    if span.numel() == 1 and reference.shape[0] > 1:
        span = span.expand(reference.shape[0])
    if span.numel() != reference.shape[0] or bool((span <= 0.0).any()):
        raise ValueError("temporal_span must contain one positive value per sample")
    return span


def _prepare_flow_pair(
    reference: Tensor,
    first: Tensor,
    second: Tensor,
    name: str,
) -> tuple[Tensor, Tensor]:
    expected = (
        reference.shape[0],
        2,
        reference.shape[-2],
        reference.shape[-1],
    )
    if tuple(first.shape) != expected or tuple(second.shape) != expected:
        raise ValueError(f"{name} flows must have shape {expected}")
    return (
        first.to(device=reference.device, dtype=reference.dtype),
        second.to(device=reference.device, dtype=reference.dtype),
    )


def _validate_inputs(
    y_prev: Tensor,
    y_next: Tensor,
    ir_prev: Tensor,
    ir_next: Tensor,
    fused_channels: int,
) -> None:
    if (
        y_prev.ndim != 4
        or y_prev.shape != y_next.shape
        or y_prev.shape[1] != fused_channels
    ):
        raise ValueError("fused endpoints must be matching BCHW tensors")
    expected_ir = (
        y_prev.shape[0],
        1,
        y_prev.shape[-2],
        y_prev.shape[-1],
    )
    if tuple(ir_prev.shape) != expected_ir or tuple(ir_next.shape) != expected_ir:
        raise ValueError(f"IR endpoints must have shape {expected_ir}")


def _num_groups(channels: int) -> int:
    for groups in (32, 16, 8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1
