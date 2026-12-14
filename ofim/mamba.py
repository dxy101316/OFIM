from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class SpatialMambaBlock(nn.Module):
    def __init__(
        self,
        *,
        channels: int,
        d_state: int,
        d_conv: int,
        expand: int,
    ) -> None:
        super().__init__()
        if min(channels, d_state, d_conv, expand) <= 0:
            raise ValueError("Mamba dimensions must be positive")
        mamba_cls = _load_mamba_class()
        self.norm = nn.LayerNorm(channels)
        self.mamba = mamba_cls(
            d_model=channels,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        self.ffn_norm = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            nn.Linear(channels, channels * 2),
            nn.GELU(),
            nn.Linear(channels * 2, channels),
        )

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4:
            raise ValueError(f"SpatialMambaBlock expects BCHW input, got {tuple(x.shape)}")
        batch, channels, height, width = x.shape
        row = x.permute(0, 2, 3, 1).reshape(batch, height * width, channels).contiguous()
        column = x.permute(0, 3, 2, 1).reshape(batch, width * height, channels).contiguous()

        row_forward = _run_mamba(self.mamba, self.norm(row))
        row_reverse = _reverse_scan(self.mamba, self.norm, row)
        column_forward = _run_mamba(self.mamba, self.norm(column))
        column_reverse = _reverse_scan(self.mamba, self.norm, column)

        row_forward = row_forward.reshape(batch, height, width, channels).permute(0, 3, 1, 2)
        row_reverse = row_reverse.reshape(batch, height, width, channels).permute(0, 3, 1, 2)
        column_forward = column_forward.reshape(batch, width, height, channels).permute(0, 3, 2, 1)
        column_reverse = column_reverse.reshape(batch, width, height, channels).permute(0, 3, 2, 1)
        mixed = 0.25 * (row_forward + row_reverse + column_forward + column_reverse)
        output = x + mixed
        output_tokens = output.permute(0, 2, 3, 1)
        output_tokens = output_tokens + self.ffn(self.ffn_norm(output_tokens))
        return output_tokens.permute(0, 3, 1, 2).contiguous()


class SpatialMambaFlowHead(nn.Module):
    def __init__(
        self,
        *,
        in_channels: int,
        channels: int,
        out_channels: int,
        downsample: int,
        d_state: int,
        d_conv: int,
        expand: int,
        depth: int,
    ) -> None:
        super().__init__()
        if min(in_channels, channels, out_channels, downsample, depth) <= 0:
            raise ValueError("SpatialMambaFlowHead dimensions must be positive")
        self.downsample = int(downsample)
        self.input_proj = nn.Sequential(
            nn.Conv2d(in_channels, channels, 3, padding=1),
            nn.GroupNorm(_num_groups(channels), channels),
            nn.SiLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            *[
                SpatialMambaBlock(
                    channels=channels,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                )
                for _ in range(int(depth))
            ]
        )
        self.head = nn.Conv2d(channels, int(out_channels), 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: Tensor) -> Tensor:
        output_size = x.shape[-2:]
        reduced_size = (
            max((output_size[0] + self.downsample - 1) // self.downsample, 1),
            max((output_size[1] + self.downsample - 1) // self.downsample, 1),
        )
        evidence = F.adaptive_avg_pool2d(x, reduced_size)
        hidden = self.input_proj(evidence)
        raw = self.head(self.blocks(hidden))
        return F.interpolate(raw, size=output_size, mode="bilinear", align_corners=False)


def _reverse_scan(mamba: nn.Module, norm: nn.LayerNorm, sequence: Tensor) -> Tensor:
    reversed_sequence = sequence.flip(dims=(1,)).contiguous()
    return _run_mamba(mamba, norm(reversed_sequence)).flip(dims=(1,)).contiguous()


def _run_mamba(mamba: nn.Module, sequence: Tensor) -> Tensor:
    if sequence.device.type != "cpu":
        return mamba(sequence)
    return _mamba_cpu_reference(mamba, sequence)


def _mamba_cpu_reference(mamba: nn.Module, hidden_states: Tensor) -> Tensor:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_ref

    batch, sequence_length, _ = hidden_states.shape
    xz = F.linear(hidden_states, mamba.in_proj.weight, mamba.in_proj.bias).transpose(1, 2)
    x, z = xz.chunk(2, dim=1)
    x = mamba.act(mamba.conv1d(x)[..., :sequence_length])

    projected = mamba.x_proj(x.transpose(1, 2).reshape(batch * sequence_length, -1))
    dt, state_b, state_c = torch.split(
        projected,
        [mamba.dt_rank, mamba.d_state, mamba.d_state],
        dim=-1,
    )
    dt = F.linear(dt, mamba.dt_proj.weight).reshape(
        batch,
        sequence_length,
        mamba.d_inner,
    ).transpose(1, 2)
    state_b = state_b.reshape(batch, sequence_length, mamba.d_state).transpose(1, 2).contiguous()
    state_c = state_c.reshape(batch, sequence_length, mamba.d_state).transpose(1, 2).contiguous()
    state_a = -torch.exp(mamba.A_log.float())

    output = selective_scan_ref(
        x,
        dt,
        state_a,
        state_b,
        state_c,
        mamba.D.float(),
        z=z,
        delta_bias=mamba.dt_proj.bias.float(),
        delta_softplus=True,
    )
    return mamba.out_proj(output.transpose(1, 2))


def _load_mamba_class():
    try:
        from mamba_ssm import Mamba
    except Exception as exc:
        raise RuntimeError(
            "Spatial Mamba requires a working mamba_ssm installation with its "
            "selective-scan kernels"
        ) from exc
    return Mamba


def _num_groups(channels: int) -> int:
    groups = min(8, channels)
    while channels % groups:
        groups -= 1
    return groups
