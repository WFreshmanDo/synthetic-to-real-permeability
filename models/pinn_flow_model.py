"""CNN field predictor for steady-state flow PINN training."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _group_norm(channels: int) -> nn.GroupNorm:
    groups = min(8, channels)
    while channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float) -> None:
        super().__init__()
        self.shortcut = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        )
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            _group_norm(out_channels),
            nn.SiLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            _group_norm(out_channels),
        )
        self.activation = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.layers(x) + self.shortcut(x))


class DownBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.MaxPool2d(kernel_size=2),
            ConvBlock(in_channels, out_channels, dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class UpBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.reduce = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.conv = ConvBlock(out_channels + skip_channels, out_channels, dropout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(
            x,
            size=skip.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        x = self.reduce(x)
        return self.conv(torch.cat([x, skip], dim=1))


class SteadyStateFlowPINNCNN(nn.Module):
    """U-Net style CNN that predicts steady pressure and velocity fields.

    The network maps a binary pore image ``(1, H, W)`` to pressure,
    horizontal velocity, and vertical velocity.
    """

    output_names = ("pressure", "velocity_x", "velocity_y")

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 32,
        dropout: float = 0.05,
        pressure_in: float = 1.0,
        pressure_out: float = 0.0,
        use_coordinate_channels: bool = True,
        hard_solid_velocity: bool = True,
    ) -> None:
        super().__init__()
        self.pressure_in = float(pressure_in)
        self.pressure_out = float(pressure_out)
        self.use_coordinate_channels = bool(use_coordinate_channels)
        self.hard_solid_velocity = bool(hard_solid_velocity)
        network_in_channels = in_channels + 2 if self.use_coordinate_channels else in_channels
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8

        self.stem = ConvBlock(network_in_channels, c1, dropout)
        self.down1 = DownBlock(c1, c2, dropout)
        self.down2 = DownBlock(c2, c3, dropout)
        self.down3 = DownBlock(c3, c4, dropout)

        self.up2 = UpBlock(c4, c3, c3, dropout)
        self.up1 = UpBlock(c3, c2, c2, dropout)
        self.up0 = UpBlock(c2, c1, c1, dropout)
        self.head = nn.Conv2d(c1, len(self.output_names), kernel_size=1)
        self._reset_output_head()

    def _reset_output_head(self) -> None:
        """Start from linear pressure drop and no-flow velocity."""
        with torch.no_grad():
            self.head.weight.zero_()
            if self.head.bias is not None:
                self.head.bias.zero_()

    def _pressure_ramp(self, output: torch.Tensor) -> torch.Tensor:
        width = output.shape[-1]
        x = torch.linspace(
            0.0,
            1.0,
            width,
            device=output.device,
            dtype=output.dtype,
        ).view(1, 1, 1, width)
        ramp = self.pressure_in + (self.pressure_out - self.pressure_in) * x
        envelope = 4.0 * x * (1.0 - x)
        pressure = ramp + envelope * output[:, 0:1]
        return torch.cat([pressure, output[:, 1:]], dim=1)

    def _with_coordinate_channels(self, x: torch.Tensor) -> torch.Tensor:
        if not self.use_coordinate_channels:
            return x
        batch_size, _channels, height, width = x.shape
        x_coord = torch.linspace(
            0.0,
            1.0,
            width,
            device=x.device,
            dtype=x.dtype,
        ).view(1, 1, 1, width).expand(batch_size, 1, height, width)
        y_coord = torch.linspace(
            0.0,
            1.0,
            height,
            device=x.device,
            dtype=x.dtype,
        ).view(1, 1, height, 1).expand(batch_size, 1, height, width)
        return torch.cat([x, x_coord, y_coord], dim=1)

    def _mask_solid_velocity(self, output: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
        if not self.hard_solid_velocity:
            return output
        fluid = (image[:, 0:1] > 0.5).to(dtype=output.dtype)
        velocity = output[:, 1:] * fluid
        return torch.cat([output[:, 0:1], velocity], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        image = x
        x = self._with_coordinate_channels(x)
        skip0 = self.stem(x)
        skip1 = self.down1(skip0)
        skip2 = self.down2(skip1)
        encoded = self.down3(skip2)

        decoded = self.up2(encoded, skip2)
        decoded = self.up1(decoded, skip1)
        decoded = self.up0(decoded, skip0)
        output = self._pressure_ramp(self.head(decoded))
        return self._mask_solid_velocity(output, image)


__all__ = ["SteadyStateFlowPINNCNN"]
