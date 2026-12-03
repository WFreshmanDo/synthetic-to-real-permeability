"""CNN regressors for permeability prediction from two-dimensional pore masks."""

from __future__ import annotations

import torch
import torch.nn as nn


def _group_norm(channels: int) -> nn.GroupNorm:
    """Select a GroupNorm group count that divides the channel count."""
    groups = min(8, channels)
    while channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class ConvNormAct(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
    ) -> None:
        padding = kernel_size // 2
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False,
            ),
            _group_norm(out_channels),
            nn.SiLU(inplace=True),
        )


class ResidualBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.conv1 = ConvNormAct(in_channels, out_channels, stride=stride)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Sequential(
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            _group_norm(out_channels),
        )
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                _group_norm(out_channels),
            )
        else:
            self.shortcut = nn.Identity()
        self.activation = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        x = self.conv1(x)
        x = self.dropout(x)
        x = self.conv2(x)
        return self.activation(x + residual)


class ImageOnlyResidualPermeabilityCNN(nn.Module):
    """Residual CNN that predicts permeability from a binary pore image."""

    def __init__(
        self,
        in_channels: int = 1,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.stem = ConvNormAct(in_channels, 32, kernel_size=5, stride=2)
        self.encoder = nn.Sequential(
            ResidualBlock(32, 32, dropout=dropout * 0.5),
            ResidualBlock(32, 64, stride=2, dropout=dropout * 0.5),
            ResidualBlock(64, 64, dropout=dropout * 0.5),
            ResidualBlock(64, 128, stride=2, dropout=dropout),
            ResidualBlock(128, 128, dropout=dropout),
            ResidualBlock(128, 192, stride=2, dropout=dropout),
            ResidualBlock(192, 192, dropout=dropout),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        regression_input_dim = 192 * 2
        self.regressor = nn.Sequential(
            nn.LayerNorm(regression_input_dim),
            nn.Linear(regression_input_dim, 256),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        learned = self.stem(x)
        learned = self.encoder(learned)
        pooled = torch.cat(
            [
                self.avg_pool(learned).flatten(1),
                self.max_pool(learned).flatten(1),
            ],
            dim=1,
        )
        return self.regressor(pooled)


class ResidualPermeabilityCNN(nn.Module):
    """Residual CNN that combines an image with four standardized descriptors.

    The image has shape (batch, 1, height, width), with one for pores and
    zero for solids. Pass the throat-size proxy, x and y
    interface densities, and left-to-right connected porosity in that order.
    """

    selected_feature_count = 4

    def __init__(
        self,
        in_channels: int = 1,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.stem = ConvNormAct(in_channels, 32, kernel_size=5, stride=2)
        self.encoder = nn.Sequential(
            ResidualBlock(32, 32, dropout=dropout * 0.5),
            ResidualBlock(32, 64, stride=2, dropout=dropout * 0.5),
            ResidualBlock(64, 64, dropout=dropout * 0.5),
            ResidualBlock(64, 128, stride=2, dropout=dropout),
            ResidualBlock(128, 128, dropout=dropout),
            ResidualBlock(128, 192, stride=2, dropout=dropout),
            ResidualBlock(192, 192, dropout=dropout),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        regression_input_dim = 192 * 2 + self.selected_feature_count
        self.regressor = nn.Sequential(
            nn.LayerNorm(regression_input_dim),
            nn.Linear(regression_input_dim, 256),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor, selected_features: torch.Tensor) -> torch.Tensor:
        if selected_features.shape[-1] != self.selected_feature_count:
            raise ValueError(
                "selected_features must have "
                f"{self.selected_feature_count} columns."
            )
        learned = self.stem(x)
        learned = self.encoder(learned)
        pooled = torch.cat(
            [
                self.avg_pool(learned).flatten(1),
                self.max_pool(learned).flatten(1),
            ],
            dim=1,
        )
        return self.regressor(torch.cat([pooled, selected_features], dim=1))


class CorrelationSelectedPhysicsFeatureCNN(ResidualPermeabilityCNN):
    """Structure-informed CNN with selected scalar inputs."""


__all__ = [
    "ImageOnlyResidualPermeabilityCNN",
    "ResidualPermeabilityCNN",
    "CorrelationSelectedPhysicsFeatureCNN",
]
