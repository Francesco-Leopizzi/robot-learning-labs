"""Visuomotor network. Fill in the TODO. SpatialSoftmax is provided."""

import torch
import torch.nn as nn


class SpatialSoftmax(nn.Module):
    def __init__(self, temperature=1.0):
        super().__init__()
        self.temperature = temperature

    def forward(self, features):
        batch, channels, height, width = features.shape
        weights = torch.softmax(features.reshape(batch, channels, -1) / self.temperature, dim=-1)
        xs = torch.linspace(-1.0, 1.0, width, device=features.device, dtype=features.dtype)
        ys = torch.linspace(-1.0, 1.0, height, device=features.device, dtype=features.dtype)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        expected_x = torch.sum(weights * grid_x.reshape(-1), dim=-1)
        expected_y = torch.sum(weights * grid_y.reshape(-1), dim=-1)
        return torch.cat([expected_x, expected_y], dim=-1)


def _conv_side(image_size):
    side = int(image_size)
    for _ in range(3):
        side = (side + 2 - 3) // 2 + 1
    return side


class VisuomotorPolicy(nn.Module):
    """T1 TODO. Stride-2 CNN, a readout of the last feature map, then a 2-layer MLP.

    Three conv layers, each kernel 3, stride 2, padding 1, ReLU: 3*frame_stack -> 32 -> 64 -> 64.
    Readout, selected by `pool`:
      spatial: SpatialSoftmax, one (x, y) per channel, 128-D
      flatten: every activation, 64 * side * side. `_conv_side` is the side length
      max / avg: AdaptiveMaxPool2d(1) or AdaptiveAvgPool2d(1), 64-D
    If use_proprio, concatenate proprioception after normalizing with the registered
    mean and std. The MLP is Linear(fused, 256), ReLU, Linear(256, 256), ReLU,
    Linear(256, 2), Tanh. `fused` is the readout size plus 4 when proprioception is on.
    """

    def __init__(self, use_proprio, proprio_mean, proprio_std, image_size, frame_stack=1, pool="spatial"):
        super().__init__()
        self.use_proprio = bool(use_proprio)
        self.image_size = int(image_size)
        self.frame_stack = int(frame_stack)
        self.pool = pool
        self.register_buffer("proprio_mean", torch.as_tensor(proprio_mean, dtype=torch.float32))
        self.register_buffer("proprio_std", torch.as_tensor(proprio_std, dtype=torch.float32))
        # T1 TODO: self.conv, the readout for `pool`, self.mlp
        self.conv = nn.Sequential(
            nn.Conv2d(3 * self.frame_stack, 32,kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64,kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64,kernel_size=3, stride=2, padding=1),
            nn.ReLU()
            )
        # Visual feature readout
        if self.pool == "spatial":
            self.readout = SpatialSoftmax()
            visual_dim = 128

        elif self.pool == "flatten":
            self.readout = nn.Flatten()
            side = _conv_side(self.image_size)
            visual_dim = 64 * side * side

        elif self.pool == "max":
            self.readout = nn.Sequential(
                nn.AdaptiveMaxPool2d(1),
                nn.Flatten()
                )
            visual_dim = 64

        elif self.pool == "avg":
            self.readout = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten()
                )
            visual_dim = 64

        else:
            raise ValueError(f"Unknown pooling mode: {self.pool}")

        #raise NotImplementedError("T1 TODO: build the visuomotor network")
        # Determine the fused feature dimension
        fused_dim = visual_dim + (4 if self.use_proprio else 0)

        # Multi-layer perceptron
        self.mlp = nn.Sequential(
            nn.Linear(fused_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 2),
            nn.Tanh()
            )

    def forward(self, image, proprio):
        # Extract visual features
        features = self.conv(image)

        # Apply the selected readout
        features = self.readout(features)

        # Normalize and concatenate proprioception if enabled
        if self.use_proprio:
            proprio_norm = (
                proprio - self.proprio_mean
            ) / self.proprio_std

            features = torch.cat(
                [features, proprio_norm], dim=1
            )

        # Predict the action
        return self.mlp(features)
