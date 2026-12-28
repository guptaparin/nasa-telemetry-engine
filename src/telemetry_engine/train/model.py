"""The causal one-step forecaster (design §5.4). One model per spacecraft."""

import torch
from torch import nn
from torch.nn import functional as F

HIDDEN = 32
KERNEL = 3
DILATIONS = (1, 2, 4, 8, 16)


class Block(nn.Module):
    """Two causal convolutions with a residual connection."""

    def __init__(self, dilation: int):
        super().__init__()
        self.pad = (KERNEL - 1) * dilation  # on the left only, so nothing looks ahead
        self.conv1 = nn.Conv1d(HIDDEN, HIDDEN, KERNEL, dilation=dilation)
        self.conv2 = nn.Conv1d(HIDDEN, HIDDEN, KERNEL, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.conv1(F.pad(x, (self.pad, 0))))
        y = F.relu(self.conv2(F.pad(y, (self.pad, 0))))
        return x + y


class TCN(nn.Module):
    """(batch, 1 + n_cmd, 128) -> (batch, 1): the next scaled value."""

    def __init__(self, n_cmd: int):
        super().__init__()
        self.inlet = nn.Conv1d(1 + n_cmd, HIDDEN, 1)
        self.blocks = nn.Sequential(*[Block(d) for d in DILATIONS])
        self.head = nn.Linear(HIDDEN, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.blocks(self.inlet(x))[:, :, -1])


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
