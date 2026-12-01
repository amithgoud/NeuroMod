"""Baseline classifier with static hidden gain and oracle input gating."""
import torch
from torch import nn

from .data import INFORMATIVE, WIDTH


class Baseline(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(WIDTH, 64)
        self.second = nn.Linear(64, 32)
        self.output = nn.Linear(32, 2)

    def forward(self, x):
        return self.output(torch.tanh(self.second(torch.tanh(self.first(x)))))


class Modulated(Baseline):
    def __init__(self, gain: float, suppression: float):
        super().__init__()
        self.gain = gain
        mask = torch.ones(WIDTH)
        mask[INFORMATIVE:] = 1 - suppression
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x):
        hidden = torch.tanh(self.gain * self.first(x * self.mask))
        return self.output(torch.tanh(self.gain * self.second(hidden)))


def optimizer(model: nn.Module, base_lr: float, multiplier: float):
    return torch.optim.SGD(model.parameters(), lr=base_lr * multiplier)
