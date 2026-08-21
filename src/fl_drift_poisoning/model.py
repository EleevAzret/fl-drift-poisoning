from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy

import numpy as np
import torch
from torch import nn


class CompactCNN(nn.Module):
    def __init__(self, classes: int = 5) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(3, 32, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Conv1d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Linear(64, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != 3:
            raise ValueError("Expected input shaped [batch, time, 3]")
        features = self.features(x.transpose(1, 2)).squeeze(-1)
        return self.classifier(features)


def state_to_vector(model: nn.Module) -> np.ndarray:
    tensors = [parameter.detach().cpu().reshape(-1) for parameter in model.parameters()]
    return torch.cat(tensors).numpy().astype(np.float64, copy=True)


def vector_to_state(model: nn.Module, vector: np.ndarray) -> OrderedDict[str, torch.Tensor]:
    vector_tensor = torch.as_tensor(vector)
    output: OrderedDict[str, torch.Tensor] = OrderedDict()
    position = 0
    for name, parameter in model.named_parameters():
        count = parameter.numel()
        part = vector_tensor[position : position + count]
        if part.numel() != count:
            raise ValueError("Parameter vector has the wrong length")
        output[name] = part.reshape(parameter.shape).to(dtype=parameter.dtype)
        position += count
    if position != vector_tensor.numel():
        raise ValueError("Parameter vector has trailing values")
    return output


def load_vector(model: nn.Module, vector: np.ndarray) -> None:
    state = model.state_dict()
    state.update(vector_to_state(model, vector))
    model.load_state_dict(state)


def local_update(
    global_model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    *,
    learning_rate: float,
    local_steps: int = 1,
    device: str = "cpu",
) -> np.ndarray:
    """Train on one batch; optimiser state is reset at each participation."""
    if local_steps <= 0:
        raise ValueError("local_steps must be positive")
    local_model = deepcopy(global_model).to(device)
    local_model.train()
    optimizer = torch.optim.Adam(local_model.parameters(), lr=learning_rate)
    loss_fn = nn.CrossEntropyLoss()
    features = torch.as_tensor(x, dtype=torch.float32, device=device)
    labels = torch.as_tensor(y, dtype=torch.long, device=device)
    before = state_to_vector(local_model)
    for _ in range(local_steps):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(local_model(features), labels)
        loss.backward()
        optimizer.step()
    return state_to_vector(local_model) - before


@torch.no_grad()
def predict(model: nn.Module, x: np.ndarray, device: str = "cpu") -> np.ndarray:
    model.eval()
    logits = model(torch.as_tensor(x, dtype=torch.float32, device=device))
    return logits.argmax(dim=1).cpu().numpy()
