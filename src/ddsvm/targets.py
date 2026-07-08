from __future__ import annotations

import torch
import torch.nn.functional as F

from ddsvm.svm_bank import BoundaryBank


def bank_tensors(bank: BoundaryBank, device: torch.device):
    return {
        "weights": torch.as_tensor(bank.weights, device=device),
        "norms": torch.as_tensor(bank.norms, device=device),
        "bias": torch.as_tensor(bank.bias, device=device),
        "d_min": torch.as_tensor(bank.d_min, device=device),
        "d_max": torch.as_tensor(bank.d_max, device=device),
    }


def synthesize_targets(
    features_hat: torch.Tensor,
    labels: torch.Tensor,
    bank: dict[str, torch.Tensor],
    theta: float,
    squeeze_power: float,
    beta: float,
    gamma: float,
) -> torch.Tensor:
    weights = bank["weights"]
    norms = bank["norms"]
    bias = bank["bias"]
    d_min = bank["d_min"]
    d_max = bank["d_max"]

    w_y = weights[labels]
    norm_y = norms[labels]
    score = torch.sum(w_y * norm_y.unsqueeze(1) * features_hat, dim=1) + bias[labels]
    dist = score / norm_y
    lo = d_min[labels]
    hi = d_max[labels]
    rho = (hi - dist) / torch.clamp(hi - lo, min=1e-6)
    magnitude = theta * torch.sign(rho) * torch.abs(rho).pow(squeeze_power) * (lo - hi / gamma)

    mean_rest = (weights.sum(dim=0, keepdim=True) - w_y) / max(weights.shape[0] - 1, 1)
    direction = F.normalize(w_y - beta * mean_rest, dim=1)
    return (features_hat - magnitude.unsqueeze(1) * direction).detach()


def geometric_adversarial_features(
    features_hat: torch.Tensor,
    labels: torch.Tensor,
    bank: dict[str, torch.Tensor],
    eps_adv: float,
) -> torch.Tensor:
    if eps_adv <= 0:
        return features_hat
    w_y = bank["weights"][labels]
    delta = -eps_adv * torch.sign(w_y)
    return F.normalize(features_hat + delta, dim=1)


def ddsvm_loss(active_features: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(active_features, targets)
