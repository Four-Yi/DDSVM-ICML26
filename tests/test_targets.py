import numpy as np
import torch

from ddsvm.svm_bank import BoundaryBank
from ddsvm.targets import bank_tensors, ddsvm_loss, synthesize_targets


def test_synthesize_targets_shape_and_detach():
    bank = BoundaryBank(
        weights=np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        norms=np.asarray([1.0, 1.0], dtype=np.float32),
        bias=np.asarray([0.0, 0.0], dtype=np.float32),
        d_min=np.asarray([0.0, 0.0], dtype=np.float32),
        d_max=np.asarray([1.0, 1.0], dtype=np.float32),
    )
    features = torch.tensor([[0.8, 0.6], [0.6, 0.8]], requires_grad=True)
    labels = torch.tensor([0, 1])

    targets = synthesize_targets(
        features,
        labels,
        bank_tensors(bank, torch.device("cpu")),
        theta=1.0,
        squeeze_power=1.0,
        beta=0.1,
        gamma=1.0,
    )

    assert targets.shape == features.shape
    assert not targets.requires_grad
    loss = ddsvm_loss(features, targets)
    loss.backward()
    assert features.grad is not None
