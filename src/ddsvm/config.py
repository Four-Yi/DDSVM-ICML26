from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DDSVMConfig:
    dataset: str = "cifar10"
    data_root: Path = Path("data")
    output_dir: Path = Path("outputs")
    batch_size: int = 128
    num_workers: int = 4
    seed: int = 42
    reduced_fraction: float | None = None
    subset_rng: str = "legacy"
    output_classes: int | None = None

    phase1_epochs: int = 200
    phase2_epochs: int = 10
    phase_switch_acc: float = 0.95
    phase_switch_metric: str = "train_acc"
    phase1_lr: float = 0.1
    phase2_lr: float = 1e-3
    momentum: float = 0.9
    nesterov: bool = True
    weight_decay: float = 5e-4

    svm_c: float = 0.01
    svm_max_iter: int = 1000
    svm_tol: float = 1e-6
    svm_reeval_epochs: int = 50
    svm_refit_train_acc: float = 0.95
    gate_svm_refit: bool = True
    freeze_bn_phase2: bool = True
    theta: float = 1.0
    squeeze_power: float = 1.0
    beta: float = 0.1
    gamma: float = 1.0
    eps_adv: float = 1.0

    device: str = "cuda"
