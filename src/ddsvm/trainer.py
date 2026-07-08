from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import AdamW, SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from ddsvm.config import DDSVMConfig
from ddsvm.svm_bank import BoundaryBank, decision_scores, fit_ovr_bank
from ddsvm.targets import (
    bank_tensors,
    ddsvm_loss,
    geometric_adversarial_features,
    synthesize_targets,
)


def train_ddsvm(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    num_classes: int,
    cfg: DDSVMConfig,
) -> None:
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    model.to(device)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    switch_metric = "test_acc" if cfg.phase_switch_metric == "val_acc" else cfg.phase_switch_metric

    if cfg.phase1_epochs > 0:
        optimizer = SGD(
            model.parameters(),
            lr=cfg.phase1_lr,
            momentum=cfg.momentum,
            weight_decay=cfg.weight_decay,
            nesterov=cfg.nesterov,
        )
        scheduler = CosineAnnealingLR(optimizer, T_max=cfg.phase1_epochs)

        for epoch in range(cfg.phase1_epochs):
            ce_loss, train_acc = train_ce_epoch(model, train_loader, optimizer, device)
            test_acc = evaluate(model, test_loader, device)
            scheduler.step()
            trigger_value = train_acc if switch_metric == "train_acc" else test_acc
            print(
                f"phase1 epoch={epoch + 1:03d} loss={ce_loss:.4f} "
                f"train_acc={train_acc:.4f} test_acc={test_acc:.4f} "
                f"trigger_{switch_metric}={trigger_value:.4f}"
            )
            if trigger_value >= cfg.phase_switch_acc:
                print(
                    f"switching to phase2: {switch_metric}={trigger_value:.4f} "
                    f">= {cfg.phase_switch_acc:.4f}"
                )
                break
    else:
        print("phase1 skipped")

    phase2_entry_path = cfg.output_dir / "phase2_entry.pt"
    torch.save({"model": model.state_dict(), "config": cfg.__dict__}, phase2_entry_path)
    print(f"saved phase2 entry {phase2_entry_path}")

    bank = refit_svm_bank(model, train_loader, num_classes, cfg, device)
    initial_svm_train_acc = evaluate_svm(model, train_loader, bank, device)
    initial_svm_test_acc = evaluate_svm(model, test_loader, bank, device)
    initial_nn_test_acc = evaluate(model, test_loader, device)
    print(
        f"phase2 initial svm_train_acc={initial_svm_train_acc:.4f} "
        f"svm_test_acc={initial_svm_test_acc:.4f} nn_test_acc={initial_nn_test_acc:.4f}"
    )
    optimizer = AdamW(phase2_parameters(model), lr=cfg.phase2_lr, weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.phase2_epochs)
    epochs_since_svm_fit = 0

    for epoch in range(cfg.phase2_epochs):
        if epochs_since_svm_fit >= cfg.svm_reeval_epochs:
            svm_train_acc = evaluate_svm(model, train_loader, bank, device)
            if (not cfg.gate_svm_refit) or svm_train_acc >= cfg.svm_refit_train_acc:
                print(
                    f"refitting svm: svm_train_acc={svm_train_acc:.4f} "
                    f"threshold={cfg.svm_refit_train_acc:.4f}"
                )
                bank = refit_svm_bank(model, train_loader, num_classes, cfg, device)
                epochs_since_svm_fit = 0
            else:
                print(
                    f"waiting svm refit: svm_train_acc={svm_train_acc:.4f} "
                    f"< {cfg.svm_refit_train_acc:.4f}"
                )

        loss, batch_svm_train_acc = train_geometry_epoch(
            model, train_loader, optimizer, bank, cfg, device
        )
        svm_train_acc = evaluate_svm(model, train_loader, bank, device)
        svm_test_acc = evaluate_svm(model, test_loader, bank, device)
        nn_test_acc = evaluate(model, test_loader, device)
        scheduler.step()
        epochs_since_svm_fit += 1
        print(
            f"phase2 epoch={epoch + 1:03d} loss={loss:.4f} "
            f"batch_svm_train_acc={batch_svm_train_acc:.4f} "
            f"svm_train_acc={svm_train_acc:.4f} svm_test_acc={svm_test_acc:.4f} "
            f"nn_test_acc={nn_test_acc:.4f}"
        )

    save_path = cfg.output_dir / "ddsvm_final.pt"
    torch.save(
        {"model": model.state_dict(), "svm_bank": bank, "config": cfg.__dict__},
        save_path,
    )
    print(f"saved {save_path}")


def refit_svm_bank(
    model: nn.Module,
    train_loader: DataLoader,
    num_classes: int,
    cfg: DDSVMConfig,
    device: torch.device,
) -> BoundaryBank:
    features, labels = extract_features(model, train_loader, device)
    bank = fit_ovr_bank(
        features,
        labels,
        num_classes,
        cfg.svm_c,
        cfg.svm_max_iter,
        cfg.svm_tol,
        cfg.seed,
    )
    train_acc = float(np.mean(np.argmax(decision_scores(features, bank), axis=1) == labels))
    print(f"svm refit complete: train_acc={train_acc:.4f}")
    return bank


def train_ce_baseline(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    cfg: DDSVMConfig,
) -> None:
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    model.to(device)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    optimizer = SGD(
        model.parameters(),
        lr=cfg.phase1_lr,
        momentum=cfg.momentum,
        weight_decay=cfg.weight_decay,
        nesterov=cfg.nesterov,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.phase1_epochs)

    for epoch in range(cfg.phase1_epochs):
        ce_loss, train_acc = train_ce_epoch(model, train_loader, optimizer, device)
        test_acc = evaluate(model, test_loader, device)
        scheduler.step()
        print(
            f"ce epoch={epoch + 1:03d} loss={ce_loss:.4f} "
            f"train_acc={train_acc:.4f} test_acc={test_acc:.4f}"
        )

    save_path = cfg.output_dir / "ce_final.pt"
    torch.save({"model": model.state_dict(), "config": cfg.__dict__}, save_path)
    print(f"saved {save_path}")


def train_ce_epoch(model: nn.Module, loader: DataLoader, optimizer, device: torch.device):
    model.train()
    total_loss = 0.0
    correct = 0
    seen = 0
    for x, y in tqdm(loader, desc="phase1", leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item()) * x.shape[0]
        correct += int((logits.argmax(dim=1) == y).sum().item())
        seen += x.shape[0]
    return total_loss / seen, correct / seen


def train_geometry_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer,
    bank,
    cfg: DDSVMConfig,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    if cfg.freeze_bn_phase2:
        freeze_batchnorm_stats(model)
    tensor_bank = bank_tensors(bank, device)
    total_loss = 0.0
    total_svm_correct = 0
    seen = 0
    for x, y in tqdm(loader, desc="phase2", leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        raw_features = model.forward_features(x)
        features_hat = F.normalize(raw_features, dim=1)
        targets = synthesize_targets(
            features_hat,
            y,
            tensor_bank,
            theta=cfg.theta,
            squeeze_power=cfg.squeeze_power,
            beta=cfg.beta,
            gamma=cfg.gamma,
        )
        active = geometric_adversarial_features(features_hat, y, tensor_bank, cfg.eps_adv)
        loss = ddsvm_loss(active, targets)
        with torch.no_grad():
            scores = features_hat @ (tensor_bank["weights"] * tensor_bank["norms"].unsqueeze(1)).t()
            scores = scores + tensor_bank["bias"]
            total_svm_correct += int((scores.argmax(dim=1) == y).sum().item())
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item()) * x.shape[0]
        seen += x.shape[0]
    return total_loss / seen, total_svm_correct / seen


def freeze_batchnorm_stats(module: nn.Module) -> None:
    for child in module.modules():
        if isinstance(child, nn.modules.batchnorm._BatchNorm):
            child.eval()


def phase2_parameters(model: nn.Module):
    if hasattr(model, "backbone"):
        return model.backbone.parameters()
    if hasattr(model, "feature_extractor"):
        return model.feature_extractor.parameters()
    return [p for name, p in model.named_parameters() if "classifier" not in name and "fc" not in name]


@torch.no_grad()
def extract_features(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    features = []
    labels = []
    for x, y in tqdm(loader, desc="extract", leave=False):
        x = x.to(device, non_blocking=True)
        raw_features = model.forward_features(x)
        features.append(F.normalize(raw_features, dim=1).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(features, axis=0), np.concatenate(labels, axis=0)


@torch.no_grad()
def evaluate_svm(
    model: nn.Module,
    loader: DataLoader,
    bank: BoundaryBank,
    device: torch.device,
) -> float:
    features, labels = extract_features(model, loader, device)
    preds = np.argmax(decision_scores(features, bank), axis=1)
    return float(np.mean(preds == labels))


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    seen = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        correct += int((logits.argmax(dim=1) == y).sum().item())
        seen += x.shape[0]
    return correct / seen
