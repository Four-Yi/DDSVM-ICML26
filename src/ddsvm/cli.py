from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ddsvm.config import DDSVMConfig
from ddsvm.data import build_loaders, seed_everything
from ddsvm.models import build_model
from ddsvm.trainer import train_ce_baseline, train_ddsvm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train DDSVM on image classification datasets.")
    parser.add_argument("--method", default="ddsvm", choices=["ddsvm", "ce"])
    parser.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100", "svhn", "stl10"])
    parser.add_argument("--model", default="resnet18", choices=["resnet18", "resnet34", "cifar-resnet18"])
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--model-load-path", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reduced-fraction", type=float, default=None)
    parser.add_argument("--subset-rng", default="legacy", choices=["legacy", "default"])
    parser.add_argument("--output-classes", type=int, default=None)
    parser.add_argument("--phase1-epochs", type=int, default=200)
    parser.add_argument("--phase2-epochs", type=int, default=10)
    parser.add_argument("--phase-switch-acc", type=float, default=0.95)
    parser.add_argument(
        "--phase-switch-metric",
        default="train_acc",
        choices=["train_acc", "test_acc", "val_acc"],
    )
    parser.add_argument("--phase1-lr", type=float, default=0.1)
    parser.add_argument("--phase2-lr", type=float, default=1e-3)
    parser.add_argument("--svm-c", type=float, default=0.01)
    parser.add_argument("--svm-max-iter", type=int, default=1000)
    parser.add_argument("--svm-tol", type=float, default=1e-6)
    parser.add_argument("--svm-reeval-epochs", type=int, default=50)
    parser.add_argument("--svm-refit-train-acc", type=float, default=0.95)
    parser.add_argument("--no-gate-svm-refit", action="store_true")
    parser.add_argument("--no-freeze-bn-phase2", action="store_true")
    parser.add_argument("--theta", type=float, default=1.0)
    parser.add_argument("--squeeze-power", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--eps-adv", type=float, default=1.0)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = DDSVMConfig(
        dataset=args.dataset,
        data_root=args.data_root,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        reduced_fraction=args.reduced_fraction,
        subset_rng=args.subset_rng,
        output_classes=args.output_classes,
        phase1_epochs=args.phase1_epochs,
        phase2_epochs=args.phase2_epochs,
        phase_switch_acc=args.phase_switch_acc,
        phase_switch_metric=args.phase_switch_metric,
        phase1_lr=args.phase1_lr,
        phase2_lr=args.phase2_lr,
        svm_c=args.svm_c,
        svm_max_iter=args.svm_max_iter,
        svm_tol=args.svm_tol,
        svm_reeval_epochs=args.svm_reeval_epochs,
        svm_refit_train_acc=args.svm_refit_train_acc,
        gate_svm_refit=not args.no_gate_svm_refit,
        freeze_bn_phase2=not args.no_freeze_bn_phase2,
        theta=args.theta,
        squeeze_power=args.squeeze_power,
        beta=args.beta,
        gamma=args.gamma,
        eps_adv=args.eps_adv,
        device=args.device,
    )
    seed_everything(cfg.seed)
    loaders = build_loaders(
        cfg.dataset,
        cfg.data_root,
        cfg.batch_size,
        cfg.num_workers,
        cfg.reduced_fraction,
        cfg.seed,
        cfg.subset_rng,
    )
    model_num_classes = cfg.output_classes or loaders.num_classes
    model = build_model(args.model, model_num_classes)
    if args.model_load_path is not None:
        checkpoint = torch.load(args.model_load_path, map_location="cpu", weights_only=False)
        state_dict = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
        model.load_state_dict(state_dict, strict=True)
        print(f"loaded model from {args.model_load_path}")
    if args.method == "ce":
        train_ce_baseline(model, loaders.train, loaders.test, cfg)
    else:
        train_ddsvm(model, loaders.train, loaders.test, loaders.num_classes, cfg)


if __name__ == "__main__":
    main()
