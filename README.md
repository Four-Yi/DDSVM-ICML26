# DDSVM ICML 2026 Code

Minimal PyTorch implementation of **DDSVM: A Differentiable Framework for Deep Support Vector Machines with Iterative Geometry-Aware Optimization**.

DDSVM is a two-phase training framework for from-scratch image classification. Phase I trains a standard cross-entropy model until the representation is linearly separable enough for SVM fitting. Phase II bypasses the classifier head, repeatedly fits one-vs-rest linear SVMs on L2-normalized deep features, and updates the backbone with SVM-derived geometry targets. The SVM boundary acts as a dynamic teacher for representation learning.

The paper reports the strongest gains in low-data natural-image settings, where DDSVM reduces top-1 error by 5.6-8.3 percentage points over cross-entropy on CIFAR-10, CIFAR-100, and STL-10 reduced-data regimes.

## Paper

**Title:** DDSVM: A Differentiable Framework for Deep Support Vector Machines with Iterative Geometry-Aware Optimization  
**Authors:** Yirun Ding, Zhihui Lai  
**Venue:** Proceedings of the 43rd International Conference on Machine Learning, Seoul, South Korea, PMLR 306, 2026  
**Code:** https://github.com/Four-Yi/DDSVM-ICML26

Official links:

- ICML poster: https://icml.cc/virtual/2026/poster/61970
- OpenReview: https://openreview.net/forum?id=l6MbbwsWUs

## Installation

This repository is packaged as a small Python project. Python 3.10 or newer is required.

```bash
uv sync
```

If you do not use `uv`, install the package with pip:

```bash
python -m pip install -e .
```

Dependencies are declared in `pyproject.toml`: PyTorch, torchvision, NumPy, scikit-learn, and tqdm.

## Quick Start

Train DDSVM on CIFAR-10 with the paper-style defaults:

```bash
uv run ddsvm-train --method ddsvm --dataset cifar10 --model resnet18
```

Train the cross-entropy baseline:

```bash
uv run ddsvm-train --method ce --dataset cifar10 --model resnet18
```

Run a reduced-data CIFAR-10 experiment using 8% of the training split:

```bash
uv run ddsvm-train --method ddsvm --dataset cifar10 --model resnet18 --reduced-fraction 0.08
```

Use CPU explicitly:

```bash
uv run ddsvm-train --method ddsvm --dataset cifar10 --device cpu
```

## Supported Settings

Datasets:

- `cifar10`
- `cifar100`
- `svhn`
- `stl10`

Models:

- `resnet18`
- `resnet34`
- `cifar-resnet18`

Training methods:

- `ddsvm`: two-phase CE warm-up plus geometry-aware SVM refinement
- `ce`: cross-entropy baseline

## Method Details Implemented Here

The implementation follows the main DDSVM loop from the paper:

1. Train a backbone and classifier head with cross-entropy.
2. Enter Phase II when the selected accuracy metric reaches the switch threshold, which defaults to `0.95`.
3. Extract L2-normalized features from the backbone.
4. Fit one-vs-rest linear SVMs with scikit-learn.
5. Build a boundary bank containing class-wise SVM normals, norms, biases, and distance statistics.
6. Synthesize detached geometry targets using the squeeze direction, rest-class repulsion, and class-wise distance bounds.
7. Optionally generate geometric adversarial features with GAS.
8. Update only the feature extractor/backbone with an MSE geometry loss.

The default method hyperparameters match the paper description:

- Phase I epochs: `200`
- Phase II epochs: `10`
- Phase switch threshold: `0.95`
- Phase I learning rate: `0.1`
- Phase II learning rate: `1e-3`
- SVM regularization `C`: `0.01`
- Squeeze strength `theta`: `1.0`
- Squeeze power: `1.0`
- Rest-class repulsion `beta`: `0.1`
- Margin scaling `gamma`: `1.0`
- GAS strength `eps_adv`: `1.0`

## Command-Line Options

Common options:

```bash
ddsvm-train \
  --method ddsvm \
  --dataset cifar10 \
  --model resnet18 \
  --data-root data \
  --output-dir outputs \
  --batch-size 128 \
  --num-workers 4 \
  --seed 42
```

DDSVM-specific options include:

```bash
--phase1-epochs 200
--phase2-epochs 10
--phase-switch-acc 0.95
--phase-switch-metric train_acc
--phase1-lr 0.1
--phase2-lr 1e-3
--svm-c 0.01
--svm-max-iter 1000
--svm-tol 1e-6
--svm-reeval-epochs 50
--svm-refit-train-acc 0.95
--theta 1.0
--squeeze-power 1.0
--beta 0.1
--gamma 1.0
--eps-adv 1.0
```

For low-data experiments, use:

```bash
--reduced-fraction 0.08
```

The subset selection is seeded. `--subset-rng legacy` uses NumPy's legacy RNG behavior, while `--subset-rng default` uses `np.random.default_rng`.

## Outputs

Training writes checkpoints to `--output-dir`, which defaults to `outputs`.

DDSVM saves:

- `phase2_entry.pt`: model state at the Phase II transition
- `ddsvm_final.pt`: final model state, SVM boundary bank, and config

The CE baseline saves:

- `ce_final.pt`: final model state and config

## Repository Layout

```text
src/ddsvm/
  cli.py        command-line entry point
  config.py     training configuration dataclass
  data.py       dataset builders and reproducibility helpers
  models.py     ResNet and CIFAR-ResNet model builders
  svm_bank.py   one-vs-rest linear SVM boundary bank
  targets.py    DDSVM target synthesis and GAS loss helpers
  trainer.py    CE and DDSVM training loops
tests/
  test_targets.py
```

## Citation

If you use this code or build on DDSVM, please cite:

```bibtex
@inproceedings{ding2026ddsvm,
  title = {DDSVM: A Differentiable Framework for Deep Support Vector Machines with Iterative Geometry-Aware Optimization},
  author = {Ding, Yirun and Lai, Zhihui},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  year = {2026},
  address = {Seoul, South Korea},
  publisher = {PMLR},
  volume = {306}
}
```

## License

This project is released under the MIT License. See [LICENSE](LICENSE).
