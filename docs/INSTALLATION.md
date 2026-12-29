# Installation

## Repository and metric checks

The lightweight integrity and metric audit supports Python 3.10 or later on Windows, Linux, and macOS.

```bash
git clone https://github.com/707728642li/PruScope.git
cd PruScope
```

No packages are required for these checks. If you use a virtual environment, keep it outside the repository so its files do not affect the integrity check. From the repository root, run:

```bash
python tools/verify_release.py
python -m unittest discover -s tests -v
```

The audit path is CPU-only and does not download data or weights.

## Full model environment

Full training/inference requires an isolated Conda environment with a CUDA-compatible PyTorch build and the Ultralytics version matching the frozen experiment. Install those components from their official channels for the target operating system and CUDA driver, then install the remaining analysis packages used by the selected script.

The exact historical environment evidence is intentionally not represented as a portable lock because it contained machine-specific paths and GPU packages. A clean, redistributable environment lock will be generated only when weight redistribution and the supported CUDA/PyTorch matrix are approved.

## Offline and proxy environments

The checks use only the Python standard library and work offline. They do not download model weights or datasets.

## Troubleshooting

- **CUDA unavailable** — the repository checks still work; model scripts require a matching GPU stack.
- **Dataset path error** — dataset YAMLs are templates containing relative placeholders; obtain approved data and update a local, untracked config.
- **Checkpoint missing** — the repository does not include model weights.
- **Integrity mismatch** — check for extra files or changes against the recorded commit. Regenerate manifests only for a deliberate repository update.
