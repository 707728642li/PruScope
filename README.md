# PruScope

PruScope is a leakage-controlled research pipeline for detecting, counting, and assigning ordered visual-development stages to plum fruit from microfruit to visual maturity.

This public repository contains the [source code](src/), [model configurations](configs/models/), and [aggregate results](evidence/metrics/). Model weights and internal orchard data are not included.

<p align="center">
  <img src="docs/assets/pruscope_model_workflow.png" alt="PruScope experimental safeguards, unified scale-stage architecture, and optional high-recall DART route" width="100%">
</p>

## Why PruScope

Small green fruit are difficult to localize because whole-canopy resizing removes detail, leaves share their color, and occlusion is common. PruScope combines:

- a stride-4 P2 path with a Cross-scale Capacity-Preserving Head (CCPH);
- validation-gated Global–Local Adaptive Fusion (GLAF);
- a Developmental Continuum Ordinal Head (DCOH) for three ordered visual cohorts;
- an optional Density-Aware microfruit Refinement Tail (DART) for recall-critical offline analysis.

The primary output is not a physiological maturity measurement. It is a set of visible-fruit locations, image-level counts, apparent-size strata, ordered stage probabilities, and a cross-sectional developmental index.

## Evidence at a glance

All values below are frozen manuscript results. Definitions and evidence status are documented in [docs/MANUSCRIPT_EVIDENCE_MAP.md](docs/MANUSCRIPT_EVIDENCE_MAP.md).

| Endpoint | Frozen result |
|---|---:|
| Three-seed PruScope A2 small-fruit AP50–95, internal | 0.433 |
| Three-seed PruScope A2 small-fruit AP50–95, external plum | 0.374 |
| Human-audited 240-image reference, overall AP50–95 | 0.498 |
| Small-green COCO-small AP50–95 on that reference | 0.205 |
| CitDet zero-tuning COCO-small AP50 / AR50 | 0.660 / 0.793 |
| DCOH reference-region macro F1 | 0.979 |
| Strict detector-to-stage macro F1 on fruit-bearing images | 0.946 |
| Joint correctly staged fruit recall | 0.459 |

These results are not interchangeable: they use different frozen protocols, checkpoints, operating points, and evidence roles. DART is an optional post-review, validation-frozen analysis and is not presented as a fresh independent confirmation.

## Workflow

```mermaid
flowchart LR
    A["Single-view orchard RGB image"] --> B["A2 detector: P2 + CCPH"]
    B --> C["Direct detections and visible count"]
    B --> D{"Validation-frozen scale-density gate"}
    D -->|selected scenes| E["GLAF tiled inference"]
    D -->|offline recall mode| F["DART local candidate refinement"]
    C --> G["Detected fruit crops"]
    E --> G
    F --> G
    G --> H["DCOH ordered stage probabilities"]
    H --> I["Cross-sectional developmental index"]
```

## Quick start: verify the metrics

Run these commands from the repository root with Python 3.10 or later. The example checks detection and counting metrics on synthetic data without a GPU or model weights.

```bash
python tools/audit_metrics.py --input examples/synthetic_metric_audit/predictions.csv --check examples/synthetic_metric_audit/expected_summary.json
python tools/verify_release.py
python -m unittest discover -s tests -v
```

The metric and integrity checks each print `PASS`. The test suite ends with `OK`. See the [tutorial](docs/TUTORIAL.md) for the input fields and calculations.

## Repository map

| Path | Purpose |
|---|---|
| `src/pruscope/` | CCPH, OSSA, GLAF, DCOH, and DART modules |
| `src/*.py` | training, inference, evaluation, bootstrap, and audit entry points |
| `configs/models/` | detector architecture configurations |
| `docs/assets/` | repository-homepage architecture and workflow artwork |
| `evidence/metrics/` | aggregate frozen results and protocol locks; no raw images or annotation coordinates |
| `docs/` | installation, reproducibility, evidence, and limitations |
| `examples/` | synthetic data and expected metric values |
| `release/` | single source of release metadata, manifest, and SHA-256 checksums |

## Installation and full analysis

The checks above use only the Python standard library. Reproducing the model experiments requires PyTorch, Ultralytics, CUDA for GPU execution, the original data partitions, and matching checkpoints. See the [installation instructions](docs/INSTALLATION.md), [reproducibility guide](docs/REPRODUCIBILITY.md), and [model card](MODEL_CARD.md).

## Data, weights, and privacy boundary

This repository does **not** contain:

- internal plum-orchard photographs or internal annotations;
- annotator identities or correction histories;
- model checkpoints or third-party foundation weights;
- raw CitDet media/annotations;
- per-image predictions that could disclose internal filenames;
- credentials, login/recovery email addresses, or local machine paths.

External plum data and CitDet remain available from their original sources and under their original terms. See [DATA_CARD.md](DATA_CARD.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Citation, support, and license

Cite the software using [CITATION.cff](CITATION.cff) and include the commit you used. For questions, see [Support](SUPPORT.md) or open a [GitHub issue](https://github.com/707728642li/PruScope/issues).

All rights reserved. Public access does not grant a reuse license. See [LICENSE](LICENSE) and [distribution status](RELEASE_READINESS.md).
