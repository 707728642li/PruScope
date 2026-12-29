# Reproducibility guide

## Evidence layers

PruScope separates four evidence layers:

1. **Architecture tests:** controlled multi-seed comparisons of A0/A1/A2/A5.
2. **Protected human reference:** complete cross-stage localization, counting, and stage evaluation.
3. **Public zero-tuning external evidence:** CitDet official test partition without training or tuning.
4. **Post-review development:** MARS and DART, explicitly labelled by validation/development/confirmation status.

Do not promote a post-review known-domain analysis to independent confirmation.

## Frozen units and controls

- Source image is the bootstrap and split unit.
- Derived images/crops stay with their source group.
- Detector thresholds, GLAF gate, count threshold, and DART validation grid are frozen before the paired test replay they govern.
- Three-seed results report the complete corrected seed set, not a best seed.
- Cached paired bootstraps compare predictions on the same source images.
- No-detection outcomes remain in strict detector-to-stage evaluation.

## Re-running aggregate audits

Use the [synthetic tutorial](TUTORIAL.md) to verify the metric calculations. Inspect the frozen aggregate results in [evidence/metrics/](../evidence/metrics/) and use the [evidence guide](EVIDENCE_GUIDE.md) to check their interpretation.

## Re-running training and inference

A complete neural-model reproduction requires assets not distributed in this repository:

- approved internal split manifests and images;
- source annotations;
- compatible pretrained starting weights;
- frozen detector/DCOH/DART checkpoints;
- an environment lock generated without local paths;
- documented checkpoint SHA-256 values.

Once those rights are approved, the stable release should add a weight manifest, a small redistributable image fixture, CPU/GPU load smoke tests, a clean-machine run log, and a versioned archival DOI.

## Publication-asset boundary

Manuscript files, publication figures, and their generation scripts are maintained outside this software repository. The reviewed architecture overview used on the repository homepage is stored at `docs/assets/pruscope_model_workflow.png` and is covered by `release/SHA256SUMS`. Reconstructing publication figures additionally requires restricted orchard images, per-image predictions, and the complete analysis workspace.

Checksums use canonical LF bytes for text files so the same Git content verifies on Windows and Linux; binary assets are hashed byte-for-byte.

## Determinism boundary

Seeds and grouped inputs are fixed, but GPU kernels, dependency versions, data-loader scheduling, and image shapes can produce small numerical differences. Report both the requested seed and the actual framework/runtime versions. Do not treat bitwise identity as a substitute for source-group integrity and paired statistical evaluation.
