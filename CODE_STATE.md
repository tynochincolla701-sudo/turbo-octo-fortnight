# Code State: TS-FSAR Baseline with CLIP-FSAR EC-SASE/EC-MM Patch

Commit snapshot date: 2026-07-15.

## Project and research goal

This workspace studies few-shot action recognition with CLIP-based visual and text representations. The checked-in root project is the TS-FSAR research baseline, whose implementation is built on CLIP-FSAR. The current corrected EC-SASE/EC-MM work is preserved as an integration patch under `tmp/clipfsar_remote_edit/`; it targets the upstream CLIP-FSAR repository rather than the root TS-FSAR runtime.

The active EC-SASE/EC-MM goal is support-calibrated ordered-stage semantic evidence followed by additive, uncertainty-aware modulation of frame distances before the unchanged bidirectional OTAM dynamic program.

## Entry points

### Root TS-FSAR baseline

- Training, validation and testing entry: `python main.py --cfg <config.yaml>`.
- Dataset launch scripts: `scripts/<dataset>/metatrain_*.sh` and `scripts/<dataset>/metatest_*.sh`.
- Main model construction: `trainers/model.py`.
- Few-shot task wrapper and losses: `trainers/ts_fsar.py`.

Example commands, after setting dataset paths and installing the external CLIP weights:

```bash
python main.py --cfg configs/hmdb51/Metatrain_1shot.yaml
python main.py --cfg configs/hmdb51/Metatest_1shot.yaml
```

### CLIP-FSAR EC-SASE/EC-MM patch

- Completed CLIP-FSAR integration source: `tmp/clipfsar_remote_edit/models/base/few_shot.server_current.py`.
- Destination in an upstream CLIP-FSAR checkout: `models/base/few_shot.py`.
- CPU unit tests: `tmp/clipfsar_remote_edit/tests/test_ec_satm.py`.
- HMDB51 A1-A4 configuration templates: `tmp/clipfsar_remote_edit/configs/frozen_main/hmdb51/`.
- Normalized ordered-stage corpus: `tmp/clipfsar_remote_edit/corpus/normalized/hmdb51_ordered_stages.yml`.

The patch is not a standalone copy of upstream CLIP-FSAR. To execute it, place the listed files into a compatible CLIP-FSAR checkout and provide that project's existing `runs/run.py`, backbone, registry, dataset and base-configuration files.

## Configuration state

Root TS-FSAR configurations are under `configs/{hmdb51,kinetics100,ssv2_full,ssv2_small,ucf101}/` and inherit `configs/base.yaml` through the project configuration loader.

The corrected HMDB51 CLIP-FSAR ladder contains:

- A1: fixed three-bin stage assignment with uniform Dirichlet weights; EC-MM disabled.
- A2: soft stage assignment with positional prior and uniform reliability; EC-MM disabled.
- A3: soft assignment with dynamic EC-SASE reliability; EC-MM disabled.
- A4: EC-SASE plus additive EC-MM mismatch penalty; main prediction uses modulated OTAM logits.

Each A1-A4 directory contains `smoke20`, `train5000_val1000`, and `test10000` templates. Repository-relative paths are used for code, corpus and outputs. Dataset files and checkpoints must be supplied locally.

## Key directories

- `datasets/`: root TS-FSAR dataset source code; raw videos are intentionally excluded.
- `trainers/`: TS-FSAR model and task-level implementation.
- `configs/`: TS-FSAR dataset configurations and split metadata.
- `prompts/`: TS-FSAR class-level prompt JSON files.
- `scripts/`: root TS-FSAR launch scripts.
- `tmp/clipfsar_remote_edit/models/base/`: active CLIP-FSAR EC-SASE/EC-MM patch modules.
- `tmp/clipfsar_remote_edit/tests/`: CPU unit tests for the corrected patch.
- `tmp/clipfsar_remote_edit/configs/frozen_main/hmdb51/`: sanitized A1-A4 templates.

## Baseline data flow

In the official CLIP-FSAR path represented by the patch, the data flow is:

1. The frozen CLIP visual encoder produces raw per-frame visual features.
2. The frozen CLIP text encoder produces class-text and fixed ordered-stage anchors.
3. EC-SASE consumes only raw, pre-class-text-modulation visual features.
4. The official matching stream may pass query/support features through the Temporal Transformer (`context2`) and support class-text prototype modulation.
5. Query-to-support frame cosine distances form a shot-wise `[Bq, N, K, T, T]` matrix.
6. EC-MM adds a non-negative stage-mismatch penalty to real frame distances.
7. The unchanged original OTAM dynamic program is applied in both temporal directions and averaged across shots.

For the `frozen_clip_otam` control mode, matching features equal raw features. The root TS-FSAR runtime instead uses its own LSN and TS-DCM path in `trainers/`.

## Implemented modules

- `feature_views.py`: explicit raw-feature and matching-feature streams.
- `support_views.py` and `datasets_base_ssv2_few_shot.py`: dual support-view sampling interfaces with deterministic evaluation offsets and fallback reporting.
- `stage_corpus.py`: strict three-stage normalized corpus loader, fixed prompt construction, frozen stage anchors and averaged null anchor.
- `ec_sase.py`: per-shot/per-view stage assignment, null stage, stage aggregation, stability/coverage/confidence/discriminativeness evidence, monotonic positive calibrator and Dirichlet shrinkage.
- `shotwise_otam.py`: shot-wise cosine distance construction and wrapper around the unchanged OTAM function.
- `ec_mm.py`: additive-only mismatch penalty gated by stage certainty and real-stage assignment confidence.
- `few_shot.server_current.py`: integration into the CLIP-FSAR forward/loss path, optional semantic auxiliary loss (default weight `0.0`) and diagnostic outputs.
- `test_ec_satm.py`: CPU tests for numerical identity when disabled, non-decreasing distances, uncertainty bounds, permutation behavior, null assignment, stability, discriminativeness and tensor validity.

## Legacy and inactive code state

The root TS-FSAR code does not directly call EC-SASE or EC-MM. Within the CLIP-FSAR integration source, older SASE/TAM/M1/SC-CPM definitions remain for compatibility with the historical upstream file, but the corrected A1-A4 templates explicitly disable legacy `SASE_ENABLE` and `TAM_ENABLE`. SC-CPM and old archived configurations are excluded from this snapshot.

`tmp/clipfsar_remote_edit/models/base/few_shot.py` is an older local snapshot and is deliberately ignored. The completed integration is `few_shot.server_current.py`.

## Not implemented or not included

- No independent Task Aggregator, visual-pair MLP, prototype semantic modulation or complex Stage Transformer is part of the corrected route.
- Semantic logits are not fused into inference logits; the optional auxiliary cross-entropy branch is disabled by default.
- A complete standalone upstream CLIP-FSAR source tree is not duplicated in this workspace patch.
- GPU training results for the corrected method are not included in this snapshot.
- Datasets, raw videos, CLIP weights, checkpoints, environment directories and experiment outputs are not included.

## Validation commands

The patch unit tests can be run from a compatible environment with PyTorch and the patch modules importable:

```bash
PYTHONPATH=tmp/clipfsar_remote_edit/models/base:tmp/clipfsar_remote_edit \
python -m unittest tmp.clipfsar_remote_edit.tests.test_ec_satm
```

No GPU training or long-running evaluation is required for this code-state validation.
