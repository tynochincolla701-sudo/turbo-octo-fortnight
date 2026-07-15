# Code State: TS-FSAR Root with CLIP-FSAR EC-SASE/EC-MM Integration Patch

State date: 2026-07-15.

## Scope

The repository root remains the TS-FSAR project. Its runtime entry is `python main.py --cfg <config>`, with model code under `trainers/` and root dataset code under `datasets/`.

The corrected EC-SASE/EC-MM implementation is an integration patch for an upstream CLIP-FSAR checkout and lives under `tmp/clipfsar_remote_edit/`. It does not replace the root TS-FSAR algorithm path.

## Corrected CLIP-FSAR path

`tmp/clipfsar_remote_edit/models/base/few_shot.server_current.py` now has an explicit corrected path selected by `TRAIN.SHOTWISE_OTAM_ENABLE=true`:

1. Frozen CLIP encodes pre-text raw support/query frames.
2. EC-SASE reads only those raw features.
3. Each support shot independently receives its dataset-global class text and passes through the original `context2`; query matching features use the original query `context2` path.
4. Support matching features are grouped as `[N,K,T,d]` without pre-OTAM shot averaging.
5. `shotwise_frame_distance` builds `[Bq,N,K,T,T]` cosine distances.
6. EC-MM adds a non-negative stage-mismatch penalty using support assignment `[N,K,T,S]`.
7. The unchanged upstream `OTAM_cum_dist_v2` is called in both temporal directions for every shot; only resulting shot distances are averaged.

The original prototype-OTAM path remains available only when shot-wise OTAM and EC-SASE/EC-MM are disabled.

## Implemented modules

- `feature_views.py`: explicit raw/matching feature interface.
- `stage_corpus.py`: strict normalized three-stage corpus loading, fixed prompt encoding and averaged fixed null anchors.
- `ec_sase.py`: class-conditional support/query assignment, per-shot/per-view stage features, leave-one-candidate-out stability, coverage, confidence, episode-wide discriminativeness, positive monotonic evidence calibration, Dirichlet shrinkage and scaled semantic logits.
- `ec_mm.py`: strict shot-wise `[Bq,N,K,T,T]` additive-only mismatch modulation.
- `shotwise_otam.py`: shot-wise frame distances, unchanged-OTAM wrapper and mode-logit contract.
- `support_views.py`: independent train sampling, deterministic evaluation offsets and fallback metadata.
- `datasets_base_ssv2_few_shot.py`: upstream `Ssv2_few_shot` patch returning `support_set_view1`, `support_set_view2` and `support_view_metadata` from the same support video.
- `tools/audit_stage_corpus.py`: read-only rule audit; it never rewrites corpus YAML.

No Task Aggregator, visual-pair MLP, Stage Transformer, prototype semantic modulation, legacy SASE/TAM inference path or semantic-logit inference fusion was added.

## Mode definitions

- `analysis_only`: base visual OTAM logits; semantic outputs are diagnostics only.
- `semantic_only`: semantic logits are the main logits.
- `matching_only`: modulated shot-wise OTAM logits are the main logits.
- `full`: modulated shot-wise OTAM logits remain the inference logits; semantic CE is optional during training only.

`EC_SASE_SEMANTIC_AUX_WEIGHT` defaults to `0.0`. It is applied only in `full` mode and does not redefine inference logits.

## HMDB51 experiment definitions

- C0: official CLIP-FSAR prototype OTAM, EC-SASE/EC-MM off.
- A0: corrected shot-wise CLIP-FSAR OTAM, EC-SASE/EC-MM off.
- A1: hard three-bin assignment, uniform weights, semantic-only analysis.
- A2: soft assignment plus position prior, uniform weights, semantic-only analysis.
- A3: soft assignment, true dual view, dynamic evidence and Dirichlet shrinkage, semantic-only analysis.
- A4: same shot-wise aggregation as A0 plus EC-SASE and EC-MM; `full` mode, no inference fusion.

A1-A3 analyze the semantic branch and are not visual-OTAM incremental models. C0/A0 distinguish prototype-vs-shot aggregation; only A0/A4 isolate EC-SASE/EC-MM at a common aggregation policy.

## Dataset dual-view verification

The checked-in upstream dataset patch registers only `Ssv2_few_shot`. Its `__getitem__` requests view IDs 0 and 1 for the same selected video, returns both tensors, and records temporal indices and spatial-fallback metadata. Unit tests verify independent train sampling, deterministic evaluation offsets and fallback recording.

This repository snapshot does not contain the complete upstream CLIP-FSAR dataset registry/config tree for HMDB51, UCF101, Kinetics100, SSv2 Small and SSv2 Full. Therefore actual dual-view delivery has not been verified for all five datasets. If a selected upstream dataset does not return view2, A3/A4 fail explicitly with `EC-SASE stability requires a genuinely sampled second support view.` No view1 copying or silent fallback remains.

## Validation completed

- CPU unit/integration suite: 36 tests passing.
- Python syntax compilation: passed for all modified Python patch files.
- Synthetic `[N=3,K=2,T=5,Bq=4,S=3]` raw-to-loss forward/backward: passed; EC-SASE evidence parameters and EC-MM lambda receive finite gradients.
- HMDB51 corpus audit: 51 classes inspected; CSV and Markdown reports generated without changing YAML.
- GPU smoke test: not run.
- Real dataset dataloader/model construction/A0-A4 run: not run because this repository is not a complete upstream CLIP-FSAR checkout and contains neither datasets nor CLIP weights.

Passing unit tests are not evidence of an accuracy improvement. No real training or benchmark accuracy was obtained.

## Commands

```bash
PYTHONPATH=tmp/clipfsar_remote_edit/models/base:tmp/clipfsar_remote_edit \
python -m unittest tmp.clipfsar_remote_edit.tests.test_ec_satm

python tmp/clipfsar_remote_edit/tools/audit_stage_corpus.py \
  --corpus tmp/clipfsar_remote_edit/corpus/normalized/hmdb51_ordered_stages.yml \
  --csv tmp/clipfsar_remote_edit/reports/hmdb51_stage_corpus_audit.csv \
  --markdown tmp/clipfsar_remote_edit/reports/hmdb51_stage_corpus_audit.md
```

Datasets, videos, CLIP weights, checkpoints, environments and experiment outputs are intentionally not included.
