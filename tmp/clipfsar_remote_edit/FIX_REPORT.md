# EC-SASE / EC-MM Shot-wise Integration Fix Report

Date: 2026-07-15

## 1. Previous data flow

The previous integrated forward encoded support videos, applied support class text/context, averaged K support shots into one class prototype, built `[Bq,N,T,T]` distances, and passed shot-averaged `[N,T,S]` support assignment to EC-MM. `semantic_only` still returned visual logits. Stability compared each candidate with a center containing that same candidate, while a missing second view was replaced by a copy of view1.

## 2. Corrected data flow

```text
support video view1 -> frozen CLIP raw [N,K,T,d] -> EC-SASE
support video view2 -> frozen CLIP raw [N,K,T,d] -> EC-SASE stability

support raw per shot -> inject that shot's class text -> context2
                     -> support matching [N,K,T,d]
query raw -> query context2 -> query matching [Bq,T,d]

shotwise cosine distance [Bq,N,K,T,T]
 -> EC-MM additive penalty [Bq,N,K,T,T]
 -> unchanged forward OTAM + unchanged reverse OTAM per shot
 -> mean over K -> logits [Bq,N]
```

EC-SASE never receives class-text-modulated matching features. Dataset-global class IDs select stage/class anchors; episode-local labels only group support shots. Query labels are absent from the EC-SASE forward interface.

## 3. Confirmed issues and fixes

### True shot-wise OTAM

The corrected forward groups matching features as `[N,K,T,d]` and calls the existing `shotwise_frame_distance` and `shotwise_bidirectional_otam`. EC-MM receives `support_stage_assignment_by_shot` with shape `[N,K,T,S]`. Base and modulated logits use exactly the same OTAM wrapper and shot averaging. `SHOTWISE_OTAM_ENABLE=true` rejects `MERGE_BEFORE=true` instead of silently falling back.

### EC_SATM_MODE behavior

The accepted modes are `analysis_only`, `semantic_only`, `matching_only`, and `full`. Semantic scale is now stored and multiplies semantic logits. `semantic_only` returns semantic logits; analysis returns base visual logits; matching/full return modulated visual logits. `full` permits an optional semantic auxiliary CE only during training and does not fuse semantic logits at inference.

### Leave-one-candidate-out stability

For each class/stage candidate, the validation center subtracts that candidate's weighted contribution. Only candidates with positive own and excluding-center mass participate. A lone valid candidate yields stability 0 with `stability_available=false`, not 1. The monotonic calibrator dynamically selects enabled evidence components; `EC_SASE_USE_STABILITY=false` removes stability entirely.

### Genuine second support view

View1 is never copied into view2. With stability enabled, absent view2 raises a clear ValueError. With stability disabled, V=1 forward is supported. The available `Ssv2_few_shot` patch samples view IDs 0/1 from the same video and records fallback metadata. Complete upstream dataset implementations for all requested benchmarks are absent from this snapshot, so cross-dataset delivery remains an explicit pre-training check.

## 4. Modified and added files

- `models/base/ec_sase.py`
- `models/base/ec_mm.py`
- `models/base/shotwise_otam.py`
- `models/base/few_shot.server_current.py`
- `datasets_base_ssv2_few_shot.py`
- `tests/test_ec_satm.py`
- `configs/frozen_main/hmdb51/{C0,A0,A1,A2,A3,A4}/`
- `tools/audit_stage_corpus.py`
- `reports/hmdb51_stage_corpus_audit.csv`
- `reports/hmdb51_stage_corpus_audit.md`
- root `CODE_STATE.md`

## 5. Configuration definitions

- C0: official prototype OTAM.
- A0: shot-wise OTAM, no EC modules.
- A1: hard/uniform semantic analysis.
- A2: soft+position/uniform semantic analysis.
- A3: dynamic dual-view Dirichlet semantic analysis.
- A4: A0 aggregation plus EC-SASE/EC-MM, full mode, semantic auxiliary weight default 0.

## 6. Tests

Executed:

```text
D:\py\Anaconda3\envs\py39\python.exe -m unittest tmp.clipfsar_remote_edit.tests.test_ec_satm
```

Result at report creation: 36 tests passed. The suite covers distance and assignment shapes, manual/permutation/K=1 OTAM behavior, EC-MM non-decrease and zero gates, LOO stability, real-view enforcement, dynamic calibrator components, four mode definitions, label-free assignment, config contracts, read-only corpus audit, and a finite forward/backward synthetic episode.

Python syntax compilation also passed for all modified Python files.

## 7. Unresolved verification

- A compatible complete upstream CLIP-FSAR checkout has not been assembled in this local repository.
- HMDB51, UCF101 and Kinetics100 upstream dataset classes are not included here; their view2 delivery is not verified.
- SSv2 Small/Full configuration-to-registry linkage cannot be proven from the incomplete upstream snapshot, although the included `Ssv2_few_shot` class itself returns two views.
- No real HMDB51 episode, A0/A4 smoke run, checkpoint load or benchmark evaluation was run.
- Short-video spatial fallback is recorded, but must be checked with the real upstream transform/crop configuration before training.

## 8. GPU

No GPU command was run.

## 9. Accuracy

No real training or testing accuracy was obtained. Unit-test success must not be described as an accuracy gain.
