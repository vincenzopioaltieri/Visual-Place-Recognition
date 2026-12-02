# Iterative Development Plan — Visual Place Recognition (AML 2026–27)

**Course:** Advanced Machine Learning A.Y. 2026–27, Politecnico di Torino  
**Team:** 4 members (comparable Python / PyTorch / Git background)  
**Hard Deadline:** **January 14, 2027**  
**Related Docs:** [`REFERENCES.md`](./REFERENCES.md) · [`theory/INDEX.md`](./theory/INDEX.md) · [`docs/ITERATION_LOG.md`](./docs/ITERATION_LOG.md)

---

## 1. Repository Audit Summary

Audit of the starter repository (`FarInHeight/Visual-Place-Recognition-Project-26-27`, local fork `Visual-Place-Recognition/`):

| File | Already Implemented | Intentional TODOs / Missing | Bugs, Gaps & Risks to Fix in Step 1 |
| :--- | :--- | :--- | :--- |
| `models/resnet.py` | `ResNetDescriptor` scaffold (`resnet18`/`resnet50`), L2-normalized `forward()`, `avg` pooling, BN-eval override in `train()`. | `extract_features()` and `gem_pool()` raise `NotImplementedError`; `NetVLAD` and `SALAD` missing; learnable GeM parameter `p` not declared. | Hardcodes `output_dim=256` for `resnet18` (`conv4`/`layer3`), conflicting with Row 1 zero-shot GAP over final conv (`layer4`, `512`-d); only supports `frozen`/`full` (no partial layer freezing or configurable crop depth); unused `layer4`/`fc` remain in `self.backbone`; `frozen` + `avg` leaves zero trainable params and crashes SGD; forcing all BN modules to `.eval()` may harm new heads/end-to-end tuning. |
| `utils.py` | `seed_everything()`, atomic `save_checkpoint()` (model, optimizer, AMP scaler, RNG states, config, `training_split_hash`). | `contrastive_loss()` raises `NotImplementedError`. | `save_checkpoint()` omits `aggregation`, head hyperparameters, `crop_layer`/`ft_strategy`, `output_dim`, `scheduler_state_dict`, and `wandb_run_id`. |
| `parser.py` | CLI flags for mode, paths, batch/place sampling, LR, WD, margin, seed. | Missing `--aggregation`, `--crop-layer`/`--ft-strategy`, `--split-manifest`, `--optimizer`, `--scheduler`, and W&B flags. | **Wrong defaults:** `--backbone` defaults to `resnet50` and `--output-dir` to `artifacts/resnet50_gem` (mandatory baselines require `resnet18`). |
| `training.py` | Place-disjoint GSV-XS split, `DataLoader`, AMP `fp16` training loop, per-epoch `validation_recall()`, `last.pt`/`best.pt`, `training_history.json`, strict resume validation. | No LR scheduler; no W&B logging; no persistent split manifest file (recomputed from `min_images_per_place` & `seed`). | **Hardcodes `"gem"` aggregation** (line 95) and `SGD` optimizer (line 100); `contrastive_loss()` runs outside `autocast` without explicit `.float()` cast (fp16 instability risk); loop iterates `training_loader` once and breaks at `steps_per_epoch` (silently runs fewer steps if `len(training_loader) < steps_per_epoch`). |
| `evaluation.py` | `extract_descriptors()` (L2-norm, AMP), `recall_at_n()` (UTM `25 m` radius via `NearestNeighbors`, top-`20` cosine matmul, `R@1/5/10/20`), `evaluate_benchmarks()` (all 7 test sets), `validation_recall()` (1 gallery + 1 query per val place by `place_id`). | Does not record `output_dim` in output JSON. | `recall_at_n()` ignores caller `device` (re-checks CUDA globally); divides hits by `len(query_paths)` even if `queries_without_positives > 0` (must check counts across all 7 test sets and align with `VPR-methods-evaluation` convention); `validation_recall()` checks exact `place_id` rather than `25 m` UTM radius (verify minimum inter-place distance in GSV-XS). |
| `main.py` | Entry point, arg validation, atomic `results.json` write. | No flag to skip redundant zero-shot evaluation when evaluating a trained checkpoint. | **Hardcodes `"gem"`** when loading `--checkpoint` in `--mode evaluate` (line 73); zero-shot Row 1 calls `ResNetDescriptor("avg", ...)` which must use final conv (`layer4`, `512`-d), not `conv4`. |
| `datasets/train_dataset.py` | `place_id_from_path()` (`fields[-2]`), `group_gsv_images()`, `PlaceDataset` (`P x K` sampling). | Cannot load a frozen train/val split manifest JSON. | Uses unseeded Python `random.sample` inside `__getitem__` without `worker_init_fn` (multi-worker nondeterminism). |
| `datasets/test_dataset.py` | `PathDataset`, `coordinates_from_paths()` (`fields[1:3]`), `benchmark_sets()` for `SF-XS test`, `Tokyo-XS`, and all 5 `SVOX` test subsets. | Clean — matches all 7 test sets. | Assumes single UTM zone per dataset (valid for SF/Tokyo/Oxford; verify on downloaded filenames). |
| `datasets/transforms.py` | Fixed `224x224` resize, ImageNet mean/std, `list_images()`. | Configurable augmentation flag. | `RandAugment(num_ops=3)` includes aggressive rotations/shears/inversions that can hurt VPR; treat as a validation ablation item. |
| `download_datasets.py` | Downloads & unpacks `tokyo_xs`, `sf_xs`, `gsv_xs`, `svox` via `gdown`. | No `--data-dir` flag; no skip-if-exists guard. | Hardcodes local `data/`; re-downloads unconditionally (triggers Google Drive rate limits). |
| `Colab_examples.ipynb` | Basic Drive mount, clone, `pip install -e .`, train snippet. | Points to upstream repo instead of team fork; tells users to run `download_datasets.py` every session. | Must switch to team fork URL + one-time persistent dataset path on shared Google Drive. |
| `pyproject.toml` & `.gitignore` | Editable install, core PyTorch/sklearn deps, ignores `artifacts/` and `pdf/`. | `wandb` (and optional `tqdm`, `pytest`) missing from `pyproject.toml`. | **Critical `.gitignore` gap:** `data/`, `*.pt`, `*.pth`, `*.ckpt`, `*.zip`, and `wandb/` are **not ignored** — high risk of accidentally committing datasets or weights. |

---

## 2. Non-Negotiable Technical Guardrails

These rules apply across every step and Gate (source: `project_4_VPR_AML2026.pdf`):

1. **Resolution & Retrieval:** Fixed `224x224` px for all training and evaluation. Top-`K = 20` KNN retrieval; positive match radius `tau = 25` m. Report `Recall@1`, `Recall@5`, `Recall@10` (plus `Recall@20` if Extension `6.2` is chosen) and embedding dimensionality for every model.
2. **Zero Data Leakage:**
   - **`GSV-XS` (train + val only):** Construct one fixed validation split **grouped by `place_id` (or city) — never random image-level splitting**. Freeze it in a tracked manifest (`splits/gsv_xs_split.json`) and reuse it unchanged across all baselines and extensions.
   - **7 Untouched Test Sets:** `SF-XS test` (ignore `SF-XS` train/val), `Tokyo-XS`, and `SVOX` reported separately per condition (`Snow`, `Rain`, `Sun`, `Night`, `Overcast`). **Never** use any test set for hyperparameter tuning, early stopping, or model selection.
   - **`SVOX` train split:** Strictly forbidden everywhere **except** fitting learned uncertainty estimators if Extension `6.3` is chosen.
3. **Mandatory Baselines (`ResNet18` ImageNet-pretrained + Contrastive Loss on `GSV-XS`):**
   - Row 1 (Zero-shot): `ResNet18 (pre-trained, no fine-tuning)` with GAP over the **final convolutional feature map** (`layer4`/`conv5`, `512`-d).
   - Fine-tuning pilot: compare fine-tuning strategies on `ResNet18 + GAP` using `GSV-XS` validation only, pick the single best strategy, and **freeze it identically** for `NetVLAD`, `GeM`, and `SALAD`.
4. **Resumability & Repo Hygiene:** Full per-epoch checkpoints saved to persistent storage (Google Drive) containing model, optimizer, scheduler, AMP scaler, RNG states, epoch, and run config. **Never commit or zip datasets or model weights.**
5. **Incremental Report Discipline:** Draft report sections at each Gate (split percentage/method, exact contrastive loss equation + citation + margin, validation-only hyperparameter justification, zero-shot vs fine-tuned and `NetVLAD`/`GeM`/`SALAD` analysis).

---

## 3. Timeline Overview (Nov 26, 2026 → Jan 14, 2027)

7 weeks total, explicitly buffering the late-December holiday slowdown (**Dec 23 – Jan 2**):

| Step | Window | Core Objective | Hard Gate Date | Incremental Report Deliverable |
| :--- | :--- | :--- | :--- | :--- |
| **Step 0** | Nov 26 – Dec 1 | Theory jigsaw, lab prep, repo/Drive/W&B bootstrap | **Gate 0: Dec 1** | Report outline + BibTeX skeleton |
| **Step 1** | Dec 2 – Dec 9 | Fix starter repo, freeze `GSV-XS` split, zero-shot Row 1 (7 test sets), `ResNet18 + GAP` fine-tuning pilot | **Gate 1: Dec 9** | Draft Sec. 1 (Problem & Protocol) & Sec. 2 (Datasets, Split & Contrastive Loss) |
| **Step 2** | Dec 10 – Dec 20 | Train & tune `GeM`, `NetVLAD`, `SALAD` (val only) → evaluate complete Table 1 on all 7 test sets → pick Extension | **Gate 2: Dec 20** *(pre-holiday lock)* | Draft Sec. 3 (Mandatory Baselines, Table 1, Hyperparameters & Error Analysis) |
| **Step 3** | Dec 21 – Jan 6 *(includes Dec 23–Jan 2 holiday buffer)* | Implement, validate, and test the chosen Extension (`6.1`–`6.6`) | **Gate 3: Jan 6** | Draft Sec. 4 (Extension Method, Results & Discussion) |
| **Step 4** | Jan 7 – Jan 13 | Reproducibility check, code cleanup, final figures/tables, PDF review | **Submission: Jan 14** | Final PDF Report + clean GitHub repo / code-only zip |

---

## 4. Step 0 — Onboarding, Theory, Lab Prep & Team Infrastructure *(Detailed)*

**Window:** Nov 26 – Dec 1, 2026 | **Gate 0:** Dec 1, 2026

### 4.1 Course Lab Propaedeuticity

| Lab | Priority | Concrete VPR Takeaways | Links |
| :--- | :--- | :--- | :--- |
| **Lab 1 — Dataset & DataLoader** | **High** | Custom `Dataset`/`DataLoader`, `@`-metadata parsing, `224x224` transforms, VPR-safe augmentation audit (`RandAugment` vs photometric-only). | [NB 1a](https://colab.research.google.com/drive/1CfXwKlB4EIgasClLBi6-OggWFjwVIT5U?usp=sharing) · [NB 1b](https://colab.research.google.com/drive/1AVbofw_tN794gQ8JeH75OxaL4_rao_8f?usp=sharing) |
| **Lab 2 — Training a Custom Model** | **High** | Custom `nn.Module` heads (`GeM`, `NetVLAD`, `SALAD`), clean train/eval loops, extending `state_dict` saving to full resumable checkpoints. | [NB 2](https://colab.research.google.com/drive/1AyPjSbUWr6Y46mlYNqwRA7BO3Yuxwo1m) |
| **Lab 3 — Project Setup from Scratch** | **High** | Modular repo layout, Git branch/PR workflow, `pyproject.toml`/deps, local → GitHub → Colab loop, shared W&B experiment tracking. | [Skeleton](https://github.com/FarInHeight/lab-project-skeleton) · [NB 3](https://colab.research.google.com/drive/1sLHv8x3p_SOI2Y6wo5sf1XaId329HxH4?usp=sharing) |
| **Lab 5 — Transfer Learning** | **High** | ImageNet-pretrained `ResNet18` adaptation, selective freezing/fine-tuning, W&B run logging. | [NB 5](https://colab.research.google.com/drive/12F1MewpyfmssKbNEBIKDlYsDVRb2tYQ0?usp=sharing) |
| **Lab 4 — AlexNet & ResNet** | **Medium** | ResNet stage anatomy (`conv1`..`conv5_x` ↔ `layer1`..`layer4`) needed for `conv4` cropping & selective freezing; strict train/val/test discipline. | [NB 4](https://colab.research.google.com/drive/1CN3ogAYfF2YZ8BybmDAOS3gfCqfvGFm_) |
| **Lab 6 — RNNs / ConvLSTM** | **Low (Skip)** | Video RNNs are unrelated to single-image VPR; only skim pre-`avgpool` spatial feature extraction and backbone freezing if needed. | — |

### 4.2 Theory Study — 4-Person Jigsaw Protocol

Use [`theory/INDEX.md`](./theory/INDEX.md) as the shared reading order. Each member reads their assigned primary PDFs, verifies every `[TO VERIFY]` item in the corresponding `theory/*.md` cards, updates any verified formulas/numbers via PR, and delivers a 10-minute briefing in a 45-minute team sync before Gate 0:

- **Member 1 (Problem, Benchmarks & Datasets):** `[16]` VPR Survey, `[1]` GSV-Cities, `[4]` SF-XL, `[22]` Tokyo 24/7, `[6]` SVOX.
- **Member 2 (Backbones, Cropping & Metric Learning):** `[11]` ResNet, `[5]` Deep VGL Benchmark, `[9]` Contrastive Loss.
- **Member 3 (Classical & Pooling Aggregators):** `[2]` NetVLAD, `[19]` GeM (+ learned whitening overview).
- **Member 4 (Modern OT Aggregation & Full-Pipeline Context):** `[13]` SALAD, `[3]` MegaLoc, `[8]` RANSAC.

### 4.3 Shared Infrastructure Setup Checklist

- [ ] **GitHub Team Fork & Workflow:** Confirm all 4 members have Collaborator push access to the single team fork (`origin`). Enable branch protection or team rule: no direct commits to `main`; use short-lived feature branches (`feat/<topic>`, `exp/<topic>`) + 1 peer review per PR.
- [ ] **Strict `.gitignore` Patch (first PR):** Add `data/`, `*.pt`, `*.pth`, `*.ckpt`, `*.zip`, `wandb/`, and `.DS_Store` to `.gitignore`; verify `git status` never tracks datasets or weights.
- [ ] **One-Time Shared Google Drive Datasets:** One member downloads `gsv_xs`, `sf_xs`, `tokyo_xs`, `svox` **once** into a shared Drive folder (`SharedDrive/VPR_AML26/data/`), verifies the folder layout against `README.md`, and shares read-only access with all 4 Google accounts (keep `SharedDrive/VPR_AML26/artifacts/<member_or_run>/` writable for checkpoints). In Colab, copy/extract or symlink from Drive to `/content/data` (local SSD) for fast I/O, while writing checkpoints directly to Drive.
- [ ] **Shared W&B Project:** Create a single W&B team/project (e.g., `polito-aml26-vpr`). Agree on run naming (`step<N>_<arch>_<agg>_<tag>`), `group` naming, and mandatory logged fields (`val/R@1`, `val/R@5`, `val/R@10`, `train/loss`, `lr`, `epoch`, `output_dim`, `split_hash`).
- [ ] **Colab Free ↔ Local GPU Parity:** Add `wandb` (and `pytest` / `tqdm` if desired) to `pyproject.toml`. Verify `python -m pip install -e .` works on both local environments and Colab Free (T4 15 GB) with **zero hardcoded paths** (all paths via CLI `--data-root`, `--train-dir`, `--output-dir`, `--split-manifest`).

### 4.4 Gate 0 Exit Criteria (Target: Dec 1)
1. All 4 members have completed High-priority labs (1, 2, 3, 5) and the 45-min theory jigsaw briefing; all `[TO VERIFY]` items in core `theory/*.md` files resolved.
2. Datasets reside persistently on shared Google Drive and match the exact expected directory tree (verified image counts logged in [`docs/ITERATION_LOG.md`](./docs/ITERATION_LOG.md)).
3. `.gitignore` hardened, W&B team project live, and every member can run a 10-second `python main.py --help` smoke check on Colab Free and/or local GPU.

---

## 5. Step 1 — Shared Infrastructure, Frozen Split, Zero-Shot Baseline & Fine-Tuning Pilot *(Detailed)*

**Window:** Dec 2 – Dec 9, 2026 | **Gate 1:** Dec 9, 2026  
**Goal:** Eliminate every starter-repo bug/TODO blocking baselines, freeze the `GSV-XS` split, establish Row 1 (Zero-Shot) across all 7 test sets, and freeze the single best `ResNet18` fine-tuning strategy on `GSV-XS` validation.

### 5.1 4-Person Ownership Split

| Owner | Scope & Files | Concrete Deliverables |
| :--- | :--- | :--- |
| **Owner 1 — Data, Split Manifest & Drive Parity** | `download_datasets.py`, `datasets/train_dataset.py`, `datasets/transforms.py`, `splits/gsv_xs_split.json`, `Colab_examples.ipynb` | 1. Add `--data-dir` and skip-if-exists to `download_datasets.py`; update `Colab_examples.ipynb` to use team fork + Drive dataset cache.<br>2. Build a one-shot split script creating `splits/gsv_xs_split.json` (place-disjoint or city-disjoint; default 90% train / 10% val, deterministic validation `(gallery, query)` pairs frozen in manifest). Run a **zero-leakage audit**: confirm zero shared `place_id`, report minimum train↔val UTM distance and city overlap, and verify `GSV-XS` total place count.<br>3. Add `worker_init_fn` seeding for `PlaceDataset` and an explicit `--augment` switch (`none` / `color` / `randaugment`) so `RandAugment` can be validated rather than blindly assumed. |
| **Owner 2 — Training Engine, Loss, Checkpointing & W&B** | `utils.py`, `parser.py`, `training.py`, `pyproject.toml` | 1. Implement `contrastive_loss(descriptors, labels, margin)` in `utils.py` in `float32` (explicitly choose & document either Hadsell `[9]`/`[19]` Euclidean-distance formulation on L2-norm vectors or cosine-similarity margin formulation, balancing positive/negative pair means in `P x K` batches) + pytest unit tests (zero-loss edge case, gradient flow, fp16 input safety).<br>2. Fix `parser.py` defaults (`--backbone resnet18`, `--output-dir artifacts/resnet18_...`) and add `--aggregation`, `--agg-config` (JSON string for head-specific kwargs so Step 2 owners never edit `parser.py`), `--ft-strategy`, `--split-manifest`, `--optimizer` (`sgd`/`adam`/`adamw`), `--scheduler` (`none`/`cosine`/`step`), and W&B CLI flags.<br>3. Refactor `training.py` to remove hardcoded `"gem"`, call optional `model.init_aggregator(training_loader, device)` once before epoch 0 when not resuming (for `NetVLAD` k-means init), integrate optional scheduler + W&B logging, save/restore `aggregation`, `agg_config`, `ft_strategy`, `output_dim`, `scheduler_state_dict`, and `wandb_run_id` in `last.pt`/`best.pt`, and fix `steps_per_epoch > len(training_loader)` silent truncation.<br>4. Verify full Colab-interrupt resume test (train 2 epochs → kill → resume to epoch 4 → bit/metric-consistent continuation). |
| **Owner 3 — Evaluation Pipeline & Zero-Shot Row 1** | `evaluation.py`, `main.py`, `datasets/test_dataset.py` | 1. Fix `evaluation.py`: pass `device` explicitly into `recall_at_n()`, record `output_dim` in every result dict, inspect `queries_without_positives` across all 7 test sets (`SF-XS test`, `Tokyo-XS`, 5 `SVOX` subsets) and verify denominator convention against `VPR-methods-evaluation`.<br>2. Fix `main.py` `--mode evaluate` to reconstruct model dynamically from checkpoint metadata (`backbone`, `aggregation`, `ft_strategy`, head kwargs) instead of hardcoded `"gem"`; add `--skip-zeroshot` flag.<br>3. Run & verify **Table 1 Row 1 (`ResNet18` ImageNet-pretrained, no fine-tuning, GAP over final conv `layer4`, `512`-d)** across all 7 test sets and log in W&B + `docs/ITERATION_LOG.md`. |
| **Owner 4 — Backbone Cropping & `ResNet18 + GAP` Fine-Tuning Pilot** | `models/resnet.py`, `models/__init__.py`, `models/aggregators/` | 1. Implement `ResNetDescriptor.extract_features()` supporting explicit truncation + freezing strategies via `ft_strategy`:<br>• `zeroshot_conv5` (full `layer4`, `512`-d, frozen — for Row 1)<br>• `crop_conv4_full` (crop after `layer3`/`conv4`, `256`-d, train all)<br>• `crop_conv4_freeze_conv3` (crop after `layer3`, freeze `conv1..layer2`, train `layer3`)<br>• `full_conv5_freeze_conv4` (keep `layer4`, `512`-d, freeze `conv1..layer3`, train `layer4`)<br>• `full_conv5_full` (keep `layer4`, `512`-d, train all)<br>Prune unused layers (e.g., `layer4`, `fc`) when cropping to save VRAM/checkpoint size; handle `frozen` BN option cleanly; add a minimal `models/aggregators/` plugin layout + dispatch registry in `models/resnet.py` and a no-op `init_aggregator(train_loader, device)` hook so Step 2 heads live in separate files without conflicts.<br>2. Add shape/grad unit tests for every `ft_strategy`.<br>3. Once Owners 1–2 merge, run the controlled `ResNet18 + GAP` fine-tuning pilot on `GSV-XS` **validation only** (also quick check: BN frozen vs unfrozen, SGD vs AdamW, margin sanity) and recommend the single winning `ft_strategy` for Gate 1. |

> **Mid-Step 1 Sync Milestone (Dec 5):** Owners 1, 2, and 4 merge their code PRs (with unit tests passing) by **Dec 5** so Owner 3 (Zero-Shot Row 1) and Owner 4 (`ResNet18 + GAP` fine-tuning pilot) have Dec 6–9 unblocked for GPU runs before Gate 1.

### 5.2 Module Interface Contracts (Freeze on Day 1 of Step 1)

Agree on these 4 contracts on Dec 2 so all 4 owners develop and unit-test in parallel without blocking each other:

1. **Split Manifest (`splits/gsv_xs_split.json`)** *(Owner 1 → Owners 2, 3, 4)*:
   ```json
   {
     "seed": 42,
     "min_images_per_place": 4,
     "val_fraction": 0.1,
     "split_strategy": "place_id_disjoint",
     "sha256": "<hex>",
     "train_place_ids": ["..."],
     "val_place_ids": ["..."],
     "val_pairs": [{"place_id": "...", "gallery": "rel/path.jpg", "query": "rel/path.jpg"}]
   }
   ```
   *(Store paths relative to `--train-dir` so the manifest works identically on Colab and local machines.)*

2. **Model Factory Signature (`models/resnet.py` + `models/aggregators/`)** *(Owner 4 → Owners 2, 3)*:
   ```python
   ResNetDescriptor(
       aggregation: str = "avg",          # "avg" | "gem" | "netvlad" | "salad" (dispatched to models/aggregators/)
       pretrained: bool = True,
       ft_strategy: str = "crop_conv4_full",
       backbone_name: str = "resnet18",
       agg_config: dict | None = None,    # head-specific hyperparams via --agg-config JSON (e.g., {"p": 3.0}, {"num_clusters": 64})
       freeze_bn: bool = True,
   )
   # Guarantees:
   # - model.output_dim: int (exact final descriptor dimensionality)
   # - model(images: FloatTensor[B, 3, 224, 224]) -> FloatTensor[B, output_dim], L2-normalized
   # - model.init_aggregator(train_loader, device) -> None (no-op by default; overridden by NetVLAD for k-means centroid init before epoch 0)
   ```

3. **Checkpoint Schema (`last.pt` / `best.pt`)** *(Owner 2 → Owner 3)*:
   Required keys: `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict` (or `None`), `scaler_state_dict`, `epoch`, `best_validation_recall_at_1`, `backbone`, `aggregation`, `agg_config`, `ft_strategy`, `output_dim`, `freeze_bn`, `similarity_margin`, `loss_type`, `training_split_hash`, `training_config`, `wandb_run_id`, plus Python/NumPy/Torch/CUDA RNG states.

4. **Evaluation Output (`results.json`)** *(Owner 3)*:
   Each model entry records `output_dim`, `ft_strategy`, `aggregation`, `positive_distance_threshold_m`, and nested dicts for `SF-XS/test`, `Tokyo-XS/test`, and `SVOX/{snow,rain,sun,night,overcast}` with `R@1`, `R@5`, `R@10`, `R@20`, `queries`, `queries_without_positives`.

### 5.3 Gate 1 Exit Criteria (Target: Dec 9)
- [ ] Frozen `splits/gsv_xs_split.json` committed, leakage-audited, and loaded by `training.py`.
- [ ] Unit tests pass for `contrastive_loss`, all `ft_strategy` shapes/gradients, and checkpoint save/resume round-trip.
- [ ] **Table 1 Row 1** (`ResNet18` ImageNet zero-shot + GAP on `layer4`, `512`-d) evaluated across all 7 test sets and logged in [`docs/ITERATION_LOG.md`](./docs/ITERATION_LOG.md).
- [ ] Fine-tuning pilot completed on `ResNet18 + GAP` (`GSV-XS` val only); **one single `ft_strategy` frozen** for Step 2.
- [ ] **Report Draft:** Sections 1–2 drafted (task setup, datasets & exact split construction/percentage, exact contrastive loss formulation + citation + margin, pilot rationale).
- [ ] Gate 1 Retrospective completed in [`docs/ITERATION_LOG.md`](./docs/ITERATION_LOG.md) and Step 2 hyperparameters/budgets finalized.

---

## 6. Step 2 — Mandatory Baselines (`GeM`, `NetVLAD`, `SALAD`) *(Outline — Finalized at Gate 1)*

**Window:** Dec 10 – Dec 20, 2026 | **Gate 2:** Dec 20, 2026  
**Prerequisite:** Frozen `ft_strategy`, split manifest, loss formulation, and resumable W&B trainer from Gate 1.

### 6.1 Parallel 4-Person Allocation (Maximizing 4× Colab Free T4 GPUs)

Each aggregation lead implements their head in an isolated file under `models/aggregators/` (passing head hyperparams via `--agg-config` without modifying `parser.py` or `training.py`) and trains on their own Colab Free account + shared Drive dataset cache so all 3 baselines run in parallel:

- **Owner A — `ResNet18 w/ GeM` `[19]` (`models/aggregators/gem.py`):** Implement `GeM` pooling (learnable `p` initialized to `3.0`, clamped `eps=1e-6` for fp16/bf16 numerical stability). Tune LR, margin, and optional learnable vs fixed `p` on `GSV-XS` validation.
- **Owner B — `ResNet18 w/ NetVLAD` `[2]` (`models/aggregators/netvlad.py`):** Implement `NetVLAD` layer (`1x1` conv soft assignment + cluster residuals + intra-normalization + L2-norm) with k-means centroid initialization on `GSV-XS` train local features via the `init_aggregator(train_loader, device)` hook (reference: `deep-visual-geo-localization-benchmark`). Validate cluster count `K` (e.g., `64` vs `32`; `256 * 64 = 16,384`-d if `conv4`), LR (often separate/higher LR or Adam vs SGD), and T4 VRAM footprint.
- **Owner C — `ResNet18 w/ SALAD` `[13]` (`models/aggregators/salad.py`):** Implement `SALAD` optimal-transport aggregator (`cluster_features`, `score`, learnable `dust_bin`, log-domain Sinkhorn iterations) adapted for a CNN feature map (no ViT `[CLS]` token: validate GAP-projected global token `g` vs local-only `g = 0`, cluster count `m`, projected dim `l`, Sinkhorn iterations `t`). Check dimensionality vs VRAM (`m * l + g`, e.g., `64 * 128 + 256 = 8,448`-d or compact `64 * 64 + 128`).
- **Owner D — Cross-Cutting Validation, Error Analysis & Extension Scouting:** Maintain uniform evaluation script & Table 1 generator, run controlled sanity checks (e.g., augmentation/optimizer consistency across heads), perform **diagnostic error analysis** on validation and (once Gate 2 models freeze) across the 7 test sets (especially `SVOX` weather/night drops, `R@1` vs `R@20` headroom, descriptor memory size, and confidence/distance separation), and prepare the Gate 2 Extension Decision brief.

### 6.2 Gate 2 Exit Criteria (Target: Dec 20 — Before Holidays)
- [ ] All 4 rows of **Table 1** (`Zero-Shot GAP`, `NetVLAD`, `GeM`, `SALAD`) trained with the **identical frozen `ft_strategy`** and evaluated **once** on all 7 test sets (`SF-XS test`, `Tokyo-XS`, `SVOX` Snow/Rain/Sun/Night/Overcast) reporting `R@1 / R@5 / R@10` and `output_dim`.
- [ ] Every hyperparameter choice documented and backed solely by `GSV-XS` validation curves/W&B runs.
- [ ] **Extension Choice Locked (`6.1`–`6.6`)** using the Decision Matrix below, with concrete 4-person Step 3 task plan logged in [`docs/ITERATION_LOG.md`](./docs/ITERATION_LOG.md).
- [ ] **Report Draft:** Section 3 drafted (Table 1, zero-shot vs fine-tuned analysis, `NetVLAD` vs `GeM` vs `SALAD` comparison with hypotheses across domains).

---

## 7. Gate 2 Extension Decision Matrix (Sections `6.1`–`6.6`)

Keep the extension **completely open until Gate 2**. Use actual baseline bottlenecks to pick one:

| Extension | Diagnostic Trigger from Baselines | Impl. Effort | Colab Free T4 Cost | 4-Person Parallelizability | Extra Tier-2 Papers for `theory/` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **6.1 Does the Loss Function Matter?** *(Contrastive vs Triplet `[12]` vs Multi-Similarity `[24]`)* | Baselines show slow convergence, unstable loss curves, or weak separation across `SF-XS`/`SVOX` despite good head design; want controlled metric-learning depth. | **Low–Med** (swap loss + in-batch mining on ≥2 heads; reuse Contrastive runs). | **Medium** (4 new training runs: 2 losses × ≥2 heads + val tuning). | **High** (1 member per `(loss, head)` pair + 1 mining/analysis lead). | `[12]`, `[24]` |
| **6.2 Can Re-ranking Improve Performance at an Acceptable Cost?** *(SuperGlue `[20]`, LoFTR `[21]`, SuperPoint+LightGlue `[7, 15]` on top-20)* | Large gap between `R@1` and `R@20` across test sets (correct place is retrieved in top-20 but ranked low), especially on `Tokyo-XS` / `SVOX`. | **Medium** (inference-only integration; reference `To-Match-or-Not-to-Match`; careful latency benchmarking + RANSAC). | **Med–High** (no training, but matching `K=20` pairs × 3 matchers × ≥3 VPR models × 7 test sets takes significant T4 wall time). | **High** (1 member per matcher + 1 timing/RANSAC/Table 2 harness lead). | `[7]`, `[15]`, `[20]`, `[21]` |
| **6.3 How Can Retrieval-Only Signals Estimate Uncertainty?** *(L2 dist `[18]`, PA-score `[10]`, SUE `[26]`, custom/learned LR or VAE `[14]`; AUPRC, Spearman, $R^2$ `[23]`, AUSC `[25]`)* | High failure rate on severe `SVOX` shifts (`Night`/`Snow`/`Rain`) where reliability/rejection matters; want rich scientific novelty without retraining VPR backbones. | **Medium** (frozen baselines; implement post-hoc scores + learned estimator on `GSV-XS`/`SVOX` train + calibration metrics). | **Low** (descriptor extraction once; post-hoc scoring & LR/VAE training are very fast on T4/CPU). | **High** (1 classical scores, 1 SUE/PA-score, 1 learned LR/VAE + custom score, 1 metrics/AUPRC/AUSC harness). | `[10]`, `[14]`, `[18]`, `[23]`, `[25]`, `[26]` |
| **6.4 How Can Descriptor Memory Be Reduced?** *(PCA, PCA-whitening, Learned Whitening `[19]` on ≥2 models)* | High-dim heads (`NetVLAD` 16k-d, `SALAD` 8k-d) dominate recall while compact `GeM` (256-d) trails; want crisp memory-vs-recall curves. | **Low–Med** (fit PCA/PCAw on `GSV-XS` train descriptors; train learned whitening linear layer on `GSV-XS` train; sweep dims). | **Low** (fast feature extraction + linear/PCA sweeps on T4/CPU). | **Medium** (1 PCA/PCAw, 1 learned whitening, 1 dim-sweep/storage metrics, 1 plotting/analysis). | None new (covered by Tier-1 `[19]`) |
| **6.5 How Do Transformer Backbones Perform for VPR?** *(e.g., DINOv2 ViT-S/14 `[17]` zero-shot GAP + NetVLAD, GeM, SALAD)* | `ResNet18` struggles heavily on cross-domain `SVOX`/`Tokyo-XS` and team wants to quantify CNN vs ViT foundation-model representations cleanly. | **Medium** (patch-token spatial reshape excluding `[CLS]`/register tokens; reuse Step 2 heads & pipeline). | **Med–High** (ViT-S/14 fine-tuning pilot + 3 heads on `224x224` fits T4 with AMP + partial freezing). | **High** (mirrors Step 2: 1 ViT adapter/pilot + 3 heads in parallel). | `[17]` |
| **6.6 Got Your Own Idea?** | Specific hypothesis grounded in baseline failure analysis — **must obtain instructor approval before Gate 2 closes**. | Varies | Varies | Design explicitly at Gate 2 | Topic-dependent |

---

## 8. Step 3 & Step 4 — High-Level Execution & Final Submission

### Step 3 — Chosen Extension (Dec 21, 2026 – Jan 6, 2027 | Gate 3: Jan 6)
- **Kickoff (Dec 21–22):** Immediately add Tier-2 paper cards for the selected extension into `theory/`, finalize module contracts and 4-person split in [`docs/ITERATION_LOG.md`](./docs/ITERATION_LOG.md), and build a minimal smoke-tested pipeline before the holiday dip.
- **Holiday Buffer (Dec 23 – Jan 2):** Async experiments on 4× Colab Free accounts with strict resumable checkpoints and W&B logging; no blocking multi-person merges scheduled during peak holidays.
- **Gate 3 (Jan 6):** All extension experiments frozen on validation, evaluated on the 7 test sets with all required extension metrics, and **Report Section 4** drafted.

### Step 4 — Consolidation, Code Hygiene & Final PDF Report (Jan 7 – Jan 13, 2027 | Submit: Jan 14)
- **Code Hygiene & Reproducibility Audit:**
  - [ ] Remove dead scripts, scratch notebooks, hardcoded Colab/local paths, and debug prints.
  - [ ] Confirm **zero model weights (`*.pt`, `*.pth`) and zero datasets (`data/`)** exist in git history or the submission zip.
  - [ ] Verify `README.md` contains exact reproduction commands (setup, split manifest, train, resume, evaluate baselines, run extension).
  - [ ] Run a clean end-to-end smoke test from a fresh clone (`pip install -e .` + unit tests + `--help`).
- **Final PDF Report Checklist:**
  - [ ] Follows course guidelines; clean figures, LaTeX tables, and consistent notation.
  - [ ] Includes exact `GSV-XS` train/val split percentage and place-disjoint construction method.
  - [ ] States exact Contrastive Loss equation, citation/implementation, and margin hyperparameter.
  - [ ] Table 1 covers all 4 mandatory baselines across all 7 test sets (`SF-XS test`, `Tokyo-XS`, 5 separate `SVOX` conditions) with `R@1`, `R@5`, `R@10`, and dimensionality.
  - [ ] Justifies all hyperparameters from `GSV-XS` validation only; never leaks test sets.
  - [ ] Compares fine-tuned vs zero-shot and `NetVLAD` vs `GeM` vs `SALAD` with grounded explanations.
  - [ ] Completes all required metrics, hardware/timing disclosures (if `6.2`), and discussion for the chosen Extension (`6.1`–`6.6`).
  - [ ] Full proofread by all 4 members by **Jan 13** (24-hour buffer before Jan 14 deadline).
