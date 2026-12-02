# Iterative Development Plan — Visual Place Recognition (AML 2026–27)

**Course:** Advanced Machine Learning A.Y. 2026–27, Politecnico di Torino  
**Team:** 4 members — **P1:** Miky (`Data & SALAD`) · **P2:** Fede (`Training & NetVLAD`) · **P3:** Cla (`Evaluation & Framework`) · **P4:** Vince (`Model Architecture & GeM`)  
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
| `datasets/train_dataset.py` | `place_id_from_path()` (`fields[-2]`), `group_gsv_images()`, `PlaceDataset` (`P x K` sampling; PyTorch `_worker_loop` seeds Python/NumPy/Torch per worker). | Cannot load a frozen train/val split manifest JSON. | Verify end-to-end reproducibility across multi-worker runs and checkpoint resume (optionally pass explicit `worker_init_fn` if desired). |
| `datasets/test_dataset.py` | `PathDataset`, `coordinates_from_paths()` (`fields[1:3]`), `benchmark_sets()` for `SF-XS test`, `Tokyo-XS`, and all 5 `SVOX` test subsets. | Clean — matches all 7 test sets. | Assumes single UTM zone per dataset (valid for SF/Tokyo/Oxford; verify on downloaded filenames). |
| `datasets/transforms.py` | Fixed `224x224` resize, ImageNet mean/std, `list_images()`. | Configurable augmentation flag. | `RandAugment(num_ops=3)` includes aggressive rotations/shears/inversions that can hurt VPR; treat as a validation check item (non-blocking). |
| `download_datasets.py` | Downloads & unpacks `tokyo_xs`, `sf_xs`, `gsv_xs`, `svox` via `gdown`. | No `--data-dir` flag; no skip-if-exists guard. | Hardcodes local `data/`; re-downloads unconditionally (triggers Google Drive rate limits). |
| `Colab_examples.ipynb` | Basic Drive mount, clone, `pip install -e .`, train snippet. | Points to upstream repo instead of team fork; tells users to run `download_datasets.py` every session. | Must switch to team fork URL + one-time persistent dataset path on shared Google Drive. |
| `pyproject.toml` & `.gitignore` | Editable install, core PyTorch/sklearn deps; `.gitignore` **already excludes** `artifacts/`, `pdf/`, `data/`, `*.pt`, `*.pth`, `*.ckpt`, `*.zip`, `wandb/`, and `.DS_Store`. | Optional dev/logging extras (`pytest`, `tqdm`, `wandb`) not in `pyproject.toml`. | Keep optional tooling (`wandb`, `pytest`) non-blocking so core training/evaluation runs out-of-the-box with minimal dependencies. |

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
| **Step 0** | Nov 26 – Dec 3 | Shared theory study, interface/split/protocol agreement, repo & Drive bootstrap | **Gate 0: Dec 3** | Report outline + BibTeX skeleton |
| **Step 1 (Phase 1)** | Dec 2 – Dec 9 | Shared infrastructure, frozen `GSV-XS` split, synthetic-tensor head dev (`SALAD`/`NetVLAD`/`GeM`), zero-shot Row 1 implementation & validation smoke test, `ResNet18 + GAP` pilot | **Gate 1: Dec 9** | Draft Sec. 1 (Problem & Protocol) & Sec. 2 (Datasets, Split & Contrastive Loss) |
| **Step 2 (Phase 2)** | Dec 10 – Dec 20 | Train & tune `SALAD`, `NetVLAD`, `GeM` (val only) → pick Extension (val only) → evaluate frozen Table 1 on 7 test sets | **Gate 2: Dec 20** *(pre-holiday lock)* | Draft Sec. 3 (Mandatory Baselines, Table 1, Hyperparameters & Error Analysis) |
| **Step 3 (Phase 3)** | Dec 21 – Jan 6 *(includes Dec 23–Jan 2 holiday buffer)* | Implement, validate, and test the chosen Extension (`6.1`–`6.6`) across a fresh 4-person split | **Gate 3: Jan 6** | Draft Sec. 4 (Extension Method, Results & Discussion) |
| **Step 4** | Jan 7 – Jan 13 | Reproducibility check, code cleanup, final figures/tables, PDF review | **Submission: Jan 14** | Final PDF Report + clean GitHub repo / code-only zip |

---

## 4. Step 0 — Onboarding, Theory, Lab Prep & Initial Team Agreement *(Detailed)*

**Window:** Nov 26 – Dec 3, 2026 | **Gate 0:** Dec 3, 2026

### 4.1 Course Lab Propaedeuticity

| Lab | Priority | Concrete VPR Takeaways | Links |
| :--- | :--- | :--- | :--- |
| **Lab 1 — Dataset & DataLoader** | **High** | Custom `Dataset`/`DataLoader`, `@`-metadata parsing, `224x224` transforms, VPR-safe augmentation audit (`RandAugment` vs photometric-only). | [NB 1a](https://colab.research.google.com/drive/1CfXwKlB4EIgasClLBi6-OggWFjwVIT5U?usp=sharing) · [NB 1b](https://colab.research.google.com/drive/1AVbofw_tN794gQ8JeH75OxaL4_rao_8f?usp=sharing) |
| **Lab 2 — Training a Custom Model** | **High** | Custom `nn.Module` heads (`GeM`, `NetVLAD`, `SALAD`), clean train/eval loops, extending `state_dict` saving to full resumable checkpoints. | [NB 2](https://colab.research.google.com/drive/1AyPjSbUWr6Y46mlYNqwRA7BO3Yuxwo1m) |
| **Lab 3 — Project Setup from Scratch** | **High** | Modular repo layout, Git branch/PR workflow, `pyproject.toml`/deps, local → GitHub → Colab loop, shared W&B experiment tracking. | [Skeleton](https://github.com/FarInHeight/lab-project-skeleton) · [NB 3](https://colab.research.google.com/drive/1sLHv8x3p_SOI2Y6wo5sf1XaId329HxH4?usp=sharing) |
| **Lab 5 — Transfer Learning** | **High** | ImageNet-pretrained `ResNet18` adaptation, selective freezing/fine-tuning, W&B run logging. | [NB 5](https://colab.research.google.com/drive/12F1MewpyfmssKbNEBIKDlYsDVRb2tYQ0?usp=sharing) |
| **Lab 4 — AlexNet & ResNet** | **Medium** | ResNet stage anatomy (`conv1`..`conv5_x` ↔ `layer1`..`layer4`) needed for `conv4` cropping & selective freezing; strict train/val/test discipline. | [NB 4](https://colab.research.google.com/drive/1CN3ogAYfF2YZ8BybmDAOS3gfCqfvGFm_) |
| **Lab 6 — RNNs / ConvLSTM** | **Low (Skip)** | Video RNNs are unrelated to single-image VPR; only skim pre-`avgpool` spatial feature extraction and backbone freezing if needed. | — |

### 4.2 Theory Study — Shared Foundations & Role-Aligned Deep Dives

Use [`theory/INDEX.md`](./theory/INDEX.md) as the shared reading order so everyone understands the full VPR pipeline (`VPR` & retrieval metrics, global descriptors & metric learning, `Contrastive Loss`, `GeM`, `NetVLAD`, `SALAD` & Optimal Transport, candidate extensions) before finalizing roles, then deepen each `P1`–`P4` vertical (resolving `[TO VERIFY]` items in `theory/*.md`):

- **P1 (Data Engineering & `SALAD`):** `[1]` GSV-Cities, `[6]` SVOX, `[13]` SALAD (`+ [3]` MegaLoc).
- **P2 (Training Engine & `NetVLAD`):** `[9]` Contrastive Loss, `[2]` NetVLAD (`+ [5]` Deep VGL Benchmark).
- **P3 (Evaluation & Experimental Framework):** `[16]` VPR Survey, `[4]` SF-XL, `[22]` Tokyo 24/7, `[8]` RANSAC + candidate Extensions overview.
- **P4 (Model Architecture & `GeM`):** `[11]` ResNet, `[19]` GeM (+ fine-tuning strategies in `[5]`).

### 4.3 Shared Infrastructure Setup Checklist

- [ ] **GitHub Team Fork & Workflow:** Confirm all 4 members have Collaborator push access to the single team fork (`origin`). Use short-lived feature branches (`feat/<topic>`, `exp/<topic>`) and lightweight PRs (keep git workflow lean and non-blocking).
- [x] **`.gitignore` Verification:** Verified — `data/`, `*.pt`, `*.pth`, `*.ckpt`, `*.zip`, `wandb/`, `artifacts/`, `pdf/`, and `.DS_Store` are already excluded in `.gitignore`.
- [ ] **One-Time Shared Google Drive Datasets:** One member (`P1`) downloads `gsv_xs`, `sf_xs`, `tokyo_xs`, `svox` **once** into a shared Drive folder (`SharedDrive/VPR_AML26/data/`), verifies the folder layout against `README.md`, and shares read-only access with all 4 Google accounts (keep `SharedDrive/VPR_AML26/artifacts/<member_or_run>/` writable for checkpoints). In Colab, copy/extract or symlink from Drive to `/content/data` (local SSD) for fast I/O, while writing checkpoints directly to Drive.
- [ ] **Experiment Logging (`training_history.json` + Optional W&B):** Keep `training_history.json` as the zero-dependency mandatory log; optionally set up a shared W&B project (e.g., `polito-aml26-vpr`) behind an opt-in `--wandb` flag so it never blocks local/Colab runs.
- [ ] **Colab Free ↔ Local GPU Parity:** Verify `python -m pip install -e .` works on both local environments and Colab Free (T4 15 GB) with **zero hardcoded paths** (all paths via CLI `--data-root`, `--train-dir`, `--output-dir`, `--split-manifest`).

### 4.4 Gate 0 Exit Criteria (Target: Dec 1–3)
1. All 4 members have completed core theory study (`VPR`, metric learning, `Contrastive Loss`, `GeM`, `NetVLAD`, `SALAD`, retrieval metrics, candidate extensions) and agreed on interfaces, split protocol, and stable `P1`–`P4` ownership.
2. Datasets reside persistently on shared Google Drive and match the exact expected directory tree (verified image counts logged in [`docs/ITERATION_LOG.md`](./docs/ITERATION_LOG.md)).
3. Every member can run a 10-second `python main.py --help` smoke check on Colab Free and/or local GPU.

---

## 5. Step 1 (Phase 1) — Shared Infrastructure, Frozen Split, Zero-Shot Baseline & Fine-Tuning Pilot *(Detailed)*

**Window:** Dec 2 – Dec 9, 2026 | **Gate 1:** Dec 9, 2026  
**Goal:** Eliminate every starter-repo bug/TODO blocking baselines, freeze the `GSV-XS` split, implement and validate Row 1 (Zero-Shot) on `GSV-XS` validation, and freeze the single best `ResNet18` fine-tuning strategy on `GSV-XS` validation. Defer all final test-set evaluations to Step 2, after extension selection and baseline configuration freezing.

> **Real Parallelism Across Phases 1 & 2:** Stable end-to-end ownership (`P1`–`P4`) pairs each Phase 1 infrastructure module with its Phase 2 baseline so workload stays balanced (`P1: Data + SALAD`, `P2: Training + NetVLAD`, `P3: Eval + Extension Prep`, `P4: Backbone/Pilot + GeM`). **Phases 1 and 2 overlap in code development:** once the 6 interface contracts below are agreed on Day 1, aggregators (`SALAD`, `NetVLAD`, `GeM`), loss, and evaluator are implemented and unit-tested immediately using synthetic data/tensors (`[B, C, H, W]`), without waiting for the rest of the pipeline. **Only final baseline training waits for the `ResNet18 + GAP` pilot and pipeline integration.**

### 5.1 Stable 4-Person Ownership (`P1`–`P4`: Phase 1 Infrastructure + Early Aggregator Dev)

| Role (`P1`–`P4`) | Scope & Files | Phase 1 Deliverables (+ Parallel Synthetic-Tensor Prep for Phase 2) |
| :--- | :--- | :--- |
| **P1 (Miky) — Data Engineering & `SALAD`** | `download_datasets.py`, `datasets/train_dataset.py`, `datasets/transforms.py`, `splits/gsv_xs_split.json`, `Colab_examples.ipynb`, `models/aggregators/salad.py` | 1. Manage persistent Drive dataset storage; add `--data-dir` and skip-if-exists to `download_datasets.py`; update `Colab_examples.ipynb` to use team fork + Drive cache.<br>2. Build shared `splits/gsv_xs_split.json` (place-disjoint, default 90% train / 10% val, deterministic `(gallery, query)` val pairs). Run **zero-leakage & reproducibility audit**: zero shared `place_id`, check inter-place UTM distances on `GSV-XS` (to verify `place_id` vs `25 m` validation alignment), and verify `DataLoader` resume reproducibility.<br>3. Add configurable `--augment` (`none` / `color` / `randaugment`, non-blocking ablation).<br>4. *Parallel Phase 2 prep:* implement & unit-test CNN-adapted `SALAD` (`models/aggregators/salad.py`: projections, log-Sinkhorn, dustbin) on synthetic feature maps. |
| **P2 (Fede) — Training Engine & `NetVLAD`** | `utils.py`, `parser.py`, `training.py`, `pyproject.toml`, `models/aggregators/netvlad.py` | 1. Implement shared `contrastive_loss(descriptors, labels, margin)` in `utils.py` in `float32` + unit tests (zero-loss edge case, gradient flow, fp16 safety).<br>2. Fix `parser.py` defaults (`--backbone resnet18`, `--output-dir artifacts/resnet18_...`) and add `--aggregation`, `--agg-config` (JSON string for head kwargs), `--ft-strategy`, `--split-manifest`, `--optimizer` (`sgd`/`adam`/`adamw`), plus optional non-blocking `--scheduler` and `--wandb` flags.<br>3. Generalize `training.py`: remove hardcoded `"gem"`, call optional `model.init_aggregator(training_loader, device)` before epoch 0 when not resuming, persist full metadata in `last.pt`/`best.pt` + `training_history.json`, and fix `steps_per_epoch > len(training_loader)` truncation. Verify end-to-end checkpoint resume.<br>4. *Parallel Phase 2 prep:* implement & unit-test `NetVLAD` (`models/aggregators/netvlad.py` + centroid init hook) on synthetic tensors. |
| **P3 (Cla) — Evaluation & Experimental Framework** | `evaluation.py`, `main.py`, `datasets/test_dataset.py` | 1. Verify descriptor extraction, top-20 retrieval, and `recall_at_n()`: pass `device` explicitly, record `output_dim` in output JSON, check `queries_without_positives` denominator convention across the 7 benchmarks, and verify whether `validation_recall()` should stay `place_id`-based or align with `25 m` UTM radius.<br>2. Fix `main.py` `--mode evaluate` to reconstruct any model dynamically from checkpoint metadata (`backbone`, `aggregation`, `ft_strategy`, `agg_config`) instead of hardcoded `"gem"`; add `--skip-zeroshot`.<br>3. Implement & verify **Row 1 Zero-Shot Baseline (`ResNet18 + GAP`, no fine-tuning, `layer4`, `512`-d)** using synthetic inputs and `GSV-XS` validation. Defer evaluation across all 7 test sets to Step 2, after extension selection and baseline configuration freezing.<br>4. *Parallel Phase 2 prep:* build uniform comparison table generator and begin early scouting/scaffolding for candidate Extensions (e.g., `6.3` / `6.4`). |
| **P4 (Vince) — Model Architecture & `GeM`** | `models/resnet.py`, `models/__init__.py`, `models/aggregators/__init__.py`, `models/aggregators/gem.py` | 1. Implement `ResNet18` feature extraction, layer cropping, and selective freezing in `ResNetDescriptor` (`zeroshot_conv5` `512`-d, `crop_conv4_full` `256`-d, `crop_conv4_freeze_conv3`, `full_conv5_freeze_conv4`, `full_conv5_full`), pruning unused stages and handling `freeze_bn` cleanly.<br>2. Define the common aggregator interface (`models/aggregators/` + `init_aggregator` no-op default) and shape/gradient unit tests for every `ft_strategy`.<br>3. *Parallel Phase 2 prep:* implement & unit-test `GeM` (`models/aggregators/gem.py`: learnable `p`, `fp16`-safe `eps` clamping).<br>4. Once `P1`–`P2` merge, run the **`ResNet18 + GAP` fine-tuning pilot** on `GSV-XS` **validation only** and select the single common `ft_strategy` for Phase 2. |

> **Mid-Step 1 Integration Milestone (Dec 5):** `P1` (split & DataLoader), `P2` (loss & core trainer), `P3` (validation evaluator), and `P4` (ResNet18 backbone & GAP) merge their essential Phase 1 components by **Dec 5**, so Zero-Shot validation and the fine-tuning pilot can run during Dec 6–9. Optional tooling and advanced features must not block this milestone.

### 5.2 Module Interface Contracts (Agree at Initial Team Sync)

Agree on these 6 contracts upfront so `P1`–`P4` develop and unit-test in parallel with synthetic data/tensors:

1. **Split Manifest (`splits/gsv_xs_split.json`)** *(`P1` → `P2`, `P3`, `P4`)*:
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

2. **Model Factory Signature (`models/resnet.py` + `models/aggregators/`)** *(`P4` → `P1`, `P2`, `P3`)*:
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

3. **Checkpoint Schema (`last.pt` / `best.pt`)** *(`P2` → `P3`)*:
   Required keys: `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict` (or `None`), `scaler_state_dict`, `epoch`, `best_validation_recall_at_1`, `backbone`, `aggregation`, `agg_config`, `ft_strategy`, `output_dim`, `freeze_bn`, `similarity_margin`, `loss_type`, `training_split_hash`, `training_config`, `wandb_run_id` (optional), plus Python/NumPy/Torch/CUDA RNG states.

4. **Evaluation Output (`results.json`)** *(`P3`)*:
   Each model entry records `output_dim`, `ft_strategy`, `aggregation`, `positive_distance_threshold_m`, and nested dicts for `SF-XS/test`, `Tokyo-XS/test`, and `SVOX/{snow,rain,sun,night,overcast}` with `R@1`, `R@5`, `R@10`, `R@20`, `queries`, `queries_without_positives`.

5. **Aggregator Interface (`models/aggregators/`)** *(P4 → P1, P2, P3)*:

   - Each aggregator is implemented as a `torch.nn.Module`.
   - Input: spatial feature maps `[B, C, H, W]`.
   - Output: global descriptors `[B, output_dim]`.
   - Each aggregator exposes `output_dim: int`.
   - Input channels must be configurable according to the selected backbone.
   - **SALAD spatial constraint:** Under the standard dustbin formulation, require `num_clusters < H * W` for strictly positive dustbin mass.
     - Conv4 (`14 x 14`): 196 spatial locations.
     - Conv5 (`7 x 7`): 49 spatial locations.
     - Cluster count must be selected according to the backbone configuration chosen during the fine-tuning pilot.
   - The common VPR model guarantees final L2 normalization.
   - Method-specific normalization remains inside each aggregator.
   - All trainable operations must support backpropagation.
   - Each aggregator must support independent synthetic-tensor tests.
   - Initialization requiring training data must use the shared
     `model.init_aggregator(train_loader, device)` hook.

6. **DataLoader Batch Contract (`P1` → `P2`)**:

   - Images: tensor of shape `[P, K, 3, 224, 224]`,
     where P is the number of places per batch and K
     is the number of images per place.
   - Labels: integer place labels of shape `[P, K]`.
   - The Training Engine flattens images to
     `[P*K, 3, 224, 224]` and labels to `[P*K]`,
     preserving their alignment.
   - Images from the same place must share the same label.
   - Images from different places must have distinct labels.
   - The VPR model returns descriptors of shape `[P*K, d]`.
   - The Contrastive Loss receives the descriptors and
     their corresponding flattened labels.
   - Verify batch shapes and label alignment through
     synthetic unit tests.



### 5.3 Gate 1 Exit Criteria (Target: Dec 9)
- [ ] Frozen `splits/gsv_xs_split.json` committed, leakage-audited, validation protocol (`place_id` vs `25 m`) verified, and loaded by `training.py`.
- [ ] Unit tests pass for `contrastive_loss`, all `ft_strategy` shapes/gradients, synthetic-tensor forward passes of `GeM`/`NetVLAD`/`SALAD`, and checkpoint save/resume round-trip.
- [ ] **Table 1 Row 1** (`ResNet18` ImageNet zero-shot + GAP on `layer4`, `512`-d) implemented, verified on `GSV-XS` validation, and ready for final test evaluation in Step 2. Validation results logged in [`docs/ITERATION_LOG.md`](./docs/ITERATION_LOG.md).
- [ ] Fine-tuning pilot completed on `ResNet18 + GAP` (`GSV-XS` val only); **one single common `ft_strategy` frozen** for Step 2.
- [ ] **Report Draft:** Sections 1–2 drafted (task setup, datasets & exact split construction/percentage, exact contrastive loss formulation + citation + margin, pilot rationale).
- [ ] Gate 1 Retrospective completed in [`docs/ITERATION_LOG.md`](./docs/ITERATION_LOG.md) and Step 2 training budgets finalized.

---

## 6. Step 2 (Phase 2) — Mandatory Baselines (`SALAD`, `NetVLAD`, `GeM`) & Extension Prep

**Window:** Dec 10 – Dec 20, 2026 | **Gate 2:** Dec 20, 2026  
**Prerequisite for Final Training:** Common `ft_strategy` selected on validation by the pilot, frozen split manifest, and integrated trainer/evaluator from Gate 1.

### 6.1 Parallel 4-Person Execution (`P1`–`P4` Phase 2)

Each baseline owner trains their pre-built aggregator head on the GSV-XS training split and selects hyperparameters and checkpoints exclusively on the validation split, using their own Colab account and the shared Drive dataset cache. Final evaluation on the 7 test sets takes place only after extension selection and baseline configuration freezing:

- **P1 (Miky) — `ResNet18 w/ SALAD` `[13]` (`models/aggregators/salad.py`):** Train and tune CNN-adapted `SALAD` (`cluster_features`, `score`, learnable `dust_bin`, log-domain Sinkhorn iterations; validate global GAP token `g` vs local-only `g = 0`, cluster count `m`, projected dim `l`, Sinkhorn iterations `t`, LR) strictly on `GSV-XS` validation; check `output_dim` vs T4 VRAM (`e.g., 64 * 128 + 256 = 8,448`-d or compact `64 * 64 + 128`). Ensure that the selected cluster count satisfies
the spatial constraint defined in Section 5.2.
- **P2 (Fede) — `ResNet18 w/ NetVLAD` `[2]` (`models/aggregators/netvlad.py`):** Run k-means centroid initialization on `GSV-XS` train local features via `init_aggregator(train_loader, device)`, then train and tune `NetVLAD` (`1x1` conv soft assignment + cluster residuals + intra-normalization + L2-norm; validate cluster count `K` such as `64` vs `32`, `256 * 64 = 16,384`-d if `conv4`, optimizer/LR, and T4 VRAM) strictly on `GSV-XS` validation.
- **P3 (Cla) — Comparative Evaluation, Validation Error Analysis & Extension Coordination:** Verify uniform evaluation across all 4 frozen baselines (`Zero-Shot GAP`, `NetVLAD`, `GeM`, `SALAD`), compile the shared comparative table + validation error analysis, and lead early experimental preparation & scaffolding for the mandatory Extension so Step 3 starts with zero downtime.
- **P4 (Vince) — `ResNet18 w/ GeM` `[19]` (`models/aggregators/gem.py`):** Train and tune `GeM` (learnable `p` initialized to `3.0`, `fp16`-safe `eps=1e-6` clamping; validate learnable vs fixed `p`, LR, and margin) strictly on `GSV-XS` validation.

### 6.2 Gate 2 Exit Criteria (Target: Dec 20 — Before Holidays)
- [ ] **Extension Choice Locked (`6.1`–`6.6`) strictly from `GSV-XS` validation diagnostics & architectural trade-offs (zero test-set peeking)**, with a fresh balanced 4-person Step 3 task split logged in [`docs/ITERATION_LOG.md`](./docs/ITERATION_LOG.md).
- [ ] All 4 rows of **Table 1** (`Zero-Shot GAP`, `NetVLAD`, `GeM`, `SALAD`) evaluated at frozen configurations on all 7 test sets, reporting `R@1 / R@5 / R@10` and `output_dim`. The Zero-Shot GAP baseline uses the unmodified ImageNet-pretrained ResNet18 with GAP over `layer4`. The three fine-tuned models share the same `ft_strategy` selected through the GSV-XS validation pilot.
- [ ] Every hyperparameter choice documented and backed solely by `GSV-XS` validation curves/logs.
- [ ] **Report Draft:** Section 3 drafted (Table 1, zero-shot vs fine-tuned analysis, `NetVLAD` vs `GeM` vs `SALAD` comparison across domains).

---

## 7. Extension Selection Matrix (Sections `6.1`–`6.6` — Zero Test-Set Leakage)

Select one common mandatory extension **without using Test Set results to drive the decision** — base the choice solely on **`GSV-XS` validation behavior, architectural properties (e.g., descriptor memory footprint), scientific interest, compute budget, and 4-person parallelizability** (early frontrunners to evaluate closely: **`6.3` Uncertainty Estimation** and **`6.4` Descriptor Memory Reduction**). Once chosen, re-partition Step 3 cleanly across all 4 members:

| Extension | Validation-Only / Architectural Rationale | Impl. Effort | Colab Free T4 Cost | 4-Person Parallelizability | Extra Tier-2 Papers for `theory/` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **6.1 Does the Loss Function Matter?** *(Contrastive vs Triplet `[12]` vs Multi-Similarity `[24]`)* | Validation curves show slow convergence, unstable loss, or weak positive/negative margin separation despite good head design; want controlled metric-learning depth. | **Low–Med** (swap loss + in-batch mining on ≥2 heads; reuse Contrastive runs). | **Medium** (4 new training runs: 2 losses × ≥2 heads + val tuning). | **High** (1 member per `(loss, head)` pair + 1 mining/analysis lead). | `[12]`, `[24]` |
| **6.2 Can Re-ranking Improve Performance at an Acceptable Cost?** *(SuperGlue `[20]`, LoFTR `[21]`, SuperPoint+LightGlue `[7, 15]` on top-20)* | Large validation gap between `R@1` and `R@20` (correct place retrieved in top-20 on `GSV-XS` val but ranked below top-1); want two-stage geometric verification analysis. | **Medium** (inference-only integration; reference `To-Match-or-Not-to-Match`; careful latency benchmarking + RANSAC). | **Med–High** (no training, but matching `K=20` pairs × 3 matchers × ≥3 VPR models × 7 test sets takes significant T4 wall time). | **High** (1 member per matcher + 1 timing/RANSAC/Table 2 harness lead). | `[7]`, `[15]`, `[20]`, `[21]` |
| **6.3 How Can Retrieval-Only Signals Estimate Uncertainty?** *(L2 dist `[18]`, PA-score `[10]`, SUE `[26]`, custom/learned LR or VAE `[14]`; AUPRC, Spearman, $R^2$ `[23]`, AUSC `[25]`)* | High scientific value on reliability/rejection using frozen baseline descriptors (no backbone retraining); fast post-hoc scoring + learned estimator on `GSV-XS`/`SVOX` train. | **Medium** (frozen baselines; implement post-hoc scores + learned estimator on `GSV-XS`/`SVOX` train + calibration metrics). | **Low** (descriptor extraction once; post-hoc scoring & LR/VAE training are very fast on T4/CPU). | **High** (1 classical scores, 1 SUE/PA-score, 1 learned LR/VAE + custom score, 1 metrics/AUPRC/AUSC harness). | `[10]`, `[14]`, `[18]`, `[23]`, `[25]`, `[26]` |
| **6.4 How Can Descriptor Memory Be Reduced?** *(PCA, PCA-whitening, Learned Whitening `[19]` on ≥2 models)* | Clear architectural gap on validation between high-dim heads (`NetVLAD` 16k-d, `SALAD` 8k-d) and compact `GeM` (`256`-d); crisp memory-vs-recall trade-off curves. | **Low–Med** (fit PCA/PCAw on `GSV-XS` train descriptors; train learned whitening linear layer on `GSV-XS` train; sweep dims). | **Low** (fast feature extraction + linear/PCA sweeps on T4/CPU). | **Medium–High** (1 PCA/PCAw, 1 learned whitening, 1 dim-sweep/storage metrics, 1 plotting/analysis). | None new (covered by Tier-1 `[19]`) |
| **6.5 How Do Transformer Backbones Perform for VPR?** *(e.g., DINOv2 ViT-S/14 `[17]` zero-shot GAP + NetVLAD, GeM, SALAD)* | Quantify CNN (`ResNet18`) vs ViT foundation-model spatial representations under the exact same aggregator heads and validation protocol. | **Medium** (patch-token spatial reshape excluding `[CLS]`/register tokens; reuse Step 2 heads & pipeline). | **Med–High** (ViT-S/14 fine-tuning pilot + 3 heads on `224x224` fits T4 with AMP + partial freezing). | **High** (mirrors Step 2: 1 ViT adapter/pilot + 3 heads in parallel). | `[17]` |
| **6.6 Got Your Own Idea?** | Specific hypothesis grounded in validation error analysis — **must obtain instructor approval before Gate 2 closes**. | Varies | Varies | Design explicitly at Gate 2 | Topic-dependent |

---

## 8. Step 3 & Step 4 — High-Level Execution & Final Submission

### Step 3 — Chosen Extension (Dec 21, 2026 – Jan 6, 2027 | Gate 3: Jan 6)
- **Kickoff (Dec 21–22):** Immediately add Tier-2 paper cards for the selected extension into `theory/`, finalize module contracts and 4-person split in [`docs/ITERATION_LOG.md`](./docs/ITERATION_LOG.md), and build a minimal smoke-tested pipeline before the holiday dip.
- **Holiday Buffer (Dec 23 – Jan 2):** Async experiments on 4× Colab Free accounts with strict resumable checkpoints and experiment logging (`training_history.json` + optional W&B); no blocking multi-person merges scheduled during peak holidays.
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
