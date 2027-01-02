# Iteration & Gate Decision Log — VPR Project (AML 2026–27)

Living engineering log tracking runs, validation metrics, Gate-only test metrics, and step-to-step pivots.  
**Related Docs:** [`PLAN.md`](../PLAN.md) · [`REFERENCES.md`](../REFERENCES.md) · [`theory/INDEX.md`](../theory/INDEX.md)

> **Leakage Rule:** Only fill the `Key Test Metrics [Gate only]` column once a model/config is frozen at a Gate. Never log or inspect test-set metrics during hyperparameter search.

---

## 1. Experiment Summary Table

| Step | Date | Owner | W&B Group / Run | Key Val Metrics (`GSV-XS` R@1/5/10) | Key Test Metrics `[Gate only]` (`SF-XS` / `Tokyo-XS` / `SVOX` avg) | Decision |
| :---: | :---: | :---: | :--- | :--- | :--- | :--- |
| Step 0 | 2026-11-26 | Team | *infra-bootstrap* | — | — | Starter repo audited; plan & theory cards created. |
| Step 1 | 2026-12-19 | P3 (Cla) | `step1_zeroshot_r18_gap` (`scripts/row1_validation.py`) | 22.91 / 34.97 / 40.81 (CPU); 22.92 / 35.02 / 40.81 (Colab T4) — 6251 val queries, Place ID criterion | *Defer to Step 2* | Row 1 verified on val: ResNet18 ImageNet, layer4/conv5 + GAP, 512-D, 0 trainable params; split sha256 `a745ae95988f…` (56263 train / 6251 val places). |
| Step 1 | 2026-12-27 | P4 (Vince) + P3 (Cla) | `pilot_r18_gap_*` (4 runs, Ep 1–3 + GPU `--resume` to Ep 8; top 2 to Ep 10), recalls at `tau = 25 m` | **`crop_conv4_full` (Ep 8): 25.47 / 45.98 / 55.59** (`256`-D); `full_conv5_full` (Ep 6): 23.96 / 44.42 / 54.34 (`512`-D); `full_conv5_freeze_conv4` (Ep 7): 23.48 / 43.83 / 54.09 (`512`-D); `crop_conv4_freeze_conv3` (Ep 8): 21.98 / 41.26 / 50.84 (`256`-D) | *Do not evaluate* | **Freeze `ft_strategy = crop_conv4_full`** (`256`-D, `14×14` = 196 tokens, `freeze_bn=True`) for all Step 2 heads; beats Zero-Shot on all metrics (`+2.53 pp` R@1, `+10.95 pp` R@5, `+14.76 pp` R@10). |
| Step 2 | 2026-12-27 | P4 (Vince) | `gem_G1_learnp_lr1e4_m05` (`G1–G4` tuning, `tau = 25 m`) | **`G1` (Ep 8, `p=2.3114`): 26.00 / 44.90 / 54.97** (`256`-D); `G2` (`p=3.0` fixed): 25.24; `G4` (`lr=3e-4`): 21.95; `G3` (`m=0.2`): 11.09 | *Defer until `ms:freeze`* | **Freeze `GeM` (`G1`, `P4.17`)** (`checkpoints/vince/gem_G1_learnp_lr1e4_m05/best.pt`); beats Zero-Shot (`+3.06 pp` R@1) and GAP (`+0.53 pp` R@1). |
| Step 2 | TBD | P1–P3 (Miky, Fede, Cla) | `step2_r18_{salad,netvlad}` | TBD | TBD *(Gate 2 Table 1)* | Freeze `SALAD` & `NetVLAD` → evaluate frozen Table 1 (7 test sets). |
| Step 3 | TBD | Team | `step3_ext6x_*` | TBD | TBD *(Gate 3)* | Freeze extension results. |

### 1.1 Step 1 Fine-Tuning Pilot Comparison (`P4.11–P4.12`, `GSV-XS` Validation Only)

Common protocol: `ResNet18` (ImageNet-1K `DEFAULT`) + `GAP` (`avg`), `freeze_bn=True`, `cosine_contrastive` (`margin=0.5`), `Adam` (`lr=1e-4`, `wd=1e-4`), `1,000` steps/epoch (`P=32` places × `K=4` imgs = `128` imgs/step), `224×224` (`RandAugment(num_ops=3)`), `seed=42`, split `splits/gsv_xs_split.json` (`sha256: a745ae95988fa695173eb84516c0a87a454a0fe6adcb3c3561e00ec4ed246cae`), Colab GPU AMP `fp16`. Initial 3-epoch pilot runs (`P4`, ~9.5 min/epoch on T4) were extended via `--resume` to 8 epochs (`P3`) to confirm convergence past Zero-Shot and verify GPU checkpoint resumption end-to-end. The top two strategies were then continued to 10 epochs (`P3`) to check whether they were still improving.

**Validation criterion (updated 2026-12-29):** the assignment sets `tau = 25 m` and `K = 20` for every experiment, so all validation recalls used in the report and for model comparison are computed with these values, the same criterion as the test sets. They are recomputed on the saved checkpoints (`best.pt` and `last.pt`) with `validation_recall_from_manifest(..., utm_threshold=25.0)`. Place ID is used only to build the training pairs. `training.py` now also selects `best.pt` with `R@1` at 25 m; the runs completed before this change (fine-tuning pilot and `GeM` `G1`–`G4`) picked the epoch with Place ID, so for them the better of `best.pt` and `last.pt` at 25 m is kept. No retraining is needed: the criterion does not enter the loss, so the weights do not change. The effect is small: only 56 of the 6,251 validation queries have another place within 25 m, so the gap cannot exceed `0.90 pp`; on Zero-Shot it is at most `0.02 pp` (`22.91 / 34.97 / 40.81 / 47.30%` with Place ID, `22.92 / 34.99 / 40.83 / 47.32%` at 25 m). On the 12 fine-tuned checkpoints evaluated, moving from Place ID to 25 m raises every recall by at most `0.05 pp`, and no epoch or strategy choice changes. Values in this section are at 25 m (Colab T4), except where Place ID is stated.

| `ft_strategy` | `run_id` | Feature Grid (`C × H × W`) | `output_dim` | Ep 3 `R@1` (Place ID) | Best Ep (`≤8`, top 2 `≤10`) | **Best `R@1`** | `R@5` | `R@10` | `R@20` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *`zeroshot_conv5` (Row 1 ref.)* | `step1_zeroshot_r18_gap` | `512 × 7 × 7` | 512 | *22.92* | — | *22.94* | *35.03* | *40.83* | *47.32* |
| **`crop_conv4_full` (FROZEN)** | `3a8c5f04af0642129f1fe932ac3e2f9b` | **`256 × 14 × 14`** | **256** | **21.24** | **8** | **25.47** | **45.98** | **55.59** | **65.73** |
| `full_conv5_full` | `8b6c5ccf311b42638e801d273facb7d0` | `512 × 7 × 7` | 512 | 20.86 | 6 | 23.96 | 44.42 | 54.34 | 65.37 |
| `full_conv5_freeze_conv4` | `c98fb641f81648d294a7507534aacd84` | `512 × 7 × 7` | 512 | 20.25 | 7 | 23.48 | 43.83 | 54.09 | 64.50 |
| `crop_conv4_freeze_conv3` | `a5528781b92d4923933766748be663b1` | `256 × 14 × 14` | 256 | 19.60 | 8 | 21.98 | 41.26 | 50.84 | 61.30 |

**Extension to 10 epochs (top two strategies, same settings):** `crop_conv4_full` levels off after epoch 8 (`25.37%` `R@1` at epoch 10), so the best checkpoint does not change. `full_conv5_full` drops from `23.96%` (epoch 6) to `22.60%` (epoch 10) while its training loss keeps decreasing, which suggests overfitting. Checkpoints and histories: shared Drive, `checkpoints/cla_pilot_fine_tuning/`.

**Optimizer check: Adam vs SGD (`GSV-XS` validation only).** Same setup as `crop_conv4_full` above (`ResNet18 + GAP`, margin `0.5`, 8 epochs, seed 42, same split). Only the optimizer and its learning rate change. Recalls at `tau = 25 m`, epoch 8.

| Run | `run_id` | Optimizer | `lr` | `R@1` | `R@5` | `R@10` | `R@20` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **A1** | `3a8c5f04af0642129f1fe932ac3e2f9b` | **Adam** | `1e-4` | **25.47** | **45.98** | **55.59** | **65.73** |
| S1 | `84e32b0e8ff24130b410e53306b68133` | SGD (momentum 0.9) | `1e-2` | 16.13 | 34.52 | 43.80 | 53.56 |
| S2 | `edc3e46f05fd448ba7c0be89a49b9377` | SGD (momentum 0.9) | `3e-2` | 19.74 | 39.02 | 48.17 | 58.58 |

- **Decision:** keep Adam for all heads. It beats the best SGD run by `5.73 pp` `R@1`.
- **Limit:** SGD was still improving at epoch 8 and its best run uses the highest `lr` tested, so the result holds for this budget and these learning rates only.
- Checkpoints and histories: shared Drive, `checkpoints/cla_adam_vs_sgd/` (S1, S2) and `checkpoints/cla_pilot_fine_tuning/crop_conv4_full/` (A1).

**Selection Rationale (`P4.12`):**
1. **Best on all four metrics when each strategy is taken at its best-`R@1` epoch (`R@1 = 25.47%`, `R@5 = 45.98%`, `R@10 = 55.59%`, `R@20 = 65.73%`)** on `GSV-XS` validation, beating Zero-Shot (`22.94% / 35.03% / 40.83% / 47.32%`) by `+2.53 / +10.95 / +14.76 / +18.41 pp` at **half the descriptor size (`256`-D vs `512`-D)** while pruning `layer4`. At epoch 8 alone, `full_conv5_full` is slightly higher on `R@10` (`56.04%`) and `R@20` (`66.41%`, both with Place ID: that epoch was not saved), but selection is based on `R@1`.
2. **No early saturation & full fine-tuning > partial freezing:** both `conv5` variants plateau by epochs 6–7 (`23.96%` and `23.48%`), whereas `crop_conv4_full` keeps improving through epoch 8, then stays stable up to epoch 10 (`25.37%`), and outperforms `crop_conv4_freeze_conv3` by `+3.49 pp` `R@1` (`full_conv5_full` also beats `full_conv5_freeze_conv4` by `+0.48 pp`).
3. **Spatial grid compatibility for Step 2 heads:** `conv4` preserves `14×14 = 196` spatial tokens (vs `7×7 = 49` on `conv5`), satisfying `SALAD` capacity (`num_clusters < 196`, allowing `M = 64`), keeping `NetVLAD` at `256 × 64 = 16,384`-D (vs `32,768`-D on `conv5`), and giving `GeM` 4× finer spatial pooling.
4. **Step 2 budget note:** `crop_conv4_full` peaks at epoch 8 (`25.47%`) and does not improve at epochs 9–10 (`24.57%` with Place ID, `25.37%`), so Step 2 baselines should run for at least `8` epochs (`8,000` steps, extendable via `--resume` if still improving) and evaluate tighter negative margins.

### 1.2 Step 2 `GeM` Validation Tuning & Freeze (`P4.13–P4.17`, `GSV-XS` Validation Only)

Fixed settings: `backbone=resnet18`, `aggregation=gem`, `ft_strategy=crop_conv4_full` (`output_dim=256`, `14×14` grid, `freeze_bn=True`), `loss_type=cosine_contrastive`, `optimizer=adam`, `wd=1e-4`, `epochs=8`, `steps_per_epoch=1000`, `P=32`, `K=4`, `224×224` (`RandAugment(num_ops=3)`), `seed=42`, `splits/gsv_xs_split.json` (`sha256: a745ae95988fa695173eb84516c0a87a454a0fe6adcb3c3561e00ec4ed246cae`). One-factor-at-a-time ablation around `G1`; recalls recomputed on saved `best.pt` (and `last.pt` for `G4`) at `tau = 25 m`, `K = 20` on Colab T4 (`checkpoints/cla_pilot_fine_tuning/validation_25m.json`):

| Run Code | `run_id` | `agg_config` (`p_init`, `learn_p`) | `lr` | `margin` | Best Ep | **Val `R@1` (`25 m`)** | `R@5` | `R@10` | `R@20` | `R@1` (Place ID) | Final `p` |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Row 1 ref.* | `step1_zeroshot_r18_gap` | *Zero-Shot `conv5` + GAP (`512`-D)* | — | — | — | *22.94* | *35.03* | *40.83* | *47.32* | *22.92* | — |
| *Pilot ref.* | `3a8c5f04af0642129f1fe932ac3e2f9b` | *`crop_conv4_full` + GAP (`256`-D)* | `1e-4` | `0.5` | 8 | *25.47* | *45.98* | *55.59* | *65.73* | *25.45* | *1.0000* |
| **`G1` (FROZEN)** | `e3248c4f68e14b8fa7a5510d88b7cafe` | **`{"p": 3.0, "learn_p": true}`** | **`1e-4`** | **`0.5`** | **8** | **26.00** | **44.90** | **54.97** | **64.17** | **25.98** | **`2.3114`** |
| **`G2`** | `448369d413544a279ac75f80eb298e63` | `{"p": 3.0, "learn_p": false}` | `1e-4` | `0.5` | 8 | 25.24 | 44.74 | 54.06 | 63.81 | 25.23 | `3.0000` |
| **`G4`** | `d4d3b26daf3e4760acaf68d138caf34b` | `{"p": 3.0, "learn_p": true}` | `3e-4` | `0.5` | 6 | 21.95 | 39.79 | 48.66 | 58.18 | 21.93 | `1.4929` |
| **`G3`** | `b86dda7d767a494980cd9c76a070b406` | `{"p": 3.0, "learn_p": true}` | `1e-4` | `0.2` | 8 | 11.09 | 25.18 | 33.51 | 43.21 | 11.09 | `2.3231` |

**Validation Findings (`P4.16`):**
1. **Learnable `p` beats both extremes (`G1` vs `G2` and GAP):** adapting `p` from `3.0` to **`2.3114`** outperforms fixed `p = 3.0` (`+0.76 pp` R@1, `+0.91 pp` R@10, lower epoch-8 train loss `0.1410` vs `0.1426`) and fine-tuned `GAP` (`p = 1.0`, `+0.53 pp` R@1), and beats Zero-Shot (`512`-D) by `+3.06 pp` R@1 at half the dimensionality (`256`-D).
2. **`lr = 1e-4` outperforms `3e-4` (`+4.05 pp` R@1):** under a constant LR, `3e-4` (`G4`) converges fast in epoch 1 (`20.33%` Place ID) but stalls around `21.9%` (with 2 AMP overflow skips in epochs 5–6) and drives `p` down to `1.4929`; epoch 6 (`21.95%` at `25 m`) also beats epoch 8 (`21.88%`).
3. **`margin = 0.5` strongly beats `0.2` (`+14.91 pp` R@1):** because post-ReLU `GeM` descriptors lie in the non-negative orthant ($\mathbb{R}_{\ge 0}^{256}$), forcing all negative pairs below cosine similarity `0.2` (`G3`) collapses pre-trained features (`loss = 0.3862 → 0.2584`), while `GeM`'s log-space `fp32` forward remained numerically stable (`0` NaNs across all `32,000` steps).

**Frozen `GeM` Record (`P4.17` — Ready for Gate 2 Final Test after team `ms:freeze`):**
- **Checkpoint:** `checkpoints/vince/gem_G1_learnp_lr1e4_m05/best.pt` (`run_id: e3248c4f68e14b8fa7a5510d88b7cafe`, `epoch = 8`)
- **Model Config (`C02`/`C03`):** `backbone=resnet18`, `aggregation=gem`, `agg_config={"p": 3.0, "learn_p": true}`, `ft_strategy=crop_conv4_full`, `freeze_bn=True`, `output_dim=256`, learned `aggregator.p = 2.3114`
- **Split & Preprocessing:** `splits/gsv_xs_split.json` (`sha256: a745ae95988fa695173eb84516c0a87a454a0fe6adcb3c3561e00ec4ed246cae`), `224×224`, `RandAugment(num_ops=3)` (train only), `Adam(lr=1e-4, wd=1e-4)`, `cosine_contrastive(margin=0.5)`, `seed=42`
- **Frozen Val Metrics (`GSV-XS`, `tau = 25 m`, `K = 20`):** `R@1 = 26.00%`, `R@5 = 44.90%`, `R@10 = 54.97%`, `R@20 = 64.17%` *(Place ID: `25.98%`)* — **zero test sets evaluated.**

---

### 1.3 Step 2 NetVLAD experiments (P2.18–P2.19, GSV-XS validation only)

**Design.** We compared 32 and 64 clusters using commit `1dcedb1`. Both runs used the shared GSV-XS split (`a745ae95988f`, 56,263 training and 6,251 validation places), ImageNet ResNet18 cropped at conv4, `crop_conv4_full`, frozen BatchNorm statistics, 224 × 224 inputs, training RandAugment (3 operations) and seed 42. Each run initialized its own centroids with k-means++ on 50,000 training descriptors (50 per image, 10 initializations, seed 42). We kept Adam at a constant learning rate of 1e-4 and weight decay of 1e-4, using the GAP pilot as a reference. Both used cosine contrastive loss with margin 0.5.

**Budget.** Each run completed 8 epochs of 1,000 batches (32 places × 4 images) on a Colab Tesla T4 with AMP. Each processed 8,000 batches and completed 8,000 optimizer updates. We saved `netvlad_init.pt`, `training_history.json`, `last.pt` and `best.pt` separately for each run. We checked the epoch history and checkpoint metadata against the split and run IDs.

| Run | Run ID | K | D | FP32 / image | Best epoch | R@1 | R@5 | R@10 | R@20 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| N32 | `c11ef1b5eeee46f5ad52b1f39dc0d34c` | 32 | 8,192 | 32 KiB | 8 | 21.76 | 41.31 | 50.54 | 60.90 |
| N64 | `8a2c344dcb774d458b2699f6a111b138` | 64 | 16,384 | 64 KiB | 7 | 20.94 | 39.79 | 49.14 | 58.87 |

**Measurements.** The 6,251-image gallery requires 195.34 MiB for N32 and 390.69 MiB for N64 in FP32. Two synthetic training updates at batch size 128 peaked at 1,700.06 and 1,704.31 MiB of PyTorch GPU allocations. During the eight real epochs, including validation and checkpoint writes, peak allocations were 1,696.06 and 1,701.19 MiB. The epochs took 65 min 53 s and 66 min 57 s respectively, excluding setup.

**Validation.** Recall values are percentages from the checkpoint with the highest validation R@1 (25 m, top 20). N32 led by 0.82 percentage points with half the descriptor storage. This comparison uses one seed and fixes the optimizer and learning rate. No final benchmark has been evaluated for these runs.

---

## 2. Gate Retrospectives

### Gate 0 Retrospective — Onboarding & Infrastructure *(Target: 2026-12-01)*
- **Completed Work:**
  - [ ] High-priority labs (1, 2, 3, 5) reviewed; 4-person theory jigsaw completed and `[TO VERIFY]` tags resolved.
  - [ ] Shared Google Drive dataset cache verified (record exact image/place counts: `GSV-XS`: `___` imgs / `___` places; `SF-XS test`: `___` db / `___` q; `Tokyo-XS`: `___` db / `___` q; `SVOX`: `___` gallery / `___` queries per condition).
  - [ ] `.gitignore` hardened; shared W&B project live; Colab Free + local smoke checks green.
- **Observed Results & Failure Modes:** *(record any Drive quota/symlink, dependency, or Colab runtime issues)*
- **Compute / Colab Bottlenecks:** *(note Drive → `/content` copy times and T4 allocation behavior)*
- **Decisions Made:** *(confirm exact Step 1 owner assignments & interface contracts)*
- **Next-Step Plan & 4-Person Task Reallocation (Step 1):** *(adjust `PLAN.md` Sec. 5.1 if needed)*
- **Report Sections Updated:** Report outline + BibTeX initialized.

---

### Gate 1 Retrospective — Infra, Frozen Split, Zero-Shot & Fine-Tuning Pilot *(Target: 2026-12-09)*
- **Completed Work:**
  - [x] Frozen split manifest `splits/gsv_xs_split.json` committed (`90`% train / `10`% val — `56,263` train / `6,251` val places; `sha256`: `a745ae95988fa695173eb84516c0a87a454a0fe6adcb3c3561e00ec4ed246cae`; zero place overlap verified).
  - [x] Contrastive loss formulation finalized (`cosine_contrastive`: `(1 - sim_pos).mean() + relu(sim_neg - margin).mean()`, default margin = `0.5`) + unit tests passing (`214 passed`).
  - [x] Checkpointing resume round-trip verified on Colab GPU *(4 pilot runs cleanly resumed from epoch 3 → epoch 8 via `--resume`, two of them again to epoch 10; opt-in `--wandb` merged in `PR #8`)*.
  - [ ] Row 1 Zero-Shot `ResNet18 + GAP` (`layer4`, `512`-d) evaluated on all 7 test sets *(validated on `GSV-XS` val; 7 test sets deferred to Gate 2)*.
  - [x] `ResNet18 + GAP` fine-tuning pilot completed on `GSV-XS` validation (`P4.11–P4.12`, Sec. 1.1).
- **Observed Results & Failure Modes:** Across 8 epochs (`8,000` steps; top two strategies up to 10), `crop_conv4_full` wins on all four metrics at the best-`R@1` epoch (`25.47%` R@1 / `45.98%` R@5 / `55.59%` R@10 / `65.73%` R@20), beating Zero-Shot (`22.94%` R@1) at half the dimensionality (`256`-D). Both `conv5` variants plateau at epochs 6–7 (`23.96%` and `23.48%`), and full backbone unfreezing beats partial freezing at both depths (`+3.49 pp` on `conv4`, `+0.48 pp` on `conv5`). At epoch 10 `crop_conv4_full` is stable (`25.37%`), while `full_conv5_full` drops to `22.60%`. `freeze_bn=True` remained stable under AMP `fp16`.
- **Compute / Colab Bottlenecks:** ~`9.5 min/epoch` (`1,000` steps × `128` imgs + `6,251`-query val) on Colab T4 with local SSD `/content/data` and `--num-workers 2` (~`29 min` per 3-epoch pilot run).
- **Decisions Made:**
  - Frozen `ft_strategy`: **`crop_conv4_full`** (`output_dim` before head = **`256`**, spatial grid = `14×14` = `196` tokens, `freeze_bn = True`).
  - Frozen augmentation / optimizer / scheduler defaults for Step 2: `224×224` + `RandAugment(num_ops=3)`, `Adam` (`lr=1e-4` baseline, constant LR, head-specific validation tuning allowed).
- **Next-Step Plan & 4-Person Task Reallocation (Step 2):** *(lock exact search grids & Colab quota budgets for `GeM`, `NetVLAD`, `SALAD`, and Cross-Cutting lead)*
- **Report Sections Updated:** Draft Sec. 1 (Intro & Protocol) and Sec. 2 (Datasets, Split, Contrastive Loss & Pilot).

---

### Gate 2 Retrospective — Mandatory Baselines & Extension Selection *(Target: 2026-12-20)*
- **Completed Work:**
  - [ ] Complete **Table 1** (`Zero-Shot GAP`, `NetVLAD`, `GeM`, `SALAD`) across all 7 test sets (`SF-XS test`, `Tokyo-XS`, `SVOX` Snow/Rain/Sun/Night/Overcast) with `R@1 / R@5 / R@10` and dimensionality.
  - [ ] Validation-only hyperparameter justification table finalized.
  - [ ] Error analysis across domains (`R@1` vs `R@20` gap, `SVOX` Night/Snow failure modes, embedding size vs recall).
- **Observed Results & Failure Modes:** *(summarize winners/losers across datasets and hypothesized reasons)*
- **Compute / Colab Bottlenecks:** *(note NetVLAD/SALAD VRAM or epoch duration limits on T4)*
- **Decisions Made:**
  - **Chosen Extension (`6.1`–`6.6`):** `___`
  - **Diagnostic Justification:** *(tie directly to baseline findings)*
  - **Tier-2 Papers to Add to `theory/`:** `___`
- **Next-Step Plan & 4-Person Task Reallocation (Step 3):** *(define concrete 4-person tasks, interfaces, and Dec 23–Jan 2 holiday-safe milestones)*
- **Report Sections Updated:** Draft Sec. 3 (Mandatory Baselines, Table 1 & Comparative Analysis).

---

### Gate 3 Retrospective — Extension Freeze & Final Polish *(Target: 2027-01-06)*
- **Completed Work:**
  - [ ] Extension code merged, validated, and evaluated on all required test sets & metrics.
  - [ ] All tables/plots generated cleanly from saved JSON artifacts.
- **Observed Results & Failure Modes:** *(key findings, limitations, negative/unexpected results explained)*
- **Compute / Colab Bottlenecks:** *(any timing/hardware disclosures required for the report, especially for `6.2`)*
- **Decisions Made:** *(feature freeze — no new experiments after Jan 6; focus exclusively on hygiene & report)*
- **Next-Step Plan & 4-Person Task Reallocation (Step 4):** *(assign code cleanup, reproducibility check, PDF editing/figures, final proofread)*
- **Report Sections Updated:** Draft Sec. 4 (Extension) & Sec. 5 (Conclusions).
