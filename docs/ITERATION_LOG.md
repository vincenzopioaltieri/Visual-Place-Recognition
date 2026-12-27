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
| Step 1 | 2026-12-27 | P4 (Vince) | `pilot_r18_gap_*` (4 runs, Colab T4 AMP) | **`crop_conv4_full`: 21.24 / 39.88 / 48.78** (`256`-D); `full_conv5_full`: 20.86 / 39.75 / 49.96 (`512`-D); `full_conv5_freeze_conv4`: 20.25 / 39.90 / 49.56 (`512`-D); `crop_conv4_freeze_conv3`: 19.60 / 37.91 / 47.05 (`256`-D) | *Do not evaluate* | **Freeze `ft_strategy = crop_conv4_full`** (`256`-D, `14×14` = 196 tokens, `freeze_bn=True`) for all Step 2 heads. |
| Step 2 | TBD | P1–P4 (Miky, Fede, Cla, Vince) | `step2_r18_{salad,netvlad,gem}` | TBD | TBD *(Gate 2 Table 1)* | Pick Extension (val only) → freeze Table 1. |
| Step 3 | TBD | Team | `step3_ext6x_*` | TBD | TBD *(Gate 3)* | Freeze extension results. |

### 1.1 Step 1 Fine-Tuning Pilot Comparison (`P4.11–P4.12`, `GSV-XS` Validation Only)

Common protocol: `ResNet18` (ImageNet-1K `DEFAULT`) + `GAP` (`avg`), `freeze_bn=True`, `cosine_contrastive` (`margin=0.5`), `Adam` (`lr=1e-4`, `wd=1e-4`), `3` epochs × `1000` steps (`P=32` places × `K=4` imgs = `128` imgs/step), `224×224` (`RandAugment(num_ops=3)`), `seed=42`, split `splits/gsv_xs_split.json` (`sha256: a745ae95988fa695173eb84516c0a87a454a0fe6adcb3c3561e00ec4ed246cae`), Colab T4 AMP `fp16` (~9.5 min/epoch).

| `ft_strategy` | `run_id` | Feature Grid (`C × H × W`) | `output_dim` | Ep 1 `R@1` | Ep 2 `R@1` | **Ep 3 `R@1`** | Ep 3 `R@5` | Ep 3 `R@10` | Ep 3 `R@20` | Ep 3 Train Loss |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *`zeroshot_conv5` (Row 1 ref.)* | `step1_zeroshot_r18_gap` | `512 × 7 × 7` | 512 | — | — | *22.91* | *34.97* | *40.81* | — | — |
| **`crop_conv4_full` (FROZEN)** | `3a8c5f04af0642129f1fe932ac3e2f9b` | **`256 × 14 × 14`** | **256** | 15.97 | **19.92** | **21.24** | 39.88 | 48.78 | 58.33 | 0.1528 |
| `full_conv5_full` | `8b6c5ccf311b42638e801d273facb7d0` | `512 × 7 × 7` | 512 | **16.01** | 19.40 | 20.86 | 39.75 | **49.96** | **60.21** | **0.1337** |
| `full_conv5_freeze_conv4` | `c98fb641f81648d294a7507534aacd84` | `512 × 7 × 7` | 512 | 13.58 | 16.08 | 20.25 | **39.90** | 49.56 | 59.64 | 0.1457 |
| `crop_conv4_freeze_conv3` | `a5528781b92d4923933766748be663b1` | `256 × 14 × 14` | 256 | 14.73 | 18.70 | 19.60 | 37.91 | 47.05 | 56.55 | 0.1558 |

**Selection Rationale (`P4.12`):**
1. **Top primary metric (`R@1 = 21.24%`)** on `GSV-XS` validation and tied `R@5` (`39.88%` vs `39.75%`) at **half the descriptor size (`256`-D vs `512`-D)** while pruning `layer4`.
2. **Full unfreezing beats partial freezing** at both truncation depths (`+1.64 pp` `R@1` on `conv4`; `+0.61 pp` `R@1` on `conv5`).
3. **Spatial grid compatibility for Step 2 heads:** `conv4` preserves `14×14 = 196` spatial tokens (vs `7×7 = 49` on `conv5`), satisfying `SALAD` capacity (`num_clusters < 196`, allowing `M = 64`), keeping `NetVLAD` at `256 × 64 = 16,384`-D (vs `32,768`-D on `conv5`), and giving `GeM` 4× finer spatial pooling.
4. **Step 2 budget note:** at 3 epochs (`3,000` steps ≈ `1.7` passes of `GSV-XS`), `R@5`/`R@10` already exceed Zero-Shot by `+4.9` / `+8.0 pp` while `R@1` is still climbing monotonically (`15.97 → 19.92 → 21.24`); Step 2 baselines will train for `8` epochs (`8,000` steps) and evaluate tighter negative margins.

### 1.2 Step 2 `GeM` Validation Experiment Matrix (`P4.13–P4.14`)

Fixed settings: `backbone=resnet18`, `aggregation=gem`, `ft_strategy=crop_conv4_full` (`output_dim=256`, `freeze_bn=True`), `loss_type=cosine_contrastive`, `optimizer=adam`, `wd=1e-4`, `epochs=8`, `steps_per_epoch=1000`, `P=32`, `K=4`, `seed=42`, `splits/gsv_xs_split.json`. One-factor-at-a-time ablation around `G1`:

| Run Code | `agg_config` (`p_init`, `learn_p`) | `learning_rate` | `similarity_margin` | Isolated Factor vs `G1` | Val `best R@1 / R@5 / R@10` (Ep) | Final `p` |
| :---: | :--- | :---: | :---: | :--- | :---: | :---: |
| **`G1`** | `{"p": 3.0, "learn_p": true}` | `1e-4` | `0.5` | Anchor baseline | *TBD* | *TBD* |
| **`G2`** | `{"p": 3.0, "learn_p": false}` | `1e-4` | `0.5` | Fixed vs learnable `p` | *TBD* | `3.000` |
| **`G3`** | `{"p": 3.0, "learn_p": true}` | `1e-4` | `0.2` | Tighter negative cosine margin | *TBD* | *TBD* |
| **`G4`** | `{"p": 3.0, "learn_p": true}` | `3e-4` | `0.5` | Higher learning rate | *TBD* | *TBD* |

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
  - [ ] Checkpointing resume round-trip verified on Colab Free; W&B logging active *(CPU synthetic round-trip verified in `PR #8`; opt-in `--wandb` merged)*.
  - [ ] Row 1 Zero-Shot `ResNet18 + GAP` (`layer4`, `512`-d) evaluated on all 7 test sets *(validated on `GSV-XS` val; 7 test sets deferred to Gate 2)*.
  - [x] `ResNet18 + GAP` fine-tuning pilot completed on `GSV-XS` validation (`P4.11–P4.12`, Sec. 1.1).
- **Observed Results & Failure Modes:** Full backbone fine-tuning outperforms partial freezing at both `conv4` (`21.24%` vs `19.60%` `R@1`) and `conv5` (`20.86%` vs `20.25%` `R@1`), with `freeze_bn=True` stable under AMP `fp16` (only 1 skipped step out of `12,000` total across 4 runs). At 3 epochs (`3,000` steps), `R@5`/`R@10` already beat Zero-Shot by `+4.9` / `+8.0 pp`, while `R@1` requires more epochs (`8`) and/or tighter negative margin in Step 2.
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
