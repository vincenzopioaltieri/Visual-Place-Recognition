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
| Step 1 | TBD | P4 (Vince) | `step1_ft_pilot_*` | TBD | *Do not evaluate* | Pick & freeze single `ft_strategy`. |
| Step 2 | TBD | P1–P4 (Miky, Fede, Cla, Vince) | `step2_r18_{salad,netvlad,gem}` | TBD | TBD *(Gate 2 Table 1)* | Pick Extension (val only) → freeze Table 1. |
| Step 3 | TBD | Team | `step3_ext6x_*` | TBD | TBD *(Gate 3)* | Freeze extension results. |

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
  - [ ] Frozen split manifest `splits/gsv_xs_split.json` committed (`___`% train / `___`% val; `sha256`: `___`; zero place overlap verified; min train↔val UTM dist = `___` m).
  - [ ] Contrastive loss formulation finalized (`___`, margin = `___`, citation: `___`) + unit tests passing.
  - [ ] Checkpointing resume round-trip verified on Colab Free; W&B logging active.
  - [ ] Row 1 Zero-Shot `ResNet18 + GAP` (`layer4`, `512`-d) evaluated on all 7 test sets.
  - [ ] `ResNet18 + GAP` fine-tuning pilot completed on `GSV-XS` validation.
- **Observed Results & Failure Modes:** *(compare `crop_conv4_full`, `crop_conv4_freeze_conv3`, `full_conv5_freeze_conv4`, `full_conv5_full`, BN mode, `RandAugment` vs photometric, `queries_without_positives` on test sets)*
- **Compute / Colab Bottlenecks:** *(time per epoch on T4, DataLoader bottleneck, VRAM usage)*
- **Decisions Made:**
  - Frozen `ft_strategy`: `___` (`output_dim` before head = `___`).
  - Frozen augmentation / optimizer / scheduler defaults for Step 2: `___`.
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
