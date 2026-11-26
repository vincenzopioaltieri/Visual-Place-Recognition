# [5] Deep Visual Geo-localization Benchmark

## Metadata
- **Title:** Deep Visual Geo-localization Benchmark
- **Authors:** Gabriele Berton, Riccardo Mereu, Gabriele Trivigno, Carlo Masone, Gabriela Csurka, Torsten Sattler, Barbara Caputo
- **Venue / Year:** CVPR 2022, pp. 5396–5407
- **Open-Access URL:** https://arxiv.org/abs/2204.03444
- **Codebase:** https://github.com/gmberton/deep-visual-geo-localization-benchmark
- **Verification Status:** `Verified from abstract+sections`

---

## Problem & Core Intuition
Prior VPR papers varied simultaneously in datasets, image resolutions, backbone cropping depths, mining strategies, optimizers, and evaluation protocols — making it impossible to isolate which architectural choices actually drive retrieval recall versus compute/memory cost.

**Core intuition:** Build a unified, modular VPR training and evaluation benchmark that decouples **backbone architecture & cropping**, **aggregation layer**, **negative mining**, **loss**, **image resolution**, and **post-processing (PCA/whitening)** under standardized datasets and `Recall@N` ($\tau = 25\text{ m}$).

---

## Method / Architecture / Key Equations
1. **Modular VPR Taxonomy Benchmarked:**
   - **Backbones:** VGG-16, ResNet-18, ResNet-50, ResNet-101, Compact Convolutional Transformers (CCT), ViT (`[TO VERIFY]` full list in Table 1/2).
   - **Backbone Cropping (`conv4` vs `conv5`):** Compares retaining full convolutional stacks (`conv5_x` / `layer4`) against cropping ResNets at `conv4_x` (`layer3`).
     - Key empirical finding: Cropping ResNet backbones at **`conv4`** halves feature channel dimensionality (`256` vs `512` for ResNet-18; `1024` vs `2048` for ResNet-50), keeps higher spatial resolution ($14 \times 14$ vs $7 \times 7$ on $224 \times 224$ inputs), lowers extraction/matching cost, and frequently **matches or outperforms** `conv5` in average Recall@N.
   - **Aggregators:** SPoC (GAP), MAC, R-MAC, GeM, NetVLAD, CRN, SPE-NetVLAD.
   - **Training Protocol & Mining:** Evaluates triplet margin loss (Euclidean distance, margin $0.1$) under full-database vs partial-database hard-negative mining, plus multi-scale/resolution ablations.
2. **Standardized Evaluation:**
   - Primary metric: `Recall@1` and `Recall@5` (and `Recall@10`/`@20`) with geographic positive threshold $\tau = 25\text{ m}$ across diverse test sets (Pitts30k, Tokyo 24/7, MSLS, SVOX, etc.).

---

## Important Hyperparameters & Practical Details
- **Default reference repo settings (for Pitts30k / triplet setups):** Adam optimizer, LR $\approx 10^{-5}$, triplet margin $0.1$, cropped `resnet18conv4` / `resnet50conv4` with early layers optionally frozen.
- **Aggregator dimensionality trade-off:**
  - `ResNet18 (conv4) + GeM / GAP`: `256`-d (tiny memory footprint, fast KNN).
  - `ResNet18 (conv4) + NetVLAD (K=64)`: `16,384`-d (stronger representation, 64× larger index).
- **Exact benchmark recall tables (ResNet18 vs ResNet50, `conv4` vs `conv5`, GeM vs NetVLAD, freezing ablations):** `[TO VERIFY]` against Tables 2–5 of `arXiv:2204.03444` during Step 0 jigsaw.

---

## Direct Relevance to Our VPR Project
- **Direct Basis for Project Fine-Tuning Recommendation:** Section 5.2 of `project_4_VPR_AML2026.pdf` explicitly cites `[5]` to recommend cropping `ResNet18` to `conv4` (`layer3`, 256 channels) and fine-tuning end-to-end — and instructs us to test `conv4` cropping vs partial freezing strategies on `ResNet18 + GAP` validation in Step 1.
- **Reference Implementation:** Its companion repo (`gmberton/deep-visual-geo-localization-benchmark`) is an official reference for implementing `ResNet18` truncation, `GeM`, and `NetVLAD` (including $k$-means initialization).
- **Zero-Shot vs Cropped Caution:** Note that the starter repo hardcoded `self.output_dim = 256` for `resnet18` (assuming `conv4`), whereas Table 1 Row 1 (zero-shot) explicitly asks for GAP over the **final convolutional feature map** (`conv5` / `layer4`, `512`-d). We must support both depths cleanly.

---
*Navigation:* [`theory/INDEX.md`](./INDEX.md) · [`REFERENCES.md`](../REFERENCES.md) · [`PLAN.md`](../PLAN.md)
