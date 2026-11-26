# [1] GSV-Cities: Toward Appropriate Supervised Visual Place Recognition

## Metadata
- **Title:** GSV-Cities: Toward Appropriate Supervised Visual Place Recognition
- **Authors:** Amar Ali-bey, Brahim Chaib-draa, Philippe Giguère
- **Venue / Year:** *Neurocomputing*, vol. 513, pp. 194–203, 2022
- **Open-Access URL:** https://arxiv.org/abs/2210.10239
- **Verification Status:** `Verified from abstract+sections`

---

## Problem & Core Intuition
Traditional VPR datasets (e.g., Pittsburgh, MSLS) provide continuous GPS-tagged street-view images rather than cleanly separated discrete place classes. As a result, deep metric learning pipelines required expensive offline/online nearest-neighbor mining across the entire training corpus to build positive/negative tuples without false negatives.

**Core intuition:** Construct a large-scale supervised VPR dataset where physical locations are explicitly grouped into mutually disjoint **places (classes)**, each represented by multiple images captured across years, seasons, weather, and viewpoints. Grouping places as clean classes turns VPR training into fast, mining-free $P \times K$ batch metric learning.

---

## Method / Architecture / Key Equations
1. **Place-Grouped Dataset Construction:**
   - Collects ~530k Google Street View images spanning 40+ cities over ~14 years, grouped into >62,000 physical places spaced at least 100 m apart (`[TO VERIFY]` exact city/image/place counts in the final Neurocomputing table).
   - Each place contains multiple images (4 to 20 per place) under diverse illumination, weather, and viewpoint conditions.
2. **$P \times K$ Mini-Batch Formation:**
   - Sample $P$ distinct places per batch and $K$ images per place (batch size $B = P \cdot K$).
   - Every same-place pair inside the batch is a guaranteed positive; every cross-place pair is a guaranteed negative (due to geographic separation), eliminating expensive corpus-wide mining.
3. **Metric Learning Objectives Evaluated:**
   - Benchmarks multiple deep metric learning losses (Contrastive Loss, Triplet Margin Loss, Multi-Similarity Loss, proxy/ArcFace losses) on the place-grouped batches.
   - Highlights **Multi-Similarity (MS) Loss** (`[24]`) as strongest on GSV-Cities:
     $$\mathcal{L}_{\text{MS}} = \frac{1}{|B|} \sum_{i \in B} \left\{ \frac{1}{\alpha} \log\!\left[1 + \sum_{j \in P_i} e^{-\alpha(S_{ij} - \lambda)}\right] + \frac{1}{\beta} \log\!\left[1 + \sum_{k \in N_i} e^{\beta(S_{ik} - \lambda)}\right] \right\}$$
     where $S_{ij}$ is cosine similarity between L2-normalized descriptors, $P_i$/$N_i$ are in-batch positive/negative sets for anchor $i$, and $\alpha, \beta, \lambda$ control pair weighting and margin.
4. **Conv-AP Aggregation:**
   - Also introduces **Conv-AP** ($1\times 1$ conv channel projection + adaptive spatial average pooling) as a fast alternative to GeM/NetVLAD (`[TO VERIFY]` exact Conv-AP hyperparameters & ablation table in paper).

---

## Important Hyperparameters & Practical Details
- **Batch structure:** $P$ places $\times$ $K = 4$ images/place (paper/repo commonly uses $P = 64$ or $100$ depending on GPU VRAM; `[TO VERIFY]` exact $P$ and LR schedule in Table/Section 4 of PDF).
- **Optimizer & speed:** Adam / AdamW (or SGD with momentum depending on ablation `[TO VERIFY]`); because offline mining is eliminated, epochs run in minutes and models converge rapidly (typically ~10–20 epochs on full GSV-Cities).
- **Exact Contrastive Loss benchmark settings:** Margin, mining wrapper, and exact recall comparison vs MS Loss in the paper's loss ablation table `[TO VERIFY]`.

---

## Direct Relevance to Our VPR Project
- **Training & Validation Data (`GSV-XS`):** Our `GSV-XS` dataset is an eXtra Small subset of GSV-Cities whose filename `note` field (`fields[-2]`) stores `place_id` as `number_city`.
- **Zero-Leakage Split Design:** Because images sharing a `place_id` depict the same physical location across time, our `GSV-XS` validation set **must** be split by `place_id` (or city), never randomly by image.
- **Batch Loader:** Directly motivates `PlaceDataset` in `datasets/train_dataset.py` (`--batch-size` places $\times$ `--images-per-place` = 4) and explains why in-batch pair construction works cleanly without offline database mining.
- **Extension `6.1` Link:** If we select Extension `6.1` (*Does the Loss Function Matter?*), this paper provides the primary context for comparing Contrastive vs Triplet vs Multi-Similarity Loss on place-grouped batches.

---
*Navigation:* [`theory/INDEX.md`](./INDEX.md) · [`REFERENCES.md`](../REFERENCES.md) · [`PLAN.md`](../PLAN.md)
