# [9] Dimensionality Reduction by Learning an Invariant Mapping (Contrastive Loss)

## Metadata
- **Title:** Dimensionality Reduction by Learning an Invariant Mapping
- **Authors:** Raia Hadsell, Sumit Chopra, Yann LeCun
- **Venue / Year:** CVPR 2006, vol. 2, pp. 1735–1742
- **Open-Access URL:** http://yann.lecun.com/exdb/publis/pdf/hadsell-chopra-lecun-06.pdf
- **Verification Status:** `Verified from abstract+sections`

---

## Problem & Core Intuition
Standard dimensionality reduction methods (e.g., PCA, MDS) preserve raw pixel distances and cannot learn invariance to complex domain transformations (viewpoint, lighting, occlusion).

**Core intuition (DrLIM — Dimensionality Reduction by Learning an Invariant Mapping):** Train a Siamese parameterized mapping $G_W(\mathbf{X})$ using pairwise similarity labels so that semantically similar inputs (same place) are pulled together in embedding space, while dissimilar inputs (different places) are pushed apart whenever they fall closer than a margin $m$.

---

## Method / Architecture / Key Equations
Let $\mathbf{X}_1, \mathbf{X}_2$ be an input pair, $G_W(\cdot)$ the shared encoder producing embeddings, and $D_W = \|G_W(\mathbf{X}_1) - G_W(\mathbf{X}_2)\|_2$ the Euclidean distance between embeddings.

1. **Original Hadsell et al. (2006) Formulation:**
   With binary pair label $Y = 0$ for **similar** (positive) pairs and $Y = 1$ for **dissimilar** (negative) pairs:
   $$\mathcal{L}(W, Y, \mathbf{X}_1, \mathbf{X}_2) = (1 - Y)\,\frac{1}{2}\big(D_W\big)^2 + Y\,\frac{1}{2}\big(\max(0,\, m - D_W)\big)^2$$
   - **Attractive term ($Y=0$):** Quadratic spring pulling positive pairs toward distance $0$.
   - **Repulsive term ($Y=1$):** One-sided spring pushing negative pairs apart only if $D_W < m$; negatives already separated by $D_W \ge m$ contribute zero loss and zero gradient.

2. **Equivalent Unit-Hypersphere / Cosine Formulation (for L2-Normalized VPR Descriptors):**
   When descriptors are L2-normalized ($\|\mathbf{u}\|_2 = \|\mathbf{v}\|_2 = 1$), Euclidean distance and cosine similarity $s = \mathbf{u}^\top \mathbf{v} \in [-1, 1]$ satisfy:
   $$D_W^2 = \|\mathbf{u} - \mathbf{v}\|_2^2 = 2(1 - s) \implies D_W = \sqrt{2(1 - s)} \in [0, 2]$$
   - In **Radenović et al. `[19]`**, the label convention is inverted ($y=1$ positive, $y=0$ negative) with Euclidean margin $m \in [0.7, 0.85]$ on L2-normalized descriptors.
   - In **cosine-similarity contrastive variants** (as hinted by the starter repo's `--similarity-margin 0.5`), positives minimize $(1 - s)$ or $(1 - s)^2$ and negatives minimize $\max(0, s - m_{\text{sim}})$ or $\max(0, s - m_{\text{sim}})^2$. Note that $s = 0.5$ corresponds to $D_W = \sqrt{2(1 - 0.5)} = 1.0$.

---

## Important Hyperparameters & Practical Details
- **Margin $m$:** Critical scale parameter. For L2-normalized descriptors:
  - Euclidean distance margin $m \in (0, 2)$ (commonly $m \approx 0.7\text{–}1.0$ in retrieval `[19]`).
  - Cosine similarity margin $m_{\text{sim}} \in (-1, 1)$ (starter repo default `0.5`).
- **Positive/Negative Imbalance in $P \times K$ Batches:** In a mini-batch of $P=32$ places $\times$ $K=4$ images ($B=128$), there are $P \cdot K(K-1) = 384$ ordered positive pairs vs $P(P-1)K^2 = 15{,}872$ negative pairs (~41:1 ratio).
  - **Practical rule:** Never take a naive single mean over all $B(B-1)$ pairs (most negatives already satisfy the margin and will dilute gradients to near-zero). Compute mean positive loss and mean (active/all) negative loss cleanly, and always cast descriptors to `float32` before computing distances/similarities under AMP.
- **Exact original paper margin / architecture details on NORB/MNIST:** `[TO VERIFY]` if cited in background, though our implementation targets L2-normalized VPR embeddings.

---

## Direct Relevance to Our VPR Project
- **Mandatory Step 1 Implementation (`utils.py::contrastive_loss`):** Currently raises `NotImplementedError`.
- **Mandatory Report Requirement (Section 5.2):** The PDF explicitly mandates that we state **which exact contrastive-loss formulation we implemented**, cite the paper/implementation followed (`[9]` / `[19]` / cosine variant), write its exact equation, and justify the chosen margin hyperparameter via `GSV-XS` validation.
- **Consistency Across Baselines:** Once chosen and verified in Step 1, the **exact same contrastive loss implementation** must train `ResNet18` with `GAP` (pilot), `GeM`, `NetVLAD`, and `SALAD` (and serve as the baseline loss if Extension `6.1` is chosen).

---
*Navigation:* [`theory/INDEX.md`](./INDEX.md) · [`REFERENCES.md`](../REFERENCES.md) · [`PLAN.md`](../PLAN.md)
