# [13] Optimal Transport Aggregation for Visual Place Recognition (SALAD)

## Metadata
- **Title:** Optimal Transport Aggregation for Visual Place Recognition
- **Authors:** Sergio Izquierdo, Javier Civera
- **Venue / Year:** CVPR 2024, pp. 17658–17668
- **Open-Access URL:** https://arxiv.org/abs/2311.15937
- **Official Codebase:** https://github.com/serizba/salad
- **Verification Status:** `Verified from abstract+sections`

---

## Problem & Core Intuition
NetVLAD (`[2]`) assigns every local image feature independently to $K$ cluster centers using a per-feature softmax. That causes two limitations:
1. It ignores **cluster-to-feature** balance (multiple features can collapse onto a few clusters, ignoring mutual competition).
2. Every background/dynamic feature (sky, pedestrians, passing cars, shadows) is **forced** to distribute probability mass of $1$ across real clusters, injecting noise into the global descriptor.

**Core intuition (SALAD — Sinkhorn Algorithm for Locally Aggregated Descriptors):** Reformulate local-to-cluster aggregation as an entropy-regularized **Optimal Transport (OT)** problem solved differentiably via the **Sinkhorn-Knopp** algorithm, augment the cluster set with a learnable **dustbin** cluster to discard uninformative local features, and avoid explicit $k$-means cluster centroids by projecting local features via MLPs.

---

## Method / Architecture / Key Equations
Given $n$ local features $\{\mathbf{t}_1, \dots, \mathbf{t}_n\} \subset \mathbb{R}^{d}$ (plus an optional global token $\mathbf{t}_0 \in \mathbb{R}^{d}$, e.g. ViT `[CLS]` token):

1. **Three Lightweight Projection Branches (`1x1` Conv / MLP):**
   - **Reduced local features (`cluster_features`):** $\mathbf{f}_i = \text{MLP}_f(\mathbf{t}_i) \in \mathbb{R}^{l}$ (e.g., $l = 128$).
   - **Cluster affinity scores (`score`):** $\mathbf{s}_i = \text{MLP}_s(\mathbf{t}_i) \in \mathbb{R}^{m}$, forming score matrix $\mathbf{S} \in \mathbb{R}^{n \times m}$ over $m$ clusters.
   - **Global scene token (`token_features`):** $\mathbf{g} = \text{MLP}_g(\mathbf{t}_0) \in \mathbb{R}^{g}$ (e.g., $g = 256$).

2. **Dustbin Augmentation:**
   Append a learnable scalar parameter $z \in \mathbb{R}$ (`dust_bin`) as an extra column to $\mathbf{S}$, forming $\bar{\mathbf{S}} = [\mathbf{S},\; z \cdot \mathbf{1}_{n \times 1}] \in \mathbb{R}^{n \times (m + 1)}$.

3. **Entropy-Regularized Optimal Transport via Log-Domain Sinkhorn:**
   Solve for a transport plan $\bar{\mathbf{P}} \in \mathbb{R}_{+}^{n \times (m+1)}$ satisfying marginal constraints $\bar{\mathbf{P}}\mathbf{1}_{m+1} = \boldsymbol{\mu}$ (each local token has fixed mass) and $\bar{\mathbf{P}}^\top \mathbf{1}_{n} = \boldsymbol{\kappa}$ (clusters share balanced mass, while the dustbin absorbs excess/noise mass `[TO VERIFY]` exact marginal definitions $\boldsymbol{\mu}, \boldsymbol{\kappa}$ and Sinkhorn regularization scaling in Eq. 4–7 of `arXiv:2311.15937`):
   - Solved iteratively in log-space (`log_otp_solver`) for $T$ Sinkhorn iterations (differentiable and numerically stable).
   - Drop the dustbin column to obtain $\mathbf{P} = \bar{\mathbf{P}}_{:, 1:m} \in \mathbb{R}^{n \times m}$.

4. **Aggregation & Concatenation (No Residual Subtraction):**
   Unlike NetVLAD, SALAD aggregates projected local features directly without subtracting cluster centers:
   $$V_{j, k} = \sum_{i=1}^{n} P_{i, k}\, f_{i, j}, \qquad j \in \{1,\dots,l\},\; k \in \{1,\dots,m\}$$
   - Apply intra-normalization per cluster, flatten $\mathbf{V} \in \mathbb{R}^{m \cdot l}$, concatenate with global vector $\mathbf{g} \in \mathbb{R}^{g}$, and apply final L2-normalization (`[TO VERIFY]` exact normalization sequence between $\mathbf{V}$ and $\mathbf{g}$ in `salad.py`).
   - Output dimensionality: $D_{\text{out}} = m \cdot l + g$ (default DINOv2-SALAD: $64 \times 128 + 256 = 8{,}448$-d).

---

## Important Hyperparameters & Practical Details
- **Default DINOv2-SALAD config:** $m = 64$ clusters, $l = 128$ local dim, $g = 256$ global token dim (`8,448`-d total), `dust_bin` initialized to $1.0$ `[TO VERIFY]`, Sinkhorn iterations $T = 3$ `[TO VERIFY]` exact $T$ in official `salad.py`.
- **Training recipe (original paper):** DINOv2 ViT-B/14 (last 4 blocks unfrozen), trained on GSV-Cities with Multi-Similarity Loss, AdamW, cosine schedule (`[TO VERIFY]` exact LR, epochs, and batch size in Section 4.1).
- **No $k$-means initialization required:** Unlike NetVLAD, SALAD initializes cleanly end-to-end via standard PyTorch layer initialization.

---

## Direct Relevance to Our VPR Project
- **Mandatory Baseline (Step 2):** One of the three required aggregation layers (`ResNet18 w/ SALAD`).
- **Critical CNN Adaptation Design Choice:** SALAD was designed for ViT (which emits both patch tokens and a `[CLS]` token), whereas **`ResNet18` outputs only a spatial feature map** (`[B, C, H', W']`, e.g. `[B, 256, 14, 14]` at `conv4` → $n = 196$ spatial locations). For Step 2, we must explicitly validate on `GSV-XS` val:
  1. **Global token branch:** Synthesize $\mathbf{t}_0 = \text{GAP}(\mathbf{F})$ fed to `token_features` (`g > 0`) vs omit global token (`g = 0`, output dim $= m \cdot l$).
  2. **Compact channel dimensions:** Since `ResNet18` `conv4` has $C = 256$ (vs DINOv2-B's $768$), validate $(m, l, g)$ choices (e.g., $m \in \{32, 64\}$, $l \in \{64, 128\}$) to avoid over-parameterization and keep T4 memory low.
- **Extension `6.5` Synergy:** If we pick Extension `6.5` (DINOv2 ViT-S/14), our SALAD module transfers directly with native `[CLS]` + patch tokens.

---
*Navigation:* [`theory/INDEX.md`](./INDEX.md) · [`REFERENCES.md`](../REFERENCES.md) · [`PLAN.md`](../PLAN.md)
