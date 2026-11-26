# [19] Fine-Tuning CNN Image Retrieval with No Human Annotation (GeM & Learned Whitening)

## Metadata
- **Title:** Fine-Tuning CNN Image Retrieval with No Human Annotation
- **Authors:** Filip Radenović, Giorgos Tolias, Ondřej Chum
- **Venue / Year:** *IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI)*, vol. 41, no. 7, pp. 1655–1668, 2018
- **Open-Access URL:** https://arxiv.org/abs/1711.02512
- **Verification Status:** `Verified from abstract+sections`

---

## Problem & Core Intuition
Before GeM, CNN retrieval descriptors relied on either **Global Average Pooling (SPoC)** — which dilutes discriminative landmark activations with uniform background clutter — or **Global Max Pooling (MAC)** — which keeps only the single peak activation per channel and discards spatial context. Meanwhile, standard unsupervised PCA whitening often suppresses discriminative directions when post-processing CNN embeddings.

**Core intuition:** Introduce a differentiable, trainable **Generalized-Mean (GeM)** pooling layer that smoothly interpolates between average and max pooling via a learnable exponent $p$, train it end-to-end with **contrastive loss** on automatically mined 3D Structure-from-Motion (SfM) matching/non-matching pairs, and replace unsupervised PCA whitening with **discriminatively learned whitening ($L_w$)**.

---

## Method / Architecture / Key Equations
1. **Generalized-Mean (GeM) Pooling:**
   For a non-negative CNN activation map $\mathcal{X} \in \mathbb{R}_{\ge 0}^{C \times H \times W}$ (post-ReLU), where $\mathcal{X}_k$ is the 2D activation grid of channel $k$ with $|\mathcal{X}_k| = H \cdot W$ spatial locations:
   $$f_k^{(g)} = \left(\frac{1}{|\mathcal{X}_k|} \sum_{x \in \mathcal{X}_k} x^{p_k}\right)^{\frac{1}{p_k}}, \qquad k = 1, \dots, C$$
   followed by global L2-normalization $\mathbf{f} \leftarrow \mathbf{f}^{(g)} / \|\mathbf{f}^{(g)}\|_2$.
   - $p_k = 1 \implies$ Global Average Pooling (`SPoC`).
   - $p_k \to \infty \implies$ Global Max Pooling (`MAC`).
   - Can use a single **shared learnable scalar $p$** across all channels (most common and fewer params) or per-channel $p_k$. In PyTorch, clamp activations to $\max(x, \varepsilon)$ (e.g., $\varepsilon = 10^{-6}$) before raising to power $p$ to avoid `0^p` / `NaN` backward gradients.

2. **Contrastive Loss on L2-Normalized Descriptors:**
   With pair label $y = 1$ (matching/positive) and $y = 0$ (non-matching/negative) and Euclidean distance $D(\mathbf{q}, \mathbf{x}) = \|\mathbf{f}(\mathbf{q}) - \mathbf{f}(\mathbf{x})\|_2$:
   $$\mathcal{L}(\mathbf{q}, \mathbf{x}, y) = \frac{1}{2}\, y\, D(\mathbf{q}, \mathbf{x})^2 + \frac{1}{2}\, (1 - y)\, \max\!\big(0,\, \tau - D(\mathbf{q}, \mathbf{x})\big)^2$$

3. **Discriminatively Learned Whitening ($L_w$):**
   Instead of computing covariance over all descriptors blindly (PCAw), uses matching pairs ($\mathcal{C}_S$, intra-class covariance) and non-matching pairs ($\mathcal{C}_D$, inter-class covariance) from training tuples to compute a linear whitening & dimensionality-reduction projection matrix $P$ (or an end-to-end FC layer) followed by L2-normalization (`[TO VERIFY]` exact closed-form eigendecomposition formula for $P$ from $C_S$ and $C_D$ in Section 3.4 of `arXiv:1711.02512`).

---

## Important Hyperparameters & Practical Details
- **Initial GeM exponent:** $p_0 = 3.0$ (standard strong prior; learned end-to-end via backpropagation; clamp $p \ge 1.0$ or $p > 0$ during optimization for stability).
- **Contrastive margin $\tau$:** Paper uses $\tau = 0.7$ for AlexNet (`256`-d) and $\tau = 0.85$ for VGG/ResNet (`512`/`2048`-d) under Euclidean distance on L2-normalized vectors.
- **Descriptor dimensionality:** Preserves backbone channel count $C$ (`256`-d for `ResNet18` cropped at `conv4`, `512`-d at `conv5`) — orders of magnitude smaller than NetVLAD (`16,384`-d) and SALAD (`~8,448`-d).
- **Original optimization:** Adam optimizer, SfM-mined tuples (1 query + 1 hard positive + 5 hard negatives `[TO VERIFY]` exact LR, tuple size, and epochs in Section 4).

---

## Direct Relevance to Our VPR Project
- **Mandatory Baseline (Step 2):** One of the three required aggregation heads (`ResNet18 w/ GeM`), currently a `NotImplementedError` stub (`ResNetDescriptor.gem_pool`) in `models/resnet.py`.
- **Implementation Guardrail:** Clamp `features.clamp(min=1e-6)` and compute `pow(p)` in `float32` (to avoid AMP `fp16` overflow when $p > 3$!) before returning `[B, C, 1, 1]`. Validate shared scalar `p` vs fixed `p=3.0` on `GSV-XS` validation.
- **Contrastive Loss Reference (Step 1):** Directly supplies a standard VPR/retrieval contrastive-loss reference formulation and margin range (`[19]` alongside `[9]`).
- **Extension `6.4` Core Reference:** If we choose Extension `6.4` (*How Can Descriptor Memory Be Reduced?*), Section 3.4 of this paper is the exact specification for **learned whitening** vs PCA and PCA-whitening.

---
*Navigation:* [`theory/INDEX.md`](./INDEX.md) · [`REFERENCES.md`](../REFERENCES.md) · [`PLAN.md`](../PLAN.md)
