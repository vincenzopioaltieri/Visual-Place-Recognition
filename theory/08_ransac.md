# [8] Random Sample Consensus (RANSAC)

## Metadata
- **Title:** Random Sample Consensus: A Paradigm for Model Fitting with Applications to Image Analysis and Automated Cartography
- **Authors:** Martin A. Fischler, Robert C. Bolles
- **Venue / Year:** *Communications of the ACM*, vol. 24, no. 6, pp. 381–395, 1981
- **Open-Access / Official URL:** https://doi.org/10.1145/358669.358692 *(ACM DL)*
- **Verification Status:** `Verified from abstract+sections`

---

## Problem & Core Intuition
Least-squares estimation breaks down catastrophically when input data contains gross **outliers** (e.g., false keypoint correspondences between two images).

**Core intuition (RANSAC):** Instead of fitting a geometric model to all correspondences at once, repeatedly sample the **minimum subset** of $n$ points needed to instantiate a candidate model (e.g., homography or fundamental matrix), count how many remaining correspondences agree with it within a geometric error tolerance (**inliers**), and retain the model with the largest consensus set.

---

## Method / Architecture / Key Equations
1. **Iterative Algorithm:**
   - Randomly draw $n$ correspondences (e.g., $n = 4$ for 2D homography, $n = 7$ or $8$ for Fundamental matrix `[TO VERIFY]` exact estimator used in `To-Match-or-Not-to-Match`).
   - Fit candidate geometric transform $H$ or $F$ to the $n$ points.
   - Count **inliers** whose reprojection / Sampson error falls below threshold $\epsilon$.
   - Repeat for $N$ trials; keep the largest inlier set (optionally refit on all inliers).
2. **Required Number of Iterations ($N$):**
   Let $w$ be the inlier ratio and $p$ be the desired probability (e.g., $p = 0.99$) of drawing at least one outlier-free sample of size $n$:
   $$1 - (1 - w^n)^N = p \implies N = \frac{\ln(1 - p)}{\ln(1 - w^n)}$$
   *(Practical implementations update $w$ adaptively whenever a larger consensus set is discovered.)*

---

## Important Hyperparameters & Practical Details
- **Compute Cost:** Scales rapidly as $w$ drops or $n$ grows; running local matching + RANSAC on top-$K = 20$ retrieved candidates per query adds substantial per-query latency compared to millisecond global descriptor KNN.
- **Error threshold $\epsilon$ & confidence $p$:** Tune/fix cleanly from standard OpenCV/PyTorch matcher conventions (never tune on test sets).

---

## Direct Relevance to Our VPR Project
- **VPR Pipeline Context (Section 1 / Fig. 1 of Project PDF):** Explains the optional geometric **re-ranking** stage in VPR: counting geometrically verified RANSAC inliers between a query and its top-$K$ global-retrieval candidates suppresses perceptually aliased false positives.
- **Core Foundation for Extension `6.2`:** If selected at Gate 2, candidates retrieved by `ResNet18` baselines (top $K=20$) are matched with `SuperGlue`, `LoFTR`, and `SuperPoint + LightGlue` and re-ranked by their post-RANSAC inlier count, with explicit latency vs recall reporting.

---
*Navigation:* [`theory/INDEX.md`](./INDEX.md) · [`REFERENCES.md`](../REFERENCES.md) · [`PLAN.md`](../PLAN.md)
