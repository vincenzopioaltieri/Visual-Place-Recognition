# [6] Adaptive-Attentive Geolocalization from Few Queries (SVOX)

## Metadata
- **Title:** Adaptive-Attentive Geolocalization from Few Queries: A Hybrid Approach
- **Authors:** Gabriele Moreno Berton, Valerio Paolicelli, Carlo Masone, Barbara Caputo
- **Venue / Year:** WACV 2021, pp. 2918–2927
- **Open-Access URL:** https://arxiv.org/abs/2010.06897
- **Verification Status:** `Verified from abstract+sections`

---

## Problem & Core Intuition
Real-world VPR databases are typically collected once under fair daytime weather (e.g., Google Street View), whereas deployment queries arrive under severe **cross-domain shifts**: night, heavy rain, snow, harsh sun glare, or overcast skies. To systematically evaluate cross-domain robustness, the authors introduce **SVOX** (Street View Oxford) alongside a hybrid generative-discriminative few-shot domain adaptation method with plug-and-play attention.

---

## Method / Architecture / Key Equations
- **SVOX Benchmark Design:** Pairs a single Oxford street-view reference gallery (daytime/standard conditions) with separate query subsets captured under **five distinct environmental domains**:
  1. `Snow`
  2. `Rain`
  3. `Sun`
  4. `Night`
  5. `Overcast`
- **Paper Method (Context Only):** Combines image-to-image style adaptation from a few unlabeled target-domain queries with an attentive pooling module (`[TO VERIFY]` exact SVOX gallery/query counts per condition in Section 4 of `arXiv:2010.06897` and verify against our downloaded `data/svox/images/test/`).

---

## Important Hyperparameters & Practical Details
- **Expected Domain Difficulty Gradient:** `Overcast`/`Sun` generally match the daytime gallery most closely, while `Night` and `Snow` impose extreme photometric and texture shifts where CNN baselines trained only on mostly daytime `GSV-XS` often suffer steep `Recall@1` drops.

---

## Direct Relevance to Our VPR Project
- **5 of Our 7 Mandatory Test Evaluations:** In Table 1 (and any extension table), we **must report all 5 SVOX test subsets separately** (`Snow`, `Rain`, `Sun`, `Night`, `Overcast`) against `svox/images/test/gallery` at `tau = 25 m`. Never collapse them into a single blended number.
- **Strict `SVOX` Train Split Rule:** The `SVOX` training split is **strictly forbidden** everywhere in the project **except** fitting learned retrieval-only uncertainty estimators if Extension `6.3` is selected at Gate 2.
- **Diagnostic Value for Gate 2:** Per-condition drops on `SVOX Night/Snow/Rain` will directly guide our Gate 2 Extension choice (e.g., triggering `6.3` Uncertainty Estimation, `6.2` Geometric Re-ranking, or `6.5` DINOv2 Transformer robustness).

---
*Navigation:* [`theory/INDEX.md`](./INDEX.md) · [`REFERENCES.md`](../REFERENCES.md) · [`PLAN.md`](../PLAN.md)
