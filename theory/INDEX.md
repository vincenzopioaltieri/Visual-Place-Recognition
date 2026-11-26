# VPR Theory Study Roadmap (`theory/`)

Structured reading order for **Step 0** (4-person jigsaw protocol in [`PLAN.md`](../PLAN.md#42-theory-study--4-person-jigsaw-protocol)).  
Master citation index: [`REFERENCES.md`](../REFERENCES.md) · Experiment log: [`docs/ITERATION_LOG.md`](../docs/ITERATION_LOG.md)

> **Scope Note (Tier 2 Deferred):** This folder currently contains **only Tier 1 (Core)** papers (`[1, 2, 3, 4, 5, 6, 8, 9, 11, 13, 16, 19, 22]`). **Tier 2** extension-specific paper summaries (`6.1`–`6.5`) will be created immediately after **Gate 2** once the team locks its extension choice.

---

## Ordered Learning Roadmap

### Stage 1 — Problem Framing & VPR Retrieval Pipeline
*Goal: Understand VPR as image retrieval, KNN search, `Recall@N` (`tau = 25 m`, `K = 20`), and why appearance/viewpoint shifts break naive matching.*
1. **[`16_vpr_survey.md`](./16_vpr_survey.md)** (`[16]` Masone & Caputo, 2021) — Taxonomy of deep VPR: global descriptors, metric learning, re-ranking, and domain challenges.
2. **[`03_megaloc.md`](./03_megaloc.md)** (`[3]` Berton & Masone, 2025) — Modern unified perspective bridging VPR, landmark retrieval, and visual localization.
- *Paired Labs:* Lab 3 (Project Setup).

### Stage 2 — Backbones, Cropping & Standardized Benchmarking
*Goal: Understand ResNet stage anatomy (`conv4` vs `conv5`), why cropping to `conv4` works well in VPR, and how fine-tuning strategies affect retrieval.*
3. **[`11_resnet.md`](./11_resnet.md)** (`[11]` He et al., 2016) — ResNet-18 block structure (`conv2_x`..`conv5_x`), channel counts (`256` at `conv4`, `512` at `conv5`), and residual gradients.
4. **[`05_deep_vgl_benchmark.md`](./05_deep_vgl_benchmark.md)** (`[5]` Berton et al., 2022) — Systematic VPR benchmark: `conv4` cropping, backbone/aggregator trade-offs, and standardized evaluation.
- *Paired Labs:* Lab 4 (AlexNet & ResNet), Lab 5 (Transfer Learning).

### Stage 3 — Metric Learning & Contrastive Training on Place-Grouped Data
*Goal: Formulate `P x K` place-grouped mini-batches on `GSV-XS` and implement a mathematically sound, well-documented Contrastive Loss.*
5. **[`09_contrastive_loss.md`](./09_contrastive_loss.md)** (`[9]` Hadsell, Chopra & LeCun, 2006) — Foundational Siamese contrastive objective, Euclidean distance vs cosine similarity margins, and pair-balancing considerations.
6. **[`01_gsv_cities.md`](./01_gsv_cities.md)** (`[1]` Ali-bey et al., 2022) — Places-as-classes `GSV-Cities` design (`GSV-XS` parent dataset), `P x K` batching eliminating offline mining, and supervised metric learning.
- *Paired Labs:* Lab 1 (Dataset & DataLoader), Lab 2 (Training a Custom Model).

### Stage 4 — Global Feature Aggregation (Mandatory Baselines)
*Goal: Understand the exact math, inductive biases, dimensionality, and CNN implementation details of our three mandatory aggregation layers.*
7. **[`19_gem.md`](./19_gem.md)** (`[19]` Radenović, Tolias & Chum, 2018) — Generalized-Mean (GeM) pooling (`p=1` GAP → `p→∞` max), contrastive fine-tuning, and learned whitening (also relevant if Extension `6.4` is chosen).
8. **[`02_netvlad.md`](./02_netvlad.md)** (`[2]` Arandjelovic et al., 2016) — Differentiable VLAD via `1x1` conv + softmax soft assignment, cluster residuals, k-means initialization, and intra- + L2-normalization.
9. **[`13_salad.md`](./13_salad.md)** (`[13]` Izquierdo & Civera, 2024) — Optimal transport aggregation via log-domain Sinkhorn-Knopp, dustbin cluster for background rejection, and adapting SALAD to CNNs (`ResNet18` without `[CLS]`).
- *Paired Labs:* Lab 2 (Custom `nn.Module` heads).

### Stage 5 — Datasets, Domain Shift & Optional Refinement Context
*Goal: Know what each of our 7 test evaluations stresses and understand geometric re-ranking & uncertainty motivation.*
10. **[`04_sf_xl.md`](./04_sf_xl.md)** (`[4]` Berton et al., 2022) — Dense urban street-view benchmark (`SF-XS` parent dataset) and scalability motivation.
11. **[`22_tokyo247.md`](./22_tokyo247.md)** (`[22]` Torii et al., 2015) — Extreme day/sunset/night illumination & viewpoint shifts (`Tokyo-XS` parent dataset).
12. **[`06_svox.md`](./06_svox.md)** (`[6]` Berton et al., 2021) — Cross-domain weather & lighting benchmark (`SVOX`: Snow, Rain, Sun, Night, Overcast).
13. **[`08_ransac.md`](./08_ransac.md)** (`[8]` Fischler & Bolles, 1981) — Geometric outlier rejection via RANSAC inlier counting (optional re-ranking stage in VPR pipelines; core foundation if Extension `6.2` is chosen).

---

## Verification Protocol for Step 0 Jigsaw

Every card carries a **Verification Status** header and explicit `[TO VERIFY]` tags for any exact equation constant or dataset number not directly read from the full PDF during initial bootstrapping. During Step 0, each jigsaw owner reads the open-access PDF for their assigned papers, replaces `[TO VERIFY]` tags with verified facts, and upgrades the status to `Verified from full paper`.
