# Master Reference Index — Visual Place Recognition (AML 2026–27)

**Related Docs:** [`PLAN.md`](./PLAN.md) · [`theory/INDEX.md`](./theory/INDEX.md) · [`docs/ITERATION_LOG.md`](./docs/ITERATION_LOG.md)

---

## 1. Code Repositories

| Repository | URL | Role in Project |
| :--- | :--- | :--- |
| **Starting Repository** *(mandatory base)* | `https://github.com/FarInHeight/Visual-Place-Recognition-Project-26-27` | Official starter codebase (forked as our shared team repository). |
| **Deep VGL Benchmark** | `https://github.com/gmberton/deep-visual-geo-localization-benchmark` | Reference for training VPR backbones, `conv4` cropping, GeM, and NetVLAD initialization/training. |
| **VPR Methods Evaluation** | `https://github.com/gmberton/VPR-methods-evaluation` | Reference for standardized VPR retrieval evaluation (`Recall@N`, UTM `25 m` positives, zero-positive query handling). |
| **To-Match-or-Not-to-Match** | `https://github.com/FarInHeight/To-Match-or-Not-to-Match` | Reference for image matching / geometric re-ranking (Extension `6.2`) and retrieval-only uncertainty estimation (Extension `6.3`). |
| **Lab 3 Project Skeleton** | `https://github.com/FarInHeight/lab-project-skeleton` | Reference for modular PyTorch repo layout, Git collaboration, and W&B integration. |

---

## 2. Datasets, Links & Usage Rules

- **Google Drive Link 1 (`GSV-XS`, `Tokyo-XS`, `SF-XS`):** `https://drive.google.com/drive/folders/1Ucy9JONT26EjDAjIJFhuL9qeLxgSZKmf?usp=sharing`
- **Google Drive Link 2 (`SVOX`):** `https://drive.google.com/file/d/16iuk8voW65GaywNUQlWAbDt6HZzAJ_t9/view?usp=sharing`
- **Storage Rule:** Download **once** into our shared Google Drive folder to avoid Google Drive rate-limit blocks; never commit or zip datasets.

### Filename Metadata Schema (`@`-separated)
```text
@UTM_easting@UTM_northing@UTM_zone_number@UTM_zone_letter@latitude@longitude@pano_id@tile_num@heading@pitch@roll@height@timestamp@note@extension
```
- `fields[1]`, `fields[2]` → `(UTM_easting, UTM_northing)` used for `tau = 25 m` ground-truth positive matching on test sets.
- `fields[-2]` (`note`) → For `GSV-XS`, encodes the place ID formatted as `number_city`.

### Strict Split Usage Rules

| Dataset | Allowed Usage | Forbidden Usage / Notes |
| :--- | :--- | :--- |
| **`GSV-XS`** (`data/gsv_xs/train`) | **Training + Validation** (hold out a single frozen **place-disjoint** or city-disjoint validation manifest `splits/gsv_xs_split.json`). | Never perform a random image-level split (causes place leakage). |
| **`SF-XS`** (`data/sf_xs/test/{database,queries}`) | **Testing only** (`SF-XS test`, 1 of 7 test evaluations). | Ignore `SF-XS` train and validation splits completely. |
| **`Tokyo-XS`** (`data/tokyo_xs/test/{database,queries}`) | **Testing only** (1 of 7 test evaluations). | Never use for tuning, early stopping, or model selection. |
| **`SVOX` test** (`data/svox/images/test/{gallery,queries_*}`) | **Testing only** — report all **5 subsets separately**: `Snow`, `Rain`, `Sun`, `Night`, `Overcast` (5 of 7 test evaluations). | Never aggregate away per-condition scores; never use for tuning. |
| **`SVOX` train** | **Extension `6.3` ONLY** (fitting learned retrieval-only uncertainty estimators). | Strictly forbidden for training/tuning VPR backbones, PCA/whitening, or evaluation. |

---

## 3. Course Labs (Propaedeuticity for Step 0)

| Lab | Priority | Links | Project Relevance |
| :--- | :--- | :--- | :--- |
| **Lab 1 — Dataset & DataLoader** | **High** | [NB 1a](https://colab.research.google.com/drive/1CfXwKlB4EIgasClLBi6-OggWFjwVIT5U?usp=sharing) · [NB 1b](https://colab.research.google.com/drive/1AVbofw_tN794gQ8JeH75OxaL4_rao_8f?usp=sharing) | Custom `Dataset`/`DataLoader`, `@`-metadata parsing, `224x224` transforms & VPR-safe augmentation. |
| **Lab 2 — Training a Custom Model** | **High** | [NB 2](https://colab.research.google.com/drive/1AyPjSbUWr6Y46mlYNqwRA7BO3Yuxwo1m) | Custom `nn.Module` aggregation heads, train/eval loops, full resumable checkpointing. |
| **Lab 3 — Project Setup from Scratch** | **High** | [Skeleton](https://github.com/FarInHeight/lab-project-skeleton) · [NB 3](https://colab.research.google.com/drive/1sLHv8x3p_SOI2Y6wo5sf1XaId329HxH4?usp=sharing) | Modular repo layout, Git/PR workflow, dependencies, local→GitHub→Colab loop, shared W&B tracking. |
| **Lab 5 — Transfer Learning** | **High** | [NB 5](https://colab.research.google.com/drive/12F1MewpyfmssKbNEBIKDlYsDVRb2tYQ0?usp=sharing) | ImageNet-pretrained `ResNet18` adaptation, fine-tuning, W&B logging. |
| **Lab 4 — AlexNet & ResNet** | **Medium** | [NB 4](https://colab.research.google.com/drive/1CN3ogAYfF2YZ8BybmDAOS3gfCqfvGFm_) | ResNet stage/block anatomy (`conv4` cropping & selective freezing), train/val/test discipline. |
| **Lab 6 — RNNs / ConvLSTM** | **Low (Skip)** | — | Video action recognition with RNNs is unrelated to VPR; only pre-`avgpool` feature maps & freezing overlap marginally. |

---

## 4. Literature Index (All 26 Papers from `project_4_VPR_AML2026.pdf`)

### Tier 1 — Core Papers (Step 0, Summarized in `theory/`)

| Ref | Paper | Venue / Year | Open-Access / Official Link | Summary Card |
| :---: | :--- | :--- | :--- | :--- |
| `[1]` | A. Ali-bey, B. Chaib-draa, P. Giguere — *GSV-Cities: Toward Appropriate Supervised Visual Place Recognition* | Neurocomputing 2022 | https://arxiv.org/abs/2210.10239 | [`theory/01_gsv_cities.md`](./theory/01_gsv_cities.md) |
| `[2]` | R. Arandjelovic et al. — *NetVLAD: CNN Architecture for Weakly Supervised Place Recognition* | CVPR 2016 | https://arxiv.org/abs/1511.07247 | [`theory/02_netvlad.md`](./theory/02_netvlad.md) |
| `[3]` | G. Berton, C. Masone — *MegaLoc: One Retrieval to Place Them All* | CVPR 2025 | https://arxiv.org/abs/2502.17237 | [`theory/03_megaloc.md`](./theory/03_megaloc.md) |
| `[4]` | G. Berton, C. Masone, B. Caputo — *Rethinking Visual Geo-localization for Large-Scale Applications* (SF-XL) | CVPR 2022 | https://arxiv.org/abs/2204.02287 | [`theory/04_sf_xl.md`](./theory/04_sf_xl.md) |
| `[5]` | G. Berton et al. — *Deep Visual Geo-localization Benchmark* | CVPR 2022 | https://arxiv.org/abs/2204.03444 | [`theory/05_deep_vgl_benchmark.md`](./theory/05_deep_vgl_benchmark.md) |
| `[6]` | G. M. Berton et al. — *Adaptive-Attentive Geolocalization from Few Queries: A Hybrid Approach* (SVOX) | WACV 2021 | https://arxiv.org/abs/2010.06897 | [`theory/06_svox.md`](./theory/06_svox.md) |
| `[8]` | M. A. Fischler, R. C. Bolles — *Random Sample Consensus (RANSAC)* | CACM 1981 | https://doi.org/10.1145/358669.358692 | [`theory/08_ransac.md`](./theory/08_ransac.md) |
| `[9]` | R. Hadsell, S. Chopra, Y. LeCun — *Dimensionality Reduction by Learning an Invariant Mapping* | CVPR 2006 | http://yann.lecun.com/exdb/publis/pdf/hadsell-chopra-lecun-06.pdf | [`theory/09_contrastive_loss.md`](./theory/09_contrastive_loss.md) |
| `[11]` | K. He et al. — *Deep Residual Learning for Image Recognition* (ResNet) | CVPR 2016 | https://arxiv.org/abs/1512.03385 | [`theory/11_resnet.md`](./theory/11_resnet.md) |
| `[13]` | S. Izquierdo, J. Civera — *Optimal Transport Aggregation for Visual Place Recognition* (SALAD) | CVPR 2024 | https://arxiv.org/abs/2311.15937 | [`theory/13_salad.md`](./theory/13_salad.md) |
| `[16]` | C. Masone, B. Caputo — *A Survey on Deep Visual Place Recognition* | IEEE Access 2021 | https://doi.org/10.1109/ACCESS.2021.3054937 | [`theory/16_vpr_survey.md`](./theory/16_vpr_survey.md) |
| `[19]` | F. Radenović, G. Tolias, O. Chum — *Fine-Tuning CNN Image Retrieval with No Human Annotation* (GeM & Learned Whitening) | IEEE TPAMI 2018 | https://arxiv.org/abs/1711.02512 | [`theory/19_gem.md`](./theory/19_gem.md) |
| `[22]` | A. Torii et al. — *24/7 Place Recognition by View Synthesis* (Tokyo 24/7) | CVPR 2015 | https://openaccess.thecvf.com/content_cvpr_2015/html/Torii_247_Place_Recognition_2015_CVPR.html | [`theory/22_tokyo247.md`](./theory/22_tokyo247.md) |

---

### Tier 2 — Extension-Specific Papers (On-Demand After Gate 2)

> Do **not** summarize these until Gate 2 locks the extension choice.

#### Section 6.1 — Loss Functions
| Ref | Paper | Venue / Year | Open-Access Link |
| :---: | :--- | :--- | :--- |
| `[12]` | E. Hoffer, N. Ailon — *Deep Metric Learning Using Triplet Network* | SIMBAD 2015 | https://arxiv.org/abs/1412.6622 |
| `[24]` | X. Wang et al. — *Multi-Similarity Loss with General Pair Weighting for Deep Metric Learning* | CVPR 2019 | https://arxiv.org/abs/1904.06627 |

#### Section 6.2 — Image Matching & Geometric Re-ranking
| Ref | Paper | Venue / Year | Open-Access Link |
| :---: | :--- | :--- | :--- |
| `[7]` | D. DeTone, T. Malisiewicz, A. Rabinovich — *SuperPoint: Self-Supervised Interest Point Detection and Description* | CVPRW 2018 | https://arxiv.org/abs/1712.07629 |
| `[15]` | P. Lindenberger, P.-E. Sarlin, M. Pollefeys — *LightGlue: Local Feature Matching at Light Speed* | ICCV 2023 | https://arxiv.org/abs/2306.13643 |
| `[20]` | P.-E. Sarlin et al. — *SuperGlue: Learning Feature Matching with Graph Neural Networks* | CVPR 2020 | https://arxiv.org/abs/1911.11763 |
| `[21]` | J. Sun et al. — *LoFTR: Detector-Free Local Feature Matching with Transformers* | CVPR 2021 | https://arxiv.org/abs/2104.00680 |

#### Section 6.3 — Retrieval-Only Uncertainty Estimation
| Ref | Paper | Venue / Year | Open-Access Link |
| :---: | :--- | :--- | :--- |
| `[10]` | S. Hausler, T. Fischer, M. Milford — *Unsupervised Complementary-Aware Multi-Process Fusion for Visual Place Recognition* (PA-score) | arXiv 2021 | https://arxiv.org/abs/2112.04701 |
| `[14]` | D. P. Kingma, M. Welling — *Auto-Encoding Variational Bayes* (VAE) | ICLR 2014 / arXiv 2013 | https://arxiv.org/abs/1312.6114 |
| `[18]` | N. Piasco et al. — *A Survey on Visual-Based Localization: On the Benefit of Heterogeneous Data* | Pattern Recognition 2018 | https://www.sciencedirect.com/science/article/pii/S0031320317303448 |
| `[23]` | U. Upadhyay et al. — *ProbVLM: Probabilistic Adapter for Frozen Vision-Language Models* | ICCV 2023 | https://arxiv.org/abs/2307.00398 |
| `[25]` | F. Warburg et al. — *Bayesian Metric Learning for Uncertainty Quantification in Image Retrieval* | NeurIPS 2023 | https://arxiv.org/abs/2302.01332 |
| `[26]` | M. Zaffar, L. Nan, J. F. P. Kooij — *On the Estimation of Image-Matching Uncertainty in Visual Place Recognition* (SUE) | CVPR 2024 | https://arxiv.org/abs/2404.00546 |

#### Section 6.4 — Descriptor Memory Reduction (PCA & Learned Whitening)
- Uses `[19]` (Radenović et al., 2018 — already summarized in [`theory/19_gem.md`](./theory/19_gem.md)).

#### Section 6.5 — Transformer Backbones
| Ref | Paper | Venue / Year | Open-Access Link |
| :---: | :--- | :--- | :--- |
| `[17]` | M. Oquab et al. — *DINOv2: Learning Robust Visual Features without Supervision* | TMLR 2024 | https://arxiv.org/abs/2304.07193 · https://openreview.net/forum?id=a68SUt6zFt |
