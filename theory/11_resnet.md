# [11] Deep Residual Learning for Image Recognition (ResNet)

## Metadata
- **Title:** Deep Residual Learning for Image Recognition
- **Authors:** Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun
- **Venue / Year:** CVPR 2016, pp. 770–778
- **Open-Access URL:** https://arxiv.org/abs/1512.03385
- **Verification Status:** `Verified from abstract+sections`

---

## Problem & Core Intuition
Deep plain CNNs suffer from the **degradation problem**: as network depth increases, training accuracy saturates and then degrades rapidly — not due to overfitting, but because stacked nonlinear layers struggle to approximate identity mappings and optimize smoothly.

**Core intuition:** Reformulate layers to learn a **residual function** $\mathcal{F}(\mathbf{x}) = \mathcal{H}(\mathbf{x}) - \mathbf{x}$ with an identity shortcut connection $\mathbf{y} = \mathcal{F}(\mathbf{x}, \{W_i\}) + \mathbf{x}$ (using a $1\times 1$ projection $W_s \mathbf{x}$ when spatial stride or channel count changes). Gradients flow unimpeded through identity shortcuts during backpropagation.

---

## Method / Architecture / Key Equations
1. **Residual Building Block (`BasicBlock` in ResNet-18/34):**
   $$\mathbf{y} = \text{ReLU}\!\big(\mathcal{F}(\mathbf{x}, \{W_1, W_2\}) + W_s \mathbf{x}\big), \qquad \mathcal{F}(\mathbf{x}) = \text{BN}(W_2 * \text{ReLU}(\text{BN}(W_1 * \mathbf{x})))$$
   where each `BasicBlock` contains two $3 \times 3$ convolutions with Batch Normalization and ReLU.
2. **ResNet-18 Stage-by-Stage Anatomy (for our fixed `224x224` input):**

| Paper Stage | `torchvision` Attr | Blocks | Channels ($C$) | Output Spatial Map (`224x224` in) | Stride / Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `conv1` + pool | `conv1`, `bn1`, `relu`, `maxpool` | 1 | `64` | `56 x 56` | $7\times 7$ s2 + $3\times 3$ maxpool s2 |
| `conv2_x` | `layer1` | 2 `BasicBlock` | `64` | `56 x 56` | Stride 1 |
| `conv3_x` | `layer2` | 2 `BasicBlock` | `128` | `28 x 28` | Downsamples by 2 |
| **`conv4_x`** | **`layer3`** | **2 `BasicBlock`** | **`256`** | **`14 x 14`** *(196 spatial locs)* | **Recommended VPR crop point `[5]`** |
| **`conv5_x`** | **`layer4`** | **2 `BasicBlock`** | **`512`** | **`7 x 7`** *(49 spatial locs)* | **Final conv map (Zero-shot Row 1)** |
| Head *(dropped)* | `avgpool`, `fc` | — | `512 → 1000` | `1 x 1` | ImageNet classifier (discarded for VPR) |

---

## Important Hyperparameters & Practical Details
- **Parameter count:** ResNet-18 has ~11.7M parameters total (`[TO VERIFY]` exact parameter count when truncated at `layer3` vs `layer4`, approx ~2.8M up to `layer3` vs ~11.2M without `fc` — verify via `sum(p.numel() ...)` in Step 1).
- **Spatial resolution trade-off (`conv4` vs `conv5`):** At `224x224`, `layer3` (`conv4`) preserves a `14x14` grid (`196` local descriptors of dim `256`) with less semantic class-specialization to ImageNet categories than `layer4` (`7x7` grid, `49` local descriptors of dim `512`). For local-feature aggregators (`NetVLAD`, `SALAD`), `196` spatial tokens give 4× richer spatial support than `49` tokens.
- **Batch Normalization during fine-tuning:** Standard ResNet uses BN after every conv. Starter repo overrides `train()` to keep BN layers in `.eval()` (frozen ImageNet running stats); verify on `GSV-XS` validation whether frozen BN vs updated BN works better under end-to-end fine-tuning.

---

## Direct Relevance to Our VPR Project
- **Mandatory Backbone:** All 4 rows of Table 1 use ImageNet-pretrained `ResNet18` (`torchvision.models.resnet18(weights=ResNet18_Weights.DEFAULT)`).
- **Fixing Starter Repo Bug:** `parser.py` erroneously defaults to `resnet50`, and `models/resnet.py` leaves `extract_features()` unimplemented while hardcoding `output_dim = 256`.
- **Two Required Depths:**
  1. **Row 1 (Zero-Shot):** Must pool over the **final conv feature map** (`layer4` / `conv5_x`, `512`-d).
  2. **Fine-Tuning Pilot (Step 1):** Directly tests cropping at `layer3` (`conv4_x`, `256`-d) vs keeping `layer4` (`512`-d) and selective layer freezing on `ResNet18 + GAP`.

---
*Navigation:* [`theory/INDEX.md`](./INDEX.md) · [`REFERENCES.md`](../REFERENCES.md) · [`PLAN.md`](../PLAN.md)
