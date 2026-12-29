# Big Bend Dolphin Project

**Open-Source Dorsal-Fin Segmentation, Trailing-Edge Tracing & Photo-ID for Wild Bottlenose Dolphins (*Tursiops truncatus*)**

[![Powered by VCodeworks](https://img.shields.io/badge/Powered%20by-VCodeworks-0c2436?style=for-the-badge)](https://vcodeworks.dev)
[![Live Portal](https://img.shields.io/badge/Portal-dolphins.tomlinson.cx-c59b51?style=for-the-badge)](https://dolphins.tomlinson.cx)
[![Code License: Apache-2.0](https://img.shields.io/badge/Code-Apache--2.0-1b6a7a?style=for-the-badge)](LICENSE)
[![Weights License: AGPL-3.0](https://img.shields.io/badge/Model%20Weights-AGPL--3.0-8c6623?style=for-the-badge)](LICENSE-MODELS-AGPL3)
[![Dataset License: CC-BY-SA-4.0](https://img.shields.io/badge/Dataset%20Masks-CC--BY--SA%204.0-1b7a53?style=for-the-badge)](LICENSE-DATASET-CC-BY-SA-4.0)

> **Powered by [VCodeworks](https://vcodeworks.dev)** — VCodeworks LLC is a member of the **NVIDIA Inception** program. Local vision screening, training, and benchmarking for this project run on **NVIDIA** workstation hardware (NVIDIA GeForce RTX 4080 Super) using 100% open local AI models.

---

## Mission & Responsible Wildlife Standard (MMPA)

The **Big Bend Dolphin Project** ([dolphins.tomlinson.cx](https://dolphins.tomlinson.cx)) is an independent, self-funded citizen-science initiative out of Steinhatchee, Florida cataloging wild bottlenose dolphins from **strictly opportunistic, lawful, passive surface encounters**.

We strictly follow NOAA viewing guidelines and the U.S. Marine Mammal Protection Act (MMPA):
- Maintain at least **50 yards (150 feet)** from wild dolphins and limit observation to **30 minutes**.
- Never intercept their path, encircle, feed, touch, or swim with wild dolphins, and never use drones or underwater cameras to approach them.
- Submit only chance photos taken passively during ordinary on-water activities.

---

## Why We Built `BigBend-FinSeg`

Most existing open cetacean Photo-ID tools either rely on legacy R/C++/Apache MXNet stacks (such as `finFindR`, last updated 2023) or require heavy server infrastructure (`Wildbook/CurvRank`) without providing a lightweight, standalone PyTorch dorsal-fin pixel segmenter.

**`BigBend-FinSeg`** fills that gap: a fast single-pass PyTorch/Ultralytics `YOLOv11n-seg` model trained on hand-verified dorsal-fin polygon masks (Apple Pencil + SAM 2.1 Tiny base-sliced contours) that isolates **only** the exposed dorsal fin above the body/waterline, extracts its trailing-edge notches and leading-edge spine, and computes a mirror-, rotation-, and glare-invariant curvature fingerprint.

---

## Model Progression & Open Benchmarks

### 1. Segmentation Model Progression (`BigBend-FinSeg`)

Apples-to-apples validation on the same photo-grouped, leak-free **320-image (160 held-out fin)** evaluation split:

| Version | Training Dataset | Mask Precision | Mask Recall | Mask mAP50 | Mask mAP50-95 | Inference Speed | Status / Weights |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **v0 Baseline** | Classical GrabCut + Lab Chroma | — | — | — | — | ~45 ms | Replaced (water/shadow noise) |
| **`BigBend-FinSeg v1`** | **178** hand-traced masks (`512 px`) | 84.7% *(96.5% on 54-fin v1 val)* | 91.6% | 92.1% | 66.1% | 9.3 ms / img | [Release `v0.1.0-finseg-v1`](https://github.com/VCodework-LLC/big-bend-dolphin-project/releases/tag/v0.1.0-finseg-v1) |
| **`BigBend-FinSeg v2`** | **1,076** human-verified masks (`1,828` train / `320` val, `640 px`) | **92.9%** *(+8.1 pts)* | **97.4%** *(+5.9 pts)* | **97.0%** *(+5.0 pts)* | **78.5%** *(+12.5 pts)* | **10.8 ms / img** (CPU) | **[Download `v0.2.0-finseg-v2`](https://github.com/VCodework-LLC/big-bend-dolphin-project/releases/tag/v0.2.0-finseg-v2)** |
| **Stage 3 · 3-View Matcher** | Tight + Canonical + Silhouette fusion + Urian PQ gate | `100.0%` zero-shot BND det. | **97.6% Top-1** | **85.8% mAP** | **91.1% Opp-Side Top-1** | **~0.35 s / fin** | **Live** *(+23.6 pts mAP vs `finFindR`)* |

### 2. Zero-Shot Head-to-Head Individual Matching Benchmarks (NDD20 Wild Dolphins)

Leave-one-out retrieval evaluated **zero-shot** on unseen North Sea wild bottlenose dolphins (*Tursiops truncatus*, `N=303` fins, `26` multi-sighting individuals, `297` queries) from the **Northumberland Dolphin Dataset 2020 (NDD20)** (Newcastle University, CC-BY-NC-SA 4.0 — non-commercial scientific evaluation only; zero NDD20 images used in training). Official **`finFindR v1.8.3`** (`wildme/wbia-plugin-finfindr`) was evaluated on the exact same `303` images (`0` failures):

- **Zero-shot `BigBend-FinSeg v2` detection rate:** **100.0% (`303/303`)** on unseen *Tursiops truncatus* · **98.4% (`119/121`)** on unseen *Lagenorhynchus albirostris* (white-beaked dolphin).

| Pipeline | Top-1 | Top-5 | mAP | Same-Side Top-1 | Opposite-Side (L↔R) Top-1 | Opposite-Side Top-5 | Speed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Legacy **`finFindR v1.8.3`** *(Official R / MXNet)* | 86.9% | 92.3% | 62.2% | 84.9% | 73.6% | 80.7% | 1.27 s / fin |
| `BigBend-FinSeg v2` **Pure Silhouette Only** *(Zero Photo/Lighting)* | 88.5% | 95.3% | 61.3% | 83.5% | 75.4% | 86.4% | ~0.12 s / fin |
| Whole-Dolphin `MiewID v3` *(Baseline — No FinSeg)* | 95.6% | 98.3% | 72.0% | 93.5% | 81.8% | 91.8% | ~0.12 s / fin |
| `BigBend-FinSeg v2` Tight Crop + `MiewID v3` | 97.0% | 98.0% | 85.6% | 97.6% | **91.4%** | **97.1%** | ~0.13 s / fin |
| `BigBend-FinSeg v2` Canonical-Aligned `MiewID v3` | **98.0%** | **98.3%** | 84.3% | **98.3%** | 89.6% | 95.0% | ~0.13 s / fin |
| **Big Bend Stage 3 · 3-View Fused** *(Tight + Canonical + Silhouette)* | **97.6%** | 98.0% | **85.8%** *(+23.6 vs finFindR)* | 97.9% | **91.1%** *(+17.5 vs finFindR)* | **96.8%** | **~0.35 s / fin** |
| **Big Bend Stage 3 · 3-View + Query Expansion** *(Catalog)* | 97.3% | 98.0% | **86.4%** *(+24.2 vs finFindR)* | 97.9% | **91.8%** *(+18.2 vs finFindR)* | **97.1%** | **~0.35 s / fin** |

#### Urian (2015) Distinctiveness (`D1–D3`) & Automated Photo-Quality Breakdown
- **D1 (Highly distinctive, `n=197`):** `finFindR` `86.8%` Top-1 / `61.1%` mAP vs. **Big Bend Stage 3 `97.0%` Top-1 / `86.3%` mAP** *(+25.2 pts mAP)*
- **D2 (Moderately distinctive, `n=66`):** `finFindR` `86.4%` Top-1 / `64.7%` mAP vs. **Big Bend Stage 3 `100.0%` Top-1 / `86.0%` mAP** *(+13.6 pts Top-1, +21.3 pts mAP)*
- **D3 (Low distinctiveness / clean edge, `n=34`):** `finFindR` `88.2%` Top-1 / `64.0%` mAP vs. **Big Bend Stage 3 `97.1%` Top-1 / `82.1%` mAP** *(+8.9 pts Top-1, +18.1 pts mAP)*
- **Urian Photo-Quality Gate (local NVIDIA RTX 4080 Super):** `Focus Sharp = True` (`n=289`) achieves **`97.9%` Top-1 / `86.0%` mAP** vs. `87.5%` Top-1 / `78.3%` mAP on blurred shots (`n=8`); `Fin Complete = True` (`n=281`) achieves **`97.9%` Top-1 / `86.3%` mAP** vs. `93.8%` Top-1 / `76.5%` mAP on partially occluded fins (`n=16`).
- **Multi-species zero-shot (`416` queries including unseen white-beaked dolphins):** mAP jumped **`+13.3` pts** (`70.0% → 83.3%`) and Opposite-Side mAP jumped **`+16.6` pts** (`69.6% → 86.2%`).
- **Adding 10% `finFindR` to Big Bend Stage 3 produced `+0.0%` lift** across every metric—confirming Stage 3 fully subsumes legacy `finFindR` at **3.6× higher speed**.

See [docs/SCIENCE_AND_BENCHMARK_BLUEPRINT.md](docs/SCIENCE_AND_BENCHMARK_BLUEPRINT.md) for the full scientific methodology and references (`Urian et al. 2015`, `Weideman et al. 2020`, `Thompson et al. finFindR`, `MiewID v3`).

---

## Quickstart (`BigBend-FinSeg v2`)

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Download `bigbend_finseg_v2_1076fins.pt` from [Releases (`v0.2.0-finseg-v2`)](https://github.com/VCodework-LLC/big-bend-dolphin-project/releases/tag/v0.2.0-finseg-v2).
3. Segment and trace any dorsal-fin photo:
   ```bash
   python src/inference_demo.py \
     --weights bigbend_finseg_v2_1076fins.pt \
     --image path/to/dolphin_fin.jpg \
     --out traced_fin.jpg
   ```

---

## Licensing (Option A — Multi-Layer Open Licensing)

To keep our pipeline maximally open while strictly honoring upstream open-source and open-data licenses:

| Component | License | Details |
| :--- | :--- | :--- |
| **Pipeline, Tracing, Matching & Tooling Code** (`src/`, `docs/`) | **Apache License 2.0** | See [LICENSE](LICENSE). Permissive open source for researchers and developers. |
| **`BigBend-FinSeg` Model Weights** (`.pt` releases) | **GNU AGPL-3.0** | See [LICENSE-MODELS-AGPL3](LICENSE-MODELS-AGPL3). Required because base weights are fine-tuned from Ultralytics `YOLOv11n-seg` (AGPL-3.0). |
| **Open Dorsal-Fin Mask Dataset** (when published) | **CC-BY-SA 4.0** | See [LICENSE-DATASET-CC-BY-SA-4.0](LICENSE-DATASET-CC-BY-SA-4.0). Derived strictly from open CC0 / CC-BY / CC-BY-SA iNaturalist & GBIF observations (excludes private contributor photos). |

---

## Independent Project & Trademark Notice

The Big Bend Dolphin Project is an independent, self-funded citizen-science effort founded by Kevin Tomlinson and powered by [VCodeworks](https://vcodeworks.dev). It is not affiliated with, endorsed by, or sponsored by NOAA, FWC, the Wild Dolphin Project, Earth Species Project, Cedar Key Dolphin Project, or Sarasota Dolphin Research Program.

*NVIDIA, the NVIDIA logo, and NVIDIA Inception are trademarks and/or registered trademarks of NVIDIA Corporation in the U.S. and other countries.*
