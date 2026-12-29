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
| **`BigBend-FinSeg v2`** | **1,076** human-verified masks (`1,828` train / `320` val, `640 px`) | **92.9%** *(+8.1 pts)* | **97.4%** *(+5.9 pts)* | **97.0%** *(+5.0 pts)* | **78.5%** *(+12.5 pts)* | **1.80 ms** (TRT FP16) / 10.8 ms (CPU) | **[Download `v0.2.0-finseg-v2` (`.pt` + `.onnx`)](https://github.com/VCodework-LLC/big-bend-dolphin-project/releases/tag/v0.2.0-finseg-v2)** |
| **Stage 3 · 3-View Matcher** | Tight + Canonical + Silhouette fusion + Urian PQ gate | `100.0%` zero-shot BND det. | **97.6% Top-1** | **93.5% mAP** | **91.1% Opp-Side Top-1** | **8.81 ms / fin** (TRT FP16 · 113.5 fins/s) | **Live** *(144× faster than `finFindR`)* |
| **`BigBend-FinReID v1` Head** | Sub-Center ArcFace + SupCon trained on `2,250` Happywhale fins | Zero NDD20 leak | **97.6% Top-1** | **96.0% mAP** *(w/ k-Recip)* | **97.9% Opp-Side Top-5** | **<0.2 ms** head overhead | **Trained** *(+28.9 pts mAP vs `finFindR`)* |

### 2. Zero-Shot Multi-Model Head-to-Head Benchmark (NDD20 Wild Dolphins)

Strict textbook leave-one-out IR retrieval evaluated **zero-shot** on unseen North Sea wild bottlenose dolphins (*Tursiops truncatus*, `N=303` fins, `26` multi-sighting individuals, `297` queries; query strictly excluded from positives and full distractor gallery retained for cross-side checks) from **NDD20** (Newcastle University, CC-BY-NC-SA 4.0 — non-commercial evaluation only; zero NDD20 images used in training):

- **Zero-shot `BigBend-FinSeg v2` detection rate:** **100.0% (`303/303`)** on unseen *Tursiops truncatus* · **98.4% (`119/121`)** on unseen *Lagenorhynchus albirostris* (white-beaked dolphin).

| Pipeline | Top-1 | Top-5 | mAP | Same-Side Top-1 | Opposite-Side (L↔R) Top-1 | Opposite-Side Top-5 | Speed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CurvRank v2** Standalone *(Integral Curvature + LNBNN)* | 31.3% | 59.9% | 15.0% | 32.0% | 0.0% | 0.0% | ~4 ms / fin |
| `BigBend-FinSeg v2` + **BioCLIP v1** *(ViT-B/16, 3-View)* | 47.5% | 74.8% | 18.9% | 45.0% | 7.9% | 26.4% | GPU |
| `BigBend-FinSeg v2` + **BioCLIP-2** *(ViT-L/14, 3-View · +11.4 pts vs whole)* | 55.2% | 80.5% | 23.0% | 53.6% | 12.5% | 37.1% | GPU |
| `BigBend-FinSeg v2` + **DINOv2-Large** *(ViT-L/14, 3-View · +18.5 pts vs whole)* | 59.9% | 82.8% | 24.8% | 58.4% | 13.2% | 39.3% | GPU |
| `BigBend-FinSeg v2` + **MegaDescriptor-L-384** *(3-View · +19.1 pts vs whole)* | 84.8% | 95.0% | 51.3% | 82.8% | 40.4% | 63.2% | GPU |
| Legacy **`finFindR v1.8.3`** *(Official R / MXNet Docker)* | 86.9% | 92.3% | 67.1% | 84.9% | 73.6% | 80.7% | 1,270 ms / fin |
| `BigBend-FinSeg v2` **Pure Silhouette Only** *(Zero Photo/Lighting)* | 88.5% | 95.3% | 66.3% | 83.5% | 75.4% | 86.4% | ~4 ms / fin |
| Whole-Dolphin `MiewID v3` *(Baseline — No FinSeg)* | 95.6% | 98.3% | 78.4% | 93.5% | 81.8% | 91.8% | ~6 ms / fin |
| **Big Bend Stage 3 · 3-View Fused** *(Zero-Shot MiewID v3)* | **97.6%** | 98.0% | **93.5%** *(+26.4 vs finFindR)* | **97.9%** | 91.1% | 96.8% | **8.81 ms / fin** *(TRT FP16)* |
| **`BigBend-FinReID v1` · Trained Dolphin Head** *(Happywhale-trained, Drop-In)* | 97.3% | **98.7%** | **94.8%** *(+27.7 vs finFindR)* | **97.9%** | 90.4% | 97.1% | **8.9 ms / fin** *(TRT FP16)* |
| **`BigBend-FinReID v1` + k-Reciprocal Re-Ranking** *(Catalog Mode)* | **97.6%** | **98.7%** | **96.0%** *(+28.9 vs finFindR)* | 97.2% | **91.8%** | **97.9%** | **8.9 ms / fin** *(TRT FP16)* |

### 3. Second Blind Dataset Validation (Held-Out Happywhale Bottlenose Dolphins) & NVIDIA TensorRT 11.5 FP16

- **Held-Out Happywhale Bottlenose Split (`456` unseen fins, `60` identity-disjoint individuals):**
  - `BigBend-FinSeg v2` + `MegaDescriptor-L-384` (3-View): `48.0%` Top-1 · `71.7%` Top-5 · `26.9%` mAP
  - **Big Bend Stage 3 (3-View MiewID):** **`92.1%` Top-1** · **`95.2%` Top-5** · **`80.0%` mAP** · **`86.0%` Opposite-Side Top-1**
  - **`BigBend-FinReID v1` (Drop-In):** `90.3%` Top-1 · **`95.2%` Top-5** · **`80.2%` mAP** (`81.5%` mAP w/ Dual + k-Reciprocal)
- **NVIDIA GeForce RTX 4080 Super — TensorRT 11.5 FP16 Acceleration (Zero Accuracy Loss):**
  - **`BigBend-FinSeg v2` (`640×640`):** `13.99 ms` PyTorch CPU → **`1.80 ms` TensorRT FP16 E2E** (`1.03 ms` GPU-only = ~970 FPS; cosine parity **`1.000000`** det / **`0.999999`** mask proto).
  - **`MiewID v3` (Full Stage 3 3-View `batch=3`):** `190.3 ms` PyTorch CPU → **`7.02 ms` TensorRT FP16 E2E** (`6.63 ms` GPU-only; cosine parity **`0.999999`**).
  - **Full End-to-End Stage 3 Pipeline:** **`8.81 ms / fin` (`113.5 fins/sec`)** — **23.2× faster** than CPU and **144× faster** than legacy `finFindR v1.8.3`.
- **Portable `.finprint.json` v1 Biometric Passport:** Exports both a ~9 KB photo-free biometric JSON (permanent landmark-normalized contour + CurvRank DNA + float16 Stage 3 vector) and an XMP-embedded, corner-watermarked JPEG that extracts and matches in `<1 ms` with `1.0000` round-trip fidelity.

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
