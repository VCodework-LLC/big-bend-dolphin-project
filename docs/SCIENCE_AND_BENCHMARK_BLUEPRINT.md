# Big Bend Dolphin Project — Scientific & Model Blueprint

> **Purpose:** Ensure our open-source Python/PyTorch dorsal-fin pipeline incorporates peer-reviewed cetacean Photo-ID methodology, avoids known data-bias pitfalls, fills the gap left by legacy R/MXNet tools, and publishes reproducible head-to-head benchmarks.

---

## 1. Foundational Science & Existing Ecosystem

| System / Study | Core Scientific Technique | Strengths | Gap Addressed by Big Bend Dolphin Project |
| :--- | :--- | :--- | :--- |
| **Urian et al. (2015)** (*Marine Mammal Science*) | Standardized two-axis grading: independent **Photographic Quality (`Q1–Q3`)** + **Fin Distinctiveness (`D1–D3`)**, strict handling of mark evolution & temporary marks | Gold-standard protocol accepted by NOAA, Sarasota Dolphin Research Program, and capture-recapture population models | A human protocol rather than an AI model — we integrate `PQ` + `D1–D3` stratification directly into our dataset and benchmarks |
| **finFindR** (Thompson et al., `haimeh/finFindR`) | Neural trailing-edge isolator + **16-point local RGB patch ring** sampled along the trailing edge -> **triplet-loss CNN** (`88%` Top-1, `94%` Top-10, `97%` Top-50) | Captures *both* trailing-edge notch geometry *and* edge scars/pigmentation while ignoring ocean background | Built on **R + C++ + retired Apache MXNet** (last updated July 2023) |
| **CurvRank v2** (Weideman et al., 2020 — *Flukebook / Wildbook*) | **Multi-scale integral curvature** (sliding disks of increasing radii along the trailing edge) -> local curvature extrema descriptors -> **LNBNN** | Invariant to lighting, glare, left/right flip, and scale; robust to partial edge noise & new notches | Embedded inside large Wildbook/WBIA infrastructure; no lightweight standalone PyTorch dorsal-fin pixel segmenter |
| **MiewID** (Conservation X Labs, `miewid-msv3`) | Deep `EfficientNetV2` + `GeM` pooling + ArcFace/sub-center metric learning (`2,152`-dim embeddings) | Strong open PyTorch visual re-ID model | Does **not** segment or trace the dorsal fin itself; sensitive to messy water glare without a clean fin mask |
| **Happywhale** (Cheeseman et al.) | Tight detection + **ArcFace** metric learning + **mirror-invariant** test-time augmentation + **multi-prototype** matching per individual | Scales cleanly across multi-year sightings | Commercial/hosted platform rather than a downloadable local fin-segmentation & tracing toolbox |

---

## 2. Target Architecture

```mermaid
flowchart LR
    A["Opportunistic Photo"] --> B["BigBend-FinSeg\n(YOLOv11n-seg)\nHuman-Verified Fin Masks"]
    B --> C["Exact Fin Mask +\nTrailing / Leading Edge\n+ Tip / Base Landmarks"]
    C --> D["1. Urian Quality Gate\nPQ (Q1-Q3) + Angle + Exposure\nDistinctiveness (D1-D3)"]
    C --> E["2. CurvRank v2 Engine\nMulti-Scale Integral Curvature\n+ Local Keypoint LNBNN"]
    C --> F["3. finFindR-Style Strip\nPyTorch 16-pt Edge Ring\nTriplet / ArcFace Encoder"]
    C --> G["4. Masked MiewID v3\nMirror-Invariant\nAppearance Embedding"]
    C --> H["5. Permanent Geometry\nAspect Ratio, Falcation,\nTip Curvature"]
    E --> I["Calibrated Hybrid Ranker\n+ Auto-Aligned Superimpose\n+ Human Verification"]
    F --> I
    G --> I
    H --> I
```

---

## 3. Roadmap & Scientific Checklist

### Phase 1 — Research-Grade Segmentation & Tracing
- [x] **Interactive Apple Pencil + SAM 2.1 Tiny Masking Studio:** Enforce one consistent anatomical baseline (connecting anterior and posterior base bends, stopping cleanly at any waterline).
- [x] **`BigBend-FinSeg v1` (`YOLOv11n-seg`, 178 gold masks, 512 px):** Achieved **92.1% Mask mAP50, 66.1% Mask mAP50-95** on the 320-image benchmark split (**91.8% / 67.0%** on v1 val) at **9.3 ms/image** — published on GitHub Releases (`v0.1.0-finseg-v1`).
- [x] **`BigBend-FinSeg v2` (`YOLOv11n-seg`, 1,076 gold masks, 640 px):** Achieved **92.9% Mask Precision, 97.4% Recall, 97.0% Mask mAP50, 78.5% Mask mAP50-95 (+12.5 pts over v1)** at **10.8 ms/image** on the leak-free photo-grouped 320-image held-out validation set — published on GitHub Releases (`v0.2.0-finseg-v2`).
- [ ] **Mask-Guided Background Removal for MiewID:** Feed soft-feathered segmented fins into `MiewID` so water glare and waves stop biasing similarity scores.

### Phase 2 — Peer-Reviewed Matching Upgrades
- [ ] **Multi-Scale Integral Curvature + Local Keypoints (`CurvRank v2`):** Local extrema keypoints + LNBNN partial-edge matching to handle **mark evolution** when a dolphin acquires a new notch years later.
- [ ] **PyTorch Trailing-Edge Patch-Strip Encoder (`finFindR`-Inspired):** Multi-channel trailing-edge strip + ArcFace / Triplet-Loss encoder trained strictly with identity-disjoint train/val/test splits.
- [ ] **Permanent Fin-Shape Geometry Vector:** Rotation- and scale-invariant aspect ratio, falcation sweep, and tip curvature for lightly marked `D2` fins.
- [ ] **Urian et al. (2015) `Q1–Q3` / `D1–D3` Stratification & Multi-Prototype Matching:** Match queries against all historical verified sightings of a named individual.
- [x] **Separate Contributor Validation Buckets:** Keep citizen-science uploads and grades isolated in staging buckets until human-validated.

---

## 4. Known Pitfalls Explicitly Avoided

- **No reliance on superficial tooth rakes or temporary skin lesions** for multi-year matching (they heal and repigment over weeks to months).
- **No boat-side fin-to-tail body-length ratios** (invalid under surfacing arch and perspective distortion).
- **No raw skin-color matching** (shifts heavily with lighting, glare, and water clarity).
- **Strict identity-disjoint benchmark splits** (zero photos of the same dolphin in both training and evaluation splits).

---

## 5. Reproducible Head-to-Head Benchmark Plan

1. **Segmentation Accuracy (IoU, Boundary F1, Mask mAP50 / mAP50-95, ms/fin):**
   - Classical GrabCut vs. SAM 2.1 Zero-Shot vs. `BigBend-FinSeg v1` vs. `BigBend-FinSeg v2`.
2. **Individual Re-Identification (Top-1, Top-5, Top-10, Top-50 Accuracy & mAP, stratified by `D1` vs `D2`):**
   - Raw `MiewID v3` (unmasked) vs. Legacy `finFindR` Docker vs. Pure CurvRank-style Integral Curvature + LNBNN vs. **Big Bend Full Hybrid**.
