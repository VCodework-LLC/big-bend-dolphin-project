"""
Big Bend Dolphin Project — Trailing-Edge Geometry & Curvature Fingerprint
Licensed under the Apache License, Version 2.0 (see LICENSE).

Converts a binary dorsal-fin mask (uint8 0/255) into:
  - Normalized fin polygon (for YOLO-seg export / overlay)
  - Leading edge, trailing edge, tip, base_front, base_back, and facing direction
  - 128-dim mirror-, rotation-, scale-, and lighting-invariant multi-scale
    curvature fingerprint along the trailing edge.
"""
from typing import List, Optional, Tuple

import cv2
import numpy as np

N_TRAILING_PTS = 64
CURV_SCALES = (2, 4, 8, 14)


def resample_polyline(pts: np.ndarray, n: int) -> np.ndarray:
    if len(pts) < 2:
        return np.repeat(pts[:1], n, axis=0).astype(np.float32)
    diffs = np.diff(pts, axis=0)
    seglen = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seglen)])
    total = float(cum[-1])
    if total < 1e-6:
        return np.repeat(pts[:1], n, axis=0).astype(np.float32)
    targets = np.linspace(0.0, total, n)
    xs = np.interp(targets, cum, pts[:, 0])
    ys = np.interp(targets, cum, pts[:, 1])
    return np.stack([xs, ys], axis=1).astype(np.float32)


def compute_curvature_fingerprint(trailing: np.ndarray, interior_side: float) -> np.ndarray:
    n = len(trailing)
    chord = float(np.linalg.norm(trailing[-1] - trailing[0]))
    if chord < 1e-6:
        return np.zeros(128, dtype=np.float32)
    pts = (trailing - trailing[0]) / chord

    feats = []
    sample_idx = np.linspace(2, n - 3, 32).round().astype(int)
    for k in CURV_SCALES:
        scale_vals = []
        for idx in sample_idx:
            i0 = max(0, idx - k)
            i1 = min(n - 1, idx + k)
            p0, pm, p1 = pts[i0], pts[idx], pts[i1]
            v1 = pm - p0
            v2 = p1 - pm
            chord_v = p1 - p0
            clen = float(np.linalg.norm(chord_v))
            if clen < 1e-6:
                scale_vals.append(0.0)
                continue
            cross = float(chord_v[0] * (pm[1] - p0[1]) - chord_v[1] * (pm[0] - p0[0]))
            signed_dev = (cross / (clen * clen)) * interior_side
            n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
            if n1 > 1e-6 and n2 > 1e-6:
                c_ang = np.clip(float(np.dot(v1, v2) / (n1 * n2)), -1.0, 1.0)
                s_ang = float((v1[0] * v2[1] - v1[1] * v2[0]) / (n1 * n2)) * interior_side
                ang = float(np.arctan2(s_ang, c_ang))
            else:
                ang = 0.0
            scale_vals.append(0.6 * signed_dev + 0.4 * ang)
        arr = np.array(scale_vals, dtype=np.float32)
        arr = arr - float(np.mean(arr))
        feats.append(arr)

    vec = np.concatenate(feats).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec /= norm
    return vec


def mask_to_trace(
    mask_u8: np.ndarray, conf: float = 0.92, method: str = "bigbend_finseg_v1"
) -> Tuple[Optional[dict], Optional[np.ndarray], Optional[List[List[float]]]]:
    """Extract normalized fin contour, trailing/leading edges, landmarks, and curvature vector."""
    sh, sw = mask_u8.shape[:2]
    cnts, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None, None, None
    cnt_raw = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(cnt_raw) < max(60.0, sh * sw * 0.015):
        return None, None, None

    peri = cv2.arcLength(cnt_raw, True)
    approx = cv2.approxPolyDP(cnt_raw, max(0.8, 0.0022 * peri), True).reshape(-1, 2).astype(np.float32)
    poly_norm = [[round(float(x / sw), 4), round(float(y / sh), 4)] for x, y in approx]

    cnt = cnt_raw.reshape(-1, 2).astype(np.float32)
    pts = np.stack([cnt[:, 0] / float(sw), cnt[:, 1] / float(sh)], axis=1)
    xmin, ymin = float(pts[:, 0].min()), float(pts[:, 1].min())
    xmax, ymax = float(pts[:, 0].max()), float(pts[:, 1].max())
    fw, fh = max(1e-4, xmax - xmin), max(1e-4, ymax - ymin)

    base_band = np.where(pts[:, 1] >= ymax - 0.16 * fh)[0]
    if len(base_band) < 2:
        base_band = np.argsort(pts[:, 1])[-max(4, len(pts) // 6) :]
    left_base_idx = int(base_band[np.argmin(pts[base_band, 0])])
    right_base_idx = int(base_band[np.argmax(pts[base_band, 0])])
    p_left = pts[left_base_idx]
    p_right = pts[right_base_idx]
    base_mid = 0.5 * (p_left + p_right)

    top_band = np.where(pts[:, 1] <= ymin + 0.12 * fh)[0]
    if len(top_band) == 0:
        tip_idx = int(np.argmin(pts[:, 1]))
    else:
        dists = np.linalg.norm(pts[top_band] - base_mid, axis=1) - 1.2 * (pts[top_band, 1] - ymin)
        tip_idx = int(top_band[np.argmax(dists)])
    p_tip = pts[tip_idx]

    m = len(pts)

    def walk_segment(start_i: int, end_i: int, step: int) -> np.ndarray:
        idxs = [start_i]
        cur = start_i
        for _ in range(m):
            if cur == end_i:
                break
            cur = (cur + step) % m
            idxs.append(cur)
        return pts[idxs]

    l_fwd = walk_segment(tip_idx, left_base_idx, +1)
    l_bwd = walk_segment(tip_idx, left_base_idx, -1)
    seg_left = l_fwd if float(l_fwd[:, 1].mean()) < float(l_bwd[:, 1].mean()) else l_bwd

    r_fwd = walk_segment(tip_idx, right_base_idx, +1)
    r_bwd = walk_segment(tip_idx, right_base_idx, -1)
    seg_right = r_fwd if float(r_fwd[:, 1].mean()) < float(r_bwd[:, 1].mean()) else r_bwd

    def concavity(seg: np.ndarray, ref_center: np.ndarray) -> float:
        a, b = seg[0], seg[-1]
        ab = b - a
        alen = float(np.linalg.norm(ab))
        if alen < 1e-5:
            return 0.0
        nvec = np.array([-ab[1], ab[0]]) / alen
        if np.dot(nvec, ref_center - a) < 0:
            nvec = -nvec
        return float(np.mean(np.dot(seg - a, nvec) / alen))

    conc_left = concavity(seg_left, base_mid)
    conc_right = concavity(seg_right, base_mid)
    tip_lean = float((p_tip[0] - base_mid[0]) / fw)

    if (conc_right - conc_left) * 2.0 + tip_lean * 1.4 >= 0:
        facing = "left"
        trailing_raw, leading_raw = seg_right, seg_left
        base_front, base_back = p_left, p_right
    else:
        facing = "right"
        trailing_raw, leading_raw = seg_left, seg_right
        base_front, base_back = p_right, p_left

    trailing_64 = resample_polyline(trailing_raw, N_TRAILING_PTS)
    leading_32 = resample_polyline(leading_raw, 32)
    contour_72 = resample_polyline(np.vstack([pts, pts[:1]]), 72)

    chord_tb = trailing_64[-1] - trailing_64[0]
    mid_to_center = base_mid - trailing_64[0]
    interior_side = 1.0 if float(chord_tb[0] * mid_to_center[1] - chord_tb[1] * mid_to_center[0]) >= 0 else -1.0
    curv_vec = compute_curvature_fingerprint(trailing_64, interior_side)

    trace_dict = {
        "facing": facing,
        "confidence": round(conf, 3),
        "method": method,
        "tip": [round(float(p_tip[0]), 4), round(float(p_tip[1]), 4)],
        "base_front": [round(float(base_front[0]), 4), round(float(base_front[1]), 4)],
        "base_back": [round(float(base_back[0]), 4), round(float(base_back[1]), 4)],
        "trailing_edge": [[round(float(x), 4), round(float(y), 4)] for x, y in trailing_64],
        "leading_edge": [[round(float(x), 4), round(float(y), 4)] for x, y in leading_32],
        "contour": [[round(float(x), 4), round(float(y), 4)] for x, y in contour_72],
    }
    return trace_dict, curv_vec, poly_norm
