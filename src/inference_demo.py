#!/usr/bin/env python3
"""
Big Bend Dolphin Project — BigBend-FinSeg Standalone Inference Demo
Licensed under the Apache License, Version 2.0 (see LICENSE).

Example:
  python src/inference_demo.py \
    --weights bigbend_finseg_v1_178fins.pt \
    --image dolphin_fin.jpg \
    --out traced_fin.jpg \
    --json trace.json
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from curvature import mask_to_trace


def segment_and_trace(weights_path: str, image_path: str, imgsz: int = 640, conf: float = 0.25):
    bgr = cv2.imread(str(image_path))
    if bgr is None or bgr.size == 0:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    h, w = bgr.shape[:2]

    model = YOLO(str(weights_path))
    res = model.predict(bgr, imgsz=imgsz, conf=conf, verbose=False)
    if not res or res[0].masks is None or len(res[0].masks.data) == 0:
        return bgr, None, None, None

    confs = res[0].boxes.conf.cpu().numpy() if res[0].boxes is not None else np.ones(len(res[0].masks.data))
    best_i = int(np.argmax(confs))
    best_conf = float(confs[best_i])

    m_raw = res[0].masks.data[best_i].cpu().numpy()
    mask_u8 = (m_raw > 0.5).astype(np.uint8) * 255
    if mask_u8.shape[:2] != (h, w):
        mask_u8 = cv2.resize(mask_u8, (w, h), interpolation=cv2.INTER_NEAREST)

    num_lbl, lbls, st, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if num_lbl > 2:
        largest = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        mask_u8 = np.where(lbls == largest, 255, 0).astype(np.uint8)

    trace_dict, curv_vec, poly = mask_to_trace(mask_u8, conf=best_conf, method="bigbend_finseg_v2")
    return bgr, mask_u8, trace_dict, curv_vec


def render_overlay(bgr: np.ndarray, mask_u8: np.ndarray, trace_dict: dict) -> np.ndarray:
    vis = bgr.copy()
    h, w = vis.shape[:2]

    # Translucent emerald fin mask
    overlay = vis.copy()
    overlay[mask_u8 > 0] = (153, 211, 52)  # BGR green
    vis = cv2.addWeighted(overlay, 0.28, vis, 0.72, 0)

    # Leading edge (cyan)
    lead = np.array([[int(p[0] * w), int(p[1] * h)] for p in trace_dict["leading_edge"]], dtype=np.int32)
    cv2.polylines(vis, [lead], False, (248, 189, 56), 2, cv2.LINE_AA)

    # Trailing edge (gold — primary Photo-ID fingerprint)
    trail = np.array([[int(p[0] * w), int(p[1] * h)] for p in trace_dict["trailing_edge"]], dtype=np.int32)
    cv2.polylines(vis, [trail], False, (65, 184, 245), 3, cv2.LINE_AA)

    # Fin tip (red) & posterior base (green)
    tip = (int(trace_dict["tip"][0] * w), int(trace_dict["tip"][1] * h))
    bb = (int(trace_dict["base_back"][0] * w), int(trace_dict["base_back"][1] * h))
    cv2.circle(vis, tip, 5, (113, 113, 248), -1, cv2.LINE_AA)
    cv2.circle(vis, bb, 5, (153, 211, 52), -1, cv2.LINE_AA)
    return vis


def main():
    ap = argparse.ArgumentParser(description="Segment & trace a dolphin dorsal fin with BigBend-FinSeg.")
    ap.add_argument("--weights", required=True, help="Path to bigbend_finseg_*.pt weights")
    ap.add_argument("--image", required=True, help="Input dolphin dorsal-fin photo")
    ap.add_argument("--out", default="traced_fin.jpg", help="Output overlay image path")
    ap.add_argument("--json", default="", help="Optional path to save trace JSON + 128-dim curvature vector")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    bgr, mask_u8, trace_dict, curv_vec = segment_and_trace(args.weights, args.image, imgsz=args.imgsz, conf=args.conf)
    if trace_dict is None or mask_u8 is None:
        print("No dorsal fin detected above confidence threshold.")
        return

    vis = render_overlay(bgr, mask_u8, trace_dict)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.out, vis)
    print(f"Saved traced overlay -> {args.out} (facing={trace_dict['facing']}, conf={trace_dict['confidence']})")

    if args.json:
        payload = {**trace_dict, "curvature_128": [round(float(x), 5) for x in curv_vec.tolist()]}
        Path(args.json).write_text(json.dumps(payload, indent=2))
        print(f"Saved trace & curvature fingerprint -> {args.json}")


if __name__ == "__main__":
    main()
