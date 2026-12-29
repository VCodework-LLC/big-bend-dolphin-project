"""
Big Bend Dolphin Project — Open `.finprint.json` v1 Passport,
XMP-Embedded Watermarked Photo Exporter, and Photo-Free Verifier.

Schema: `bigbend-finprint/v1`
- Layer 1 (Permanent, Model-Agnostic Geometric DNA, ~2 KB):
    128-pt normalized leading & trailing contours, canonical landmarks
    (tip, base_front, base_back), CurvRank multi-scale curvature vector,
    notch summary, Urian D1-D3 distinctiveness, side (L/R), aspect ratio.
    Can even re-render the fin silhouette without the original photograph!
- Layer 2 (Model-Versioned Stage 3 Neural Biometric Vector, ~4.3 KB fp16):
    2,152-dim unit-normalized float16 (base64) embedding from Stage 3
    3-View Fused (0.52 Tight + 0.36 Canonical + 0.12 Silhouette), enabling
    <1 ms cosine similarity matching across catalogs without sharing raw photos.

Embedding & Watermarking:
- Embeds zlib+base64 payload inside standard JPEG APP1 XMP packet
  (`xmlns:bbfp="http://dolphins.tomlinson.cx/ns/finprint/1.0/"`) so standard
  EXIF/XMP tools preserve it and our reader extracts it losslessly.
- Stamps a clean, subtle corner watermark badge ("FINPRINT EMBEDDED · BIG BEND
  DOLPHIN PROJECT · dolphins.tomlinson.cx") with fin ID & short hash so any
  human viewer immediately knows the photo carries an embedded FinPrint.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import struct
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FINPRINT_SCHEMA = "bigbend-finprint/v1"
FINSEG_VERSION = "bigbend-finseg-v2-1076fins"
EMBEDDER_VERSION = "bigbend-stage3-3view-miewidv3"
XMP_HEADER = b"http://ns.adobe.com/xap/1.0/\x00"
XMP_NS = "http://dolphins.tomlinson.cx/ns/finprint/1.0/"


def _round_pts(pts, digits: int = 4, max_pts: int = 128):
    if not pts:
        return []
    arr = np.asarray(pts, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 2 or len(arr) < 2:
        return []
    if len(arr) > max_pts:
        idx = np.linspace(0, len(arr) - 1, max_pts).astype(int)
        arr = arr[idx]
    return [[round(float(x), digits), round(float(y), digits)] for x, y in arr[:, :2]]


def _normalize_contour_points(pts, landmarks: Optional[dict]) -> list:
    """Normalizes pixel contour into canonical landmark frame (base_back->tip unit axis)."""
    if not pts or not landmarks:
        return _round_pts(pts, 4, 128)
    try:
        arr = np.asarray(pts, dtype=np.float32)[:, :2]
        tip = np.asarray(landmarks.get("tip"), dtype=np.float32)
        bf = np.asarray(landmarks.get("base_front"), dtype=np.float32)
        bb = np.asarray(landmarks.get("base_back"), dtype=np.float32)
        mid = 0.5 * (bf + bb)
        v = tip - mid
        scale = float(np.linalg.norm(v))
        if scale < 1e-3:
            return _round_pts(arr, 4, 128)
        # Rotate so base_mid -> tip points up (+y) and normalize scale=1
        ang = np.arctan2(v[1], v[0])
        rot = -ang - np.pi / 2.0
        c, s = np.cos(rot), np.sin(rot)
        R = np.array([[c, -s], [s, c]], dtype=np.float32)
        norm = ((arr - mid) @ R.T) / scale
        return _round_pts(norm, 4, 128)
    except Exception:
        return _round_pts(pts, 4, 128)


def encode_fp16_b64(vec: Optional[np.ndarray]) -> Optional[str]:
    if vec is None:
        return None
    v = np.asarray(vec, dtype=np.float32).ravel()
    n = float(np.linalg.norm(v))
    if n > 1e-8:
        v = v / n
    raw = v.astype(np.float16).tobytes()
    return base64.b64encode(raw).decode("ascii")


def decode_fp16_b64(b64_str: Optional[str]) -> Optional[np.ndarray]:
    if not b64_str:
        return None
    raw = base64.b64decode(b64_str.encode("ascii"))
    v = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-8 else v


def build_finprint_dict(
    det_row: Dict[str, Any],
    asset_row: Optional[Dict[str, Any]] = None,
    individual_name: Optional[str] = None,
    include_gps: bool = True,
) -> Dict[str, Any]:
    """Builds a portable, self-contained `bigbend-finprint/v1` JSON dictionary."""
    det_id = int(det_row["id"])
    trace = {}
    if det_row.get("trace_json"):
        try:
            trace = json.loads(det_row["trace_json"]) if isinstance(det_row["trace_json"], str) else det_row["trace_json"]
        except Exception:
            trace = {}

    emb_vec = None
    if det_row.get("embedding"):
        try:
            emb_vec = np.frombuffer(det_row["embedding"], dtype=np.float32).copy()
        except Exception:
            emb_vec = None

    curv_vec = None
    if det_row.get("curv_vec"):
        try:
            curv_vec = np.frombuffer(det_row["curv_vec"], dtype=np.float32).copy()
        except Exception:
            curv_vec = None

    landmarks = trace.get("landmarks") or {}
    trailing_px = trace.get("trailing_edge") or trace.get("trailing_pts") or []
    leading_px = trace.get("leading_edge") or trace.get("leading_pts") or []
    poly_px = trace.get("polygon") or trace.get("contour") or []

    trailing_norm = _normalize_contour_points(trailing_px, landmarks)
    leading_norm = _normalize_contour_points(leading_px, landmarks)
    poly_norm = _normalize_contour_points(poly_px, landmarks)

    # Deterministic short biometric ID (12-char SHA-256 of canonical geometry + vector)
    h = hashlib.sha256()
    if emb_vec is not None:
        h.update(emb_vec.astype(np.float16).tobytes())
    h.update(json.dumps(trailing_norm, separators=(",", ":")).encode("utf-8"))
    fp_hash = h.hexdigest()[:12].upper()

    meta: Dict[str, Any] = {
        "fin_id": f"BBDP-FIN-{det_id}",
        "fingerprint_id": f"BBFP-{fp_hash}",
        "individual_id": det_row.get("individual_id"),
        "individual_name": individual_name,
        "species": "Tursiops truncatus",
        "project": "Big Bend Dolphin Project",
        "portal": "https://dolphins.tomlinson.cx",
        "powered_by": "VCodeworks (https://vcodeworks.dev)",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if asset_row:
        meta["trip_date"] = asset_row.get("trip_date")
        meta["taken_at"] = asset_row.get("taken_at")
        meta["region"] = asset_row.get("region")
        if include_gps and asset_row.get("lat") is not None and asset_row.get("lon") is not None:
            meta["gps"] = {
                "lat": round(float(asset_row["lat"]), 5),
                "lon": round(float(asset_row["lon"]), 5),
            }

    payload: Dict[str, Any] = {
        "schema": FINPRINT_SCHEMA,
        "metadata": meta,
        "quality": {
            "side": trace.get("side") or trace.get("facing") or "unknown",
            "urian_distinctiveness": trace.get("distinctiveness") or trace.get("urian_d") or "unknown",
            "distinctiveness_score": trace.get("distinctiveness_score"),
            "notch_count": trace.get("notch_count"),
            "sharpness": round(float(det_row["sharpness"]), 2) if det_row.get("sharpness") is not None else None,
            "vision_score": det_row.get("vision_score"),
            "crop_size": [det_row.get("crop_w"), det_row.get("crop_h")],
            "finseg_version": FINSEG_VERSION,
        },
        "geometry": {
            "version": "v1-landmark-normalized",
            "note": "Permanent model-agnostic contour normalized by (base_mid -> tip); renders silhouette without source image.",
            "trailing_edge_norm": trailing_norm,
            "leading_edge_norm": leading_norm,
            "silhouette_norm": poly_norm,
            "curvrank_fp16_b64": encode_fp16_b64(curv_vec),
            "curvrank_dim": int(curv_vec.size) if curv_vec is not None else 0,
        },
        "embedding": {
            "version": EMBEDDER_VERSION,
            "dim": int(emb_vec.size) if emb_vec is not None else 0,
            "dtype": "float16",
            "l2_normalized": True,
            "weights": {"tight_left": 0.52, "canonical_aligned": 0.36, "pure_silhouette": 0.12},
            "vector_fp16_b64": encode_fp16_b64(emb_vec),
        },
    }
    return payload


def compare_finprints(fp_a: Dict[str, Any], fp_b: Dict[str, Any]) -> Dict[str, Any]:
    """Photo-free matching between two `.finprint.json` payloads (<1 ms)."""
    va = decode_fp16_b64((fp_a.get("embedding") or {}).get("vector_fp16_b64"))
    vb = decode_fp16_b64((fp_b.get("embedding") or {}).get("vector_fp16_b64"))
    ca = decode_fp16_b64((fp_a.get("geometry") or {}).get("curvrank_fp16_b64"))
    cb = decode_fp16_b64((fp_b.get("geometry") or {}).get("curvrank_fp16_b64"))

    emb_sim = float(np.dot(va, vb)) if (va is not None and vb is not None and va.shape == vb.shape) else None
    curv_sim = float(np.dot(ca, cb)) if (ca is not None and cb is not None and ca.shape == cb.shape) else None

    if emb_sim is not None and curv_sim is not None:
        hybrid = 0.88 * emb_sim + 0.12 * curv_sim
    elif emb_sim is not None:
        hybrid = emb_sim
    else:
        hybrid = curv_sim

    return {
        "hybrid_score": round(float(hybrid), 4) if hybrid is not None else None,
        "stage3_embedding_cosine": round(float(emb_sim), 4) if emb_sim is not None else None,
        "curvrank_geometry_cosine": round(float(curv_sim), 4) if curv_sim is not None else None,
        "same_embedder": (fp_a.get("embedding") or {}).get("version") == (fp_b.get("embedding") or {}).get("version"),
    }


def _load_font(size: int) -> ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _load_font_regular(size: int) -> ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def stamp_finprint_watermark(
    pil_img: Image.Image,
    finprint: Dict[str, Any],
    draw_trace: bool = False,
    trace_px: Optional[Dict[str, Any]] = None,
) -> Image.Image:
    """
    Adds a tasteful, subtle translucent badge in the bottom-right corner so any
    viewer immediately sees the image carries an embedded machine-readable FinPrint.
    Preserves full fin clarity by keeping the badge compact along the bottom margin.
    """
    img = pil_img.convert("RGBA")
    w, h = img.size

    # Optional subtle trace overlay if requested
    if draw_trace and trace_px:
        ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        lw = max(2, int(round(min(w, h) * 0.005)))
        lead = trace_px.get("leading_edge") or trace_px.get("leading_pts") or []
        trail = trace_px.get("trailing_edge") or trace_px.get("trailing_pts") or []
        if len(lead) >= 2:
            od.line([(float(x), float(y)) for x, y in lead], fill=(56, 189, 248, 220), width=lw)
        if len(trail) >= 2:
            od.line([(float(x), float(y)) for x, y in trail], fill=(245, 184, 65, 235), width=lw + 1)
        img = Image.alpha_composite(img, ov)

    meta = finprint.get("metadata") or {}
    qual = finprint.get("quality") or {}
    fp_id = meta.get("fingerprint_id") or "BBFP"
    fin_id = meta.get("fin_id") or ""
    indiv = meta.get("individual_name")
    d_tier = qual.get("urian_distinctiveness") or ""
    side = (qual.get("side") or "").upper()[:1]

    title_txt = f"FINPRINT EMBEDDED  •  {fp_id}"
    sub_parts = ["Big Bend Dolphin Project", "dolphins.tomlinson.cx"]
    if indiv:
        sub_parts.insert(0, str(indiv))
    elif fin_id:
        sub_parts.insert(0, fin_id)
    if d_tier and d_tier != "unknown":
        sub_parts.append(f"{side}/{d_tier}" if side else str(d_tier))
    sub_txt = "  |  ".join(sub_parts)

    # Scale typography gracefully for both small crops (~320px) and full photos (2000px+)
    base_dim = max(w, h)
    f1_sz = max(11, min(26, int(base_dim * 0.018)))
    f2_sz = max(9, min(20, int(base_dim * 0.0135)))
    font_bold = _load_font(f1_sz)
    font_reg = _load_font_regular(f2_sz)

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    tb1 = draw.textbbox((0, 0), title_txt, font=font_bold)
    tb2 = draw.textbbox((0, 0), sub_txt, font=font_reg)
    tw = max(tb1[2] - tb1[0], tb2[2] - tb2[0])
    th1 = tb1[3] - tb1[1]
    th2 = tb2[3] - tb2[1]

    pad_x = max(10, int(f1_sz * 0.85))
    pad_y = max(7, int(f1_sz * 0.55))
    icon_w = max(16, int(f1_sz * 1.35))
    gap = max(8, int(f1_sz * 0.55))
    box_w = min(w - 16, pad_x * 2 + icon_w + gap + tw)
    box_h = pad_y * 2 + th1 + th2 + max(4, int(f1_sz * 0.25))

    margin = max(8, int(min(w, h) * 0.02))
    x1 = max(margin, w - box_w - margin)
    y1 = max(margin, h - box_h - margin)
    x2 = x1 + box_w
    y2 = y1 + box_h
    radius = max(6, int(f1_sz * 0.55))

    # Deep coastal navy translucent pill with warm gold border (matches brand #0C2436 / #C59B51)
    draw.rounded_rectangle(
        [x1, y1, x2, y2],
        radius=radius,
        fill=(12, 36, 54, 195),
        outline=(197, 155, 81, 230),
        width=max(1, int(f1_sz * 0.1)),
    )

    # Mini stylized dorsal-fin glyph inside the badge
    ix1 = x1 + pad_x
    iy1 = y1 + pad_y
    ix2 = ix1 + icon_w
    iy2 = y2 - pad_y
    mid_y = (iy1 + iy2) * 0.5
    fin_poly = [
        (ix1 + icon_w * 0.10, iy2 - 2),
        (ix1 + icon_w * 0.45, iy1 + 2),
        (ix1 + icon_w * 0.86, iy1 + (iy2 - iy1) * 0.14),
        (ix1 + icon_w * 0.68, mid_y),
        (ix1 + icon_w * 0.78, mid_y + (iy2 - iy1) * 0.15),
        (ix1 + icon_w * 0.86, iy2 - 2),
    ]
    draw.polygon(fin_poly, fill=(197, 155, 81, 235))
    # Tiny fingerprint arc accent
    draw.arc(
        [ix1, iy1, ix2, iy2],
        start=210,
        end=330,
        fill=(56, 189, 248, 220),
        width=max(1, int(f1_sz * 0.11)),
    )

    tx = ix2 + gap
    ty = y1 + pad_y - tb1[1]
    draw.text((tx, ty), title_txt, font=font_bold, fill=(247, 244, 236, 245))
    draw.text((tx, y1 + pad_y + th1 + max(4, int(f1_sz * 0.25)) - tb2[1]), sub_txt, font=font_reg, fill=(203, 217, 227, 235))

    out = Image.alpha_composite(img, overlay).convert("RGB")
    return out


def _build_xmp_packet(finprint: Dict[str, Any]) -> bytes:
    """Encodes the full FinPrint JSON (zlib + base64) into a standards-compliant XMP packet."""
    raw_json = json.dumps(finprint, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    compressed_b64 = base64.b64encode(zlib.compress(raw_json, level=9)).decode("ascii")
    meta = finprint.get("metadata") or {}
    fp_id = meta.get("fingerprint_id") or ""
    fin_id = meta.get("fin_id") or ""
    emb_ver = (finprint.get("embedding") or {}).get("version") or ""
    xmp = (
        '<?xpacket begin="\xef\xbb\xbf" id="W5M0MpCehiHzreSzNTczkc9d"?>'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        f'<rdf:Description rdf:about="" xmlns:bbfp="{XMP_NS}">'
        f"<bbfp:Schema>{FINPRINT_SCHEMA}</bbfp:Schema>"
        f"<bbfp:FingerprintID>{fp_id}</bbfp:FingerprintID>"
        f"<bbfp:FinID>{fin_id}</bbfp:FinID>"
        f"<bbfp:EmbedderVersion>{emb_ver}</bbfp:EmbedderVersion>"
        f"<bbfp:PayloadZlibB64>{compressed_b64}</bbfp:PayloadZlibB64>"
        "</rdf:Description>"
        "</rdf:RDF>"
        "</x:xmpmeta>"
        '<?xpacket end="w"?>'
    )
    return xmp.encode("utf-8")


def inject_xmp_into_jpeg_bytes(jpeg_bytes: bytes, xmp_packet: bytes) -> bytes:
    """Inserts a standard APP1 XMP segment right after JPEG SOI (`0xFFD8`)."""
    if not jpeg_bytes.startswith(b"\xff\xd8"):
        raise ValueError("Input bytes are not a valid JPEG")
    seg_data = XMP_HEADER + xmp_packet
    if len(seg_data) + 2 > 65535:
        raise ValueError(f"XMP payload too large for single APP1 segment: {len(seg_data)} bytes")
    app1 = b"\xff\xe1" + struct.pack(">H", len(seg_data) + 2) + seg_data
    return jpeg_bytes[:2] + app1 + jpeg_bytes[2:]


def extract_finprint_from_jpeg_bytes(jpeg_bytes: bytes) -> Optional[Dict[str, Any]]:
    """Reads and decodes an embedded `bigbend-finprint/v1` payload from a JPEG's XMP APP1 segment."""
    idx = jpeg_bytes.find(b"<bbfp:PayloadZlibB64>")
    if idx < 0:
        return None
    start = idx + len(b"<bbfp:PayloadZlibB64>")
    end = jpeg_bytes.find(b"</bbfp:PayloadZlibB64>", start)
    if end < 0:
        return None
    b64_payload = jpeg_bytes[start:end].decode("ascii").strip()
    raw_json = zlib.decompress(base64.b64decode(b64_payload))
    return json.loads(raw_json.decode("utf-8"))


def export_embedded_watermarked_jpeg(
    image_path: Path,
    finprint: Dict[str, Any],
    draw_trace: bool = False,
    trace_px: Optional[Dict[str, Any]] = None,
    quality: int = 93,
) -> Tuple[bytes, int]:
    """
    Loads `image_path`, stamps the FinPrint Embedded corner watermark badge,
    injects the full compressed `.finprint.json` into XMP APP1 metadata, and
    returns `(jpeg_bytes, xmp_payload_bytes)`.
    """
    with Image.open(image_path) as im:
        stamped = stamp_finprint_watermark(im, finprint, draw_trace=draw_trace, trace_px=trace_px)
    buf = io.BytesIO()
    stamped.save(buf, format="JPEG", quality=quality, subsampling=0)
    xmp = _build_xmp_packet(finprint)
    embedded = inject_xmp_into_jpeg_bytes(buf.getvalue(), xmp)
    return embedded, len(xmp)
