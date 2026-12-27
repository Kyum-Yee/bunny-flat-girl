#!/usr/bin/env python3
"""Diagnostic QA tool for 작품_bunny-flat-girl:
1. Exact triangle-mesh affine rasterizer from model/model.json + model/atlas.webp
   with WebGL-matching stencil clipping (nclip, clipL/R, mclip) and premultiplied alpha blending.
2. Generates:
   - out/qa/toggle_parts.png      : All permanent layers solo-overlaid on 35% 원본.png
   - out/qa/toggle_off_grid.png   : 18 key body/hair parts individually toggled OFF
   - out/qa/expr_zoom_16.png      : 4x4 face close-up grid of 10 emotions + 6 helpers
   - out/qa/toggle_report.json    : raster_check, layers, overlaps (>=1500px), expressions
"""
from __future__ import annotations

import base64
import json
import math
import pathlib
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

WORK = pathlib.Path(__file__).resolve().parent.parent
MODEL_PATH = WORK / "model" / "model.json"
ATLAS_PATH = WORK / "model" / "atlas.webp"
BG_PATH = WORK / "model" / "bg.webp"
REST_PATH = WORK / "parts" / "rest.png"
ORIG_PATH = WORK / "원본.png"
QA_DIR = WORK / "out" / "qa"

EYE_KINDS = {"eye", "clip", "iris", "hl", "lash", "lid"}
MOUTH_KINDS = {"mouth", "mclip", "teeth", "tongue"}
STENCIL_KINDS = {"clip", "mclip", "nclip"}

# Match viewer.html STENCIL / CLIPPED IDs
def stencil_id(kind: str, side: str) -> int:
    if kind == "clip":
        return 1 if side == "L" else 2
    if kind == "mclip":
        return 3
    if kind == "nclip":
        return 4
    return 0


def clipped_by(kind: str, side: str) -> int:
    if kind in ("iris", "hl"):
        return 1 if side == "L" else 2
    if kind in ("teeth", "tongue"):
        return 3
    if kind == "neck_shade":
        return 4
    return 0


STATES_16 = [
    "calm", "smile", "laugh", "wow", "love",
    "wink", "proud", "shy", "pout", "sad",
    "_shut", "_half", "_a", "_i", "_u", "_o",
]

TOGGLE_OFF_PARTS = [
    "jacket_back_l", "jacket_back_r",
    "leg_l", "leg_r",
    "lower", "inner",
    "jacket_l", "jacket_r",
    "hand_l", "hand_r",
    "arm_l", "arm_r",
    "hair_inner", "hair_back_r",
    "hair_side_l", "hair_side_r",
    "bang_c", "hair_top",
]

EXPR_PARTS_ORDER = [
    "browL", "browR",
    "lashL", "lashR",
    "lidL", "lidR",
    "eyeL", "eyeR",
    "irisL", "irisR",
    "hlL", "hlR",
    "mouth", "teeth", "tongue",
    "skinfx", "cheek",
]


@dataclass
class RasterLayer:
    meta: dict
    x0: int
    y0: int
    x1: int
    y1: int
    # Premultiplied RGBA float32 in [0, 1] over tight crop [y0:y1, x0:x1]
    rgba_pm: np.ndarray
    # Straight RGB uint8 and alpha uint8 over tight crop
    rgb_u8: np.ndarray
    alpha_u8: np.ndarray


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Menlo.ttc",
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    ]
    for p in candidates:
        if pathlib.Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def rasterize_layer(layer: dict, atlas_pm: np.ndarray, W: int, H: int, aw: int, ah: int) -> RasterLayer:
    """Rasterize one model.json layer onto its tight canvas bounding box."""
    n = int(layer["n"])
    v = np.frombuffer(base64.b64decode(layer["v"]), dtype=np.float32).reshape(n, 7)
    idx = np.frombuffer(base64.b64decode(layer["i"]), dtype=np.uint16).reshape(-1, 3)

    xy = v[:, :2]
    uv = v[:, 2:4] * np.array([aw, ah], dtype=np.float32)

    x0 = max(0, int(math.floor(float(xy[:, 0].min()))) - 1)
    y0 = max(0, int(math.floor(float(xy[:, 1].min()))) - 1)
    x1 = min(W, int(math.ceil(float(xy[:, 0].max()))) + 1)
    y1 = min(H, int(math.ceil(float(xy[:, 1].max()))) + 1)
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)

    # Fit exact affine mapping from local canvas pixel center (lx + x0 + 0.5, ly + y0 + 0.5)
    # to atlas texel coordinate (u*aw - 0.5, v*ah - 0.5), matching WebGL linear sampling.
    A = np.column_stack([xy[:, 0] - x0 - 0.5, xy[:, 1] - y0 - 0.5, np.ones(n, dtype=np.float32)])
    uv_tex = uv - 0.5
    coef, _, _, _ = np.linalg.lstsq(A, uv_tex, rcond=None)
    # coef has shape (3, 2): [u_tex, v_tex] = [lx, ly, 1] @ coef
    M_inv = coef.T.astype(np.float32)  # shape (2, 3), maps dst(lx, ly) -> src(u_tex, v_tex)

    warped = cv2.warpAffine(
        atlas_pm,
        M_inv,
        (bw, bh),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0.0, 0.0, 0.0, 0.0),
    )

    # Exact triangle coverage mask using subpixel shift=4 (1/16 px)
    tri_mask = np.zeros((bh, bw), dtype=np.uint8)
    tris_local = xy[idx] - np.array([x0 + 0.5, y0 + 0.5], dtype=np.float32)
    tris_fixed = np.rint(tris_local * 16.0).astype(np.int32)
    cv2.fillPoly(tri_mask, list(tris_fixed), 255, lineType=cv2.LINE_8, shift=4)

    m = (tri_mask > 0).astype(np.float32)[..., None]
    rgba_pm = np.clip(warped * m, 0.0, 1.0)
    alpha = rgba_pm[..., 3]
    alpha_u8 = np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)

    # Un-premultiply for straight RGB diagnostics
    rgb_straight = np.zeros((bh, bw, 3), dtype=np.float32)
    nz = alpha > 1e-4
    rgb_straight[nz] = np.clip(rgba_pm[nz, :3] / alpha[nz, None], 0.0, 1.0)
    rgb_u8 = np.clip(np.rint(rgb_straight * 255.0), 0, 255).astype(np.uint8)

    return RasterLayer(
        meta=layer,
        x0=x0, y0=y0, x1=x1, y1=y1,
        rgba_pm=rgba_pm,
        rgb_u8=rgb_u8,
        alpha_u8=alpha_u8,
    )


def resolve_state_slots(model: dict, state: str) -> dict[str, str]:
    """Return active key per slot (eyeL, eyeR, browL, browR, mouth, skinfx) for any of the 16 states."""
    emo_map = {e["id"]: e["parts"] for e in model["emotions"]}
    if state in emo_map:
        return dict(emo_map[state])

    have = {(l.get("key"), l["kind"] + l.get("side", "")) for l in model["layers"] if l.get("key")}
    slots = {}
    for s in ("eyeL", "eyeR", "browL", "browR", "mouth"):
        slots[s] = state if (state, s) in have else "calm"
    slots["skinfx"] = state if (state, "skinfx") in have else ""
    return slots


def is_layer_active_for_state(layer: dict, slots: dict[str, str]) -> bool:
    key = layer.get("key")
    if not key:
        return True
    kind = layer["kind"]
    side = layer.get("side", "")
    if kind in EYE_KINDS:
        return key == slots.get("eye" + side, "")
    if kind == "brow":
        return key == slots.get("brow" + side, "")
    if kind in MOUTH_KINDS:
        return key == slots.get("mouth", "")
    if kind == "skinfx":
        return bool(slots.get("skinfx")) and key == slots["skinfx"]
    return False


def composite_layers(
    raster_layers: list[RasterLayer],
    W: int,
    H: int,
    slots: dict[str, str],
    exclude_ids: Optional[set[str]] = None,
    bg_rgb_f32: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Composite active layers in order with exact stencil clipping.
    Returns (rgb_u8, alpha_f32) where rgb_u8 is composited over bg_rgb_f32 (or black if None).
    """
    exclude_ids = exclude_ids or set()
    # Premultiplied canvas RGBA float32
    acc_rgb = np.zeros((H, W, 3), dtype=np.float32)
    acc_a = np.zeros((H, W), dtype=np.float32)
    stencils: dict[int, np.ndarray] = {}

    neck_hidden = "neck" in exclude_ids

    for rl in raster_layers:
        meta = rl.meta
        lid = meta["id"]
        kind = meta["kind"]
        side = meta.get("side", "")

        if not is_layer_active_for_state(meta, slots):
            continue
        if neck_hidden and kind in ("nclip", "neck_shade"):
            continue
        if lid in exclude_ids and kind not in STENCIL_KINDS:
            continue

        sid = stencil_id(kind, side)
        if sid:
            mask = np.zeros((H, W), dtype=bool)
            mask[rl.y0:rl.y1, rl.x0:rl.x1] = rl.rgba_pm[..., 3] >= 0.5
            stencils[sid] = mask
            continue

        src_rgb = rl.rgba_pm[..., :3]
        src_a = rl.rgba_pm[..., 3]

        cid = clipped_by(kind, side)
        if cid:
            sm = stencils.get(cid)
            if sm is None:
                continue
            sub_sm = sm[rl.y0:rl.y1, rl.x0:rl.x1]
            src_rgb = src_rgb * sub_sm[..., None]
            src_a = src_a * sub_sm

        inv = 1.0 - src_a
        dst_rgb = acc_rgb[rl.y0:rl.y1, rl.x0:rl.x1]
        dst_a = acc_a[rl.y0:rl.y1, rl.x0:rl.x1]
        acc_rgb[rl.y0:rl.y1, rl.x0:rl.x1] = src_rgb + dst_rgb * inv[..., None]
        acc_a[rl.y0:rl.y1, rl.x0:rl.x1] = src_a + dst_a * inv

    if bg_rgb_f32 is not None:
        out_f = acc_rgb + bg_rgb_f32 * (1.0 - acc_a[..., None])
    else:
        out_f = acc_rgb

    out_u8 = np.clip(np.rint(out_f * 255.0), 0, 255).astype(np.uint8)
    return out_u8, acc_a


def compute_psnr(img_a: np.ndarray, img_b: np.ndarray) -> float:
    diff = img_a.astype(np.float32) - img_b.astype(np.float32)
    mse = float(np.mean(diff * diff))
    if mse < 1e-12:
        return 99.0
    return float(10.0 * math.log10((255.0 * 255.0) / mse))


def rgb_to_lab_f32(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB image to float32 CIE L*a*b* (L in 0..100, a/b in -128..127)."""
    rgb_f = rgb_u8.astype(np.float32) / 255.0
    return cv2.cvtColor(rgb_f, cv2.COLOR_RGB2LAB)


def extract_orig_char_mask(orig_rgb: np.ndarray, white_thr: int = 245) -> np.ndarray:
    """Extract foreground character mask from white-background 원본.png via border flood-fill."""
    H, W = orig_rgb.shape[:2]
    is_white = (orig_rgb[..., 0] >= white_thr) & (orig_rgb[..., 1] >= white_thr) & (orig_rgb[..., 2] >= white_thr)
    num_labels, labels = cv2.connectedComponents(is_white.astype(np.uint8), connectivity=4)
    border_labels = set()
    border_labels.update(np.unique(labels[0, :]).tolist())
    border_labels.update(np.unique(labels[H - 1, :]).tolist())
    border_labels.update(np.unique(labels[:, 0]).tolist())
    border_labels.update(np.unique(labels[:, W - 1]).tolist())
    border_labels.discard(0)
    bg_mask = np.isin(labels, list(border_labels))
    return ~bg_mask


def make_checkerboard(H: int, W: int, cell: int = 24, c1: int = 215, c2: int = 242) -> np.ndarray:
    yy = (np.arange(H) // cell)[:, None]
    xx = (np.arange(W) // cell)[None, :]
    pat = ((yy + xx) % 2 == 0)
    bg = np.where(pat[..., None], c1, c2).astype(np.float32) / 255.0
    return np.repeat(bg, 3, axis=2)


def draw_header(tile: Image.Image, lines: list[str], bar_h: int, font: ImageFont.ImageFont, bg=(22, 24, 30)) -> Image.Image:
    w, h = tile.size
    out = Image.new("RGB", (w, h + bar_h), bg)
    out.paste(tile, (0, bar_h))
    dr = ImageDraw.Draw(out)
    y = 4
    for i, txt in enumerate(lines):
        color = (255, 242, 160) if i == 0 else (225, 230, 238)
        dr.text((6, y), txt, fill=color, font=font)
        y += int(bar_h / max(len(lines), 1))
    return out


def make_grid(tiles: list[Image.Image], cols: int, pad: int = 6, bg=(12, 14, 18)) -> Image.Image:
    if not tiles:
        return Image.new("RGB", (100, 100), bg)
    tw, th = tiles[0].size
    rows = math.ceil(len(tiles) / cols)
    W = cols * tw + (cols + 1) * pad
    H = rows * th + (rows + 1) * pad
    canvas = Image.new("RGB", (W, H), bg)
    for idx, tile in enumerate(tiles):
        r, c = divmod(idx, cols)
        canvas.paste(tile, (pad + c * (tw + pad), pad + r * (th + pad)))
    return canvas


def main() -> None:
    QA_DIR.mkdir(parents=True, exist_ok=True)
    model = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    W, H = int(model["canvas"][0]), int(model["canvas"][1])
    aw, ah = int(model["atlasSize"][0]), int(model["atlasSize"][1])

    atlas_rgba = np.array(Image.open(ATLAS_PATH).convert("RGBA"), dtype=np.float32) / 255.0
    atlas_pm = np.empty_like(atlas_rgba)
    atlas_pm[..., :3] = atlas_rgba[..., :3] * atlas_rgba[..., 3:4]
    atlas_pm[..., 3] = atlas_rgba[..., 3]

    bg_u8 = np.array(Image.open(BG_PATH).convert("RGB"), dtype=np.uint8)
    bg_f32 = bg_u8.astype(np.float32) / 255.0
    rest_u8 = np.array(Image.open(REST_PATH).convert("RGB"), dtype=np.uint8)
    orig_u8 = np.array(Image.open(ORIG_PATH).convert("RGB").resize((W, H), Image.LANCZOS), dtype=np.uint8)
    orig_lab = rgb_to_lab_f32(orig_u8)
    orig_char_mask = extract_orig_char_mask(orig_u8)
    white_f32 = np.ones((H, W, 3), dtype=np.float32)

    layers_sorted = sorted(model["layers"], key=lambda l: l["order"])
    raster_layers = [rasterize_layer(l, atlas_pm, W, H, aw, ah) for l in layers_sorted]
    by_id = {rl.meta["id"]: rl for rl in raster_layers}

    # Build nclip mask once for solo neck_shade accuracy
    nclip_mask = np.zeros((H, W), dtype=bool)
    if "nclip" in by_id:
        nc = by_id["nclip"]
        nclip_mask[nc.y0:nc.y1, nc.x0:nc.x1] = nc.rgba_pm[..., 3] >= 0.5

    # 1. Full calm rasterization check
    calm_slots = resolve_state_slots(model, "calm")
    calm_on_bg, calm_a = composite_layers(raster_layers, W, H, calm_slots, bg_rgb_f32=bg_f32)
    calm_on_white, _ = composite_layers(raster_layers, W, H, calm_slots, bg_rgb_f32=white_f32)

    psnr_vs_rest = compute_psnr(calm_on_bg, rest_u8)
    psnr_calm_vs_orig = compute_psnr(calm_on_white, orig_u8)
    calm_opaque = calm_a >= 0.5
    missing_char_px = int((orig_char_mask & ~calm_opaque).sum())
    extra_bg_px = int((~orig_char_mask & calm_opaque).sum())

    raster_check = {
        "bg_reference": "model/bg.webp",
        "psnr_vs_rest_db": round(psnr_vs_rest, 3),
        "psnr_calm_white_vs_orig_db": round(psnr_calm_vs_orig, 3),
        "orig_char_px": int(orig_char_mask.sum()),
        "calm_render_px": int(calm_opaque.sum()),
        "missing_char_px": missing_char_px,
        "extra_bg_px": extra_bg_px,
    }
    print(f"[raster_check] PSNR vs parts/rest.png (bg=model/bg.webp): {psnr_vs_rest:.3f} dB | "
          f"calm(white) vs 원본.png: {psnr_calm_vs_orig:.3f} dB | "
          f"missing_char_px={missing_char_px:,} | extra_bg_px={extra_bg_px:,}")

    # Permanent visible layers (non-key, non-stencil)
    perm_layers = [
        rl for rl in raster_layers
        if not rl.meta.get("key") and rl.meta["kind"] not in STENCIL_KINDS
    ]

    # Precompute full-canvas opaque masks & Lab for permanent layers (for fast overlap & solo stats)
    perm_masks: dict[str, np.ndarray] = {}
    perm_lab_crops: dict[str, np.ndarray] = {}
    for rl in perm_layers:
        lid = rl.meta["id"]
        sub_m = rl.rgba_pm[..., 3] >= 0.5
        if rl.meta["kind"] == "neck_shade":
            sub_m = sub_m & nclip_mask[rl.y0:rl.y1, rl.x0:rl.x1]
        full_m = np.zeros((H, W), dtype=bool)
        full_m[rl.y0:rl.y1, rl.x0:rl.x1] = sub_m
        perm_masks[lid] = full_m
        perm_lab_crops[lid] = rgb_to_lab_f32(rl.rgb_u8)

    # 2. Per-layer solo stats & toggle-OFF dPSNR
    layers_report = []
    toggle_off_renders_checker: dict[str, tuple[np.ndarray, float, int]] = {}
    checker_f32 = make_checkerboard(H, W, cell=28)

    for rl in perm_layers:
        meta = rl.meta
        lid = meta["id"]
        full_m = perm_masks[lid]
        px = int(full_m.sum())

        if px > 0:
            sub_m = full_m[rl.y0:rl.y1, rl.x0:rl.x1]
            out_char_px = int((full_m & ~orig_char_mask).sum())
            out_char_pct = 100.0 * out_char_px / px

            sub_orig_lab = orig_lab[rl.y0:rl.y1, rl.x0:rl.x1]
            sub_layer_lab = perm_lab_crops[lid]
            dE = np.linalg.norm(sub_layer_lab[sub_m] - sub_orig_lab[sub_m], axis=1)
            solo_dE_med = float(np.median(dE))
            solo_dE_p95 = float(np.percentile(dE, 95))
        else:
            out_char_pct = 0.0
            solo_dE_med = 0.0
            solo_dE_p95 = 0.0

        # Toggle OFF render
        off_white, off_a = composite_layers(
            raster_layers, W, H, calm_slots, exclude_ids={lid}, bg_rgb_f32=white_f32
        )
        psnr_off_vs_orig = compute_psnr(off_white, orig_u8)
        off_dPSNR = psnr_off_vs_orig - psnr_calm_vs_orig  # >0: turning OFF improves match to 원본; ~0: redundant/occluded
        off_vs_calm_psnr = compute_psnr(off_white, calm_on_white)

        # Revealed pixels under this layer when turned OFF (pixels where this layer was opaque AND still opaque after turning OFF)
        revealed_px = int((full_m & (off_a >= 0.5)).sum())

        layers_report.append({
            "id": lid,
            "order": float(meta["order"]),
            "kind": meta["kind"],
            "part": meta["part"],
            "side": meta.get("side", ""),
            "px": px,
            "out_char_pct": round(out_char_pct, 2),
            "solo_dE_med": round(solo_dE_med, 2),
            "solo_dE_p95": round(solo_dE_p95, 2),
            "toggleOFF_dPSNR": round(off_dPSNR, 4),
            "toggleOFF_vs_calm_psnr": round(off_vs_calm_psnr, 2),
            "revealed_under_px": revealed_px,
            "revealed_under_pct": round(100.0 * revealed_px / px, 2) if px > 0 else 0.0,
        })

        if lid in TOGGLE_OFF_PARTS:
            off_chk, _ = composite_layers(
                raster_layers, W, H, calm_slots, exclude_ids={lid}, bg_rgb_f32=checker_f32
            )
            toggle_off_renders_checker[lid] = (off_chk, off_dPSNR, revealed_px)

    # 3. Pairwise overlaps (>= 1,500 px) among permanent layers
    overlaps_report = []
    n_perm = len(perm_layers)
    for i in range(n_perm):
        rlA = perm_layers[i]
        idA = rlA.meta["id"]
        mA = perm_masks[idA]
        pxA = int(mA.sum())
        if pxA < 1500:
            continue
        for j in range(i + 1, n_perm):
            rlB = perm_layers[j]
            idB = rlB.meta["id"]
            # Quick bbox intersection check
            ix0 = max(rlA.x0, rlB.x0)
            iy0 = max(rlA.y0, rlB.y0)
            ix1 = min(rlA.x1, rlB.x1)
            iy1 = min(rlA.y1, rlB.y1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            mB = perm_masks[idB]
            pxB = int(mB.sum())
            if pxB < 1500:
                continue
            sub_ov = mA[iy0:iy1, ix0:ix1] & mB[iy0:iy1, ix0:ix1]
            ov_px = int(sub_ov.sum())
            if ov_px < 1500:
                continue

            labA = perm_lab_crops[idA][iy0 - rlA.y0 : iy1 - rlA.y0, ix0 - rlA.x0 : ix1 - rlA.x0]
            labB = perm_lab_crops[idB][iy0 - rlB.y0 : iy1 - rlB.y0, ix0 - rlB.x0 : ix1 - rlB.x0]
            ov_dE = np.linalg.norm(labA[sub_ov] - labB[sub_ov], axis=1)
            overlaps_report.append({
                "layerA": idA,
                "layerB": idB,
                "orderA": float(rlA.meta["order"]),
                "orderB": float(rlB.meta["order"]),
                "overlap_px": ov_px,
                "pxA": pxA,
                "pxB": pxB,
                "pct_of_smaller": round(100.0 * ov_px / min(pxA, pxB), 2),
                "overlap_dE_med": round(float(np.median(ov_dE)), 2),
            })

    overlaps_report.sort(key=lambda d: -d["overlap_px"])

    # 4. Build out/qa/toggle_parts.png (all permanent layers solo overlaid on 35% 원본.png)
    orig_35 = (orig_u8.astype(np.float32) * 0.35 + 255.0 * 0.65) / 255.0
    tile_w = 300
    tile_h = round(tile_w * H / W)
    font_sm = load_font(12)
    layer_stats_by_id = {d["id"]: d for d in layers_report}

    part_tiles = []
    for rl in perm_layers:
        lid = rl.meta["id"]
        st = layer_stats_by_id[lid]
        comp = orig_35.copy()
        src_rgb = rl.rgba_pm[..., :3]
        src_a = rl.rgba_pm[..., 3]
        if rl.meta["kind"] == "neck_shade":
            sub_sm = nclip_mask[rl.y0:rl.y1, rl.x0:rl.x1]
            src_rgb = src_rgb * sub_sm[..., None]
            src_a = src_a * sub_sm
        comp[rl.y0:rl.y1, rl.x0:rl.x1] = src_rgb + comp[rl.y0:rl.y1, rl.x0:rl.x1] * (1.0 - src_a[..., None])
        comp_u8 = np.clip(np.rint(comp * 255.0), 0, 255).astype(np.uint8)
        im = Image.fromarray(comp_u8).resize((tile_w, tile_h), Image.LANCZOS)
        lines = [
            f"{lid} (ord {st['order']:g}) px={st['px']:,}",
            f"dE={st['solo_dE_med']:.1f} out={st['out_char_pct']:.1f}% off={st['toggleOFF_dPSNR']:+.3f}dB",
        ]
        part_tiles.append(draw_header(im, lines, bar_h=34, font=font_sm))

    grid_parts = make_grid(part_tiles, cols=7, pad=6)
    grid_parts.save(QA_DIR / "toggle_parts.png")

    # 5. Build out/qa/toggle_off_grid.png (18 key parts individually toggled OFF on checkerboard)
    off_tile_w = 320
    off_tile_h = round(off_tile_w * H / W)
    off_tiles = []
    for lid in TOGGLE_OFF_PARTS:
        if lid not in toggle_off_renders_checker:
            continue
        off_u8, off_dPSNR, rev_px = toggle_off_renders_checker[lid]
        st = layer_stats_by_id[lid]
        im = Image.fromarray(off_u8).resize((off_tile_w, off_tile_h), Image.LANCZOS)
        lines = [
            f"OFF: {lid} (ord {st['order']:g})",
            f"dPSNR={off_dPSNR:+.3f}dB | under={rev_px:,}px ({st['revealed_under_pct']:.0f}%)",
        ]
        off_tiles.append(draw_header(im, lines, bar_h=34, font=font_sm))

    grid_off = make_grid(off_tiles, cols=6, pad=6)
    grid_off.save(QA_DIR / "toggle_off_grid.png")

    # 6. 16-state facial expression close-up board & expression bbox/shift metrics
    hd = model["rig"]["head"]
    # Tight 420x420 face crop centered horizontally on head cx, covering brows -> chin
    crop_size = 420
    face_cx = int(round(float(hd["cx"])))
    face_cy = int(round((float(hd["top"]) + float(hd["chin"])) * 0.5 + 36))
    cx0 = max(0, min(W - crop_size, face_cx - crop_size // 2))
    cy0 = max(0, min(H - crop_size, face_cy - crop_size // 2))
    cx1 = cx0 + crop_size
    cy1 = cy0 + crop_size

    # Collect per-state metrics first (need calm baseline for dx, dy)
    def extract_state_part_boxes(slots: dict[str, str]) -> dict[str, Optional[dict]]:
        active_by_slot_name: dict[str, RasterLayer] = {}
        for rl in raster_layers:
            m = rl.meta
            if not m.get("key") or m["kind"] in STENCIL_KINDS:
                continue
            if not is_layer_active_for_state(m, slots):
                continue
            pname = m["kind"] + m.get("side", "")
            active_by_slot_name[pname] = rl

        out: dict[str, Optional[dict]] = {}
        for pname in EXPR_PARTS_ORDER:
            lookup = "skinfx" if pname == "cheek" else pname
            rl = active_by_slot_name.get(lookup)
            if rl is None:
                out[pname] = None
                continue
            ys, xs = np.nonzero(rl.rgba_pm[..., 3] >= 0.5)
            if len(xs) > 0:
                bx0 = float(rl.x0 + xs.min())
                by0 = float(rl.y0 + ys.min())
                bx1 = float(rl.x0 + xs.max() + 1)
                by1 = float(rl.y0 + ys.max() + 1)
                px_cnt = int(len(xs))
            else:
                b = rl.meta.get("box", [rl.x0, rl.y0, rl.x1, rl.y1])
                bx0, by0, bx1, by1 = [float(t) for t in b]
                px_cnt = 0
            out[pname] = {
                "layer_id": rl.meta["id"],
                "key_used": rl.meta.get("key", ""),
                "bbox": [round(bx0, 1), round(by0, 1), round(bx1, 1), round(by1, 1)],
                "cx": round((bx0 + bx1) * 0.5, 2),
                "cy": round((by0 + by1) * 0.5, 2),
                "w": round(bx1 - bx0, 2),
                "h": round(by1 - by0, 2),
                "px": px_cnt,
            }
        return out

    calm_boxes = extract_state_part_boxes(calm_slots)
    expressions_report: dict[str, dict] = {}
    expr_tiles: list[Image.Image] = []
    font_md = load_font(15)

    for st in STATES_16:
        slots = resolve_state_slots(model, st)
        img_u8, _ = composite_layers(raster_layers, W, H, slots, bg_rgb_f32=bg_f32)
        crop = img_u8[cy0:cy1, cx0:cx1]
        im = Image.fromarray(crop)

        boxes = extract_state_part_boxes(slots)
        for pname, info in boxes.items():
            if info is None:
                continue
            ref = calm_boxes.get(pname)
            if ref is not None:
                info["dx"] = round(info["cx"] - ref["cx"], 2)
                info["dy"] = round(info["cy"] - ref["cy"], 2)
            else:
                info["dx"] = None
                info["dy"] = None

        # Summary shift string for header
        m_info = boxes.get("mouth")
        m_str = f"M({m_info['dx']:+.0f},{m_info['dy']:+.0f})" if (m_info and m_info["dx"] is not None) else ""
        bL, bR = boxes.get("browL"), boxes.get("browR")
        b_str = f"B({bL['dy']:+.0f},{bR['dy']:+.0f})" if (bL and bR and bL["dy"] is not None) else ""
        lines = [f"{st}   {m_str} {b_str}".strip()]
        expr_tiles.append(draw_header(im, lines, bar_h=28, font=font_md))

        expressions_report[st] = {
            "slots": slots,
            "parts": boxes,
        }

    grid_expr = make_grid(expr_tiles, cols=4, pad=6)
    grid_expr.save(QA_DIR / "expr_zoom_16.png")

    # 7. Save toggle_report.json
    report = {
        "canvas": [W, H],
        "face_crop_box": [cx0, cy0, cx1, cy1],
        "notes": {
            "toggleOFF_dPSNR": "PSNR(calm_without_layer_on_white, 원본) - PSNR(calm_full_on_white, 원본); >0 means turning OFF gets closer to 원본, ~0 means redundant/occluded",
            "cheek_mapping": "model.json stores cheek/blush/fx under kind='skinfx'; 'cheek' mirrors 'skinfx' for convenience",
            "toggle_off_grid_layout": "6x3 grid covering all 18 explicitly requested body/hair parts",
        },
        "raster_check": raster_check,
        "layers": layers_report,
        "overlaps": overlaps_report,
        "expressions": expressions_report,
    }
    report_path = QA_DIR / "toggle_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Print concise diagnostic summary
    print("\n=== TOP 15 OVERLAPS (>= 1,500 px) ===")
    for k, ov in enumerate(overlaps_report[:15], 1):
        print(
            f"{k:2d}. {ov['layerA']:15s}({ov['orderA']:4.1f}) x {ov['layerB']:15s}({ov['orderB']:4.1f}) : "
            f"{ov['overlap_px']:7,d} px ({ov['pct_of_smaller']:5.1f}% of smaller) | dE_med={ov['overlap_dE_med']:5.2f}"
        )

    print("\n=== TOP 10 LAYERS BY solo_dE_med ===")
    for k, d in enumerate(sorted(layers_report, key=lambda x: -x["solo_dE_med"])[:10], 1):
        print(
            f"{k:2d}. {d['id']:15s} (ord {d['order']:4.1f}) px={d['px']:7,d} | "
            f"dE_med={d['solo_dE_med']:5.2f} p95={d['solo_dE_p95']:5.2f} | "
            f"out={d['out_char_pct']:5.1f}% | off_dPSNR={d['toggleOFF_dPSNR']:+.4f}dB | under={d['revealed_under_pct']:5.1f}%"
        )

    print("\n=== SAVED FILES ===")
    for fn in ("toggle_parts.png", "toggle_off_grid.png", "expr_zoom_16.png", "toggle_report.json"):
        p = QA_DIR / fn
        print(f"  {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

