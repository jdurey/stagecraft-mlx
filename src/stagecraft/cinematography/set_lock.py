"""Shallow-DoF (`T2.2`) Optical Bokeh Verification & 8x-Supersampled `4mm` Metallic Lapel-Pin Synthesis."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw


def measure_background_dof_ratio(
    rgb: np.ndarray,
    subject_boxes: list[tuple[int, int, int, int]],
    bg_boxes: list[tuple[int, int, int, int]],
) -> float:
    """Measure Laplacian high-frequency variance ratio `Var(Lap_bg) / Var(Lap_subject)`.

    Authentic `85mm T2.2` shallow depth-of-field plates satisfy `ratio <= 0.42` (eliminating `f/22` deep-focus look).
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)

    def _box_var(boxes: list[tuple[int, int, int, int]]) -> float:
        samples = [
            lap[max(0, y0) : min(gray.shape[0], y1), max(0, x0) : min(gray.shape[1], x1)].ravel()
            for x0, y0, x1, y1 in boxes
        ]
        samples = [s for s in samples if s.size > 0]
        return float(np.var(np.concatenate(samples))) if samples else 0.0

    return _box_var(bg_boxes) / max(1.0, _box_var(subject_boxes))


def apply_elliptical_subject_bokeh(
    rgb: np.ndarray,
    subject_ellipses: list[tuple[int, int, int, int]],
    blur_sigma: float = 5.5,
    feather_sigma: float = 18.0,
) -> np.ndarray:
    """Apply optical Gaussian background defocus while protecting subjects with smooth head/torso contour ellipses.

    Each tuple in `subject_ellipses` is `(center_x, center_y, radius_x, radius_y)`. Never uses sharp rectangular
    masks that leave unblurred spectator slivers next to a subject's ear.
    """
    h, w = rgb.shape[:2]
    fg_mask = np.zeros((h, w), dtype=np.float32)
    for cx, cy, rx, ry in subject_ellipses:
        cv2.ellipse(fg_mask, (int(cx), int(cy)), (max(1, int(rx)), max(1, int(ry))), 0.0, 0.0, 360.0, 1.0, -1)

    fg_soft = cv2.GaussianBlur(fg_mask, (0, 0), sigmaX=max(1.0, feather_sigma))
    fg_soft = np.clip(fg_soft, 0.0, 1.0)[:, :, None]
    blurred_bg = cv2.GaussianBlur(rgb.astype(np.float32), (0, 0), sigmaX=max(0.8, blur_sigma))
    composited = fg_soft * rgb.astype(np.float32) + (1.0 - fg_soft) * blurred_bg
    return np.clip(np.round(composited), 0, 255).astype(np.uint8)


def draw_4mm_insignia_rgba(diam: float = 3.8, hollow: bool = False, lum_scale: float = 1.0) -> Image.Image:
    """Render an 8x-supersampled photorealistic `4mm` (`3.4-4.3 px`) metallic brass collar pin with contact shadow."""
    ss = 8
    pad = 2
    box = int(math.ceil(diam + pad * 2))
    hi = Image.new("RGBA", (box * ss, box * ss), (0, 0, 0, 0))
    draw = ImageDraw.Draw(hi)

    cx = (box / 2.0) * ss
    cy = (box / 2.0) * ss
    r = (diam / 2.0) * ss

    def _scaled(rgb_tuple: tuple[int, int, int], alpha: int = 255) -> tuple[int, int, int, int]:
        return (
            int(np.clip(rgb_tuple[0] * lum_scale, 0, 255)),
            int(np.clip(rgb_tuple[1] * lum_scale, 0, 255)),
            int(np.clip(rgb_tuple[2] * lum_scale, 0, 255)),
            alpha,
        )

    sh_x, sh_y = 0.40 * ss, 0.50 * ss
    r_sh = r * 1.15
    draw.ellipse([cx + sh_x - r_sh, cy + sh_y - r_sh, cx + sh_x + r_sh, cy + sh_y + r_sh], fill=(6, 6, 8, 130))
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=_scaled((122, 88, 32), 255))
    r_in = r * 0.86
    draw.ellipse([cx - r_in, cy - r_in, cx + r_in, cy + r_in], fill=_scaled((214, 178, 84), 255))
    r_hl = r * 0.56
    hl_x, hl_y = cx - r * 0.22, cy - r * 0.22
    draw.ellipse([hl_x - r_hl, hl_y - r_hl, hl_x + r_hl, hl_y + r_hl], fill=_scaled((246, 228, 158), 185))
    if hollow:
        r_core = r * 0.44
        draw.ellipse(
            [cx - r_core * 1.08, cy - r_core * 1.08, cx + r_core * 1.08, cy + r_core * 1.08],
            fill=_scaled((110, 80, 30), 255),
        )
        draw.ellipse([cx - r_core, cy - r_core, cx + r_core, cy + r_core], fill=(16, 15, 14, 245))
    return hi.resize((box, box), Image.Resampling.LANCZOS)


def normalize_collar_insignia_4mm(
    rgb: np.ndarray,
    collar_specs: list[dict[str, Any]],
    seed: int = 404,
) -> np.ndarray:
    """Erase oversized generative collar buttons via local cloth-patch synthesis and composite exact `4mm` pins.

    Each spec dictionary accepts:
      - `erase`: list of `(cx, cy, radius_px)` circles to heal with surrounding neutral collar cloth
      - `pins`: list of `(cx, cy, diam_px, is_hollow)` target `4mm` pins to composite
      - `proof`: `(x0, y0, x1, y1)` local collar bounding box
    """
    if not collar_specs:
        return rgb.copy()

    h, w = rgb.shape[:2]
    work = rgb.copy().astype(np.float32)
    rng = np.random.default_rng(seed)

    for spec in collar_specs:
        x0p, y0p, x1p, y1p = spec["proof"]
        mask = np.zeros((h, w), dtype=np.uint8)
        yy, xx = np.ogrid[:h, :w]
        for cx, cy, rad in spec.get("erase", ()):
            mask[((xx - cx) ** 2 + (yy - cy) ** 2) <= (rad**2)] = 255

        if np.any(mask > 0):
            bx0, by0 = max(0, x0p - 10), max(0, y0p - 10)
            bx1, by1 = min(w, x1p + 10), min(h, y1p + 10)
            patch = work[by0:by1, bx0:bx1]
            pmask = cv2.dilate(mask[by0:by1, bx0:bx1], np.ones((3, 3), np.uint8)) > 0
            clean_cloth = (~pmask) & ((patch[:, :, 0] - patch[:, :, 2]) <= 14.0)
            donors = patch[clean_cloth]
            if len(donors) >= 4:
                sampled = donors[rng.integers(0, len(donors), size=int(np.sum(pmask)))]
                patch[pmask] = sampled
                work[by0:by1, bx0:bx1] = patch

    pil_img = Image.fromarray(np.clip(np.round(work), 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")
    lum_map = 0.299 * work[:, :, 0] + 0.587 * work[:, :, 1] + 0.114 * work[:, :, 2]

    for spec in collar_specs:
        x0p, y0p, x1p, y1p = spec["proof"]
        local_lum = float(np.median(lum_map[max(0, y0p) : min(h, y1p), max(0, x0p) : min(w, x1p)]))
        lum_scale = float(np.clip(0.75 + (local_lum / 180.0) * 0.45, 0.65, 1.25))
        for px, py, diam, hollow in spec.get("pins", ()):
            pin_im = draw_4mm_insignia_rgba(diam=float(diam), hollow=bool(hollow), lum_scale=lum_scale)
            ox = int(round(px - pin_im.width / 2.0))
            oy = int(round(py - pin_im.height / 2.0))
            pil_img.alpha_composite(pin_im, dest=(ox, oy))

    return np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
