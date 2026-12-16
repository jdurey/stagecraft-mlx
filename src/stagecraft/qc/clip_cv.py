"""Fast OpenCV Post-Render Clip QA Gate (`~0.15s/clip`).

Deterministically detects and flags rendered `.mp4` diffusion artifacts:
  1. `#808080` neutral-grey border bleed (`border_grey_jump >= 0.08`)
  2. Global HSV scene/palette drift (`corr < 0.58`)
  3. Same-palette mid-clip jump-cuts (`max_jump >= 21.0 and jump_ratio >= 4.5`)
  4. Dynamic corner vignettes / vanishing foreground furniture (`corner_drop >= 0.55`)
  5. Stray hot-pixel sparkles on macro prop inserts (`connected_blobs >= 10`)
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def check_visual_continuity_cv(
    mp4_path: Path | str,
    *,
    is_prop_insert: bool = False,
    allow_street_motion: bool = False,
) -> tuple[bool, str]:
    """Run deterministic OpenCV continuity assertions across sampled frames of a rendered `.mp4` clip."""
    p = Path(mp4_path)
    cap = cv2.VideoCapture(str(p))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n < 12:
        cap.release()
        return False, f"too_short({n})"

    thumbs: list[np.ndarray] = []
    full_samples: dict[int, np.ndarray] = {}
    sample_set = {2, n // 4, n // 2, (3 * n) // 4, max(2, n - 4)}
    f_idxs: list[int] = []

    idx = 0
    while True:
        ok, im = cap.read()
        if not ok or im is None:
            break
        if idx in sample_set:
            full_samples[idx] = im
        if idx % 3 == 0:
            thumbs.append(cv2.resize(im, (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32))
            f_idxs.append(idx)
        idx += 1
    cap.release()

    if len(thumbs) < 4 or 2 not in full_samples:
        return False, "decode_err"

    def _border_grey_fraction(im: np.ndarray) -> float:
        band = np.concatenate(
            [
                im[:24, :].reshape(-1, 3),
                im[-24:, :].reshape(-1, 3),
                im[:, :24].reshape(-1, 3),
                im[:, -24:].reshape(-1, 3),
            ],
            axis=0,
        ).astype(np.float32)
        return float(np.mean(np.max(np.abs(band - 128.0), axis=1) < 18.0))

    def _hsv_hist(im: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        return hist

    f0_full = full_samples[2]
    bg0 = _border_grey_fraction(f0_full)
    h0 = _hsv_hist(f0_full)

    for s_i, im_s in sorted(full_samples.items()):
        if s_i == 2:
            continue
        bg = _border_grey_fraction(im_s)
        if bg - bg0 >= 0.08:
            return False, f"grey_bleed({bg0:.2f}->{bg:.2f}@f{s_i})"
        corr = float(cv2.compareHist(h0, _hsv_hist(im_s), cv2.HISTCMP_CORREL))
        if corr < 0.58 and not allow_street_motion:
            return False, f"scene_drift(corr={corr:.2f}@f{s_i})"

    arr = np.stack(thumbs, axis=0)
    diffs = np.mean(np.abs(arr[1:] - arr[:-1]), axis=(1, 2, 3))
    med = float(np.median(diffs)) + 1.0
    max_pos = int(np.argmax(diffs))
    max_jump = float(diffs[max_pos])
    jump_ratio = max_jump / med
    if max_jump >= 21.0 and jump_ratio >= 4.5:
        return False, f"mid_cut(f{f_idxs[max_pos + 1]},j={max_jump:.1f},r={jump_ratio:.1f})"

    if not allow_street_motion:
        def _corner_stats(bgr_96: np.ndarray) -> tuple[float, float]:
            gray = 0.114 * bgr_96[:, :, 0] + 0.587 * bgr_96[:, :, 1] + 0.299 * bgr_96[:, :, 2]
            ch, cw = 8, 12
            corners = 0.25 * (
                float(np.mean(gray[:ch, :cw]))
                + float(np.mean(gray[:ch, -cw:]))
                + float(np.mean(gray[-ch:, :cw]))
                + float(np.mean(gray[-ch:, -cw:]))
            )
            top_mid = float(np.mean(gray[:ch, 34:62]))
            return corners, top_mid

        c0, tm0 = _corner_stats(arr[0])
        if c0 > 24.0:
            for k_i in range(1, len(arr)):
                ck, tmk = _corner_stats(arr[k_i])
                drop = (c0 - ck) / c0
                if drop >= 0.55 and tmk >= tm0 * 0.78:
                    return False, f"dyn_vignette(drop={drop:.2f}@f{f_idxs[k_i]})"

    if is_prop_insert:
        g0_p = cv2.cvtColor(cv2.resize(f0_full, (672, 384)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        for s_i, im_s in sorted(full_samples.items()):
            if s_i == 2:
                continue
            gi = cv2.cvtColor(cv2.resize(im_s, (672, 384)), cv2.COLOR_BGR2GRAY).astype(np.float32)
            hot = ((gi > 228.0) & ((gi - g0_p) > 80.0)).astype(np.uint8)
            n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(hot, connectivity=8)
            blobs = sum(1 for lbl in range(1, n_lbl) if 2 <= int(stats[lbl, cv2.CC_STAT_AREA]) <= 95)
            if blobs >= 10:
                return False, f"stray_sparkles(blobs={blobs}@f{s_i})"

    return True, "ok"
