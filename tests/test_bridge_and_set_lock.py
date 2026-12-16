"""Tests for FL2VA seamless bridge seam easing, shallow-DoF elliptical bokeh, and 4mm collar pin synthesis."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from stagecraft.cinematography.set_lock import (
    apply_elliptical_subject_bokeh,
    draw_4mm_insignia_rgba,
    measure_background_dof_ratio,
    normalize_collar_insignia_4mm,
)
from stagecraft.inference.bridge_fl2va import (
    apply_cosine_envelope,
    ease_bridge_seams,
    plan_fl2va_silent_bridge,
    quantize_h3_bridge_frames,
    read_wav_stereo_f32,
    write_wav_stereo_f32,
)


def test_quantize_h3_bridge_frames_lands_on_1_plus_4k_lattice() -> None:
    for inner in (24, 51, 80, 120):
        q = quantize_h3_bridge_frames(inner, min_h3_frames=49, max_h3_frames=157)
        assert (q - 1) % 4 == 0
        assert 49 <= q <= 157
        assert q >= min(157, inner + 2)


def test_plan_silent_bridge_and_ease_rgb_decode_bias(tmp_path: Path) -> None:
    vo_wav = tmp_path / "booth_vo.wav"
    t = np.linspace(0.0, 2.0, 96000, endpoint=False, dtype=np.float32)
    stereo = np.stack([0.2 * np.sin(2 * np.pi * 220 * t), 0.2 * np.sin(2 * np.pi * 220 * t)], axis=1)
    write_wav_stereo_f32(vo_wav, apply_cosine_envelope(stereo))
    loaded = read_wav_stereo_f32(vo_wav)
    assert loaded.shape == (96000, 2)
    assert abs(float(loaded[0, 0])) < 1e-3  # Cosine fade-in starts at 0.0

    with pytest.raises(ValueError, match="<d> speech tags"):
        plan_fl2va_silent_bridge(
            "br_bad",
            tmp_path / "a.png",
            tmp_path / "b.png",
            "Host listens <d>[English] oops</d>",
            tmp_path / "out.mp4",
            explicit_gap_dur_s=1.5,
        )

    spec = plan_fl2va_silent_bridge(
        "br_01",
        tmp_path / "a.png",
        tmp_path / "b.png",
        "Host nods attentively toward screen-left.",
        tmp_path / "out.mp4",
        offscreen_vo_wav_48k=vo_wav,
    )
    assert (spec.h3_frames - 1) % 4 == 0
    assert spec.inner_frames_24 >= 50

    # Simulate +12 RGB Video-VAE decode brightness jump on bridge clip relative to anchors
    prev_last = np.full((64, 96, 3), 100, dtype=np.uint8)
    next_first = np.full((64, 96, 3), 100, dtype=np.uint8)
    bridge_raw = np.full((34, 64, 96, 3), 112, dtype=np.uint8)
    eased = ease_bridge_seams(bridge_raw, prev_last, next_first, target_inner_frames=32, max_ease_frames=10)
    assert eased.shape == (32, 64, 96, 3)
    # Head and tail boundary frames are pulled smoothly toward anchor luminance (100) rather than popping at 112
    assert float(eased[0].mean()) < 103.0
    assert float(eased[-1].mean()) < 103.0


def test_shallow_dof_measurement_and_elliptical_bokeh() -> None:
    rng = np.random.default_rng(42)
    # Deep-focus f/22 image where background has equal high-frequency checkerboard noise as foreground
    deep_focus = rng.integers(30, 225, size=(384, 672, 3), dtype=np.uint8)
    subj_boxes = [(260, 90, 410, 340)]
    bg_boxes = [(20, 30, 180, 260), (490, 30, 650, 260)]

    raw_ratio = measure_background_dof_ratio(deep_focus, subj_boxes, bg_boxes)
    assert raw_ratio > 0.80  # Fails T2.2 shallow-DoF gate (<= 0.42)

    refined = apply_elliptical_subject_bokeh(deep_focus, subject_ellipses=[(335, 215, 95, 145)], blur_sigma=6.0)
    new_ratio = measure_background_dof_ratio(refined, subj_boxes, bg_boxes)
    assert new_ratio <= 0.42


def test_4mm_insignia_supersampled_synthesis_and_collar_healer() -> None:
    pin = draw_4mm_insignia_rgba(diam=3.8, hollow=True, lum_scale=1.0)
    assert pin.mode == "RGBA"
    assert 7 <= pin.width <= 10

    # Create dark neutral collar cloth with an oversized bright yellow/gold 16px AI button
    collar = np.full((120, 160, 3), 36, dtype=np.uint8)
    cv2.circle(collar, (80, 60), 8, (235, 200, 70), -1)
    healed = normalize_collar_insignia_4mm(
        collar,
        collar_specs=[
            {
                "proof": (55, 35, 105, 85),
                "erase": [(80, 60, 10)],
                "pins": [(76, 60, 3.8, False), (84, 60, 3.8, True)],
            }
        ],
    )
    assert healed.shape == collar.shape
    # Outer ring of old bloated button (y=60, x=88 -> wait: old button center 80 radius 8, top at y=53) is healed back to dark cloth
    assert int(healed[53, 80, 0]) < 80
