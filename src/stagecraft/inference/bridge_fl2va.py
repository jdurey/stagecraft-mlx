"""Pixel-Locked Bookended `FL2VA` Seamless Bridge Planner & Bidirectional Video-VAE RGB Seam Easer."""

from __future__ import annotations

import math
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SAMPLE_RATE_HZ = 48000
SAMPLES_PER_FRAME_24P = SAMPLE_RATE_HZ // 24  # Exact 2000 samples per 24fps frame


@dataclass
class SpeakingAnchorSegment:
    """On-camera speaking beat anchoring a continuous unbroken camera take."""

    segment_id: str
    frames_24p_rgb: np.ndarray
    wav_48k_path: Path
    first_png: Path
    last_png: Path
    chyron_active: bool = False


@dataclass(frozen=True)
class SilentFL2VABridgeSpec:
    """Planned pixel-locked silent reaction / off-screen VO bridge between two speaking anchors."""

    bridge_id: str
    first_png: Path
    last_png: Path
    prompt: str
    out_mp4: Path
    seed: int
    inner_frames_24: int
    h3_frames: int
    pre_vo_pad_s: float = 0.14
    post_vo_pad_s: float = 0.16
    offscreen_vo_wav_48k: Path | None = None
    chyron_active: bool = False


def read_wav_stereo_f32(wav_path: Path, expected_sr: int = SAMPLE_RATE_HZ) -> np.ndarray:
    """Load a 16-bit PCM WAV as `(N, 2)` float32 stereo in `[-1.0, 1.0]`."""
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sr = wf.getframerate()
        if sr != expected_sr:
            raise ValueError(f"Expected {expected_sr} Hz WAV, got {sr} Hz in {wav_path}")
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    if channels == 1:
        return np.stack([pcm, pcm], axis=1)
    return pcm.reshape(-1, channels)[:, :2]


def write_wav_stereo_f32(wav_path: Path, samples: np.ndarray, sr: int = SAMPLE_RATE_HZ) -> Path:
    """Write `(N, 2)` float32 stereo samples to disk as 16-bit 48 kHz PCM WAV."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples, -0.99, 0.99)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return wav_path


def apply_cosine_envelope(
    samples: np.ndarray,
    fade_in_s: float = 0.032,
    fade_out_s: float = 0.052,
    sr: int = SAMPLE_RATE_HZ,
) -> np.ndarray:
    """Apply click-free raised-cosine fade-in (`32 ms`) and fade-out (`52 ms`) envelopes."""
    n = samples.shape[0]
    if n < 8:
        return samples.copy()
    out = samples.copy()
    fi = min(n // 3, max(1, int(round(fade_in_s * sr))))
    fo = min(n // 3, max(1, int(round(fade_out_s * sr))))
    in_curve = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fi, dtype=np.float32)))
    out_curve = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fo, dtype=np.float32)))
    if out.ndim == 2:
        out[:fi] *= in_curve[:, None]
        out[-fo:] *= out_curve[:, None]
    else:
        out[:fi] *= in_curve
        out[-fo:] *= out_curve
    return out


def quantize_h3_bridge_frames(
    inner_frames_24: int,
    min_h3_frames: int = 49,
    max_h3_frames: int = 157,
) -> int:
    """Quantize bridge length to valid temporal VAE `1 + 4k` lattice (`>= inner_frames_24 + 2`)."""
    raw_needed = max(min_h3_frames, int(inner_frames_24) + 2)
    aligned = 1 + 4 * int(math.ceil((raw_needed - 1) / 4.0))
    return min(max_h3_frames, max(min_h3_frames, aligned))


def plan_fl2va_silent_bridge(
    bridge_id: str,
    prev_last_png: Path,
    next_first_png: Path,
    prompt: str,
    out_mp4: Path,
    seed: int = 303,
    offscreen_vo_wav_48k: Path | None = None,
    pre_vo_pad_s: float = 0.14,
    post_vo_pad_s: float = 0.16,
    explicit_gap_dur_s: float | None = None,
    min_h3_frames: int = 85,
    chyron_active: bool = False,
) -> SilentFL2VABridgeSpec:
    """Plan a silent bookended `FL2VA` bridge with `references=()` and zero `<d>` speech tags."""
    if "<d>" in prompt or "</d>" in prompt:
        raise ValueError(f"Silent FL2VA bridge '{bridge_id}' must not contain <d> speech tags.")
    if "\u2014" in prompt:
        raise ValueError(f"Silent FL2VA bridge '{bridge_id}' prompt contains a banned em-dash.")

    if offscreen_vo_wav_48k is not None:
        vo_samples = read_wav_stereo_f32(offscreen_vo_wav_48k).shape[0]
        inner_dur_s = pre_vo_pad_s + (vo_samples / float(SAMPLE_RATE_HZ)) + post_vo_pad_s
    elif explicit_gap_dur_s is not None:
        inner_dur_s = max(0.75, float(explicit_gap_dur_s))
    else:
        raise ValueError(f"Bridge '{bridge_id}' requires either offscreen_vo_wav_48k or explicit_gap_dur_s.")

    inner_frames_24 = max(24, int(round(inner_dur_s * 24.0)))
    h3_frames = quantize_h3_bridge_frames(inner_frames_24, min_h3_frames=min_h3_frames, max_h3_frames=157)
    return SilentFL2VABridgeSpec(
        bridge_id=bridge_id,
        first_png=prev_last_png,
        last_png=next_first_png,
        prompt=prompt,
        out_mp4=out_mp4,
        seed=seed,
        inner_frames_24=inner_frames_24,
        h3_frames=h3_frames,
        pre_vo_pad_s=pre_vo_pad_s,
        post_vo_pad_s=post_vo_pad_s,
        offscreen_vo_wav_48k=offscreen_vo_wav_48k,
        chyron_active=chyron_active,
    )


def ease_bridge_seams(
    bridge_rgb: np.ndarray,
    prev_last_rgb: np.ndarray,
    next_first_rgb: np.ndarray,
    target_inner_frames: int,
    max_ease_frames: int = 14,
) -> np.ndarray:
    """Drop duplicated bookend frames (`bridge_rgb[0]` & `bridge_rgb[-1]`), temporally resample to
    `target_inner_frames`, and ease per-channel RGB Video-VAE decode bias across `<= 14` boundary frames.
    """
    if bridge_rgb.shape[0] < 5:
        raise ValueError(f"Bridge clip too short for bookend stripping: {bridge_rgb.shape}")

    head_delta = prev_last_rgb.astype(np.float32) - bridge_rgb[0].astype(np.float32)
    tail_delta = next_first_rgb.astype(np.float32) - bridge_rgb[-1].astype(np.float32)
    head_bias = np.mean(head_delta, axis=(0, 1), keepdims=True)
    tail_bias = np.mean(tail_delta, axis=(0, 1), keepdims=True)

    inner = bridge_rgb[1:-1].astype(np.float32)
    if inner.shape[0] != target_inner_frames:
        idxs = np.linspace(0, inner.shape[0] - 1, target_inner_frames)
        i0 = np.floor(idxs).astype(int)
        i1 = np.minimum(inner.shape[0] - 1, i0 + 1)
        frac = (idxs - i0)[:, None, None, None].astype(np.float32)
        inner = (1.0 - frac) * inner[i0] + frac * inner[i1]

    m = inner.shape[0]
    ease_k = min(max_ease_frames, max(2, m // 2))
    for k in range(ease_k):
        weight = (ease_k - k) / float(ease_k + 1)
        inner[k] += weight * head_bias
        inner[m - 1 - k] += weight * tail_bias

    return np.clip(np.round(inner), 0, 255).astype(np.uint8)
