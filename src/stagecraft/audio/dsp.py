"""ITU-R BS.1770-4 Speech-Gated Loudness, `<145 Hz` Hum Purity Gate & Sample-Rate-Safe FFmpeg Filter Builder."""

from __future__ import annotations

import math
import re
import wave
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import butter, lfilter

# ITU-R BS.1770-4 48 kHz K-weighting biquad coefficients (Stage 1 pre-filter + Stage 2 RLB high-pass)
_B1_48K = np.array([1.53512485958697, -2.69169618940638, 1.19839281085285], dtype=np.float64)
_A1_48K = np.array([1.0, -1.69065929318241, 0.73248077421585], dtype=np.float64)
_B2_48K = np.array([1.0, -2.0, 1.0], dtype=np.float64)
_A2_48K = np.array([1.0, -1.99004745483398, 0.99007225036621], dtype=np.float64)


def k_weight_1d(samples_1d: np.ndarray) -> np.ndarray:
    """Apply two-stage ITU-R BS.1770-4 K-weighting IIR filter at `48 kHz`."""
    return lfilter(_B2_48K, _A2_48K, lfilter(_B1_48K, _A1_48K, samples_1d.astype(np.float64)))


def measure_speech_lufs_and_peak(pcm_stereo: np.ndarray) -> dict[str, Any]:
    """Measure speech-gated ITU-R BS.1770-4 loudness (`-42 LUFS` abs / `-10 LU` rel gate) and true digital peak.

    Ignores internal dramatic pauses and trailing silence padding that trick clip-wide `loudnorm` into
    over-boosting padded dialogue lines `+3.5..+4.5 dB` hotter than unpadded lines.
    """
    if pcm_stereo.size == 0 or len(pcm_stereo) < 960:
        return {"has_speech": False, "lufs": -99.0, "peak_dbfs": -99.0}

    stereo = pcm_stereo if pcm_stereo.ndim == 2 else np.stack([pcm_stereo, pcm_stereo], axis=1)
    peak = float(np.max(np.abs(stereo)))
    peak_dbfs = 20.0 * math.log10(max(peak, 1e-7))

    kw0 = k_weight_1d(stereo[:, 0])
    kw1 = k_weight_1d(stereo[:, 1])
    msq = kw0 * kw0 + kw1 * kw1
    n = len(msq)
    win = min(4800, n)  # 100 ms blocks at 48 kHz
    hop = max(240, min(1200, win // 4))

    csum = np.concatenate(([0.0], np.cumsum(msq)))
    starts = np.arange(0, n - win + 1, hop)
    blk_energy = (csum[starts + win] - csum[starts]) / win
    blk_lufs = -0.691 + 10.0 * np.log10(np.maximum(blk_energy, 1e-12))

    abs_mask = blk_lufs > -42.0
    if not np.any(abs_mask):
        return {
            "has_speech": False,
            "lufs": round(float(np.max(blk_lufs)), 2),
            "peak_dbfs": round(peak_dbfs, 2),
        }

    e_abs = blk_energy[abs_mask]
    rel_threshold = (-0.691 + 10.0 * np.log10(float(np.mean(e_abs)))) - 10.0
    rel_mask = abs_mask & (blk_lufs >= rel_threshold)
    e_selected = blk_energy[rel_mask] if np.any(rel_mask) else e_abs
    gated_lufs = -0.691 + 10.0 * np.log10(float(np.mean(e_selected)))
    return {
        "has_speech": True,
        "lufs": round(float(gated_lufs), 2),
        "peak_dbfs": round(float(peak_dbfs), 2),
    }


def measure_wav_hum_and_peak(wav_path: Path, low_cutoff_hz: float = 145.0) -> dict[str, Any]:
    """Measure sample rate, peak amplitude, and `<145 Hz` ambient hum floor inside speech pauses."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float64) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)

    peak_lin = float(np.max(np.abs(pcm))) if pcm.size else 0.0
    if len(pcm) < sr // 2:
        return {
            "file": wav_path.name,
            "sr": sr,
            "peak_linear": round(peak_lin, 4),
            "pause_low_hum_dbfs": -90.0,
        }

    b_lp, a_lp = butter(4, low_cutoff_hz / (0.5 * sr), btype="low")
    low_band = lfilter(b_lp, a_lp, pcm)

    win = max(256, int(0.05 * sr))
    n_blocks = len(pcm) // win
    full_blocks = pcm[: n_blocks * win].reshape(n_blocks, win)
    low_blocks = low_band[: n_blocks * win].reshape(n_blocks, win)

    full_rms = np.sqrt(np.mean(full_blocks * full_blocks, axis=1))
    quiet_cutoff = float(np.percentile(full_rms, 30))
    pause_mask = full_rms <= max(quiet_cutoff, 1e-6)
    pause_low_rms = float(np.sqrt(np.mean(low_blocks[pause_mask] ** 2))) if np.any(pause_mask) else 0.0
    hum_dbfs = 20.0 * math.log10(max(pause_low_rms, 1e-6))

    return {
        "file": wav_path.name,
        "sr": sr,
        "peak_linear": round(peak_lin, 4),
        "pause_low_hum_dbfs": round(hum_dbfs, 2),
    }


def audit_voice_references(
    voice_ref_paths: Sequence[Path],
    rvc_routes: Mapping[str, tuple[str, str]] | None = None,
    rvc_dataset_seconds: Mapping[str, float] | None = None,
    max_pause_hum_dbfs: float = -38.0,
    min_rvc_dataset_sec: float = 300.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Audit dry `-16.0 LUFS` voice reference stems for `<145 Hz` hum bleed, clipping, and `>= 300s` RVC floors."""
    metrics: list[dict[str, Any]] = []
    violations: list[dict[str, Any]] = []

    for vp in voice_ref_paths:
        if not vp.is_file():
            violations.append({"rule": "MISSING_VOICE_REF", "file": str(vp), "detail": f"Missing voice ref: {vp}"})
            continue
        m = measure_wav_hum_and_peak(vp)
        metrics.append(m)
        if m["sr"] not in (44100, 48000):
            violations.append(
                {
                    "rule": "VOICE_REF_SAMPLE_RATE",
                    "file": vp.name,
                    "detail": f"{vp.name} sample rate is {m['sr']} Hz (expected 48000 Hz).",
                }
            )
        if m["peak_linear"] > 0.992:
            violations.append(
                {
                    "rule": "VOICE_REF_CLIPPING",
                    "file": vp.name,
                    "detail": f"{vp.name} peaks at {m['peak_linear']:.4f} (normalize to -16 LUFS, TP <= -1.5 dBTP).",
                }
            )
        if m["pause_low_hum_dbfs"] > max_pause_hum_dbfs:
            violations.append(
                {
                    "rule": "VOICE_REF_HUM_CONTAMINATION",
                    "file": vp.name,
                    "detail": (
                        f"{vp.name} pause <145 Hz hum is {m['pause_low_hum_dbfs']} dBFS "
                        f"(> {max_pause_hum_dbfs} dBFS ceiling)."
                    ),
                }
            )

    if rvc_routes and rvc_dataset_seconds:
        for speaker, (mode, model_name) in rvc_routes.items():
            if mode == "rvc" and model_name in rvc_dataset_seconds:
                sec = float(rvc_dataset_seconds[model_name])
                if sec < min_rvc_dataset_sec:
                    violations.append(
                        {
                            "rule": "UNDERFIT_TINY_RVC_MODEL_BAN",
                            "file": model_name,
                            "detail": (
                                f"Speaker '{speaker}' routed to RVC model '{model_name}' trained on {sec:.0f}s "
                                f"(< {min_rvc_dataset_sec:.0f}s floor); use 'denoise_only'."
                            ),
                        }
                    )

    return metrics, violations


def build_clip_loudnorm_filter(
    target_lufs: float = -18.0,
    true_peak_db: float = -1.5,
    lra: float = 7.0,
    sample_rate_hz: int = 48000,
    highpass_hz: int = 85,
    post_pad_sec: float = 0.0,
) -> str:
    """Build a sample-rate-safe FFmpeg audio filtergraph (`loudnorm -> aresample=48000 [-> apad]`).

    FFmpeg's `loudnorm` internally upsamples `48 kHz` inputs to `192 kHz` (`4x`). Placing `aresample=48000`
    immediately after `loudnorm` prevents sample-based `atrim` filters from truncating dialogue to `25%`
    duration, and placing `apad` AFTER `aresample` prevents silence padding from inflating speech gain.
    """
    chain = [
        f"highpass=f={int(highpass_hz)}",
        f"loudnorm=I={target_lufs:.1f}:TP={true_peak_db:.1f}:LRA={lra:.1f}",
        f"aresample={int(sample_rate_hz)}",
    ]
    if post_pad_sec > 0.0:
        chain.append(f"apad=pad_dur={post_pad_sec:.2f}")
    return ",".join(chain)


def assert_safe_loudnorm_filtergraph(filtergraph: str, allow_short_line_lookahead_pad: bool = False) -> None:
    """Validate an FFmpeg `-af` string against the `192 kHz` `loudnorm` truncation & pre-`apad` inflation bugs."""
    stages = [s.strip() for s in filtergraph.split(",") if s.strip()]
    loudnorm_idxs = [i for i, s in enumerate(stages) if s.startswith("loudnorm")]
    if not loudnorm_idxs:
        return

    for idx in loudnorm_idxs:
        # 1. Must be followed immediately by aresample=48000 before any sample-based atrim
        later = stages[idx + 1 :]
        has_aresample_first = bool(later and later[0].startswith("aresample="))
        has_sample_atrim = any("end_sample" in s or "start_sample" in s for s in later)
        if not has_aresample_first:
            if has_sample_atrim:
                raise ValueError(
                    "LOUDNORM_192KHZ_ATRIM_TRUNCATION: sample-based atrim follows loudnorm without immediate aresample=48000."
                )
            raise ValueError("LOUDNORM_MISSING_IMMEDIATE_ARESAMPLE: place aresample=48000 immediately after loudnorm.")

        # 2. Ban pre-loudnorm silence padding unless explicitly bounded by exact post-aresample duration atrim
        earlier = stages[:idx]
        has_pre_apad = any(s.startswith("apad") for s in earlier)
        has_exact_time_atrim = any(re.match(r"^atrim=0:[0-9.]+$", s) for s in later)
        if has_pre_apad and not (allow_short_line_lookahead_pad and has_exact_time_atrim):
            raise ValueError(
                "PRE_LOUDNORM_APAD_INFLATION_BAN: apad before clip-wide loudnorm inflates active speech by +3.8 dB."
            )
