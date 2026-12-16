"""Distributed `24p -> 60p` Bidirectional Optical-Flow Pre-Baker & Load-Guarded Worker Selection."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

from stagecraft.audio.dsp import build_clip_loudnorm_filter
from stagecraft.config import OptFlowWorkerNode
from stagecraft.schemas.manifest import ConditioningMode

MINTERPOLATE_60P_FILTER = "minterpolate=fps=60:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1"
NON_OPTFLOW_MODES = {ConditioningMode.PIL_PROP_INSERT}


def build_60p_optflow_ffmpeg_command(
    src_mp4: Path,
    out_mov: Path,
    render_mode: ConditioningMode = ConditioningMode.TOMATER_REF2VA,
    upgraded_wav_48k: Path | None = None,
    is_silent: bool = False,
    ffmpeg_bin: str = "ffmpeg",
    master_width: int = 2560,
    master_height: int = 1440,
    clip_lufs: float = -18.0,
    tail_clone_sec: float = 0.75,
) -> list[str]:
    """Build a clean `2560x1440 @ 60.00 fps` ProRes 422 `.mov` bake command (`0` per-clip CRT noise baked in).

    CRT tape noise is never baked per-clip on 60p timelines so motion vectors stay clean and Final Cut Pro
    can apply a single top-lane (`Lane +3`) Motion Adjustment Layer across the entire episode.
    """
    fps_chain = "fps=60" if render_mode in NON_OPTFLOW_MODES else MINTERPOLATE_60P_FILTER
    vf = (
        f"scale={master_width}:{master_height}:flags=lanczos+accurate_rnd,"
        f"{fps_chain},"
        f"tpad=stop_mode=clone:stop_duration={tail_clone_sec:.2f}"
    )

    cmd = [ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-y", "-i", str(src_mp4)]
    audio_input_idx = 0
    if upgraded_wav_48k is not None:
        cmd.extend(["-i", str(upgraded_wav_48k)])
        audio_input_idx = 1

    if is_silent:
        cmd.extend(
            [
                "-f",
                "lavfi",
                "-i",
                "anullsrc=channel_layout=stereo:sample_rate=48000",
                "-map",
                "0:v:0",
                "-map",
                f"{audio_input_idx + 1}:a:0",
                "-shortest",
                "-vf",
                vf,
            ]
        )
    else:
        af = build_clip_loudnorm_filter(target_lufs=clip_lufs, sample_rate_hz=48000, post_pad_sec=tail_clone_sec)
        cmd.extend(
            [
                "-map",
                "0:v:0",
                "-map",
                f"{audio_input_idx}:a:0",
                "-vf",
                vf,
                "-af",
                af,
            ]
        )

    cmd.extend(
        [
            "-r",
            "60",
            "-fps_mode",
            "cfr",
            "-c:v",
            "prores_ks",
            "-profile:v",
            "2",
            "-pix_fmt",
            "yuv422p10le",
            "-c:a",
            "pcm_s24le",
            "-ar",
            "48000",
            "-ac",
            "2",
            str(out_mov),
        ]
    )
    return cmd


def select_available_optflow_worker(
    workers: Sequence[OptFlowWorkerNode],
    load_probe_fn: Callable[[OptFlowWorkerNode], float | None] | None = None,
) -> OptFlowWorkerNode:
    """Select the highest-capacity healthy worker respecting `max_load_1m` guards (e.g. live broadcast hosts)."""
    for node in workers:
        if node.max_load_1m is not None and load_probe_fn is not None:
            cur_load = load_probe_fn(node)
            if cur_load is None or cur_load > node.max_load_1m:
                continue
        return node
    return OptFlowWorkerNode(name="local_fallback", host="LOCAL", ffmpeg_bin="ffmpeg", nice_prefix="nice -n 15", slots=2)
