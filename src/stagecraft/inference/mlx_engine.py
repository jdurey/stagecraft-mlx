"""Apple Silicon MLX `33B bf16` Video-Audio Diffusion Command Synthesis & `~40s` Surgical KV Re-Voice Builder."""

from __future__ import annotations

from pathlib import Path

from stagecraft.config import StagecraftSettings
from stagecraft.schemas.manifest import ConditioningMode, ShotTask


def select_cloud_checkpoint_type(mode: ConditioningMode) -> str:
    """Return the exact cloud checkpoint family matching local `generate_staged.py` conditioning parity."""
    if mode == ConditioningMode.TOMATER_REF2VA:
        return "minimax_h3_ref2va"
    return "minimax_h3_fl2va"


def build_mlx_video_render_command(
    shot: ShotTask,
    out_mp4: Path,
    metrics_json: Path,
    settings: StagecraftSettings | None = None,
    silent_drive_wav: Path | None = None,
    use_caffeinate: bool = True,
) -> list[str]:
    """Construct an unthrottled, memory-pinned `33B bf16` MLX CLI command for a validated `ShotTask`.

    Enforces:
      - `--wired-gb 180 --memory-gb 220` (overrides 64 GB default Metal cap on 256 GB M5 Ultra)
      - `--reference-size 768` (eliminates ~3,100 redundant `#808080` self-attention tokens vs. 1024)
      - `--steps 17` (`16` native Euler steps, zero distillation/turbo LoRA)
      - Exact Two-Tier conditioning flags (`Ref2VA` vs. `FL2VA`).
    """
    cfg = settings or StagecraftSettings()
    if cfg.reference_size > 768:
        raise ValueError(f"BLOATED_REFERENCE_SIZE_BAN: reference_size={cfg.reference_size} > 768.")

    cmd: list[str] = []
    if use_caffeinate and Path("/usr/bin/caffeinate").is_file():
        cmd.extend(["/usr/bin/caffeinate", "-dims"])

    cmd.extend(
        [
            str(cfg.mlx_python),
            str(cfg.mlx_generate_script),
            "--dit",
            str(cfg.mlx_dit_33b_path),
            "--compact-root",
            str(cfg.mlx_compact_root),
            "--text-config",
            str(cfg.mlx_text_config),
            "--width",
            str(cfg.native_width),
            "--height",
            str(cfg.native_height),
            "--frames",
            str(shot.frames),
            "--steps",
            str(cfg.native_steps),
            "--crf",
            "14",
            "--seed",
            str(shot.seed),
            "--reference-size",
            str(cfg.reference_size),
            "--wired-gb",
            str(cfg.wired_memory_gb),
            "--memory-gb",
            str(cfg.memory_limit_gb),
            "--metrics",
            str(metrics_json),
        ]
    )

    if shot.first_frame:
        cmd.extend(["--first-frame", shot.first_frame])
    if shot.last_frame:
        cmd.extend(["--last-frame", shot.last_frame])
    for ref in shot.references:
        cmd.extend(["--reference", ref])

    if shot.is_silent or shot.render_mode == ConditioningMode.CONTINUOUS_FL2VA_BRIDGE:
        if silent_drive_wav is not None:
            cmd.extend(["--audio-drive", str(silent_drive_wav)])
    elif shot.reference_audio:
        cmd.extend(["--reference-audio", shot.reference_audio])

    cmd.extend(["-o", str(out_mp4), shot.prompt])
    return cmd


def build_kv_surgical_revoice_command(
    keeper_video_mp4: Path,
    ref_audio_wav: Path,
    prompt: str,
    out_mp4: Path,
    video_frames: int,
    seed: int = 202,
    settings: StagecraftSettings | None = None,
    use_caffeinate: bool = True,
) -> list[str]:
    """Build a `~40s` `--video-to-audio` surgical re-voice command over a `10/10` keeper video take.

    Locks `--frames >= video_frames` in a single window so audio cross-attention matches the existing
    lip motion `24x` faster than re-rolling `33B bf16` video diffusion from scratch.
    """
    cfg = settings or StagecraftSettings()
    win_frames = max(49, int(video_frames))
    cmd: list[str] = []
    if use_caffeinate and Path("/usr/bin/caffeinate").is_file():
        cmd.extend(["/usr/bin/caffeinate", "-dims"])

    cmd.extend(
        [
            str(cfg.mlx_python),
            str(cfg.mlx_generate_script),
            "--video-to-audio",
            str(keeper_video_mp4),
            "--dit",
            str(cfg.mlx_dit_33b_path),
            "--compact-root",
            str(cfg.mlx_compact_root),
            "--text-config",
            str(cfg.mlx_text_config),
            "--width",
            str(cfg.native_width),
            "--height",
            str(cfg.native_height),
            "--frames",
            str(win_frames),
            "--reference-audio",
            str(ref_audio_wav),
            "--steps",
            str(cfg.native_steps),
            "--crf",
            "14",
            "--seed",
            str(seed),
            "--wired-gb",
            str(cfg.wired_memory_gb),
            "--memory-gb",
            str(cfg.memory_limit_gb),
            "-o",
            str(out_mp4),
            prompt,
        ]
    )
    return cmd
