"""Environment-driven runtime settings for Stagecraft-MLX (`STAGECRAFT_*`)."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class OptFlowWorkerNode(BaseModel):
    """Remote SSH or local worker endpoint for `24p -> 60p` bidirectional optical-flow sharding."""

    name: str
    host: str = "LOCAL"
    ffmpeg_bin: str = "ffmpeg"
    nice_prefix: str = "nice -n 15"
    slots: int = Field(default=2, ge=1, le=32)
    max_load_1m: float | None = Field(default=None, gt=0.0)


class StagecraftSettings(BaseSettings):
    """Unified settings loaded from environment variables or `.env` (zero hardcoded personal paths)."""

    model_config = SettingsConfigDict(
        env_prefix="STAGECRAFT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"
    xmllint_bin: str = "xmllint"
    fcpxml_dtd_dir: Path = Path(
        "/Applications/Final Cut Pro.app/Contents/Frameworks/Interchange.framework/Versions/A/Resources"
    )

    # Apple Silicon MLX 33B bf16 inference defaults
    mlx_python: Path = Path("python3")
    mlx_generate_script: Path = Path("generate_staged.py")
    mlx_dit_33b_path: Path = Path("models/upstream-33b-bf16/FL2VA/transformer")
    mlx_compact_root: Path = Path("models/ddalcu-q8")
    mlx_text_config: Path = Path("models/upstream-meta/FL2VA/text_encoder/config.json")

    wired_memory_gb: int = Field(default=180, ge=16, le=512)
    memory_limit_gb: int = Field(default=220, ge=24, le=512)
    native_steps: int = Field(default=17, ge=2, le=64)
    reference_size: int = Field(default=768, ge=512, le=768)
    native_width: int = 1344
    native_height: int = 768
    master_width: int = 2560
    master_height: int = 1440

    # Broadcast audio & RVC thresholds
    sample_rate_hz: int = 48000
    clip_bake_lufs: float = -18.0
    episode_speech_lufs: float = -16.80
    peak_ceiling_dbfs: float = -1.00
    min_rvc_dataset_sec: float = 300.0
    max_pause_hum_dbfs: float = -38.0
    max_syllables_per_sec: float = 4.6
    speech_breath_pad_sec: float = 1.10

    # Cloud burst cost estimator defaults (96 GB Server GPU)
    cloud_gpu_hourly_usd: float = 1.69
    cloud_volume_floor_usd: float = 5.00
    local_min_per_video_clip: float = 16.5
    local_min_per_kv_revoice: float = 0.70
    cloud_min_per_clip_per_gpu: float = 4.2

    # Cooperative OS lock files
    metal_lock_path: Path = Path("/tmp/stagecraft_metal_gpu.lock")
    priority_lease_lock_path: Path = Path("/tmp/stagecraft_priority_pipeline.lock")
    priority_lease_meta_path: Path = Path("/tmp/stagecraft_priority_pipeline.json")

    optflow_workers: list[OptFlowWorkerNode] = Field(default_factory=list)
