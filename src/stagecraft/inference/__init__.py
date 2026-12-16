"""Apple Silicon MLX 33B bf16 inference routing, OS flock pipeline leases, FL2VA seamless bridges, and 60p optical-flow sharding."""

from stagecraft.inference.bridge_fl2va import (
    SilentFL2VABridgeSpec,
    SpeakingAnchorSegment,
    apply_cosine_envelope,
    ease_bridge_seams,
    plan_fl2va_silent_bridge,
    quantize_h3_bridge_frames,
    read_wav_stereo_f32,
    write_wav_stereo_f32,
)
from stagecraft.inference.fleet_optflow import (
    MINTERPOLATE_60P_FILTER,
    build_60p_optflow_ffmpeg_command,
    select_available_optflow_worker,
)
from stagecraft.inference.lease import StudioPipelineLease, ancestor_pids, is_external_priority_lease_held
from stagecraft.inference.mlx_engine import (
    build_kv_surgical_revoice_command,
    build_mlx_video_render_command,
    select_cloud_checkpoint_type,
)

__all__ = [
    "MINTERPOLATE_60P_FILTER",
    "SilentFL2VABridgeSpec",
    "SpeakingAnchorSegment",
    "StudioPipelineLease",
    "ancestor_pids",
    "apply_cosine_envelope",
    "build_60p_optflow_ffmpeg_command",
    "build_kv_surgical_revoice_command",
    "build_mlx_video_render_command",
    "ease_bridge_seams",
    "is_external_priority_lease_held",
    "plan_fl2va_silent_bridge",
    "quantize_h3_bridge_frames",
    "read_wav_stereo_f32",
    "select_available_optflow_worker",
    "select_cloud_checkpoint_type",
    "write_wav_stereo_f32",
]
