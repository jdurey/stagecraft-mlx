"""Non-destructive Final Cut Pro (`FCPXML 1.11..1.15`) compilation, waveform/optical action-trimming, speech-gated voice leveling, and Apple DTD validation."""

from stagecraft.fcpxml.action_trim import (
    analyze_clip_action_trim,
    frames_to_fcpxml_time,
    insert_lane1_reaction_bridge_no_overlap,
    render_post_trim_verification_sheet,
)
from stagecraft.fcpxml.compiler import (
    TimelineClipSpec,
    compile_episode_fcpxml,
    frac_seconds,
    insert_adjust_volume_dtd_safe,
    normalize_fcpxml_dialogue_lufs,
    shift_node_gain_db,
    validate_fcpxml_dtd,
)

__all__ = [
    "TimelineClipSpec",
    "analyze_clip_action_trim",
    "compile_episode_fcpxml",
    "frac_seconds",
    "frames_to_fcpxml_time",
    "insert_adjust_volume_dtd_safe",
    "insert_lane1_reaction_bridge_no_overlap",
    "normalize_fcpxml_dialogue_lufs",
    "render_post_trim_verification_sheet",
    "shift_node_gain_db",
    "validate_fcpxml_dtd",
]
