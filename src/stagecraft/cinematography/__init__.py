"""Computational cinematography: 3D pinhole frustums, 180-degree continuity auditing, eyeline blueprints, and shallow-DoF set locking."""

from stagecraft.cinematography.audit_180 import Audit180Report, audit_episode_dialogue_180
from stagecraft.cinematography.compositor_3d import (
    apply_diffuse_contact_shadows,
    extract_object_id_mask,
    is_anatomical_side_visible,
    sort_actors_back_to_front,
)
from stagecraft.cinematography.eyeline_drawer import (
    OnFrameGazeVector,
    OverheadActorSpec,
    OverheadRaySpec,
    ShotEyelineSpec,
    render_onframe_eyeline_storyboard,
    render_overhead_eyeline_blueprint,
)
from stagecraft.cinematography.geometry_3d import (
    actor_face_resolvable_in_lens,
    audit_layer1_kinematics,
    clamp_state_swap_outside_roi,
    compute_anatomical_neck_turn_deg,
    compute_straight_table_screen_slope_deg,
    project_3d_point_pinhole,
    verify_neck_turn_reciprocity,
    verify_straight_table_eye_level,
)
from stagecraft.cinematography.set_lock import (
    apply_elliptical_subject_bokeh,
    draw_4mm_insignia_rgba,
    measure_background_dof_ratio,
    normalize_collar_insignia_4mm,
)

__all__ = [
    "Audit180Report",
    "OnFrameGazeVector",
    "OverheadActorSpec",
    "OverheadRaySpec",
    "ShotEyelineSpec",
    "actor_face_resolvable_in_lens",
    "apply_diffuse_contact_shadows",
    "apply_elliptical_subject_bokeh",
    "audit_episode_dialogue_180",
    "audit_layer1_kinematics",
    "clamp_state_swap_outside_roi",
    "compute_anatomical_neck_turn_deg",
    "compute_straight_table_screen_slope_deg",
    "draw_4mm_insignia_rgba",
    "extract_object_id_mask",
    "is_anatomical_side_visible",
    "measure_background_dof_ratio",
    "normalize_collar_insignia_4mm",
    "project_3d_point_pinhole",
    "render_onframe_eyeline_storyboard",
    "render_overhead_eyeline_blueprint",
    "sort_actors_back_to_front",
    "verify_neck_turn_reciprocity",
    "verify_straight_table_eye_level",
]
