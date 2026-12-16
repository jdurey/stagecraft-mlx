"""3D Z-Buffer Object-ID Compositing, Ray-Traced Contact Shadow Extraction & Anatomical Chirality Gating.

Implements the deterministic 3D soundstage compositing math pairing ray-traced empty/posed room passes
with per-actor neural foreground alpha mattes while guaranteeing `MSE == 0.0` across protected set fixtures.
"""

from __future__ import annotations

import math

import numpy as np

from stagecraft.schemas.manifest import ActorPose3D, Camera3DSpec


def extract_object_id_mask(
    objid_rgb: np.ndarray,
    target_rgb: tuple[int, int, int],
    tolerance: int = 4,
) -> np.ndarray:
    """Extract a boolean pixel mask from an un-antialiased Z-buffer Object-ID pass."""
    target = np.asarray(target_rgb, dtype=np.int16)[None, None, :]
    diff = np.max(np.abs(objid_rgb.astype(np.int16) - target), axis=2)
    return diff <= int(tolerance)


def sort_actors_back_to_front(
    actors_3d: dict[str, ActorPose3D],
    camera: Camera3DSpec,
    actor_heights_m: dict[str, float] | None = None,
) -> list[tuple[str, float]]:
    """Sort visible actors strictly BACK-TO-FRONT (descending Euclidean distance to camera center)."""
    heights = actor_heights_m or {}
    cam_pos = np.asarray(camera.pos, dtype=np.float64)
    ranked: list[tuple[str, float]] = []
    for actor_id, pose in actors_3d.items():
        h = float(heights.get(actor_id, 1.78))
        z_mid = h * 0.55
        pt = np.array([pose.pos[0], pose.pos[1], z_mid], dtype=np.float64)
        dist = float(np.linalg.norm(pt - cam_pos))
        ranked.append((actor_id, round(dist, 4)))
    ranked.sort(key=lambda item: (-item[1], item[0]))
    return ranked


def apply_diffuse_contact_shadows(
    empty_set_rgb: np.ndarray,
    posed_proxy_rgb: np.ndarray,
    actor_union_mask: np.ndarray,
    protected_fixture_mask: np.ndarray | None = None,
    min_shadow_gain: float = 0.38,
) -> np.ndarray:
    """Transfer ray-traced diffuse floor/chair/table contact shadows (`Posed / Empty`) onto `empty_set_rgb`
    while clamping `protected_fixture_mask` pixels to exact `MSE == 0.0` permanence.
    """
    if empty_set_rgb.shape != posed_proxy_rgb.shape:
        raise ValueError("empty_set_rgb and posed_proxy_rgb must have identical dimensions.")

    empty_f = empty_set_rgb.astype(np.float32)
    posed_f = posed_proxy_rgb.astype(np.float32)

    ratio = np.clip(posed_f / np.maximum(empty_f, 1.0), float(min_shadow_gain), 1.0)
    receive_mask = (~actor_union_mask).copy()
    if protected_fixture_mask is not None:
        receive_mask &= ~protected_fixture_mask

    out = empty_f.copy()
    out[receive_mask] = np.clip(np.round(empty_f[receive_mask] * ratio[receive_mask]), 0, 255)
    if protected_fixture_mask is not None:
        out[protected_fixture_mask] = empty_f[protected_fixture_mask]
    return out.astype(np.uint8)


def is_anatomical_side_visible(
    actor_xy: tuple[float, float],
    torso_yaw_deg: float,
    camera: Camera3DSpec,
    side: str = "RIGHT",
    min_dot: float = -0.10,
) -> tuple[bool, float]:
    """True iff an actor's anatomical `LEFT` or `RIGHT` side faces the camera (`dot(normal, to_cam) >= min_dot`).

    Prevents asymmetrical accessories (single-ear headsets, side holsters, asymmetrical lapel pins) from
    hallucinating onto the opposite side of the body on reverse camera angles.
    """
    yaw_rad = math.radians(float(torso_yaw_deg))
    # Forward unit vector in XY: (cos(yaw), sin(yaw))
    # Anatomical LEFT normal: (-sin(yaw), cos(yaw)); Anatomical RIGHT normal: (sin(yaw), -cos(yaw))
    if side.upper() == "RIGHT":
        normal_xy = np.array([math.sin(yaw_rad), -math.cos(yaw_rad)], dtype=np.float64)
    elif side.upper() == "LEFT":
        normal_xy = np.array([-math.sin(yaw_rad), math.cos(yaw_rad)], dtype=np.float64)
    else:
        raise ValueError(f"side must be 'LEFT' or 'RIGHT', got '{side}'.")

    to_cam_xy = np.array([camera.pos[0] - actor_xy[0], camera.pos[1] - actor_xy[1]], dtype=np.float64)
    norm = float(np.linalg.norm(to_cam_xy))
    if norm < 1e-6:
        return False, 0.0
    to_cam_xy /= norm

    dot_val = float(np.dot(normal_xy, to_cam_xy))
    return dot_val >= min_dot, round(dot_val, 4)
