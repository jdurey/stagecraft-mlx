"""3D Pinhole Projection, Anatomical Neck-Turn Reciprocity, Straight-Table V-Kink Geometry & Layer 1 Kinematics."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from stagecraft.schemas.manifest import Camera3DSpec, EpisodeManifest, PostureType, ShotTask

SENSOR_WIDTH_MM = 36.0
SENSOR_HEIGHT_MM = 20.25  # Full-frame 16:9 aperture
MAX_WALK_SPEED_MPS = 1.35
MIN_POSTURE_TRANSITION_SEC = 1.80
MIN_ASIDE_EARSHOT_DIST_M = 2.00


def wrap_angle_deg(angle_deg: float) -> float:
    """Wrap any angle in degrees into `[-180.0, 180.0)`."""
    return ((float(angle_deg) + 180.0) % 360.0) - 180.0


def project_3d_point_pinhole(
    point_xyz: tuple[float, float, float],
    camera: Camera3DSpec,
) -> tuple[float, float, float]:
    """Project world `(X, Y, Z)` meters through a `36.0 x 20.25 mm` 16:9 pinhole camera -> `(u, v, depth_m)`."""
    cam_pos = np.asarray(camera.pos, dtype=np.float64)
    cam_look = np.asarray(camera.look, dtype=np.float64)
    fwd = cam_look - cam_pos
    fwd /= float(np.linalg.norm(fwd)) + 1e-9

    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, world_up)
    right_norm = float(np.linalg.norm(right))
    if right_norm < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right /= right_norm
    up = np.cross(right, fwd)

    rel = np.asarray(point_xyz, dtype=np.float64) - cam_pos
    depth = float(np.dot(rel, fwd))
    if depth <= 0.05:
        return (-9.0, -9.0, depth)

    u = 0.5 + (float(np.dot(rel, right)) / depth) * (camera.lens_mm / SENSOR_WIDTH_MM)
    v = 0.5 - (float(np.dot(rel, up)) / depth) * (camera.lens_mm / SENSOR_HEIGHT_MM)
    return (u, v, depth)


def actor_face_resolvable_in_lens(
    shot: ShotTask,
    camera: Camera3DSpec,
    actor_id: str,
    actor_height_m: float = 1.78,
) -> bool:
    """True iff the actor projects inside `[0.03..0.97]` of the 16:9 sensor and within `2.4x` focus on `>=85mm`."""
    pose = shot.actors_3d.get(actor_id)
    if pose is None:
        return False
    eye_z = actor_height_m * (0.68 if pose.posture == PostureType.SIT else 0.91)
    head_xyz = (pose.pos[0], pose.pos[1], eye_z)

    cam_pos = np.asarray(camera.pos, dtype=np.float64)
    cam_look = np.asarray(camera.look, dtype=np.float64)
    d_focus = float(np.linalg.norm(cam_look - cam_pos))
    d_actor = float(np.linalg.norm(np.asarray(head_xyz, dtype=np.float64) - cam_pos))
    if camera.lens_mm >= 85.0 and d_actor > 2.4 * max(0.8, d_focus):
        return False

    u, v, depth = project_3d_point_pinhole(head_xyz, camera)
    if depth <= 0.25:
        return False
    return 0.03 <= u <= 0.97 and 0.03 <= v <= 0.97


def compute_anatomical_neck_turn_deg(torso_yaw_deg: float, gaze_yaw_deg: float) -> float:
    """Return signed anatomical neck rotation `gaze_yaw - torso_yaw` in `[-180, 180)`.

    Positive = turning toward the actor's anatomical LEFT (counter-clockwise in XY);
    Negative = turning toward the actor's anatomical RIGHT (clockwise in XY).
    """
    return wrap_angle_deg(gaze_yaw_deg - torso_yaw_deg)


def verify_neck_turn_reciprocity(
    torso_a_deg: float,
    gaze_a_deg: float,
    torso_b_deg: float,
    gaze_b_deg: float,
    min_turn_deg: float = 5.0,
) -> tuple[bool, dict[str, float]]:
    """Verify the Universal 3D Anatomical Neck-Turn Reciprocity Law for opposing speakers.

    When Speaker A's chair faces `+F` and Speaker B's chair faces `-F` (`~180 deg` apart),
    gazing across the room along an oblique sightline requires BOTH speakers to turn their
    necks in the SAME anatomical direction (both anatomical LEFT or both anatomical RIGHT).
    """
    neck_a = compute_anatomical_neck_turn_deg(torso_a_deg, gaze_a_deg)
    neck_b = compute_anatomical_neck_turn_deg(torso_b_deg, gaze_b_deg)
    metrics = {"neck_a_deg": round(neck_a, 2), "neck_b_deg": round(neck_b, 2)}
    if abs(neck_a) < min_turn_deg and abs(neck_b) < min_turn_deg:
        return True, metrics
    same_sign = (neck_a * neck_b) > 0.0
    return same_sign, metrics


def compute_straight_table_screen_slope_deg(camera_pitch_deg: float, camera_yaw_deg: float) -> float:
    """Compute apparent 2D screen-space tilt angle (degrees) of a horizontal straight table edge.

    Follows pinhole horizon geometry: `tan(alpha) = tan(pitch) * sin(yaw)`.
    """
    slope = math.tan(math.radians(camera_pitch_deg)) * math.sin(math.radians(camera_yaw_deg))
    return math.degrees(math.atan(slope))


def verify_straight_table_eye_level(
    camera_pitch_deg: float,
    camera_yaw_deg: float,
    max_table_tilt_deg: float = 2.0,
) -> tuple[bool, float]:
    """Enforce low seated eye-level (`<= 2.0 deg` apparent tabletop tilt) to eliminate reverse-cut V-kinks."""
    tilt_deg = abs(compute_straight_table_screen_slope_deg(camera_pitch_deg, camera_yaw_deg))
    return tilt_deg <= max_table_tilt_deg, round(tilt_deg, 3)


def clamp_state_swap_outside_roi(
    base_rgb: np.ndarray,
    edited_rgb: np.ndarray,
    roi_xyxy: tuple[int, int, int, int],
    feather_px: int = 6,
) -> np.ndarray:
    """Clamp localized state-swap edits strictly inside `roi_xyxy` so exterior pixels maintain `MSE == 0.0`."""
    if base_rgb.shape != edited_rgb.shape:
        raise ValueError(f"Shape mismatch: {base_rgb.shape} vs {edited_rgb.shape}")
    h, w = base_rgb.shape[:2]
    x0, y0, x1, y1 = (
        max(0, min(w, int(roi_xyxy[0]))),
        max(0, min(h, int(roi_xyxy[1]))),
        max(0, min(w, int(roi_xyxy[2]))),
        max(0, min(h, int(roi_xyxy[3]))),
    )
    out = base_rgb.copy()
    if x1 <= x0 or y1 <= y0:
        return out

    roi_h, roi_w = y1 - y0, x1 - x0
    alpha = np.ones((roi_h, roi_w), dtype=np.float32)
    if feather_px > 0 and roi_h > feather_px * 2 and roi_w > feather_px * 2:
        ramp_y = np.minimum(np.arange(roi_h), np.arange(roi_h)[::-1]).astype(np.float32)
        ramp_x = np.minimum(np.arange(roi_w), np.arange(roi_w)[::-1]).astype(np.float32)
        alpha_y = np.clip(ramp_y / float(feather_px), 0.0, 1.0)[:, None]
        alpha_x = np.clip(ramp_x / float(feather_px), 0.0, 1.0)[None, :]
        alpha = cv2.GaussianBlur(alpha_y * alpha_x, (0, 0), sigmaX=max(0.8, feather_px * 0.25))
        # Enforce strict 0.0 boundary ring so outside-ROI MSE stays identically 0.0
        alpha[0, :] = 0.0
        alpha[-1, :] = 0.0
        alpha[:, 0] = 0.0
        alpha[:, -1] = 0.0

    blended = (
        alpha[:, :, None] * edited_rgb[y0:y1, x0:x1].astype(np.float32)
        + (1.0 - alpha[:, :, None]) * base_rgb[y0:y1, x0:x1].astype(np.float32)
    )
    out[y0:y1, x0:x1] = np.clip(np.round(blended), 0, 255).astype(np.uint8)
    return out


def audit_layer1_kinematics(
    manifest: EpisodeManifest,
    max_walk_mps: float = MAX_WALK_SPEED_MPS,
    min_posture_sec: float = MIN_POSTURE_TRANSITION_SEC,
    min_earshot_m: float = MIN_ASIDE_EARSHOT_DIST_M,
) -> dict[str, Any]:
    """Layer 1 physical continuity firewall: actor speed, posture transitions, earshot, and camera jump-cuts."""
    violations: list[dict[str, Any]] = []
    prev_shot: ShotTask | None = None

    for shot in manifest.shots:
        if shot.is_exterior:
            prev_shot = None
            continue

        if prev_shot is not None:
            if (
                shot.cam_id
                and prev_shot.cam_id
                and shot.cam_id == prev_shot.cam_id
                and not shot.allow_same_cam_state_cut
                and shot.continuous_group is None
            ):
                violations.append(
                    {
                        "shot_id": shot.shot_id,
                        "rule": "BACK_TO_BACK_CAMERA_JUMP_CUT",
                        "detail": f"Consecutive shots {prev_shot.shot_id} -> {shot.shot_id} reuse camera '{shot.cam_id}'.",
                    }
                )

            for aid, pose in shot.actors_3d.items():
                if aid not in prev_shot.actors_3d:
                    continue
                prev_pose = prev_shot.actors_3d[aid]
                dist = math.hypot(pose.pos[0] - prev_pose.pos[0], pose.pos[1] - prev_pose.pos[1])
                speed = dist / max(0.25, prev_shot.duration_24p_sec)
                if dist > 0.35 and speed > max_walk_mps and not shot.bridged_walk:
                    violations.append(
                        {
                            "shot_id": shot.shot_id,
                            "actor": aid,
                            "rule": "ACTOR_TELEPORT_SPEED_EXCEEDED",
                            "detail": f"{aid} moved {dist:.2f}m at {speed:.2f}m/s (> {max_walk_mps:.2f}m/s).",
                        }
                    )
                if prev_pose.posture != pose.posture and shot.duration_24p_sec < min_posture_sec:
                    violations.append(
                        {
                            "shot_id": shot.shot_id,
                            "actor": aid,
                            "rule": "INSTANT_POSTURE_SWAP",
                            "detail": (
                                f"{aid} changed {prev_pose.posture} -> {pose.posture} in "
                                f"{shot.duration_24p_sec:.2f}s (< {min_posture_sec:.2f}s)."
                            ),
                        }
                    )

        aside_target = shot.third_person_aside_about
        if (
            aside_target
            and shot.speaker in shot.actors_3d
            and aside_target in shot.actors_3d
        ):
            sp = shot.actors_3d[shot.speaker].pos
            tp = shot.actors_3d[aside_target].pos
            d_ear = math.hypot(sp[0] - tp[0], sp[1] - tp[1])
            if d_ear < min_earshot_m:
                violations.append(
                    {
                        "shot_id": shot.shot_id,
                        "rule": "THIRD_PERSON_ASIDE_WITHIN_EARSHOT",
                        "detail": f"{shot.speaker} speaks aside about {aside_target} at {d_ear:.2f}m (< {min_earshot_m:.2f}m).",
                    }
                )

        prev_shot = shot

    return {
        "layer": 1,
        "passed": len(violations) == 0,
        "shot_count": len(manifest.shots),
        "violations": violations,
    }
