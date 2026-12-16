"""Tests for 3D Z-buffer compositing, ray-traced contact shadow shielding, chirality gating, and 60p optflow routing."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from stagecraft.cinematography.compositor_3d import (
    apply_diffuse_contact_shadows,
    extract_object_id_mask,
    is_anatomical_side_visible,
    sort_actors_back_to_front,
)
from stagecraft.config import OptFlowWorkerNode
from stagecraft.fcpxml.action_trim import render_post_trim_verification_sheet
from stagecraft.inference.fleet_optflow import (
    MINTERPOLATE_60P_FILTER,
    build_60p_optflow_ffmpeg_command,
    select_available_optflow_worker,
)
from stagecraft.schemas.manifest import ActorPose3D, Camera3DSpec, ConditioningMode, PostureType


def test_zbuffer_object_id_mask_and_back_to_front_depth_order() -> None:
    objid = np.zeros((64, 64, 3), dtype=np.uint8)
    objid[10:30, 15:40] = (0, 204, 68)
    mask = extract_object_id_mask(objid, (0, 204, 68), tolerance=2)
    assert int(mask.sum()) == 20 * 25

    cam = Camera3DSpec(cam_id="c1", pos=(0.0, -3.0, 1.3), look=(0.0, 0.0, 1.2), lens_mm=50.0)
    actors = {
        "FOREGROUND": ActorPose3D(pos=(0.0, -1.0), posture=PostureType.SIT),
        "MIDGROUND": ActorPose3D(pos=(0.5, 0.5), posture=PostureType.SIT),
        "BACKGROUND": ActorPose3D(pos=(-0.4, 2.8), posture=PostureType.STAND),
    }
    ordered = [aid for aid, _ in sort_actors_back_to_front(actors, cam)]
    assert ordered == ["BACKGROUND", "MIDGROUND", "FOREGROUND"]


def test_raytraced_contact_shadows_preserve_zero_mse_on_protected_fixtures() -> None:
    empty_set = np.full((80, 100, 3), 180, dtype=np.uint8)
    posed_proxy = empty_set.copy()
    # Floor shadow darkens lower center; stray proxy bounce also touches protected graphic panel at top-right
    posed_proxy[50:75, 30:70] = 110
    posed_proxy[5:25, 70:95] = 95

    actor_mask = np.zeros((80, 100), dtype=bool)
    actor_mask[20:50, 40:60] = True
    panel_mask = np.zeros((80, 100), dtype=bool)
    panel_mask[5:25, 70:95] = True

    shadowed = apply_diffuse_contact_shadows(
        empty_set,
        posed_proxy,
        actor_union_mask=actor_mask,
        protected_fixture_mask=panel_mask,
    )
    # Floor receives diffuse contact shadow
    assert int(shadowed[60, 50, 0]) == 110
    # Protected graphic panel maintains exact MSE == 0.0 against empty_set
    mse_panel = float(np.mean((shadowed[panel_mask].astype(np.float64) - empty_set[panel_mask].astype(np.float64)) ** 2))
    assert mse_panel == 0.0


def test_anatomical_chirality_visibility_prevents_opposite_ear_bleed() -> None:
    # Actor at (0, 0) facing North (+90 deg): anatomical RIGHT faces East (+X), anatomical LEFT faces West (-X)
    cam_east = Camera3DSpec(cam_id="east", pos=(2.5, 0.0, 1.3), look=(0.0, 0.0, 1.3), lens_mm=85.0)
    cam_west = Camera3DSpec(cam_id="west", pos=(-2.5, 0.0, 1.3), look=(0.0, 0.0, 1.3), lens_mm=85.0)

    vis_r_east, dot_re = is_anatomical_side_visible((0.0, 0.0), 90.0, cam_east, side="RIGHT")
    vis_r_west, dot_rw = is_anatomical_side_visible((0.0, 0.0), 90.0, cam_west, side="RIGHT")
    assert vis_r_east is True and dot_re > 0.95
    assert vis_r_west is False and dot_rw < -0.95


def test_60p_optflow_command_builder_and_load_guarded_worker_selection(tmp_path: Path) -> None:
    cmd_live = build_60p_optflow_ffmpeg_command(
        src_mp4=tmp_path / "s01.mp4",
        out_mov=tmp_path / "s01_1440p60.mov",
        render_mode=ConditioningMode.TOMATER_REF2VA,
    )
    cmd_str = " ".join(cmd_live)
    assert MINTERPOLATE_60P_FILTER in cmd_str
    assert "aresample=48000" in cmd_str
    assert "prores_ks" in cmd_str

    # Static PIL prop insert uses direct fps=60 without optical-flow warping artifacts
    cmd_pil = build_60p_optflow_ffmpeg_command(
        src_mp4=tmp_path / "prop.mp4",
        out_mov=tmp_path / "prop_1440p60.mov",
        render_mode=ConditioningMode.PIL_PROP_INSERT,
        is_silent=True,
    )
    assert MINTERPOLATE_60P_FILTER not in " ".join(cmd_pil)
    assert "anullsrc" in " ".join(cmd_pil)

    workers = [
        OptFlowWorkerNode(name="broadcast_mini", host="worker-a", max_load_1m=11.0, slots=4),
        OptFlowWorkerNode(name="secondary_pro", host="worker-b", max_load_1m=18.0, slots=6),
    ]
    chosen = select_available_optflow_worker(
        workers,
        load_probe_fn=lambda n: 14.2 if n.name == "broadcast_mini" else 4.5,
    )
    assert chosen.name == "secondary_pro"


def test_post_trim_verification_contact_sheet_renders(tmp_path: Path) -> None:
    mp4 = tmp_path / "sample.mp4"
    vw = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (320, 180))
    for i in range(20):
        vw.write(np.full((180, 320, 3), 40 + i * 5, dtype=np.uint8))
    vw.release()

    sheet = render_post_trim_verification_sheet(
        [("s01", mp4, {"in_f": 3, "out_f": 17, "total_f": 20, "drift_trimmed": 1.2, "spikes_in_window": []})],
        out_jpg=tmp_path / "trim_sheet.jpg",
    )
    assert sheet.is_file() and sheet.stat().st_size > 8_000
