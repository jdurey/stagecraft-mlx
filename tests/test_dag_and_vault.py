"""Tests for SHA-256 DAG planning, zero-delete vault routing, OS flock leases, and MLX command builders."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from stagecraft.config import StagecraftSettings
from stagecraft.inference.lease import StudioPipelineLease, is_external_priority_lease_held
from stagecraft.inference.mlx_engine import (
    build_kv_surgical_revoice_command,
    build_mlx_video_render_command,
    select_cloud_checkpoint_type,
)
from stagecraft.planner.dag import (
    StageKind,
    build_dag_plan,
    compute_shot_cache_key,
    estimate_compute_budget,
)
from stagecraft.planner.vault import archive_rejected_take, classify_reject_category
from stagecraft.schemas.manifest import ConditioningMode, EpisodeManifest

EXAMPLE_MANIFEST = Path(__file__).resolve().parents[1] / "examples" / "studio_dialogue_manifest.json"


def test_cache_key_determinism_and_mutation_sensitivity(tmp_path: Path) -> None:
    manifest = EpisodeManifest.model_validate_json(EXAMPLE_MANIFEST.read_text(encoding="utf-8"))
    shot = manifest.shots[4]  # s05_guests_table_reply (HYBRID_FL2VA)
    rig_file = tmp_path / "refs" / "rigs" / "rig_z1_guests_2shot_mcu.png"
    rig_file.parent.mkdir(parents=True, exist_ok=True)
    rig_file.write_bytes(b"png_bytes_v1")

    k1 = compute_shot_cache_key(shot, base_dir=tmp_path)
    k2 = compute_shot_cache_key(shot, base_dir=tmp_path)
    assert k1 == k2

    # Mutating underlying rig bytes invalidates content-addressed cache key
    rig_file.write_bytes(b"png_bytes_v2_edited_collar")
    k3 = compute_shot_cache_key(shot, base_dir=tmp_path)
    assert k3 != k1


def test_dag_places_continuous_24p_bridge_before_60p_optflow(tmp_path: Path) -> None:
    manifest = EpisodeManifest.model_validate_json(EXAMPLE_MANIFEST.read_text(encoding="utf-8"))
    plan = build_dag_plan(manifest, cache_dir=tmp_path / ".cache", base_dir=tmp_path)
    node_ids = [n.node_id for n in plan.nodes]
    idx_bridge = node_ids.index("bridge24p:grp_host_booth_open")
    idx_optflow = node_ids.index("optflow60p:grp_host_booth_open")
    idx_prores = node_ids.index("prores:grp_host_booth_open")
    idx_fcpxml = node_ids.index(f"fcpxml:{manifest.episode_id}")
    assert idx_bridge < idx_optflow < idx_prores < idx_fcpxml

    # Simulate verified cached render artifact
    render_node = next(n for n in plan.nodes if n.node_id == "render:s05_guests_table_reply")
    assert render_node.stage == StageKind.RENDER_CLIP_33B
    assert render_node.artifact_path is not None
    art_p = Path(render_node.artifact_path)
    art_p.parent.mkdir(parents=True, exist_ok=True)
    art_p.write_bytes(b"0" * 40_000)

    plan2 = build_dag_plan(manifest, cache_dir=tmp_path / ".cache", base_dir=tmp_path)
    render_node2 = next(n for n in plan2.nodes if n.node_id == "render:s05_guests_table_reply")
    assert render_node2.cached is True


def test_compute_budget_decouples_40s_kv_revoices() -> None:
    manifest = EpisodeManifest.model_validate_json(EXAMPLE_MANIFEST.read_text(encoding="utf-8"))
    est = estimate_compute_budget(
        manifest,
        cached_shot_ids=["s01_host_open_a"],
        kv_revoice_shot_ids=["s03_host_open_b"],
        cloud_balance_usd=12.00,
    )
    # 6 total shots: 1 PIL prop insert excluded from GPU diffusion, 1 cached, 1 KV revoice -> 3 full renders
    assert est.pending_full_video_renders == 3
    assert est.pending_40s_kv_revoices == 1
    assert est.hours_saved_via_kv_revoice > 0.20
    assert est.cloud_balance_safe_to_burst is True


def test_zero_delete_vault_archives_and_writes_json_receipt(tmp_path: Path) -> None:
    assert classify_reject_category("grey_bleed(0.01->0.14)") == "02_visual_glitches_and_ghosts"
    assert classify_reject_category("COLLAPSED_WORD_STUTTER") == "01_audio_bloopers_and_slurs"
    assert classify_reject_category("alt_camera_framing") == "03_alternate_and_superseded_takes"

    bad_clip = tmp_path / "s01_attempt1.mp4"
    bad_clip.write_bytes(b"x" * 4096)
    vault_dir = tmp_path / "vault"
    dest = archive_rejected_take(
        bad_clip,
        vault_root=vault_dir,
        shot_id="s01",
        reason="mid_cut(f18)",
        qa_meta={"jump_ratio": 5.4},
        speaker="HOST",
        expected_text="Welcome back.",
    )
    assert dest is not None and dest.is_file()
    assert not bad_clip.exists()
    assert "02_visual_glitches_and_ghosts" in str(dest)
    meta = json.loads(dest.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["shot_id"] == "s01"
    assert meta["jump_ratio"] == 5.4


def test_studio_pipeline_lease_recognizes_self_and_blocks_external_pid(tmp_path: Path) -> None:
    lock_p = tmp_path / "lease.lock"
    meta_p = tmp_path / "lease.json"
    with StudioPipelineLease("unit_test_owner", lock_path=lock_p, meta_path=meta_p):
        # Current process is in its own ancestor set -> not blocked
        held_self, _ = is_external_priority_lease_held(lock_path=lock_p, meta_path=meta_p)
        assert held_self is False

        # Separate Python process without current PID in synthetic ancestor set -> detects held lock
        probe_code = (
            "from pathlib import Path; "
            "from stagecraft.inference.lease import is_external_priority_lease_held; "
            f"held, desc = is_external_priority_lease_held(Path({str(lock_p)!r}), Path({str(meta_p)!r}), my_ancestors={{999999}}); "
            "assert held is True and 'unit_test_owner' in desc"
        )
        subprocess.run([sys.executable, "-c", probe_code], check=True)

    held_after, _ = is_external_priority_lease_held(lock_path=lock_p, meta_path=meta_p, my_ancestors={999999})
    assert held_after is False


def test_mlx_command_builders_enforce_memory_and_reference_flags(tmp_path: Path) -> None:
    manifest = EpisodeManifest.model_validate_json(EXAMPLE_MANIFEST.read_text(encoding="utf-8"))
    tom_shot = manifest.shots[0]
    fl2_shot = manifest.shots[4]
    cfg = StagecraftSettings()

    assert select_cloud_checkpoint_type(tom_shot.render_mode) == "minimax_h3_ref2va"
    assert select_cloud_checkpoint_type(fl2_shot.render_mode) == "minimax_h3_fl2va"

    cmd = build_mlx_video_render_command(
        tom_shot,
        out_mp4=tmp_path / "out.mp4",
        metrics_json=tmp_path / "met.json",
        settings=cfg,
        use_caffeinate=False,
    )
    assert "--wired-gb" in cmd and "180" in cmd
    assert "--reference-size" in cmd and "768" in cmd
    assert cmd.count("--reference") == 3
    assert "--first-frame" not in cmd

    kv_cmd = build_kv_surgical_revoice_command(
        keeper_video_mp4=tmp_path / "keeper.mp4",
        ref_audio_wav=tmp_path / "ref.wav",
        prompt=tom_shot.prompt,
        out_mp4=tmp_path / "revoiced.mp4",
        video_frames=121,
        settings=cfg,
        use_caffeinate=False,
    )
    assert "--video-to-audio" in kv_cmd
    assert "121" in kv_cmd
    assert tom_shot.render_mode == ConditioningMode.TOMATER_REF2VA
