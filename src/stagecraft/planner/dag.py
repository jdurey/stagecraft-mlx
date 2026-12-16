"""Content-addressed SHA-256 DAG compiler, cache resolver, and compute budget estimator."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from stagecraft.config import StagecraftSettings
from stagecraft.schemas.manifest import BroadcastFormat, ConditioningMode, EpisodeManifest, ShotTask


class StageKind(StrEnum):
    """Ordered pipeline stages across an episode DAG."""

    PREFLIGHT_AUDIT = "preflight_audit"
    RENDER_CLIP_33B = "render_clip_33b"
    POST_RENDER_QA = "post_render_qa"
    VOICE_RVC_48K = "voice_rvc_48k"
    CONTINUOUS_BRIDGE_24P = "continuous_bridge_24p"
    OPTFLOW_60P = "optflow_60p"
    PRORES_HANDLE_BAKE = "prores_handle_bake"
    FCPXML_MASTER = "fcpxml_master"


@dataclass(frozen=True)
class DagNode:
    """Single content-addressed task node in the execution graph."""

    node_id: str
    stage: StageKind
    cache_key: str
    shot_id: str | None = None
    depends_on: tuple[str, ...] = ()
    cached: bool = False
    artifact_path: str | None = None


@dataclass
class DagPlan:
    """Compiled topological execution plan for an EpisodeManifest."""

    episode_id: str
    delivery_fps: int
    nodes: list[DagNode] = field(default_factory=list)

    @property
    def pending_nodes(self) -> list[DagNode]:
        return [n for n in self.nodes if not n.cached]

    @property
    def cached_nodes(self) -> list[DagNode]:
        return [n for n in self.nodes if n.cached]


@dataclass(frozen=True)
class ComputeEstimate:
    """Upfront local M5 Ultra vs. 96 GB Cloud GPU burst and 40s KV revoice budget."""

    total_shots: int
    already_cached_clips: int
    pending_full_video_renders: int
    pending_40s_kv_revoices: int
    est_local_mlx_hours: float
    hours_saved_via_kv_revoice: float
    est_4gpu_cloud_burst_hours: float
    est_cloud_burst_usd: float
    cloud_balance_safe_to_burst: bool


def compute_file_sha256(path: Path | str | None) -> str:
    """Return hex SHA-256 of an on-disk asset, or a deterministic path sentinel when dry-planning."""
    if not path:
        return "none"
    p = Path(path)
    if not p.is_file():
        return f"missing:{p.as_posix()}"
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_shot_cache_key(
    shot: ShotTask,
    settings: StagecraftSettings | None = None,
    base_dir: Path | None = None,
) -> str:
    """Compute deterministic SHA-256 over conditioning mode, prompt, frames, seed, and input bytes."""
    cfg = settings or StagecraftSettings()

    def _resolve(rel_or_abs: str | None) -> Path | None:
        if not rel_or_abs:
            return None
        p = Path(rel_or_abs)
        return p if p.is_absolute() or base_dir is None else (base_dir / p)

    payload = {
        "shot_id": shot.shot_id,
        "render_mode": shot.render_mode.value,
        "frames": shot.frames,
        "seed": shot.seed,
        "prompt": shot.prompt,
        "native_steps": cfg.native_steps,
        "reference_size": cfg.reference_size,
        "width": cfg.native_width,
        "height": cfg.native_height,
        "first_frame_sha256": compute_file_sha256(_resolve(shot.first_frame)),
        "last_frame_sha256": compute_file_sha256(_resolve(shot.last_frame)),
        "references_sha256": [compute_file_sha256(_resolve(r)) for r in shot.references],
        "reference_audio_sha256": compute_file_sha256(_resolve(shot.reference_audio)),
        "vo_spoken_dialogue": shot.vo_spoken_dialogue or "",
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_dag_plan(
    manifest: EpisodeManifest,
    cache_dir: Path | None = None,
    base_dir: Path | None = None,
    settings: StagecraftSettings | None = None,
) -> DagPlan:
    """Compile an EpisodeManifest into an ordered, cache-aware execution DAG."""
    cfg = settings or StagecraftSettings()
    plan = DagPlan(episode_id=manifest.episode_id, delivery_fps=manifest.delivery_fps)

    preflight_hash = hashlib.sha256(
        manifest.model_dump_json().encode("utf-8")
    ).hexdigest()[:24]
    preflight_id = f"preflight:{manifest.episode_id}"
    plan.nodes.append(
        DagNode(
            node_id=preflight_id,
            stage=StageKind.PREFLIGHT_AUDIT,
            cache_key=preflight_hash,
            depends_on=(),
            cached=False,
        )
    )

    bake_terminal_ids: list[str] = []
    continuous_groups: dict[str, list[str]] = {}

    for shot in manifest.shots:
        shot_key = compute_shot_cache_key(shot, settings=cfg, base_dir=base_dir)
        short_key = shot_key[:24]
        clip_artifact = (
            (cache_dir / "artifacts" / short_key / f"{shot.shot_id}.mp4")
            if cache_dir is not None
            else None
        )
        is_cached = bool(clip_artifact and clip_artifact.is_file() and clip_artifact.stat().st_size > 32_000)

        render_id = f"render:{shot.shot_id}"
        plan.nodes.append(
            DagNode(
                node_id=render_id,
                stage=StageKind.RENDER_CLIP_33B,
                cache_key=short_key,
                shot_id=shot.shot_id,
                depends_on=(preflight_id,),
                cached=is_cached,
                artifact_path=str(clip_artifact) if clip_artifact else None,
            )
        )

        qa_id = f"qa:{shot.shot_id}"
        plan.nodes.append(
            DagNode(
                node_id=qa_id,
                stage=StageKind.POST_RENDER_QA,
                cache_key=hashlib.sha256(f"qa:{shot_key}".encode()).hexdigest()[:24],
                shot_id=shot.shot_id,
                depends_on=(render_id,),
                cached=is_cached,
            )
        )
        upstream_id = qa_id

        if not shot.is_silent and shot.render_mode != ConditioningMode.CONTINUOUS_FL2VA_BRIDGE:
            rvc_id = f"rvc48k:{shot.shot_id}"
            plan.nodes.append(
                DagNode(
                    node_id=rvc_id,
                    stage=StageKind.VOICE_RVC_48K,
                    cache_key=hashlib.sha256(f"rvc:{shot_key}".encode()).hexdigest()[:24],
                    shot_id=shot.shot_id,
                    depends_on=(qa_id,),
                    cached=False,
                )
            )
            upstream_id = rvc_id

        if shot.continuous_group:
            continuous_groups.setdefault(shot.continuous_group, []).append(upstream_id)
            continue

        if manifest.broadcast_format == BroadcastFormat.DAYTIME_60P_CRT:
            opt_id = f"optflow60p:{shot.shot_id}"
            plan.nodes.append(
                DagNode(
                    node_id=opt_id,
                    stage=StageKind.OPTFLOW_60P,
                    cache_key=hashlib.sha256(f"opt60:{shot_key}".encode()).hexdigest()[:24],
                    shot_id=shot.shot_id,
                    depends_on=(upstream_id,),
                )
            )
            upstream_id = opt_id

        bake_id = f"prores:{shot.shot_id}"
        plan.nodes.append(
            DagNode(
                node_id=bake_id,
                stage=StageKind.PRORES_HANDLE_BAKE,
                cache_key=hashlib.sha256(f"prores:{shot_key}:{manifest.delivery_fps}".encode()).hexdigest()[:24],
                shot_id=shot.shot_id,
                depends_on=(upstream_id,),
            )
        )
        bake_terminal_ids.append(bake_id)

    # Stitch continuous 24p groups BEFORE 60p optical-flow / ProRes handle bake
    for grp_name, member_ids in sorted(continuous_groups.items()):
        bridge_id = f"bridge24p:{grp_name}"
        grp_key = hashlib.sha256(f"grp:{grp_name}:{','.join(member_ids)}".encode()).hexdigest()[:24]
        plan.nodes.append(
            DagNode(
                node_id=bridge_id,
                stage=StageKind.CONTINUOUS_BRIDGE_24P,
                cache_key=grp_key,
                depends_on=tuple(member_ids),
            )
        )
        up_grp = bridge_id
        if manifest.broadcast_format == BroadcastFormat.DAYTIME_60P_CRT:
            opt_grp = f"optflow60p:{grp_name}"
            plan.nodes.append(
                DagNode(
                    node_id=opt_grp,
                    stage=StageKind.OPTFLOW_60P,
                    cache_key=hashlib.sha256(f"opt60:{grp_key}".encode()).hexdigest()[:24],
                    depends_on=(bridge_id,),
                )
            )
            up_grp = opt_grp

        bake_grp = f"prores:{grp_name}"
        plan.nodes.append(
            DagNode(
                node_id=bake_grp,
                stage=StageKind.PRORES_HANDLE_BAKE,
                cache_key=hashlib.sha256(f"prores:{grp_key}".encode()).hexdigest()[:24],
                depends_on=(up_grp,),
            )
        )
        bake_terminal_ids.append(bake_grp)

    plan.nodes.append(
        DagNode(
            node_id=f"fcpxml:{manifest.episode_id}",
            stage=StageKind.FCPXML_MASTER,
            cache_key=hashlib.sha256(
                f"fcpxml:{manifest.episode_id}:{manifest.target_episode_lufs}:{','.join(bake_terminal_ids)}".encode()
            ).hexdigest()[:24],
            depends_on=tuple(bake_terminal_ids),
        )
    )
    return plan


def estimate_compute_budget(
    manifest: EpisodeManifest,
    cached_shot_ids: Sequence[str] = (),
    kv_revoice_shot_ids: Sequence[str] = (),
    cloud_balance_usd: float | None = None,
    settings: StagecraftSettings | None = None,
) -> ComputeEstimate:
    """Compute wall-clock hours and cloud burst cost, decoupling 40s KV re-voicing from full 33B renders."""
    cfg = settings or StagecraftSettings()
    cached_set = set(cached_shot_ids)
    kv_set = set(kv_revoice_shot_ids)

    pending_full = [
        s.shot_id
        for s in manifest.shots
        if s.shot_id not in cached_set
        and s.shot_id not in kv_set
        and s.render_mode != ConditioningMode.PIL_PROP_INSERT
    ]
    n_vid = len(pending_full)
    n_kv = len(kv_set)

    local_hours = (n_vid * cfg.local_min_per_video_clip + n_kv * cfg.local_min_per_kv_revoice) / 60.0
    saved_hours = (n_kv * (cfg.local_min_per_video_clip - cfg.local_min_per_kv_revoice)) / 60.0
    cloud_4gpu_hours = (n_vid * cfg.cloud_min_per_clip_per_gpu) / (60.0 * 4.0)
    cloud_cost = cloud_4gpu_hours * 4.0 * cfg.cloud_gpu_hourly_usd
    safe_burst = cloud_balance_usd is not None and cloud_balance_usd > (cfg.cloud_volume_floor_usd + 0.65)

    return ComputeEstimate(
        total_shots=len(manifest.shots),
        already_cached_clips=len(cached_set),
        pending_full_video_renders=n_vid,
        pending_40s_kv_revoices=n_kv,
        est_local_mlx_hours=round(local_hours, 2),
        hours_saved_via_kv_revoice=round(saved_hours, 2),
        est_4gpu_cloud_burst_hours=round(cloud_4gpu_hours, 2),
        est_cloud_burst_usd=round(cloud_cost, 2),
        cloud_balance_safe_to_burst=safe_burst,
    )
