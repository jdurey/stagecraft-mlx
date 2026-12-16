"""Typer CLI entrypoint (`stagecraft`) for manifest validation, 180-degree auditing, DAG planning, and FCPXML QC."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import typer

from stagecraft.cinematography.audit_180 import audit_episode_dialogue_180
from stagecraft.cinematography.geometry_3d import audit_layer1_kinematics
from stagecraft.config import StagecraftSettings
from stagecraft.fcpxml.compiler import normalize_fcpxml_dialogue_lufs, validate_fcpxml_dtd
from stagecraft.planner.dag import build_dag_plan, estimate_compute_budget
from stagecraft.qc.clip_cv import check_visual_continuity_cv
from stagecraft.schemas.manifest import EpisodeManifest

app = typer.Typer(
    name="stagecraft",
    help="Deterministic 3D spatial continuity, Apple Silicon MLX 33B video-audio diffusion DAG planner, and FCPXML mastering CLI.",
    no_args_is_help=True,
)


def _load_manifest(path: Path) -> EpisodeManifest:
    if not path.is_file():
        typer.echo(json.dumps({"ok": False, "error": f"Manifest not found: {path}"}), err=True)
        raise typer.Exit(code=2)
    return EpisodeManifest.model_validate_json(path.read_text(encoding="utf-8"))


@app.command("validate")
def cmd_validate(manifest_path: Path) -> None:
    """Validate an episode JSON manifest against Pydantic v2 Two-Tier Conditioning and prompt-hygiene rules."""
    manifest = _load_manifest(manifest_path)
    typer.echo(
        json.dumps(
            {
                "ok": True,
                "episode_id": manifest.episode_id,
                "broadcast_format": manifest.broadcast_format.value,
                "delivery_fps": manifest.delivery_fps,
                "shots": len(manifest.shots),
                "zones": len(manifest.zones),
            },
            indent=2,
        )
    )


@app.command("audit-180")
def cmd_audit_180(
    manifest_path: Path,
    require_files: Annotated[
        bool,
        typer.Option("--require-files", help="Require referenced rig PNGs to exist on disk."),
    ] = False,
) -> None:
    """Run the 8 Laws of Broadcast Dialogue Cinematography & Layer 1 3D kinematics firewall."""
    manifest = _load_manifest(manifest_path)
    rep_180 = audit_episode_dialogue_180(
        manifest,
        base_dir=manifest_path.parent,
        require_files_on_disk=require_files,
    )
    rep_kin = audit_layer1_kinematics(manifest)
    passed = rep_180.passed and bool(rep_kin["passed"])
    payload = {
        "ok": passed,
        "episode_id": manifest.episode_id,
        "dialogue_180": asdict(rep_180),
        "kinematics_layer1": rep_kin,
    }
    typer.echo(json.dumps(payload, indent=2))
    if not passed:
        raise typer.Exit(code=1)


@app.command("plan")
def cmd_plan(
    manifest_path: Path,
    cache_dir: Annotated[
        Path | None,
        typer.Option("--cache-dir", help="Artifact cache directory for hit/miss inspection."),
    ] = None,
    cloud_balance_usd: Annotated[
        float | None,
        typer.Option("--cloud-balance-usd", help="Optional cloud GPU account balance."),
    ] = None,
) -> None:
    """Compile a content-addressed SHA-256 execution DAG and print local MLX vs. cloud GPU burst estimates."""
    settings = StagecraftSettings()
    manifest = _load_manifest(manifest_path)
    dag = build_dag_plan(manifest, cache_dir=cache_dir, base_dir=manifest_path.parent, settings=settings)
    cached_shots = [n.shot_id for n in dag.cached_nodes if n.shot_id]
    budget = estimate_compute_budget(
        manifest,
        cached_shot_ids=cached_shots,
        cloud_balance_usd=cloud_balance_usd,
        settings=settings,
    )
    typer.echo(
        json.dumps(
            {
                "episode_id": manifest.episode_id,
                "delivery_fps": dag.delivery_fps,
                "total_dag_nodes": len(dag.nodes),
                "cached_nodes": len(dag.cached_nodes),
                "pending_nodes": len(dag.pending_nodes),
                "compute_budget": asdict(budget),
                "dag": [asdict(n) for n in dag.nodes],
            },
            indent=2,
        )
    )


@app.command("verify-clip")
def cmd_verify_clip(
    mp4_path: Path,
    prop_insert: Annotated[
        bool,
        typer.Option("--prop", help="Enable hot-sparkle connected-components check."),
    ] = False,
    street_motion: Annotated[
        bool,
        typer.Option("--street", help="Relax static background drift thresholds."),
    ] = False,
) -> None:
    """Run deterministic OpenCV continuity QA on a rendered `.mp4` clip."""
    ok, reason = check_visual_continuity_cv(
        mp4_path,
        is_prop_insert=prop_insert,
        allow_street_motion=street_motion,
    )
    typer.echo(json.dumps({"ok": ok, "mp4": str(mp4_path), "reason": reason}, indent=2))
    if not ok:
        raise typer.Exit(code=1)


@app.command("normalize-fcpxml")
def cmd_normalize_fcpxml(
    fcpxml_path: Path,
    target_lufs: Annotated[
        float,
        typer.Option("--target-lufs", help="Speech-gated ITU-R BS.1770-4 target loudness."),
    ] = -16.80,
) -> None:
    """Idempotently normalize dialogue clips in an `.fcpxml` timeline to `-16.80 LUFS` and validate Apple DTD."""
    settings = StagecraftSettings()
    report = normalize_fcpxml_dialogue_lufs(
        fcpxml_path,
        target_lufs=target_lufs,
        peak_ceiling_dbfs=settings.peak_ceiling_dbfs,
        ffmpeg_bin=settings.ffmpeg_bin,
    )
    dtd_ok, dtd_status = validate_fcpxml_dtd(
        fcpxml_path,
        dtd_dir=settings.fcpxml_dtd_dir,
        xmllint_bin=settings.xmllint_bin,
    )
    report["dtd_valid"] = dtd_ok
    report["dtd_status"] = dtd_status
    typer.echo(json.dumps(report, indent=2))
    if not dtd_ok:
        raise typer.Exit(code=1)


@app.command("export-schema")
def cmd_export_schema(
    out_path: Annotated[
        Path | None,
        typer.Option("--out", help="Write JSON Schema to file."),
    ] = None,
) -> None:
    """Export the Pydantic v2 JSON Schema for `EpisodeManifest`."""
    schema_text = json.dumps(EpisodeManifest.model_json_schema(), indent=2) + "\n"
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(schema_text, encoding="utf-8")
    else:
        typer.echo(schema_text)


if __name__ == "__main__":
    app()
