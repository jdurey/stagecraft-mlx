# `stagecraft-mlx` Active Engineering Roadmap

This roadmap tracks upcoming milestones for `stagecraft-mlx` across distributed execution, 3D soundstage compilation, multimodal verification, and NLE timeline tooling.

## Milestone 1 — Persistent DAG Execution & Artifact Ledger (`v0.5`)
- **[ ] SQLite Content-Addressed Artifact Ledger & Resume Engine:** Persist per-node execution telemetry (`cache_key`, `wall_sec`, `seed_attempts`, `qa_metrics_json`, `vault_rejects`) in `.cache/ledger.sqlite3` with `stagecraft run` and `stagecraft status` CLI commands.
- **[ ] Distributed Ray Worker Pool for `60p` Optical-Flow & `48 kHz` Audio Mastering:** Replace static SSH subprocess pools with resource-tagged Ray tasks (`apple_mlx`, `cuda_worker`, `light_broadcast_host` load-guarded execution) with automatic Tailnet node failover.

## Milestone 2 — Headless 3D Soundstage & Neural Inpainting Automation (`v0.6`)
- **[ ] Declarative JSON Prefab Room -> Headless Blender 5.2 Cycles + Z-Buffer Compiler:** Compile declarative `room_dims_m`, `tables`, `chairs`, `fixtures`, and `cameras_3d` directly into `.blend` scenes and `1-px` Object-ID Z-buffer masks for `MSE == 0.0` background permanence.
- **[ ] Automated `#808080` `32x32` Cell-Mask Router for Post-Render Visual Rescue:** Connect `check_visual_continuity_cv` anomaly coordinates (background ghost heads, stray limbs) to automatic `32x32` latent-cell `#808080` (`RGB 128`) inpaint masks while protecting speaker face landmarks so `10/10` audio takes never require re-voicing.

## Milestone 3 — ONNX Face/Lip Biometrics & Interactive Storyboard Diffs (`v0.7`)
- **[ ] Cross-Platform ONNX `SCRFD` 3D Yaw + `ArcFace` Identity + `106-pt MAR` Lip-Sync Gate:** Bundle lightweight ONNX runtime inference for pre-render rig gaze verification (`|yaw| >= 10 deg`, cross-actor cosine `< 0.20`) and post-render speaking lip-openness variance (`MAR std >= 0.032`).
- **[ ] Self-Contained HTML Storyboard & Eyeline Inspector (`stagecraft storyboard-html`):** Export an offline HTML review bundle combining the 2D overhead blueprint, `2`-column iris-vector cards, syllable-budget gauges, and `180°` audit badges.

## Milestone 4 — Advanced NLE Timeline & BTS Packaging (`v0.8`)
- **[ ] Lossless `-c:v copy` Sidecar Generator for `> +11.5 dB` Quiet Dialogue Clips in FCPXML:** Automatically mux gain-boosted `48 kHz` `pcm_s24le` audio into lossless video-copy `.mov` sidecars whenever BS.1770-4 speech leveling exceeds Final Cut Pro's `+12.0 dB` `<adjust-volume>` ceiling.
- **[ ] Automated Outtake Reel `FCPXML` Assembler from Zero-Delete Vault Receipts:** Compile archived `01_audio_bloopers_and_slurs` and `02_visual_glitches_and_ghosts` JSON receipts into a ready-to-edit `ProRes 4444` overlay starter `.fcpxml`.
