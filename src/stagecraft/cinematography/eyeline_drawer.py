"""Visual Eyeline & Torso-Angle Vector Proof Generators (`OVERHEAD_EYELINES.png` & `STORYBOARD_WITH_EYELINES.jpg`)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class OverheadActorSpec:
    """Top-down 2D room marker with torso shoulder-bar angle (`0 = Right`, `180 = Left`, `90 = Down`, `-90 = Up`)."""

    name: str
    x: int
    y: int
    body_facing_deg: float
    bgr: tuple[int, int, int] = (220, 210, 120)


@dataclass(frozen=True)
class OverheadRaySpec:
    """Directed eye-to-eye sightline ray drawn on the 2D overhead room blueprint."""

    from_actor: str
    to_actor: str
    label: str = ""
    bgr: tuple[int, int, int] = (0, 235, 255)
    y_offset: int = 0


@dataclass(frozen=True)
class OnFrameGazeVector:
    """Projected iris-to-target sightline vector overlay for a `1344x768` camera rig frame."""

    actor_name: str
    iris_xy: tuple[int, int]
    target_xy: tuple[int, int]
    label: str
    bgr: tuple[int, int, int] = (0, 235, 255)
    label_xy: tuple[int, int] | None = None


@dataclass
class ShotEyelineSpec:
    """Single storyboard card entry with iris gaze vectors."""

    shot_id: str
    title: str
    rig_path: Path
    vectors: list[OnFrameGazeVector] = field(default_factory=list)


def draw_dashed_arrow(
    img: np.ndarray,
    p0: tuple[int, int],
    p1: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 3,
    dot_radius: int = 4,
) -> None:
    """Draw a high-contrast black-outlined dashed sightline arrow from iris `p0` to `p1`."""
    x0, y0 = p0
    x1, y1 = p1
    dist = max(1.0, float(np.hypot(x1 - x0, y1 - y0)))
    n = max(2, int(dist / 18.0))
    for i in range(0, n, 2):
        t_a = i / float(n)
        t_b = min(0.92, (i + 1.15) / float(n))
        pa = (int(round(x0 + (x1 - x0) * t_a)), int(round(y0 + (y1 - y0) * t_a)))
        pb = (int(round(x0 + (x1 - x0) * t_b)), int(round(y0 + (y1 - y0) * t_b)))
        cv2.line(img, pa, pb, (0, 0, 0), thickness + 2, cv2.LINE_AA)
        cv2.line(img, pa, pb, color, thickness, cv2.LINE_AA)
    t_s = max(0.0, 1.0 - 32.0 / dist)
    ps = (int(round(x0 + (x1 - x0) * t_s)), int(round(y0 + (y1 - y0) * t_s)))
    cv2.arrowedLine(img, ps, p1, (0, 0, 0), thickness + 2, cv2.LINE_AA, tipLength=0.55)
    cv2.arrowedLine(img, ps, p1, color, thickness, cv2.LINE_AA, tipLength=0.55)
    cv2.circle(img, p0, dot_radius + 2, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(img, p0, dot_radius, (255, 255, 255), -1, cv2.LINE_AA)


def draw_pill_label(
    img: np.ndarray,
    pos: tuple[int, int],
    text: str,
    fg: tuple[int, int, int],
    scale: float = 0.48,
) -> None:
    """Render an outlined dark HUD pill callout clipped cleanly inside frame bounds."""
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = pos
    x = max(6, min(img.shape[1] - tw - 14, x))
    y = max(th + 10, min(img.shape[0] - 10, y))
    cv2.rectangle(img, (x - 5, y - th - 6), (x + tw + 7, y + 6), (12, 14, 20), -1)
    cv2.rectangle(img, (x - 5, y - th - 6), (x + tw + 7, y + 6), fg, 1, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, 1, cv2.LINE_AA)


def render_overhead_eyeline_blueprint(
    scene_title: str,
    actors: Sequence[OverheadActorSpec],
    rays: Sequence[OverheadRaySpec],
    out_path: Path,
    axis_y: int = 320,
    camera_summary: str = "SOUTH CAMERA PIT (All cameras strictly South of 180-deg axis: Screen-Left -> RIGHT | Screen-Right <- LEFT)",
) -> Path:
    """Render a true-scale top-down 2D room blueprint with shoulder bars and gaze rays."""
    width, height = 1400, 740
    canvas = np.full((height, width, 3), 22, dtype=np.uint8)
    for gx in range(0, width, 50):
        cv2.line(canvas, (gx, 0), (gx, height), (34, 36, 42), 1)
    for gy in range(0, height, 50):
        cv2.line(canvas, (0, gy), (width, gy), (34, 36, 42), 1)

    cv2.putText(canvas, scene_title, (30, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 240, 255), 2, cv2.LINE_AA)
    cv2.line(canvas, (120, axis_y), (width - 120, axis_y), (80, 80, 115), 2, cv2.LINE_AA)

    actor_map = {a.name: a for a in actors}
    for ray in rays:
        a0 = actor_map.get(ray.from_actor)
        a1 = actor_map.get(ray.to_actor)
        if a0 is None or a1 is None:
            continue
        p0 = (a0.x, a0.y + ray.y_offset)
        p1 = (a1.x, a1.y + ray.y_offset)
        draw_dashed_arrow(canvas, p0, p1, ray.bgr, thickness=2, dot_radius=3)
        if ray.label:
            mx = (p0[0] + p1[0]) // 2 - 60
            my = (p0[1] + p1[1]) // 2 - 12
            draw_pill_label(canvas, (mx, my), ray.label, ray.bgr, scale=0.44)

    for actor in actors:
        rad = np.deg2rad(actor.body_facing_deg)
        sx = int(round(-np.sin(rad) * 30))
        sy = int(round(np.cos(rad) * 30))
        cv2.line(canvas, (actor.x - sx, actor.y - sy), (actor.x + sx, actor.y + sy), (0, 0, 0), 11, cv2.LINE_AA)
        cv2.line(canvas, (actor.x - sx, actor.y - sy), (actor.x + sx, actor.y + sy), actor.bgr, 7, cv2.LINE_AA)
        cv2.circle(canvas, (actor.x, actor.y), 17, (20, 20, 24), -1, cv2.LINE_AA)
        cv2.circle(canvas, (actor.x, actor.y), 17, actor.bgr, 3, cv2.LINE_AA)
        nx = int(round(actor.x + np.cos(rad) * 28))
        ny = int(round(actor.y + np.sin(rad) * 28))
        cv2.arrowedLine(canvas, (actor.x, actor.y), (nx, ny), (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.45)
        cv2.putText(
            canvas,
            actor.name,
            (actor.x - 34, actor.y - 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            actor.bgr,
            2,
            cv2.LINE_AA,
        )

    cv2.rectangle(canvas, (90, height - 95), (width - 90, height - 30), (32, 36, 52), -1)
    cv2.rectangle(canvas, (90, height - 95), (width - 90, height - 30), (100, 120, 185), 1)
    cv2.putText(canvas, camera_summary, (112, height - 56), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (225, 235, 255), 1, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return out_path


def render_onframe_eyeline_storyboard(
    shots: Sequence[ShotEyelineSpec],
    out_path: Path,
    cols: int = 2,
    card_wh: tuple[int, int] = (960, 540),
) -> Path:
    """Render a 2-column storyboard contact sheet with on-frame iris-to-target vector overlays."""
    cw, ch = card_wh
    header_h = 34
    pad = 16
    rows = max(1, (len(shots) + cols - 1) // cols)
    board_w = pad + cols * (cw + pad)
    board_h = pad + rows * (ch + header_h + pad)
    board = np.full((board_h, board_w, 3), 16, dtype=np.uint8)

    for idx, shot in enumerate(shots):
        r, c = divmod(idx, cols)
        x0 = pad + c * (cw + pad)
        y0 = pad + r * (ch + header_h + pad)

        raw = cv2.imread(str(shot.rig_path), cv2.IMREAD_COLOR) if shot.rig_path.is_file() else None
        if raw is None:
            raw = np.full((768, 1344, 3), 38, dtype=np.uint8)
        src_h, src_w = raw.shape[:2]
        card = cv2.resize(raw, (cw, ch), interpolation=cv2.INTER_AREA)
        sx = cw / float(src_w)
        sy = ch / float(src_h)

        for vec in shot.vectors:
            p0 = (int(round(vec.iris_xy[0] * sx)), int(round(vec.iris_xy[1] * sy)))
            p1 = (int(round(vec.target_xy[0] * sx)), int(round(vec.target_xy[1] * sy)))
            draw_dashed_arrow(card, p0, p1, vec.bgr, thickness=2, dot_radius=3)
            lbl_pos = (
                (int(round(vec.label_xy[0] * sx)), int(round(vec.label_xy[1] * sy)))
                if vec.label_xy is not None
                else (p1[0] + 8, p1[1] - 8)
            )
            draw_pill_label(card, lbl_pos, vec.label, vec.bgr, scale=0.42)

        cv2.putText(
            board,
            f"{shot.shot_id} | {shot.title}",
            (x0, y0 + 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (220, 235, 250),
            1,
            cv2.LINE_AA,
        )
        board[y0 + header_h : y0 + header_h + ch, x0 : x0 + cw] = card

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), board, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return out_path
