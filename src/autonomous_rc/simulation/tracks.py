"""Procedural 70x100 cm poster-board and backup dark-mat track worlds."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import cv2
import numpy as np

TRACK_DEFAULT_PROFILES: dict[str, str] = {
    "white_board": "white_board_black_dash",
    "pink_board": "pink_board_black_dash",
    "dark_mat": "dark_mat_white_dash",
}

_TRACK_STYLES: dict[str, dict[str, tuple[int, int, int] | int | bool]] = {
    "white_board": {
        "board_bgr": (232, 234, 236),
        "floor_bgr": (62, 68, 76),
        "border_bgr": (24, 24, 26),
        "dash_bgr": (22, 22, 24),
        "border_thickness": 9,
        "dash_thickness": 8,
        "add_green_rim": False,
        "add_start_marker": False,
    },
    "pink_board": {
        "board_bgr": (142, 122, 186),  # matches dolev0.mp4 office-lit pink poster board
        "floor_bgr": (54, 62, 74),
        "border_bgr": (24, 22, 26),
        "dash_bgr": (22, 20, 24),
        "border_thickness": 9,
        "dash_thickness": 8,
        "add_green_rim": False,
        "add_start_marker": False,
    },
    "dark_mat": {
        "board_bgr": (46, 46, 48),
        "floor_bgr": (32, 34, 38),
        "border_bgr": (232, 232, 232),
        "dash_bgr": (238, 238, 238),
        "border_thickness": 9,
        "dash_thickness": 8,
        "add_green_rim": True,
        "add_start_marker": True,
    },
}

# CCW closed periodic uniform cubic B-spline control points on 1.00 m x 0.70 m board:
# bottom straight -> right hairpin -> top inward chicane/S-bend -> left hairpin (min_r ~0.164 m).
_DEFAULT_CONTROL_POINTS = np.array(
    [
        [0.32, 0.115],
        [0.50, 0.115],
        [0.68, 0.115],
        [0.84, 0.18],
        [0.89, 0.35],
        [0.84, 0.52],
        [0.68, 0.585],
        [0.50, 0.515],
        [0.32, 0.585],
        [0.16, 0.52],
        [0.11, 0.35],
        [0.16, 0.18],
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class TrackProjection:
    """Closest-point projection of a vehicle pose onto the closed centerline."""

    s_m: float
    nearest_idx: int
    signed_cte_m: float
    abs_cte_m: float
    heading_err_rad: float


def _wrap_angle(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def _sample_closed_bspline(
    ctrl: np.ndarray,
    samples_per_seg: int = 80,
    ds_m: float = 0.002,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Sample a closed periodic uniform cubic B-spline at uniform arc-length ds_m."""
    n = len(ctrl)
    t = np.linspace(0.0, 1.0, samples_per_seg, endpoint=False, dtype=np.float64)
    t2 = t * t
    t3 = t2 * t
    b0 = ((1.0 - t) ** 3) / 6.0
    b1 = (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0
    b2 = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0
    b3 = t3 / 6.0

    dense_chunks: list[np.ndarray] = []
    for i in range(n):
        p0 = ctrl[(i - 1) % n]
        p1 = ctrl[i]
        p2 = ctrl[(i + 1) % n]
        p3 = ctrl[(i + 2) % n]
        seg = (
            b0[:, None] * p0
            + b1[:, None] * p1
            + b2[:, None] * p2
            + b3[:, None] * p3
        )
        dense_chunks.append(seg)
    dense = np.vstack(dense_chunks)

    diffs = np.roll(dense, -1, axis=0) - dense
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total_len = float(cum[-1])

    num_pts = max(120, int(round(total_len / ds_m)))
    s_uniform = np.linspace(0.0, total_len, num_pts, endpoint=False, dtype=np.float64)
    dense_closed = np.vstack([dense, dense[:1]])
    x_u = np.interp(s_uniform, cum, dense_closed[:, 0])
    y_u = np.interp(s_uniform, cum, dense_closed[:, 1])
    pts = np.column_stack([x_u, y_u])

    # Rotate array so index 0 is on the bottom straight around x=0.50 facing +X.
    bottom_candidates = np.where(pts[:, 1] < 0.25)[0]
    if len(bottom_candidates) > 0:
        start_idx = int(bottom_candidates[np.argmin(np.abs(pts[bottom_candidates, 0] - 0.50))])
        pts = np.roll(pts, -start_idx, axis=0)

    tangents = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
    norms = np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-9)
    tangents = tangents / norms

    step_lens = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    s_m = np.concatenate(([0.0], np.cumsum(step_lens[:-1])))
    length_m = float(np.sum(step_lens))
    return pts, tangents, s_m, length_m


class TrackWorld:
    """World texture and ground-truth centerline geometry for a closed loop track."""

    def __init__(
        self,
        name: str,
        *,
        board_width_m: float = 1.00,
        board_height_m: float = 0.70,
        lane_half_width_m: float = 0.072,
        floor_margin_m: float = 0.60,
        px_per_m: float = 1000.0,
        seed: int = 0,
        track_image_path: str | Path | None = None,
    ) -> None:
        if name not in TRACK_DEFAULT_PROFILES:
            allowed = ", ".join(sorted(TRACK_DEFAULT_PROFILES.keys()))
            raise ValueError(f"Unknown track '{name}'. Available tracks: {allowed}")

        self.name = name
        self.default_profile = TRACK_DEFAULT_PROFILES[name]
        self.board_width_m = float(board_width_m)
        self.board_height_m = float(board_height_m)
        self.lane_half_width_m = float(lane_half_width_m)
        self.px_per_m = float(px_per_m)
        self.origin_x_m = -float(floor_margin_m)
        self.origin_y_max_m = float(board_height_m + floor_margin_m)

        self.centerline_xy, self.tangents_xy, self.s_m, self.length_m = _sample_closed_bspline(
            _DEFAULT_CONTROL_POINTS
        )
        # Left normal perpendicular to tangent (+90 deg CCW).
        self.left_normals_xy = np.column_stack([-self.tangents_xy[:, 1], self.tangents_xy[:, 0]])

        style = _TRACK_STYLES[name]
        floor_bgr = style["floor_bgr"]
        assert isinstance(floor_bgr, tuple)
        self.floor_bgr: tuple[int, int, int] = floor_bgr

        self.texture_bgr = self._build_texture(style, seed=seed, track_image_path=track_image_path)
        self._minimap_base_cache: dict[tuple[int, int], np.ndarray] = {}

    def world_to_tex(self, x_m: float, y_m: float) -> tuple[float, float]:
        u = (x_m - self.origin_x_m) * self.px_per_m
        v = (self.origin_y_max_m - y_m) * self.px_per_m
        return u, v

    def tex_to_world_matrix(self) -> np.ndarray:
        """3x3 affine homography mapping texture pixels (u, v, 1) -> world ground (x, y, 1)."""
        inv_s = 1.0 / self.px_per_m
        return np.array(
            [
                [inv_s, 0.0, self.origin_x_m],
                [0.0, -inv_s, self.origin_y_max_m],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def _pts_to_tex_int(self, xy: np.ndarray) -> np.ndarray:
        u = (xy[:, 0] - self.origin_x_m) * self.px_per_m
        v = (self.origin_y_max_m - xy[:, 1]) * self.px_per_m
        return np.round(np.column_stack([u, v])).astype(np.int32)

    def _build_texture(
        self,
        style: dict[str, tuple[int, int, int] | int | bool],
        *,
        seed: int,
        track_image_path: str | Path | None,
    ) -> np.ndarray:
        tex_w = int(round((self.board_width_m - 2.0 * self.origin_x_m) * self.px_per_m))
        tex_h = int(round((self.board_height_m + 2.0 * (self.origin_y_max_m - self.board_height_m)) * self.px_per_m))

        board_bgr = style["board_bgr"]
        floor_bgr = style["floor_bgr"]
        border_bgr = style["border_bgr"]
        dash_bgr = style["dash_bgr"]
        border_thick = int(style["border_thickness"])
        dash_thick = int(style["dash_thickness"])
        assert isinstance(board_bgr, tuple) and isinstance(floor_bgr, tuple)
        assert isinstance(border_bgr, tuple) and isinstance(dash_bgr, tuple)

        tex = np.empty((tex_h, tex_w, 3), dtype=np.uint8)
        tex[:, :] = np.array(floor_bgr, dtype=np.uint8)

        bx1 = int(round((0.0 - self.origin_x_m) * self.px_per_m))
        by1 = int(round((self.origin_y_max_m - self.board_height_m) * self.px_per_m))
        bx2 = int(round((self.board_width_m - self.origin_x_m) * self.px_per_m))
        by2 = int(round((self.origin_y_max_m - 0.0) * self.px_per_m))

        if track_image_path is not None:
            path = Path(track_image_path)
            if not path.is_file():
                raise FileNotFoundError(f"Track image not found: {path}")
            loaded = cv2.imread(str(path))
            if loaded is None:
                raise ValueError(f"Could not decode track image: {path}")
            resized = cv2.resize(loaded, (bx2 - bx1, by2 - by1), interpolation=cv2.INTER_AREA)
            tex[by1:by2, bx1:bx2] = resized
            return tex

        # Fill poster board / mat area.
        if style["add_green_rim"]:
            tex[by1:by2, bx1:bx2] = np.array((42, 82, 46), dtype=np.uint8)
            pad = 22
            tex[by1 + pad : by2 - pad, bx1 + pad : bx2 - pad] = np.array(board_bgr, dtype=np.uint8)
        else:
            tex[by1:by2, bx1:bx2] = np.array(board_bgr, dtype=np.uint8)

        # Draw solid lane borders (left & right offset curves).
        left_xy = self.centerline_xy + self.left_normals_xy * self.lane_half_width_m
        right_xy = self.centerline_xy - self.left_normals_xy * self.lane_half_width_m
        left_px = self._pts_to_tex_int(left_xy).reshape((-1, 1, 2))
        right_px = self._pts_to_tex_int(right_xy).reshape((-1, 1, 2))
        cv2.polylines(tex, [left_px], True, border_bgr, border_thick, cv2.LINE_AA)
        cv2.polylines(tex, [right_px], True, border_bgr, border_thick, cv2.LINE_AA)

        # Draw dashed centerline (26 mm dash, 24 mm gap).
        dash_len_m = 0.026
        gap_len_m = 0.024
        period_m = dash_len_m + gap_len_m
        n = len(self.centerline_xy)
        in_dash = (self.s_m % period_m) < dash_len_m
        i = 0
        while i < n:
            if not in_dash[i]:
                i += 1
                continue
            j = i
            while j < n and in_dash[j]:
                j += 1
            seg = self._pts_to_tex_int(self.centerline_xy[i:j]).reshape((-1, 1, 2))
            if len(seg) >= 2:
                cv2.polylines(tex, [seg], False, dash_bgr, dash_thick, cv2.LINE_AA)
            i = j

        # Optional faint start/finish checkered strip for backup dark_mat realism.
        if style["add_start_marker"]:
            sx, sy = self.centerline_xy[0]
            tx, ty = self.tangents_xy[0]
            nx, ny = self.left_normals_xy[0]
            sq = 0.012
            for row in range(2):
                for col in range(-5, 5):
                    if (row + col) % 2 == 0:
                        px = sx + row * sq * tx + col * sq * nx
                        py = sy + row * sq * ty + col * sq * ny
                        u, v = self.world_to_tex(px, py)
                        u2, v2 = self.world_to_tex(px + sq * tx + sq * nx, py + sq * ty + sq * ny)
                        cv2.rectangle(
                            tex,
                            (int(min(u, u2)), int(min(v, v2))),
                            (int(max(u, u2)), int(max(v, v2))),
                            (225, 225, 225),
                            -1,
                        )

        # Deterministic subtle surface grain (std ~2.0) for non-sterile texture.
        rng = np.random.default_rng(seed)
        grain = rng.normal(0.0, 2.0, size=(tex_h // 4, tex_w // 4)).astype(np.float32)
        grain_full = cv2.resize(grain, (tex_w, tex_h), interpolation=cv2.INTER_LINEAR)
        tex = np.clip(tex.astype(np.float32) + grain_full[:, :, None], 0.0, 255.0).astype(np.uint8)
        return tex

    def start_pose(self) -> tuple[float, float, float]:
        """Return (x_m, y_m, yaw_rad) on the bottom straight facing +X."""
        x, y = float(self.centerline_xy[0, 0]), float(self.centerline_xy[0, 1])
        tx, ty = float(self.tangents_xy[0, 0]), float(self.tangents_xy[0, 1])
        return x, y, math.atan2(ty, tx)

    def project_pose(
        self,
        x_m: float,
        y_m: float,
        yaw_rad: float,
        hint_idx: int | None = None,
    ) -> TrackProjection:
        """Project pose onto the centerline using a fast local window with global fallback."""
        pts = self.centerline_xy
        n = len(pts)
        idx = -1

        if hint_idx is not None:
            half_win = 45
            idxs = (np.arange(hint_idx - half_win, hint_idx + half_win + 1) % n)
            local = pts[idxs]
            d2 = (local[:, 0] - x_m) ** 2 + (local[:, 1] - y_m) ** 2
            best_local = int(np.argmin(d2))
            if float(d2[best_local]) <= (self.lane_half_width_m * 2.2) ** 2:
                idx = int(idxs[best_local])

        if idx < 0:
            d2_all = (pts[:, 0] - x_m) ** 2 + (pts[:, 1] - y_m) ** 2
            idx = int(np.argmin(d2_all))

        dx = x_m - float(pts[idx, 0])
        dy = y_m - float(pts[idx, 1])
        nx = float(self.left_normals_xy[idx, 0])
        ny = float(self.left_normals_xy[idx, 1])
        tx = float(self.tangents_xy[idx, 0])
        ty = float(self.tangents_xy[idx, 1])

        # Positive when car is left of centerline (centerline lies to the right in FPV -> lat_err > 0).
        signed_cte = dx * nx + dy * ny
        heading_err = _wrap_angle(yaw_rad - math.atan2(ty, tx))
        return TrackProjection(
            s_m=float(self.s_m[idx]),
            nearest_idx=idx,
            signed_cte_m=signed_cte,
            abs_cte_m=abs(signed_cte),
            heading_err_rad=heading_err,
        )

    def render_minimap_base(self, width: int = 300, height: int = 210) -> np.ndarray:
        """Render and cache the static top-down board minimap."""
        key = (int(width), int(height))
        cached = self._minimap_base_cache.get(key)
        if cached is not None:
            return cached.copy()

        bx1 = int(round((0.0 - self.origin_x_m) * self.px_per_m))
        by1 = int(round((self.origin_y_max_m - self.board_height_m) * self.px_per_m))
        bx2 = int(round((self.board_width_m - self.origin_x_m) * self.px_per_m))
        by2 = int(round((self.origin_y_max_m - 0.0) * self.px_per_m))
        pad = 60
        crop = self.texture_bgr[
            max(0, by1 - pad) : min(self.texture_bgr.shape[0], by2 + pad),
            max(0, bx1 - pad) : min(self.texture_bgr.shape[1], bx2 + pad),
        ]
        base = cv2.resize(crop, (width, height), interpolation=cv2.INTER_AREA)
        self._minimap_base_cache[key] = base
        return base.copy()

    def world_to_minimap(
        self,
        x_m: float,
        y_m: float,
        width: int = 300,
        height: int = 210,
    ) -> tuple[int, int]:
        """Convert world coordinates (m) to pixel coordinates inside render_minimap_base()."""
        pad_m = 60.0 / self.px_per_m
        x_min = -pad_m
        x_max = self.board_width_m + pad_m
        y_min = -pad_m
        y_max = self.board_height_m + pad_m
        px = int(round((x_m - x_min) / (x_max - x_min) * (width - 1)))
        py = int(round((y_max - y_m) / (y_max - y_min) * (height - 1)))
        return max(0, min(width - 1, px)), max(0, min(height - 1, py))


def build_track(
    name: str,
    *,
    seed: int = 0,
    track_image_path: str | Path | None = None,
) -> TrackWorld:
    """Factory helper constructing a TrackWorld by name."""
    return TrackWorld(name=name, seed=seed, track_image_path=track_image_path)
