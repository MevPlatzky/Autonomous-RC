"""Real rectified poster-board track loader plus fallback synthetic dark_mat world."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

TRACK_DEFAULT_PROFILES: dict[str, str] = {
    "pink_70x100": "pink_board_black_dash",
    "white_70x100_a": "white_board_black_dash",
    "white_70x100_b": "white_board_black_dash",
    "white_45x130": "white_board_black_dash",
    "white_board": "white_board_black_dash",
    "pink_board": "pink_board_black_dash",
    "dark_mat": "dark_mat_white_dash",
}

_SYNTHETIC_DARK_MAT_CONTROL_POINTS = np.array(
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

_DARK_FLOOR_BGR: tuple[int, int, int] = (58, 62, 68)
_DEFAULT_PREVIEW_DIR = Path("runs") / "sim_tracks"


@dataclass(frozen=True)
class StartPoseOverride:
    """Optional manual start pose override in board meters (origin bottom-left)."""

    x_m: float
    y_m: float
    yaw_deg: float


@dataclass(frozen=True)
class TrackManifestEntry:
    """Metadata entry describing one real or fallback track in sim_tracks.yaml."""

    name: str
    image_path: str | None
    width_cm: float
    height_cm: float
    profile: str
    lab_threshold: float = 25.0
    corners: tuple[tuple[float, float], ...] | None = None
    start_pose: StartPoseOverride | None = None
    primary: bool = True
    synthetic: bool = False


@dataclass(frozen=True)
class TrackProjection:
    """Closest-point projection of a vehicle pose onto the evaluation centerline."""

    s_m: float
    nearest_idx: int
    signed_cte_m: float
    abs_cte_m: float
    heading_err_rad: float


def _wrap_angle(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def _order_quad_tl_tr_br_bl(pts: np.ndarray) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = arr.sum(axis=1)
    d = arr[:, 1] - arr[:, 0]
    return np.array(
        [
            arr[int(np.argmin(s))],  # TL
            arr[int(np.argmin(d))],  # TR
            arr[int(np.argmax(s))],  # BR
            arr[int(np.argmax(d))],  # BL
        ],
        dtype=np.float32,
    )


def detect_board_corners(image_bgr: np.ndarray, lab_threshold: float = 25.0) -> np.ndarray:
    """Auto-detect the 4 poster-board corners [TL, TR, BR, BL] in source image pixels."""
    h, w = image_bgr.shape[:2]
    crop = image_bgr[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
    gray_c = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    bright_mask = gray_c >= np.percentile(gray_c, 60)
    board_bgr = np.median(crop[bright_mask], axis=0).astype(np.uint8)

    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(np.uint8([[board_bgr]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
    diff = lab - ref_lab
    dist = np.sqrt(diff[:, :, 0] ** 2 + 2.0 * (diff[:, :, 1] ** 2 + diff[:, :, 2] ** 2))

    mask = (dist < float(lab_threshold)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (55, 55)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        raise ValueError("Could not detect poster board contour in image")

    hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
    peri = cv2.arcLength(hull, True)
    for eps in np.linspace(0.01, 0.08, 30):
        cand = cv2.approxPolyDP(hull, eps * peri, True)
        if len(cand) == 4:
            return _order_quad_tl_tr_br_bl(cand)

    rect = cv2.minAreaRect(hull)
    return _order_quad_tl_tr_br_bl(cv2.boxPoints(rect))


def rectify_board_image(
    image_bgr: np.ndarray,
    corners: np.ndarray,
    width_cm: float,
    height_cm: float,
    px_per_m: float = 1000.0,
) -> np.ndarray:
    """Apply 4-corner perspective warp to exact real physical aspect ratio."""
    dst_w = max(100, int(round((width_cm / 100.0) * px_per_m)))
    dst_h = max(100, int(round((height_cm / 100.0) * px_per_m)))
    src = _order_quad_tl_tr_br_bl(corners)
    dst = np.array(
        [[0.0, 0.0], [dst_w - 1.0, 0.0], [dst_w - 1.0, dst_h - 1.0], [0.0, dst_h - 1.0]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image_bgr, matrix, (dst_w, dst_h), flags=cv2.INTER_LINEAR)


def _seg_crosses_mask(p1: tuple[float, float], p2: tuple[float, float], mask: np.ndarray) -> bool:
    n = max(4, int(math.hypot(p2[0] - p1[0], p2[1] - p1[1]) / 2.0))
    xs = np.clip(np.round(np.linspace(p1[0], p2[0], n)).astype(int), 0, mask.shape[1] - 1)
    ys = np.clip(np.round(np.linspace(p1[1], p2[1], n)).astype(int), 0, mask.shape[0] - 1)
    return bool(np.any(mask[ys, xs] > 0))


def _resample_closed_polyline(
    pts_xy: np.ndarray,
    ds_m: float = 0.002,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Uniformly resample a closed polyline by arc length without inventing shape."""
    diffs = np.roll(pts_xy, -1, axis=0) - pts_xy
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total_len = float(cum[-1])
    if total_len < 0.2:
        raise ValueError(f"Extracted track centerline too short ({total_len:.3f} m)")

    num_pts = max(120, int(round(total_len / ds_m)))
    s_u = np.linspace(0.0, total_len, num_pts, endpoint=False, dtype=np.float64)
    closed = np.vstack([pts_xy, pts_xy[:1]])
    x_u = np.interp(s_u, cum, closed[:, 0])
    y_u = np.interp(s_u, cum, closed[:, 1])
    pts = np.column_stack([x_u, y_u])

    # Small circular smoothing (kernel ~12 mm) solely to reduce discrete centroid step noise in CTE/heading.
    k_half = 4
    padded_x = np.concatenate([pts[-k_half:, 0], pts[:, 0], pts[:k_half, 0]])
    padded_y = np.concatenate([pts[-k_half:, 1], pts[:, 1], pts[:k_half, 1]])
    kernel = np.ones(2 * k_half + 1, dtype=np.float64) / float(2 * k_half + 1)
    pts = np.column_stack(
        [np.convolve(padded_x, kernel, mode="valid"), np.convolve(padded_y, kernel, mode="valid")]
    )

    tangents = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
    norms = np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-9)
    tangents = tangents / norms
    step_lens = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    s_m = np.concatenate(([0.0], np.cumsum(step_lens[:-1])))
    return pts, tangents, s_m, float(np.sum(step_lens))


def _ensure_ccw(pts_xy: np.ndarray) -> np.ndarray:
    """Orient a closed polygon strictly counter-clockwise in world (X right, Y up)."""
    area2 = float(
        np.sum(pts_xy[:, 0] * np.roll(pts_xy[:, 1], -1) - np.roll(pts_xy[:, 0], -1) * pts_xy[:, 1])
    )
    if area2 < 0.0:
        return pts_xy[::-1].copy()
    return pts_xy.copy()


def _select_straightest_start_idx(tangents_xy: np.ndarray, half_win: int = 35) -> int:
    """Pick the index with minimum integrated heading change (straightest start segment)."""
    n = len(tangents_xy)
    angles = np.arctan2(tangents_xy[:, 1], tangents_xy[:, 0])
    d_ang = np.abs(
        (np.roll(angles, -1) - angles + math.pi) % (2.0 * math.pi) - math.pi
    )
    best_i = 0
    best_cost = float("inf")
    # Evaluate every 5th sample for speed.
    for i in range(0, n, 5):
        idxs = np.arange(i - half_win, i + half_win + 1) % n
        cost = float(np.sum(d_ang[idxs]))
        if cost < best_cost:
            best_cost = cost
            best_i = i
    return best_i


def _extract_real_track_eval_geometry(
    rectified_bgr: np.ndarray,
    board_width_m: float,
    board_height_m: float,
    px_per_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract evaluation-only (centerline_world_xy, local_half_width_m) from a rectified board.

    This geometry is NEVER passed to AutonomousPipeline; it is used solely by SimulatorBackend
    for lap counting, CTE metrics, off-track detection, and top-down minimap display.
    """
    dst_h, dst_w = rectified_bgr.shape[:2]
    gray = cv2.cvtColor(rectified_bgr, cv2.COLOR_BGR2GRAY)
    bg = cv2.GaussianBlur(gray, (81, 81), 0)
    dark = ((bg.astype(np.int16) - gray.astype(np.int16)) > 28).astype(np.uint8) * 255
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    num_l, labels, stats, cents = cv2.connectedComponentsWithStats(dark, connectivity=8)
    border_mask = np.zeros_like(dark)
    rim_margin_px = 36.0
    dash_pts: list[tuple[float, float]] = []
    for lbl in range(1, num_l):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        cx, cy = float(cents[lbl][0]), float(cents[lbl][1])
        if area > 1200 or max(bw, bh) > min(dst_h, dst_w) * 0.30:
            border_mask[labels == lbl] = 255
        elif (
            40 <= area <= 750
            and max(bw, bh) < 95
            and rim_margin_px < cx < dst_w - rim_margin_px
            and rim_margin_px < cy < dst_h - rim_margin_px
        ):
            dash_pts.append((cx, cy))

    dist_b = cv2.distanceTransform((border_mask == 0).astype(np.uint8) * 255, cv2.DIST_L2, 5)
    raw_cands = [
        (cx, cy, float(dist_b[int(round(cy)), int(round(cx))]))
        for cx, cy in dash_pts
        if float(dist_b[int(round(cy)), int(round(cx))]) >= 22.0
    ]
    if len(raw_cands) < 10:
        raise ValueError(f"Too few dashed centerline anchors extracted ({len(raw_cands)})")

    med_db = float(np.median([d for _, _, d in raw_cands]))
    db_min = max(22.0, 0.55 * med_db)
    db_max = 1.55 * med_db
    good = [(cx, cy) for cx, cy, db in raw_cands if db_min <= db <= db_max]
    if len(good) < 10:
        good = [(cx, cy) for cx, cy, _ in raw_cands]

    n = len(good)
    adj: list[list[tuple[float, int]]] = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d = float(math.hypot(good[i][0] - good[j][0], good[i][1] - good[j][1]))
            if d <= 165.0 and not _seg_crosses_mask(good[i], good[j], border_mask):
                adj[i].append((d, j))
                adj[j].append((d, i))
    for i in range(n):
        adj[i].sort()

    vis = [False] * n
    best_comp: list[int] = []
    for i in range(n):
        if vis[i]:
            continue
        comp: list[int] = []
        q: deque[int] = deque([i])
        vis[i] = True
        while q:
            u = q.popleft()
            comp.append(u)
            for _, v in adj[u]:
                if not vis[v]:
                    vis[v] = True
                    q.append(v)
        if len(comp) > len(best_comp):
            best_comp = comp

    comp_set = set(best_comp)
    best_rank: tuple[int, int, float] | None = None
    best_tour: np.ndarray | None = None
    for start in best_comp:
        if len(adj[start]) < 2:
            continue
        used = {start}
        tour = [start]
        prev_dir: tuple[float, float] | None = None
        while True:
            cur = tour[-1]
            cands = [(d, v) for d, v in adj[cur] if v in comp_set and v not in used]
            if not cands:
                break
            if prev_dir is None:
                nxt = cands[0][1]
            else:
                def _edge_score(item: tuple[float, int]) -> float:
                    d_val, v_idx = item
                    dx = good[v_idx][0] - good[cur][0]
                    dy = good[v_idx][1] - good[cur][1]
                    length = max(math.hypot(dx, dy), 1e-6)
                    cos_a = (dx * prev_dir[0] + dy * prev_dir[1]) / length
                    if cos_a < -0.15:
                        return d_val * 6.0
                    return d_val * (1.5 - 0.5 * cos_a)

                nxt = min(cands, key=_edge_score)[1]
            dx = good[nxt][0] - good[cur][0]
            dy = good[nxt][1] - good[cur][1]
            length = max(math.hypot(dx, dy), 1e-6)
            prev_dir = (dx / length, dy / length)
            tour.append(nxt)
            used.add(nxt)

        close_d = float(
            math.hypot(good[tour[-1]][0] - good[tour[0]][0], good[tour[-1]][1] - good[tour[0]][1])
        )
        closes = close_d <= 150.0 and not _seg_crosses_mask(good[tour[-1]], good[tour[0]], border_mask)
        tpts_px = np.array([good[i] for i in tour], dtype=np.float64)
        max_seg = float(np.max(np.linalg.norm(np.roll(tpts_px, -1, axis=0) - tpts_px, axis=1)))
        rank = (1 if closes else 0, len(tour), -max_seg)
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_tour = tpts_px

    if best_tour is None or len(best_tour) < 10:
        raise ValueError("Failed to extract closed dash centerline loop from rectified board")

    # Prune isolated single-node spikes/detours (>75 deg kink) whose shortcut stays off borders.
    tour_pts = [tuple(p) for p in best_tour]
    changed = True
    while changed and len(tour_pts) > 12:
        changed = False
        m = len(tour_pts)
        for i in range(m):
            p_prev = tour_pts[(i - 1) % m]
            p_cur = tour_pts[i]
            p_next = tour_pts[(i + 1) % m]
            v1x, v1y = p_cur[0] - p_prev[0], p_cur[1] - p_prev[1]
            v2x, v2y = p_next[0] - p_cur[0], p_next[1] - p_cur[1]
            l1 = math.hypot(v1x, v1y)
            l2 = math.hypot(v2x, v2y)
            if l1 < 1e-6 or l2 < 1e-6:
                continue
            cos_turn = (v1x * v2x + v1y * v2y) / (l1 * l2)
            shortcut = math.hypot(p_next[0] - p_prev[0], p_next[1] - p_prev[1])
            if cos_turn < 0.25 and shortcut <= 140.0 and not _seg_crosses_mask(p_prev, p_next, border_mask):
                tour_pts.pop(i)
                changed = True
                break
    best_tour = np.array(tour_pts, dtype=np.float64)

    # Convert rectified pixel coordinates -> world meters (origin bottom-left, +X right, +Y up).
    pts_world = np.column_stack(
        [
            best_tour[:, 0] / px_per_m,
            board_height_m - best_tour[:, 1] / px_per_m,
        ]
    )
    pts_world = _ensure_ccw(pts_world)
    pts_u, tangents_u, _, _ = _resample_closed_polyline(pts_world, ds_m=0.002)

    # Sample local half lane width directly from distance-to-solid-border along the centerline.
    u_px = np.clip(np.round(pts_u[:, 0] * px_per_m).astype(int), 0, dst_w - 1)
    v_px = np.clip(np.round((board_height_m - pts_u[:, 1]) * px_per_m).astype(int), 0, dst_h - 1)
    raw_hw_m = dist_b[v_px, u_px].astype(np.float64) / px_per_m
    raw_hw_m = np.clip(raw_hw_m, 0.035, 0.085)
    # Circular moving average (~40 mm window) for smooth local off-track boundary.
    hw_pad = np.concatenate([raw_hw_m[-10:], raw_hw_m, raw_hw_m[:10]])
    local_hw = np.convolve(hw_pad, np.ones(21, dtype=np.float64) / 21.0, mode="valid")
    return pts_u, local_hw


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
        dense_chunks.append(
            b0[:, None] * p0 + b1[:, None] * p1 + b2[:, None] * p2 + b3[:, None] * p3
        )
    dense = np.vstack(dense_chunks)
    dense = _ensure_ccw(dense)
    return _resample_closed_polyline(dense, ds_m=ds_m)


def load_track_manifest(
    manifest_path: str | Path = "sim_tracks.yaml",
) -> tuple[dict[str, TrackManifestEntry], dict[str, str]]:
    """Load real and fallback track metadata plus aliases from sim_tracks.yaml."""
    path = Path(manifest_path)
    if not path.is_file():
        return {}, {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Track manifest '{path}' must be a YAML mapping")

    aliases_raw = raw.get("aliases") or {}
    aliases = {str(k): str(v) for k, v in aliases_raw.items()}

    tracks_raw = raw.get("tracks") or {}
    entries: dict[str, TrackManifestEntry] = {}
    for name, item in tracks_raw.items():
        if not isinstance(item, dict):
            raise ValueError(f"Track entry '{name}' in '{path}' must be a mapping")
        corners_raw = item.get("corners")
        corners: tuple[tuple[float, float], ...] | None = None
        if corners_raw is not None:
            if not isinstance(corners_raw, list) or len(corners_raw) != 4:
                raise ValueError(f"Track '{name}' corners must be a list of 4 [x, y] points")
            corners = tuple((float(pt[0]), float(pt[1])) for pt in corners_raw)

        sp_raw = item.get("start_pose")
        start_pose: StartPoseOverride | None = None
        if sp_raw is not None:
            start_pose = StartPoseOverride(
                x_m=float(sp_raw["x_m"]),
                y_m=float(sp_raw["y_m"]),
                yaw_deg=float(sp_raw["yaw_deg"]),
            )

        entries[str(name)] = TrackManifestEntry(
            name=str(name),
            image_path=str(item["image_path"]) if item.get("image_path") else None,
            width_cm=float(item["width_cm"]),
            height_cm=float(item["height_cm"]),
            profile=str(item["profile"]),
            lab_threshold=float(item.get("lab_threshold", 25.0)),
            corners=corners,
            start_pose=start_pose,
            primary=bool(item.get("primary", True)),
            synthetic=bool(item.get("synthetic", False)),
        )
    return entries, aliases


def list_available_tracks(
    manifest_path: str | Path = "sim_tracks.yaml",
) -> list[TrackManifestEntry]:
    """Return ordered list of tracks defined in sim_tracks.yaml."""
    entries, _ = load_track_manifest(manifest_path)
    return list(entries.values())


def resolve_track_name(name: str, manifest_path: str | Path = "sim_tracks.yaml") -> str:
    """Resolve track aliases (e.g., white_board -> white_70x100_a)."""
    entries, aliases = load_track_manifest(manifest_path)
    resolved = aliases.get(name, name)
    if entries and resolved not in entries:
        allowed = ", ".join(sorted(list(entries.keys()) + list(aliases.keys())))
        raise ValueError(f"Unknown track '{name}'. Available: {allowed}")
    return resolved


class TrackWorld:
    """World texture and evaluation-only centerline/boundary geometry for a closed loop."""

    def __init__(
        self,
        name: str,
        *,
        direction: str = "ccw",
        board_width_m: float = 1.00,
        board_height_m: float = 0.70,
        default_profile: str = "white_board_black_dash",
        floor_margin_m: float = 0.60,
        px_per_m: float = 1000.0,
        texture_bgr: np.ndarray,
        centerline_xy: np.ndarray,
        local_half_width_m: np.ndarray,
        floor_bgr: tuple[int, int, int] = _DARK_FLOOR_BGR,
        start_pose_override: StartPoseOverride | None = None,
        source_image_path: str | None = None,
        corners_px: np.ndarray | None = None,
    ) -> None:
        if direction not in {"cw", "ccw"}:
            raise ValueError(f"direction must be 'cw' or 'ccw' (got {direction!r})")

        self.name = name
        self.direction = direction
        self.default_profile = default_profile
        self.board_width_m = float(board_width_m)
        self.board_height_m = float(board_height_m)
        self.px_per_m = float(px_per_m)
        self.origin_x_m = -float(floor_margin_m)
        self.origin_y_max_m = float(board_height_m + floor_margin_m)
        self.floor_bgr = floor_bgr
        self.texture_bgr = texture_bgr
        self.source_image_path = source_image_path
        self.corners_px = corners_px
        self._minimap_base_cache: dict[tuple[int, int], np.ndarray] = {}

        # Canonicalize loop to CCW first.
        pts = _ensure_ccw(centerline_xy)
        hw = local_half_width_m.copy()
        if not np.array_equal(pts, centerline_xy):
            hw = hw[::-1].copy()

        # Recompute tangents for start selection.
        tangents = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
        tangents = tangents / np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-9)

        if start_pose_override is not None:
            d2 = (pts[:, 0] - start_pose_override.x_m) ** 2 + (pts[:, 1] - start_pose_override.y_m) ** 2
            start_idx = int(np.argmin(d2))
        else:
            start_idx = _select_straightest_start_idx(tangents)

        pts = np.roll(pts, -start_idx, axis=0)
        hw = np.roll(hw, -start_idx, axis=0)

        if direction == "cw":
            # Reverse direction while keeping index 0 at the same physical start location.
            pts = np.vstack([pts[:1], pts[1:][::-1]])
            hw = np.concatenate([hw[:1], hw[1:][::-1]])

        tangents = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
        tangents = tangents / np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-9)
        step_lens = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)

        self.centerline_xy = pts
        self.tangents_xy = tangents
        self.left_normals_xy = np.column_stack([-tangents[:, 1], tangents[:, 0]])
        self.s_m = np.concatenate(([0.0], np.cumsum(step_lens[:-1])))
        self.length_m = float(np.sum(step_lens))
        self.local_half_width_m = hw
        self.lane_half_width_m = float(np.median(hw))
        self._start_override = start_pose_override

    def world_to_tex(self, x_m: float, y_m: float) -> tuple[float, float]:
        return (x_m - self.origin_x_m) * self.px_per_m, (self.origin_y_max_m - y_m) * self.px_per_m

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

    def start_pose(self) -> tuple[float, float, float]:
        """Return (x_m, y_m, yaw_rad) positioned on the dashed centerline facing travel direction."""
        if self._start_override is not None:
            yaw = math.radians(self._start_override.yaw_deg)
            if self.direction == "cw":
                yaw = _wrap_angle(yaw + math.pi)
            return self._start_override.x_m, self._start_override.y_m, yaw
        x, y = float(self.centerline_xy[0, 0]), float(self.centerline_xy[0, 1])
        tx, ty = float(self.tangents_xy[0, 0]), float(self.tangents_xy[0, 1])
        return x, y, math.atan2(ty, tx)

    def is_outside_board(self, x_m: float, y_m: float) -> bool:
        return (
            x_m < 0.0
            or x_m > self.board_width_m
            or y_m < 0.0
            or y_m > self.board_height_m
        )

    def is_off_track(self, x_m: float, y_m: float, proj: TrackProjection) -> bool:
        if self.is_outside_board(x_m, y_m):
            return True
        return proj.abs_cte_m > float(self.local_half_width_m[proj.nearest_idx])

    def board_edge_distance_m(self, x_m: float, y_m: float) -> float:
        """Signed distance outside the board rectangle (0 if inside, >0 if outside)."""
        dx = max(0.0, -x_m, x_m - self.board_width_m)
        dy = max(0.0, -y_m, y_m - self.board_height_m)
        return math.hypot(dx, dy)

    def project_pose(
        self,
        x_m: float,
        y_m: float,
        yaw_rad: float,
        hint_idx: int | None = None,
    ) -> TrackProjection:
        """Project pose onto the evaluation centerline (local window with global fallback)."""
        pts = self.centerline_xy
        n = len(pts)
        idx = -1

        if hint_idx is not None:
            half_win = 50
            idxs = np.arange(hint_idx - half_win, hint_idx + half_win + 1) % n
            local = pts[idxs]
            d2 = (local[:, 0] - x_m) ** 2 + (local[:, 1] - y_m) ** 2
            best_local = int(np.argmin(d2))
            if float(d2[best_local]) <= (self.lane_half_width_m * 2.5) ** 2:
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

    def _board_crop_bounds(self, pad_px: int = 60) -> tuple[int, int, int, int]:
        bx1 = int(round((0.0 - self.origin_x_m) * self.px_per_m))
        by1 = int(round((self.origin_y_max_m - self.board_height_m) * self.px_per_m))
        bx2 = int(round((self.board_width_m - self.origin_x_m) * self.px_per_m))
        by2 = int(round((self.origin_y_max_m - 0.0) * self.px_per_m))
        h, w = self.texture_bgr.shape[:2]
        return max(0, bx1 - pad_px), max(0, by1 - pad_px), min(w, bx2 + pad_px), min(h, by2 + pad_px)

    def render_minimap_base(self, width: int = 300, height: int = 260) -> np.ndarray:
        """Render aspect-preserving top-down board minimap with dark letterboxing."""
        key = (int(width), int(height))
        cached = self._minimap_base_cache.get(key)
        if cached is not None:
            return cached.copy()

        x1, y1, x2, y2 = self._board_crop_bounds(pad_px=60)
        crop = self.texture_bgr[y1:y2, x1:x2]
        ch, cw = crop.shape[:2]
        scale = min(width / max(cw, 1), height / max(ch, 1))
        nw = max(1, int(round(cw * scale)))
        nh = max(1, int(round(ch * scale)))
        resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)

        canvas = np.full((height, width, 3), 32, dtype=np.uint8)
        ox = (width - nw) // 2
        oy = (height - nh) // 2
        canvas[oy : oy + nh, ox : ox + nw] = resized
        self._minimap_base_cache[key] = canvas
        return canvas.copy()

    def world_to_minimap(
        self,
        x_m: float,
        y_m: float,
        width: int = 300,
        height: int = 260,
    ) -> tuple[int, int]:
        x1, y1, x2, y2 = self._board_crop_bounds(pad_px=60)
        cw = x2 - x1
        ch = y2 - y1
        scale = min(width / max(cw, 1), height / max(ch, 1))
        nw = max(1, int(round(cw * scale)))
        nh = max(1, int(round(ch * scale)))
        ox = (width - nw) // 2
        oy = (height - nh) // 2

        u_tex, v_tex = self.world_to_tex(x_m, y_m)
        px = int(round(ox + (u_tex - x1) * scale))
        py = int(round(oy + (v_tex - y1) * scale))
        return max(0, min(width - 1, px)), max(0, min(height - 1, py))


def save_track_previews(
    track_name: str,
    raw_image_bgr: np.ndarray,
    corners: np.ndarray,
    rectified_bgr: np.ndarray,
    world: TrackWorld,
    out_dir: Path = _DEFAULT_PREVIEW_DIR,
) -> tuple[Path, Path]:
    """Save rectified texture and side-by-side corner/start preview image under runs/sim_tracks/."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rect_path = out_dir / f"{track_name}_rectified.png"
    prev_path = out_dir / f"{track_name}_preview.png"
    cv2.imwrite(str(rect_path), rectified_bgr)

    # Left panel: source image with detected 4-corner quad.
    left = raw_image_bgr.copy()
    quad_i = np.round(corners).astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(left, [quad_i], True, (40, 230, 60), 5, cv2.LINE_AA)
    labels = ("TL", "TR", "BR", "BL")
    for idx, (cx, cy) in enumerate(np.round(corners).astype(int)):
        cv2.circle(left, (cx, cy), 14, (0, 220, 255), -1, cv2.LINE_AA)
        cv2.putText(
            left,
            labels[idx],
            (cx + 16, cy - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (0, 255, 255),
            3,
            cv2.LINE_AA,
        )

    # Right panel: rectified board with faint centerline and start pose arrows (CCW green, CW blue).
    right = rectified_bgr.copy()
    rh, rw = right.shape[:2]
    cl_px = np.column_stack(
        [
            world.centerline_xy[:, 0] * world.px_per_m,
            (world.board_height_m - world.centerline_xy[:, 1]) * world.px_per_m,
        ]
    ).astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(right, [cl_px], True, (0, 200, 255), 3, cv2.LINE_AA)

    sx, sy, syaw = world.start_pose()
    su = int(round(sx * world.px_per_m))
    sv = int(round((world.board_height_m - sy) * world.px_per_m))
    cv2.circle(right, (su, sv), 12, (40, 220, 60), -1, cv2.LINE_AA)
    # Arrow along current direction (green if ccw, blue if cw).
    arrow_len = 90.0
    eu = int(round((sx + (arrow_len / world.px_per_m) * math.cos(syaw)) * world.px_per_m))
    ev = int(round((world.board_height_m - (sy + (arrow_len / world.px_per_m) * math.sin(syaw))) * world.px_per_m))
    color = (40, 220, 60) if world.direction == "ccw" else (240, 140, 40)
    cv2.arrowedLine(right, (su, sv), (eu, ev), color, 5, tipLength=0.35)
    cv2.putText(
        right,
        f"{track_name} ({world.board_width_m*100:.0f}x{world.board_height_m*100:.0f}cm, {world.direction.upper()})",
        (12, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (20, 20, 20),
        4,
        cv2.LINE_AA,
    )
    cv2.putText(
        right,
        f"{track_name} ({world.board_width_m*100:.0f}x{world.board_height_m*100:.0f}cm, {world.direction.upper()})",
        (12, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )

    target_h = 640
    left_s = cv2.resize(left, (int(round(left.shape[1] * target_h / left.shape[0])), target_h), interpolation=cv2.INTER_AREA)
    right_s = cv2.resize(right, (int(round(rw * target_h / rh)), target_h), interpolation=cv2.INTER_AREA)
    combined = np.hstack([left_s, np.full((target_h, 12, 3), 24, dtype=np.uint8), right_s])
    cv2.imwrite(str(prev_path), combined)
    return rect_path, prev_path


def _embed_board_on_floor(
    rectified_bgr: np.ndarray,
    *,
    floor_margin_m: float = 0.60,
    px_per_m: float = 1000.0,
    floor_bgr: tuple[int, int, int] = _DARK_FLOOR_BGR,
) -> np.ndarray:
    bh, bw = rectified_bgr.shape[:2]
    pad = int(round(floor_margin_m * px_per_m))
    canvas = np.empty((bh + 2 * pad, bw + 2 * pad, 3), dtype=np.uint8)
    canvas[:, :] = np.array(floor_bgr, dtype=np.uint8)
    canvas[pad : pad + bh, pad : pad + bw] = rectified_bgr
    return canvas


def _build_synthetic_dark_mat(
    *,
    direction: str = "ccw",
    seed: int = 0,
    floor_margin_m: float = 0.60,
    px_per_m: float = 1000.0,
) -> TrackWorld:
    board_w_m, board_h_m = 1.00, 0.70
    lane_hw_m = 0.072
    pts, tangents, s_m, _ = _sample_closed_bspline(_SYNTHETIC_DARK_MAT_CONTROL_POINTS)
    normals = np.column_stack([-tangents[:, 1], tangents[:, 0]])

    bw = int(round(board_w_m * px_per_m))
    bh = int(round(board_h_m * px_per_m))
    board = np.empty((bh, bw, 3), dtype=np.uint8)
    board[:, :] = np.array((42, 82, 46), dtype=np.uint8)
    board[22 : bh - 22, 22 : bw - 22] = np.array((46, 46, 48), dtype=np.uint8)

    def _to_px(xy: np.ndarray) -> np.ndarray:
        return np.round(
            np.column_stack([xy[:, 0] * px_per_m, (board_h_m - xy[:, 1]) * px_per_m])
        ).astype(np.int32)

    left_px = _to_px(pts + normals * lane_hw_m).reshape((-1, 1, 2))
    right_px = _to_px(pts - normals * lane_hw_m).reshape((-1, 1, 2))
    cv2.polylines(board, [left_px], True, (232, 232, 232), 9, cv2.LINE_AA)
    cv2.polylines(board, [right_px], True, (232, 232, 232), 9, cv2.LINE_AA)

    period_m = 0.050
    in_dash = (s_m % period_m) < 0.026
    i = 0
    while i < len(pts):
        if not in_dash[i]:
            i += 1
            continue
        j = i
        while j < len(pts) and in_dash[j]:
            j += 1
        seg = _to_px(pts[i:j]).reshape((-1, 1, 2))
        if len(seg) >= 2:
            cv2.polylines(board, [seg], False, (238, 238, 238), 8, cv2.LINE_AA)
        i = j

    rng = np.random.default_rng(seed)
    grain = rng.normal(0.0, 2.0, size=(bh // 4, bw // 4)).astype(np.float32)
    grain_full = cv2.resize(grain, (bw, bh), interpolation=cv2.INTER_LINEAR)
    board = np.clip(board.astype(np.float32) + grain_full[:, :, None], 0.0, 255.0).astype(np.uint8)

    floor_bgr = (32, 34, 38)
    tex = _embed_board_on_floor(board, floor_margin_m=floor_margin_m, px_per_m=px_per_m, floor_bgr=floor_bgr)
    hw = np.full(len(pts), lane_hw_m, dtype=np.float64)
    return TrackWorld(
        name="dark_mat",
        direction=direction,
        board_width_m=board_w_m,
        board_height_m=board_h_m,
        default_profile="dark_mat_white_dash",
        floor_margin_m=floor_margin_m,
        px_per_m=px_per_m,
        texture_bgr=tex,
        centerline_xy=pts,
        local_half_width_m=hw,
        floor_bgr=floor_bgr,
    )


def build_track(
    name: str,
    *,
    direction: str = "ccw",
    seed: int = 0,
    manifest_path: str | Path = "sim_tracks.yaml",
    track_image_path: str | Path | None = None,
    save_previews: bool = False,
    preview_dir: Path = _DEFAULT_PREVIEW_DIR,
) -> TrackWorld:
    """Build a TrackWorld from sim_tracks.yaml (real rectified photo) or fallback dark_mat."""
    entries, aliases = load_track_manifest(manifest_path)
    resolved = aliases.get(name, name)

    if resolved == "dark_mat" and track_image_path is None:
        return _build_synthetic_dark_mat(direction=direction, seed=seed)

    if resolved in entries:
        entry = entries[resolved]
        if entry.synthetic and track_image_path is None:
            return _build_synthetic_dark_mat(direction=direction, seed=seed)
        img_path_str = str(track_image_path) if track_image_path is not None else entry.image_path
        if not img_path_str:
            raise ValueError(f"Track '{resolved}' has no image_path configured")
        img_path = Path(img_path_str)
        if not img_path.is_file():
            raise FileNotFoundError(f"Track source image not found: {img_path}")
        raw = cv2.imread(str(img_path))
        if raw is None:
            raise ValueError(f"Could not decode track image: {img_path}")

        if entry.corners is not None and track_image_path is None:
            corners = _order_quad_tl_tr_br_bl(np.array(entry.corners, dtype=np.float32))
        else:
            corners = detect_board_corners(raw, lab_threshold=entry.lab_threshold)

        rectified = rectify_board_image(raw, corners, entry.width_cm, entry.height_cm, px_per_m=1000.0)
        board_w_m = entry.width_cm / 100.0
        board_h_m = entry.height_cm / 100.0
        centerline_xy, local_hw = _extract_real_track_eval_geometry(
            rectified, board_w_m, board_h_m, px_per_m=1000.0
        )
        tex = _embed_board_on_floor(rectified, floor_margin_m=0.60, px_per_m=1000.0, floor_bgr=_DARK_FLOOR_BGR)
        world = TrackWorld(
            name=entry.name,
            direction=direction,
            board_width_m=board_w_m,
            board_height_m=board_h_m,
            default_profile=entry.profile,
            floor_margin_m=0.60,
            px_per_m=1000.0,
            texture_bgr=tex,
            centerline_xy=centerline_xy,
            local_half_width_m=local_hw,
            floor_bgr=_DARK_FLOOR_BGR,
            start_pose_override=entry.start_pose,
            source_image_path=str(img_path),
            corners_px=corners,
        )
        if save_previews:
            save_track_previews(entry.name, raw, corners, rectified, world, out_dir=preview_dir)
        return world

    if track_image_path is not None:
        img_path = Path(track_image_path)
        if not img_path.is_file():
            raise FileNotFoundError(f"Track image not found: {img_path}")
        raw = cv2.imread(str(img_path))
        if raw is None:
            raise ValueError(f"Could not decode track image: {img_path}")
        corners = detect_board_corners(raw)
        rectified = rectify_board_image(raw, corners, 70.0, 100.0, px_per_m=1000.0)
        centerline_xy, local_hw = _extract_real_track_eval_geometry(
            rectified, 0.70, 1.00, px_per_m=1000.0
        )
        tex = _embed_board_on_floor(rectified, floor_margin_m=0.60, px_per_m=1000.0, floor_bgr=_DARK_FLOOR_BGR)
        world = TrackWorld(
            name=resolved,
            direction=direction,
            board_width_m=0.70,
            board_height_m=1.00,
            default_profile=TRACK_DEFAULT_PROFILES.get(resolved, "white_board_black_dash"),
            floor_margin_m=0.60,
            px_per_m=1000.0,
            texture_bgr=tex,
            centerline_xy=centerline_xy,
            local_half_width_m=local_hw,
            floor_bgr=_DARK_FLOOR_BGR,
            source_image_path=str(img_path),
            corners_px=corners,
        )
        if save_previews:
            save_track_previews(resolved, raw, corners, rectified, world, out_dir=preview_dir)
        return world

    allowed = ", ".join(sorted(list(entries.keys()) + list(aliases.keys())))
    raise ValueError(f"Unknown track '{name}'. Available: {allowed}")
