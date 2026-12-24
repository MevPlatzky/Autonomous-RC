"""Track-color-agnostic dashed centerline detector and color-sampling helpers."""

from __future__ import annotations

from dataclasses import replace
import math

import cv2
import numpy as np

from autonomous_rc.config import PerceptionConfig, TrackProfileConfig
from autonomous_rc.core.types import FramePacket
from autonomous_rc.perception.types import ColorSample, LaneEstimate, TrackingStatus


def _bgr_to_luminance(bgr: tuple[int, int, int]) -> float:
    b, g, r = bgr
    return 0.114 * b + 0.587 * g + 0.299 * r


def _sample_patch_median_bgr(
    image: np.ndarray,
    patch: tuple[int, int, int, int],
) -> tuple[int, int, int]:
    h, w = image.shape[:2]
    x, y, pw, ph = patch
    x1 = max(0, min(w - 1, int(x)))
    y1 = max(0, min(h - 1, int(y)))
    x2 = max(x1 + 1, min(w, int(x + pw)))
    y2 = max(y1 + 1, min(h, int(y + ph)))
    region = image[y1:y2, x1:x2]
    med = np.median(region.reshape(-1, 3), axis=0)
    return (int(round(med[0])), int(round(med[1])), int(round(med[2])))


def sample_track_colors(
    image: np.ndarray,
    road_patch: tuple[int, int, int, int],
    marking_patch: tuple[int, int, int, int],
) -> ColorSample:
    """Sample median road/marking BGR colors from image patches and suggest polarity."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected BGR 3-channel image for color sampling")
    road_bgr = _sample_patch_median_bgr(image, road_patch)
    marking_bgr = _sample_patch_median_bgr(image, marking_patch)
    polarity = (
        "light_on_dark"
        if _bgr_to_luminance(marking_bgr) > _bgr_to_luminance(road_bgr)
        else "dark_on_light"
    )
    return ColorSample(
        road_color_bgr=road_bgr,
        marking_color_bgr=marking_bgr,
        suggested_polarity=polarity,
    )


def profile_from_color_sample(
    sample: ColorSample,
    base_profile: TrackProfileConfig,
    road_color_tolerance: float = 55.0,
) -> TrackProfileConfig:
    """Build a TrackProfileConfig adapted to a ColorSample."""
    if road_color_tolerance <= 0.0:
        raise ValueError("road_color_tolerance must be > 0")
    return replace(
        base_profile,
        polarity=sample.suggested_polarity,
        road_color_bgr=sample.road_color_bgr,
        road_color_tolerance=float(road_color_tolerance),
    )


def _find_band_spans(band_mask: np.ndarray, min_pixels: int = 2) -> list[float]:
    """Return horizontal centroid x-positions of active column runs in a band mask."""
    col_counts = np.count_nonzero(band_mask, axis=0)
    active = col_counts >= min_pixels
    if not np.any(active):
        return []

    spans: list[float] = []
    start: int | None = None
    for x, flag in enumerate(active):
        if flag and start is None:
            start = x
        elif not flag and start is not None:
            weights = col_counts[start:x].astype(np.float32)
            xs = np.arange(start, x, dtype=np.float32)
            spans.append(float(np.sum(xs * weights) / max(float(np.sum(weights)), 1.0)))
            start = None
    if start is not None:
        weights = col_counts[start:].astype(np.float32)
        xs = np.arange(start, len(col_counts), dtype=np.float32)
        spans.append(float(np.sum(xs * weights) / max(float(np.sum(weights)), 1.0)))
    return spans


class LaneDetector:
    """Deterministic, track-color-agnostic dashed centerline detector."""

    def __init__(
        self,
        perception_cfg: PerceptionConfig,
        profile_name: str | None = None,
    ) -> None:
        self._cfg = perception_cfg
        initial_name = profile_name if profile_name is not None else perception_cfg.default_profile
        self.set_profile(initial_name)

        self._morph_kernel: np.ndarray = self._build_morph_kernel(self._profile)
        self._road_close_kernel: np.ndarray = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 9))
        self._trapezoid_cache: tuple[tuple[int, int], np.ndarray, np.ndarray] | None = None

        self._smoothed_error = 0.0
        self._smoothed_curvature = 0.0
        self._smoothed_band_x: np.ndarray | None = None
        self._smoothed_poly: np.ndarray | None = None
        self._last_polyline: tuple[tuple[int, int], ...] = ()
        self._last_lookahead: tuple[int, int] | None = None
        self._lost_frames = self._cfg.max_coast_frames + 1
        self._has_lock = False
        self._has_initialized_error = False
        self._jump_cand_count = 0
        self._jump_cand_err: float | None = None

    @staticmethod
    def _build_morph_kernel(profile: TrackProfileConfig) -> np.ndarray:
        return cv2.getStructuringElement(cv2.MORPH_RECT, (profile.morph_kernel_width, 3))

    @property
    def profile_name(self) -> str:
        return self._profile_name

    @property
    def active_profile(self) -> TrackProfileConfig:
        return self._profile

    def set_profile(self, profile_name: str) -> None:
        if profile_name not in self._cfg.profiles:
            available = ", ".join(sorted(self._cfg.profiles.keys()))
            raise ValueError(
                f"Unknown track profile '{profile_name}'. Available profiles: {available}"
            )
        self._profile_name = profile_name
        self._profile = self._cfg.profiles[profile_name]
        self._morph_kernel = self._build_morph_kernel(self._profile)
        self.reset()

    def set_custom_profile(self, profile: TrackProfileConfig, name: str = "custom") -> None:
        self._profile_name = name
        self._profile = profile
        self._morph_kernel = self._build_morph_kernel(self._profile)
        self.reset()

    def reset(self) -> None:
        """Clear temporal smoothing and coasting state."""
        self._smoothed_error = 0.0
        self._smoothed_curvature = 0.0
        self._smoothed_band_x = None
        self._smoothed_poly = None
        self._last_polyline = ()
        self._last_lookahead = None
        self._lost_frames = self._cfg.max_coast_frames + 1
        self._has_lock = False
        self._has_initialized_error = False
        self._jump_cand_count = 0
        self._jump_cand_err = None

    def _get_trapezoid_mask(self, roi_h: int, roi_w: int) -> tuple[np.ndarray, np.ndarray]:
        key = (roi_h, roi_w)
        if self._trapezoid_cache is not None and self._trapezoid_cache[0] == key:
            return self._trapezoid_cache[1], self._trapezoid_cache[2]

        top_half = int(round(roi_w * self._cfg.roi_top_width_ratio * 0.5))
        bot_half = int(round(roi_w * self._cfg.roi_bottom_width_ratio * 0.5))
        cx = roi_w // 2
        poly = np.array(
            [
                [max(0, cx - bot_half), roi_h - 1],
                [min(roi_w - 1, cx + bot_half), roi_h - 1],
                [min(roi_w - 1, cx + top_half), 0],
                [max(0, cx - top_half), 0],
            ],
            dtype=np.int32,
        )
        mask = np.zeros((roi_h, roi_w), dtype=np.uint8)
        cv2.fillConvexPoly(mask, poly, 255)
        row_active = np.maximum(np.count_nonzero(mask, axis=1), 1).astype(np.float32)
        self._trapezoid_cache = (key, mask, row_active)
        return mask, row_active

    def _segment_markings(
        self,
        roi_bgr: np.ndarray,
        trap_mask: np.ndarray,
        row_active: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Produce (dash_mask, border_mask) inside the downscaled ROI."""
        profile = self._profile
        roi_h, roi_w = roi_bgr.shape[:2]

        # Unified polarity pipeline (KISS): invert light_on_dark and always run Black-Hat
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        if profile.polarity == "light_on_dark":
            gray = 255 - gray
        if self._cfg.blur_kernel_size > 1:
            k = self._cfg.blur_kernel_size
            gray = cv2.GaussianBlur(gray, (k, k), 0)

        enhanced = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, self._morph_kernel)
        _, binary = cv2.threshold(
            enhanced, profile.contrast_threshold, 255, cv2.THRESH_BINARY
        )

        # Suppress high-saturation distractors (e.g., colored curbs/grass on Track A)
        if profile.max_marking_saturation is not None:
            hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
            sat_ok = cv2.inRange(hsv[:, :, 1], 0, profile.max_marking_saturation)
            binary = cv2.bitwise_and(binary, sat_ok)

        # Restrict markings to road interior when a road reference color is configured
        if profile.road_color_bgr is not None:
            lab_roi = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
            ref_patch = np.array([[list(profile.road_color_bgr)]], dtype=np.uint8)
            ref_lab = cv2.cvtColor(ref_patch, cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
            diff = lab_roi - ref_lab
            dist = np.sqrt(np.sum(diff * diff, axis=2))
            road_mask = (dist <= profile.road_color_tolerance).astype(np.uint8) * 255
            road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, self._road_close_kernel)
            active_total = float(np.sum(row_active))
            if active_total > 0 and (np.count_nonzero(road_mask) / active_total) >= 0.05:
                binary = cv2.bitwise_and(binary, road_mask)

        binary = cv2.bitwise_and(binary, trap_mask)

        # Neutralize checkered start/finish rows or full-width horizontal glare bands
        row_fill = np.count_nonzero(binary, axis=1).astype(np.float32) / row_active
        bad_rows = row_fill > profile.max_row_fill_ratio
        if np.any(bad_rows):
            binary[bad_rows, :] = 0

        # Filter connected components into compact dash candidates vs. continuous solid rails
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        max_stroke_w = profile.max_stroke_width_ratio * roi_w
        max_dash_h = profile.max_dash_height_ratio * roi_h

        dash_lut = np.zeros(num_labels, dtype=np.uint8)
        border_lut = np.zeros(num_labels, dtype=np.uint8)
        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            if area < profile.min_component_area:
                continue

            is_solid_rail = bh > max_dash_h
            if profile.use_border_midpoint_fallback and is_solid_rail and bw <= roi_w * 0.65:
                border_lut[lbl] = 255

            if area > profile.max_component_area:
                continue
            if bw > max_stroke_w:
                continue
            if profile.filter_solid_borders and is_solid_rail:
                continue
            dash_lut[lbl] = 255

        dash_mask = dash_lut[labels]
        border_mask = border_lut[labels]

        return dash_mask, border_mask

    def _fit_centerline(
        self,
        ys: list[float],
        xs: list[float],
        ws: list[float],
        roi_w: int,
        roi_h: int,
    ) -> np.ndarray:
        y_arr = np.asarray(ys, dtype=np.float64)
        x_arr = np.asarray(xs, dtype=np.float64)
        w_arr = np.asarray(ws, dtype=np.float64)

        use_quad = self._cfg.fit_degree == 2 and len(ys) >= 4
        if use_quad:
            coeffs = np.polyfit(y_arr, x_arr, 2, w=w_arr)
            samples = np.polyval(coeffs, np.array([0.0, roi_h * 0.5, float(roi_h - 1)]))
            if np.all(np.isfinite(coeffs)) and np.all(
                (samples >= -0.5 * roi_w) & (samples <= 1.5 * roi_w)
            ):
                return coeffs

        lin = np.polyfit(y_arr, x_arr, 1, w=w_arr)
        return np.array([0.0, float(lin[0]), float(lin[1])], dtype=np.float64)

    def _build_full_coords(
        self,
        coeffs: np.ndarray,
        roi_w: int,
        roi_h: int,
        roi_y1_work: int,
        scale_x: float,
        scale_y: float,
        orig_w: int,
        orig_h: int,
        matched_ys: list[float] | None = None,
        matched_xs: list[float] | None = None,
    ) -> tuple[tuple[tuple[int, int], ...], tuple[int, int], float, float]:
        y_min = float(min(matched_ys)) if matched_ys else 0.0
        y_max = float(max(matched_ys)) if matched_ys else float(max(roi_h - 1, 1))

        # Draw polyline strictly through detected dash centroids (no extrapolation above board edge)
        if matched_ys and matched_xs:
            pts = sorted(zip(matched_ys, matched_xs), key=lambda p: p[0], reverse=True)
            polyline = [
                (
                    int(round(max(0.0, min(orig_w - 1.0, float(xv) * scale_x)))),
                    int(round(max(0.0, min(orig_h - 1.0, (roi_y1_work + float(yv)) * scale_y)))),
                )
                for yv, xv in pts
            ]
        else:
            y_samples = np.linspace(y_max, y_min, num=8)
            x_samples = np.polyval(coeffs, y_samples)
            polyline = [
                (
                    int(round(max(0.0, min(orig_w - 1.0, float(xv) * scale_x)))),
                    int(round(max(0.0, min(orig_h - 1.0, (roi_y1_work + float(yv)) * scale_y)))),
                )
                for yv, xv in zip(y_samples, x_samples)
            ]

        y_la_raw = (1.0 - self._cfg.lookahead_ratio) * max(roi_h - 1, 1)
        y_la = max(y_min, min(y_max, y_la_raw))
        x_la = float(np.polyval(coeffs, y_la))
        la_fx = int(round(max(0.0, min(orig_w - 1.0, x_la * scale_x))))
        la_fy = int(round(max(0.0, min(orig_h - 1.0, (roi_y1_work + y_la) * scale_y))))

        half_w = max(roi_w * 0.5, 1.0)
        lat_err = float(np.clip((x_la - half_w) / half_w, -1.0, 1.0))

        # Simple slope-based curvature proxy across detected span (avoids noisy quadratic bend)
        x_top = float(np.polyval(coeffs, y_min))
        x_bot = float(np.polyval(coeffs, y_max))
        curvature = float(np.clip((x_top - x_bot) / max(roi_w * 2.0, 1.0), -1.0, 1.0))
        if not math.isfinite(curvature):
            curvature = 0.0

        return tuple(polyline), (la_fx, la_fy), lat_err, curvature

    def _scan_bands(
        self,
        dash_mask: np.ndarray,
        border_mask: np.ndarray,
        band_edges: np.ndarray,
        roi_w: int,
        gate_half: float,
        init_band_x: np.ndarray | None,
    ) -> tuple[list[float], list[float], list[float], int, bool]:
        """Match dashed centerline anchors (and optional dual-border midpoints) bottom-to-top."""
        num_bands = len(band_edges) - 1
        min_lane_w = self._profile.min_lane_width_ratio * roi_w
        max_lane_w = self._profile.max_lane_width_ratio * roi_w

        matched_ys: list[float] = []
        matched_xs: list[float] = []
        matched_ws: list[float] = []
        dash_hits = 0
        used_border_fallback = False

        chained_ref_x: float | None = None
        for b_idx in range(num_bands - 1, -1, -1):
            by1 = int(band_edges[b_idx])
            by2 = max(by1 + 1, int(band_edges[b_idx + 1]))
            yc = 0.5 * (by1 + by2 - 1)

            if chained_ref_x is not None:
                ref_x = chained_ref_x
            elif init_band_x is not None and np.isfinite(init_band_x[b_idx]):
                ref_x = float(init_band_x[b_idx])
            else:
                ref_x = roi_w * 0.5

            dash_spans = _find_band_spans(dash_mask[by1:by2, :], min_pixels=2)
            gated = [sx for sx in dash_spans if abs(sx - ref_x) <= gate_half]
            if gated:
                best_x = min(gated, key=lambda sx: abs(sx - ref_x))
                matched_ys.append(yc)
                matched_xs.append(best_x)
                matched_ws.append(1.0)
                dash_hits += 1
                chained_ref_x = best_x
                continue

            if self._profile.use_border_midpoint_fallback:
                border_spans = _find_band_spans(border_mask[by1:by2, :], min_pixels=2)
                lefts = [bx for bx in border_spans if bx < ref_x]
                rights = [bx for bx in border_spans if bx > ref_x]
                if lefts and rights:
                    xl = max(lefts)
                    xr = min(rights)
                    lane_w = xr - xl
                    if min_lane_w <= lane_w <= max_lane_w:
                        mid_x = 0.5 * (xl + xr)
                        if abs(mid_x - ref_x) <= gate_half * 1.4:
                            matched_ys.append(yc)
                            matched_xs.append(mid_x)
                            matched_ws.append(0.5)
                            chained_ref_x = mid_x
                            used_border_fallback = True

        return matched_ys, matched_xs, matched_ws, dash_hits, used_border_fallback

    def detect(self, packet: FramePacket) -> LaneEstimate:
        """Detect the dashed lane centerline from a native-orientation BGR FramePacket."""
        image = packet.image
        if image is None or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("FramePacket.image must be a 3-channel BGR image")

        orig_h, orig_w = image.shape[:2]
        work_w = min(self._cfg.working_width, orig_w) if orig_w > 0 else self._cfg.working_width
        scale = work_w / max(orig_w, 1)
        work_h = max(2, int(round(orig_h * scale)))
        scale_x = orig_w / max(work_w, 1)
        scale_y = orig_h / max(work_h, 1)

        interp = (
            cv2.INTER_AREA
            if self._cfg.resize_interpolation == "area"
            else cv2.INTER_LINEAR
        )
        if orig_w != work_w or orig_h != work_h:
            small = cv2.resize(image, (work_w, work_h), interpolation=interp)
        else:
            small = image

        roi_y1 = int(round(self._cfg.roi_top_ratio * work_h))
        roi_y2 = max(roi_y1 + 4, int(round(self._cfg.roi_bottom_ratio * work_h)))
        roi_y2 = min(work_h, roi_y2)
        roi_bgr = small[roi_y1:roi_y2, :]
        roi_h, roi_w = roi_bgr.shape[:2]

        full_roi_box = (
            0,
            int(round(roi_y1 * scale_y)),
            orig_w,
            int(round(roi_y2 * scale_y)),
        )

        trap_mask, row_active = self._get_trapezoid_mask(roi_h, roi_w)
        dash_mask, border_mask = self._segment_markings(roi_bgr, trap_mask, row_active)

        num_bands = self._cfg.num_scanlines
        band_edges = np.linspace(0, roi_h, num=num_bands + 1, dtype=int)
        gating_mult = 1.0 if (self._has_lock and self._lost_frames == 0) else min(
            1.8, 1.0 + 0.12 * min(self._lost_frames, 6)
        )
        gate_half = self._cfg.gating_width_ratio * roi_w * gating_mult

        init_band_x = self._smoothed_band_x if self._has_lock else None
        matched_ys, matched_xs, matched_ws, _dash_hits, used_border_fallback = self._scan_bands(
            dash_mask, border_mask, band_edges, roi_w, gate_half, init_band_x
        )

        matched_count = len(matched_ys)
        weighted_hits = sum(matched_ws)
        confidence = float(min(1.0, weighted_hits / max(num_bands, 1)))

        accepted = False
        raw_poly: np.ndarray | None = None
        if matched_count >= 2 and confidence >= self._cfg.min_confidence:
            raw_poly = self._fit_centerline(matched_ys, matched_xs, matched_ws, roi_w, roi_h)
            _, _, raw_err, _ = self._build_full_coords(
                raw_poly, roi_w, roi_h, roi_y1, scale_x, scale_y, orig_w, orig_h,
                matched_ys=matched_ys, matched_xs=matched_xs,
            )
            # Guard against single-frame snaps to borders/floor: require consecutive confirmation
            if self._has_lock and abs(raw_err - self._smoothed_error) > self._cfg.max_err_jump:
                if (
                    self._jump_cand_err is not None
                    and abs(raw_err - self._jump_cand_err) <= 0.15
                ):
                    self._jump_cand_count += 1
                else:
                    self._jump_cand_count = 1
                self._jump_cand_err = raw_err
                if self._jump_cand_count >= self._cfg.reacquire_confirm_frames:
                    accepted = True
                    self._jump_cand_count = 0
                    self._jump_cand_err = None
            else:
                accepted = True
                self._jump_cand_count = 0
                self._jump_cand_err = None

        if accepted and raw_poly is not None:
            alpha = self._cfg.ema_alpha
            if not self._has_initialized_error or self._smoothed_poly is None:
                self._smoothed_poly = raw_poly.copy()
            else:
                self._smoothed_poly = alpha * raw_poly + (1.0 - alpha) * self._smoothed_poly

            polyline, la_pt, raw_err, raw_curv = self._build_full_coords(
                self._smoothed_poly, roi_w, roi_h, roi_y1, scale_x, scale_y, orig_w, orig_h,
                matched_ys=matched_ys, matched_xs=matched_xs,
            )
            self._last_polyline = polyline
            self._last_lookahead = la_pt
            if not self._has_initialized_error:
                self._smoothed_error = raw_err
                self._smoothed_curvature = raw_curv
                self._has_initialized_error = True
            else:
                self._smoothed_error = alpha * raw_err + (1.0 - alpha) * self._smoothed_error
                self._smoothed_curvature = (
                    alpha * raw_curv + (1.0 - alpha) * self._smoothed_curvature
                )

            band_ys = np.array(
                [0.5 * (band_edges[i] + max(band_edges[i] + 1, band_edges[i + 1]) - 1) for i in range(num_bands)]
            )
            self._smoothed_band_x = np.polyval(self._smoothed_poly, band_ys)
            self._lost_frames = 0
            self._has_lock = True

            return LaneEstimate(
                status=TrackingStatus.TRACKING,
                valid=True,
                lateral_error=float(np.clip(self._smoothed_error, -1.0, 1.0)),
                curvature=float(self._smoothed_curvature),
                confidence=confidence,
                lookahead_point=la_pt,
                centerline_points=polyline,
                roi_box=full_roi_box,
                matched_scanlines=matched_count,
                total_scanlines=num_bands,
                profile_name=self._profile_name,
                used_border_fallback=used_border_fallback,
            )

        # Gap / dropout / unconfirmed jump handling: COASTING -> LOST
        self._lost_frames += 1
        if self._has_lock and self._last_polyline and self._lost_frames <= self._cfg.max_coast_frames:
            decay = self._cfg.coast_decay
            self._smoothed_error *= decay
            self._smoothed_curvature *= decay
            return LaneEstimate(
                status=TrackingStatus.COASTING,
                valid=True,
                lateral_error=float(np.clip(self._smoothed_error, -1.0, 1.0)),
                curvature=float(self._smoothed_curvature),
                confidence=confidence,
                lookahead_point=self._last_lookahead,
                centerline_points=self._last_polyline,
                roi_box=full_roi_box,
                matched_scanlines=matched_count,
                total_scanlines=num_bands,
                profile_name=self._profile_name,
                used_border_fallback=used_border_fallback,
            )

        # Prolonged loss: decay smoothly to neutral
        self._smoothed_error *= self._cfg.lost_decay
        self._smoothed_curvature *= self._cfg.lost_decay
        if abs(self._smoothed_error) < 1e-4:
            self._smoothed_error = 0.0
        if abs(self._smoothed_curvature) < 1e-4:
            self._smoothed_curvature = 0.0
        self._has_lock = False
        self._smoothed_band_x = None
        self._smoothed_poly = None
        self._last_polyline = ()
        self._last_lookahead = None
        self._jump_cand_count = 0
        self._jump_cand_err = None

        return LaneEstimate(
            status=TrackingStatus.LOST,
            valid=False,
            lateral_error=float(np.clip(self._smoothed_error, -1.0, 1.0)),
            curvature=float(self._smoothed_curvature),
            confidence=confidence,
            lookahead_point=None,
            centerline_points=(),
            roi_box=full_roi_box,
            matched_scanlines=matched_count,
            total_scanlines=num_bands,
            profile_name=self._profile_name,
            used_border_fallback=used_border_fallback,
        )
