"""Track-color-agnostic dashed centerline detector and color-sampling helpers."""

from __future__ import annotations

from dataclasses import replace
import math

import cv2
import numpy as np

from autonomous_rc.config import PerceptionConfig, TrackProfileConfig
from autonomous_rc.core.types import FramePacket
from autonomous_rc.perception.types import ColorSample, LaneEstimate, SurfaceInfo, TrackingStatus

AUTO_PROFILE = "auto"  # classify the surface at runtime instead of naming a profile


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
    active = np.flatnonzero(col_counts >= min_pixels)
    if len(active) == 0:
        return []
    starts = np.concatenate([[0], np.flatnonzero(np.diff(active) > 1) + 1])
    weights = col_counts[active]
    centers = np.add.reduceat(active * weights, starts) / np.add.reduceat(weights, starts)
    return centers.tolist()


def _map_labels(lut: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """lut[labels], but several times faster for the usual case of at most 256 components."""
    if len(lut) > 256:
        return lut[labels]
    table = np.zeros(256, dtype=lut.dtype)
    table[: len(lut)] = lut
    return cv2.LUT(labels.astype(np.uint8), table)


def _flatten_glare(gray: np.ndarray, ratio: float) -> np.ndarray:
    """Cap the brightness at `ratio` times the typical road, so reflections leave no dark gaps between them."""
    road_level = float(np.median(gray[gray.shape[0] // 3 :: 2, ::2]))
    return np.minimum(gray, np.uint8(min(255.0, road_level * ratio)))


def _clamp(value: float, low: float, high: float) -> float:
    """np.clip for one number (np.clip costs 10-20 us per call)."""
    return float(min(max(value, low), high))


def _resize_roi(
    image: np.ndarray, work_w: int, work_h: int, roi_y1: int, roi_y2: int, interpolation: int
) -> np.ndarray:
    """Rows [roi_y1, roi_y2) of the frame resized to (work_w, work_h), without resizing the rest.

    General INTER_AREA is slow, only its exact halving is fast. So: halve while the picture stays at
    least twice as wide as the result, sample bilinearly at twice the size, halve again.
    """
    h, w = image.shape[:2]
    if (w, h) == (work_w, work_h):
        return image[roi_y1:roi_y2]
    size = (work_w, roi_y2 - roi_y1)
    area = interpolation == cv2.INTER_AREA
    f = 1
    while area and w // f >= 4 * work_w and w % (2 * f) == 0:
        f *= 2
    top, bottom = roi_y1 * h / work_h, roi_y2 * h / work_h
    y1 = max(0, int(top) // f - 1) * f
    y2 = min(h // f, int(bottom) // f + 2) * f
    rows = image[y1:y2]
    if f > 1:
        rows = cv2.resize(rows, (w // f, (y2 - y1) // f), interpolation=cv2.INTER_AREA)
    # The same sampling grid as for the whole frame: a cropped cv2.resize would shift it by up to a pixel.
    over = 2 if area else 1
    sx, sy = w / (f * work_w * over), h / (f * work_h * over)
    grid = np.array([[sx, 0.0, 0.5 * sx - 0.5], [0.0, sy, 0.5 * sy - 0.5 + (top - y1) / f]])
    out = cv2.warpAffine(
        rows,
        grid,
        (size[0] * over, size[1] * over),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return cv2.resize(out, size, interpolation=cv2.INTER_AREA) if area else out


_LUMA_BGR = np.array([0.114, 0.587, 0.299], dtype=np.float32)

# Ground-plane distances below are in camera heights (~5.2 cm on the real car).
_NEAR_Z = 1.2  # nearest usable ground distance
_FAR_Z = 6.0  # beyond this a border no longer triggers preview braking
_MAX_BORDER_Z = 5.0  # borders entirely beyond this are background clutter
_BRAKE_Z = 2.5  # a crossing border this close requests full slowdown
_TURN_IN_ALPHA = 0.5  # smoothing of the early turn-in push
_OFF_HUE_FRACTION = 0.25  # share of off-hue pixels that disqualifies a component
_BIAS_ALPHA = 0.25  # smoothing of the edge push, so border noise never shakes the wheel
_HEADING_ALPHA = 0.5  # smoothing of the signed lane heading used for early turn-in
_CHAIN_MAX_Z = 7.0  # dashes farther than this are too few pixels to place reliably
_CHAIN_MAX_GAP_Z = 2.6  # longest distance between consecutive dash centers
_CHAIN_MIN_ALIGN = 0.3  # cosine of the sharpest bend accepted between consecutive dashes
_JOIN_GAP_PX = 24  # max column gap (working-width pixels) bridged between border pieces
_BAND_MAX_GAP_Z = 3.0  # longest gap along the road between two dashes matched in the row bands
_PATH_MATCH_Z = 0.5  # a dash this close to the last path belongs to the lane
_PATH_MAX_DASHES = 3
_PATH_MAX_AGE = 5  # frames a path stays usable while no dash confirms it
_PATH_MIN_ALIGN = 0.5  # cosine of the sharpest bend between a dash and the next one
_PIECE_MAX_DY_PX = 5  # row offset up to which a blob beside a border end belongs to that border
_DASH_MIN_HALF_Z = 0.12  # a shorter blob has no reliable direction
_WALL_MIN_X = 0.1  # how far past the picture centre a border must be to count as driven at
_WALL_MIN_SLOPE = 0.15  # a border square across the view does not tell which way to turn
_WALL_MIN_ERROR = 0.5  # only a turn that is already under way is protected
_NOMINAL_DT_S = 0.04
_MAX_DT_S = 0.25
_EDGE_Z = 2.5  # borders within this range contribute to the edge push

# Surface classification (auto profile). Frame counts assume ~25 FPS.
# Config profile that supplies the parameters per kind (key: road_is_dark); any other profile of
# the same polarity is the fallback. The light one is the more sensitive of two near-identical
# board profiles and serves every light board, whatever its color.
_SURFACE_PARAMS = {False: "pink_board_black_dash", True: "dark_mat_white_dash"}
_STROKE_KERNEL = np.ones((3, 21), dtype=np.uint8)  # wider than any dash or border stroke
_STROKE_CONTRAST = 25  # gray levels between a stroke and the road around it
_STROKE_ROAD_TOL = 0.25  # what surrounds a stroke must match the road luminance this closely
_STROKE_MIN_PX = 40  # fewer stroke pixels than this say nothing about the surface
_SURFACE_MIN_SCORE = 0.3  # weaker evidence neither makes nor overturns a decision
_SURFACE_ALPHA = 0.2  # smoothing of the reported confidence
_SURFACE_CONFIRM_FRAMES = 10  # tracked, agreeing frames that make a decision trusted
_SURFACE_FLIP_FRAMES = 5  # consecutive opposing frames that correct an untrusted decision
_SURFACE_FLIP_FRAMES_TRUSTED = 50  # the same for a trusted one: outlasts driving through a hard shadow
_SURFACE_FORGET_FRAMES = 50  # untracked frames after which trust expires (car was moved)
_GAP_KERNEL = np.ones((9, 9), dtype=np.uint8)  # pixels of the small picture: spans a short gap between dashes
_SURFACE_TRUSTED_STRIDE = 5  # a trusted decision is re-checked only on every n-th frame


class _SurfaceClassifier:
    """Decides between a light board with dark ink and a dark road with light paint.

    Compares thin dark strokes with thin light strokes, counting only strokes that lie directly
    on the road color. No absolute brightness, hue or saturation is involved.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.road_is_dark: bool | None = None
        self.trusted = False
        self._belief = 0.0  # smoothed score: +1 only dark strokes, -1 only light strokes
        self._agreeing = 0
        self._opposing = 0
        self._untracked = 0
        self._skipped = 0  # frames since the last score of a trusted decision

    def due(self, *, tracked: bool) -> bool:
        """Whether this frame needs a score. Scoring is not free and a trusted decision is slow to change."""
        if not self.trusted:
            return True
        self._skipped += 1
        return tracked and self._skipped >= _SURFACE_TRUSTED_STRIDE  # update() ignores untracked scores

    @property
    def confidence(self) -> float:
        if self.road_is_dark is None:
            return 0.0
        return max(0.0, -self._belief if self.road_is_dark else self._belief)

    @staticmethod
    def score(roi_bgr: np.ndarray, road_bgr: np.ndarray | None) -> float | None:
        """[-1, 1] balance of dark (+) versus light (-) strokes, or None without evidence."""
        gray = cv2.GaussianBlur(cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        if road_bgr is None:
            h, w = gray.shape
            road = float(np.median(gray[h // 2 :, int(0.3 * w) : int(0.7 * w)]))
        else:
            road = float(road_bgr @ _LUMA_BGR)
        tol = max(20.0, _STROKE_ROAD_TOL * road)
        counts = []
        for op in (cv2.MORPH_CLOSE, cv2.MORPH_OPEN):  # removes dark strokes / removes light strokes
            around = cv2.morphologyEx(gray, op, _STROKE_KERNEL)
            strokes = cv2.compare(cv2.absdiff(around, gray), _STROKE_CONTRAST, cv2.CMP_GT)
            on_road = cv2.inRange(around, max(0.0, road - tol), min(255.0, road + tol))
            counts.append(cv2.countNonZero(cv2.bitwise_and(strokes, on_road)))
        dark, light = counts
        return (dark - light) / (dark + light) if dark + light >= _STROKE_MIN_PX else None

    def update(self, score: float | None, *, tracked: bool) -> bool:
        """Feed one frame; `tracked` says whether the lane was held. Returns True on a decision change.

        A score that stands for several frames (see due()) counts for all of them.
        """
        self._untracked = 0 if tracked else self._untracked + 1
        if self._untracked >= _SURFACE_FORGET_FRAMES:
            self.trusted = False
            self._agreeing = 0
        if score is None or (self.trusted and not tracked):
            return False  # off the lane the view shows floor and furniture: keep the decision
        if self.road_is_dark is None:
            if abs(score) < _SURFACE_MIN_SCORE:
                return False
            self.road_is_dark = score < 0.0
            self._belief = score
            return True
        frames = _SURFACE_TRUSTED_STRIDE if self.trusted else 1
        self._skipped = 0
        self._belief += (1.0 - (1.0 - _SURFACE_ALPHA) ** frames) * (score - self._belief)
        if (score < 0.0) == self.road_is_dark:
            self._opposing = 0
            self._agreeing += int(tracked)
            self.trusted = self.trusted or self._agreeing >= _SURFACE_CONFIRM_FRAMES
            return False
        if abs(score) < _SURFACE_MIN_SCORE:
            return False
        self._opposing += frames
        if self._opposing < (_SURFACE_FLIP_FRAMES_TRUSTED if self.trusted else _SURFACE_FLIP_FRAMES):
            return False
        self.reset()
        self.road_is_dark = score < 0.0
        self._belief = score
        return True


class LaneDetector:
    """Deterministic, track-color-agnostic dashed centerline detector."""

    def __init__(
        self,
        perception_cfg: PerceptionConfig,
        profile_name: str | None = None,
    ) -> None:
        self._cfg = perception_cfg
        self._auto = False
        self._surface = _SurfaceClassifier()
        initial_name = profile_name if profile_name is not None else perception_cfg.default_profile
        self.set_profile(initial_name)

        self._morph_kernel: np.ndarray = self._build_morph_kernel(self._profile)
        self._road_close_kernel: np.ndarray = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 9))
        self._border_kernel: np.ndarray = cv2.getStructuringElement(
            cv2.MORPH_RECT, (3, perception_cfg.border_kernel_height)
        )
        self._trapezoid_cache: tuple[tuple[int, int], np.ndarray, np.ndarray] | None = None

        self._smoothed_error = 0.0
        self._smoothed_curvature = 0.0
        self._smoothed_band_x: np.ndarray | None = None
        self._smoothed_poly: np.ndarray | None = None
        self._last_polyline: tuple[tuple[int, int], ...] = ()
        self._last_lookahead: tuple[int, int] | None = None
        self._path_px: np.ndarray | None = None  # (u, v) of the dashes behind the last accepted estimate
        self._path_age = 0
        self._dashes_only = False  # the last path came from _path_from_dashes
        self._shown_error = 0.0  # what the controller sees: the smoothed error with a limited slew rate
        self._dash_ids = np.empty(0, dtype=np.int64)
        self._dash_columns = np.empty((0, 2), dtype=np.int64)  # first and last image column of each dash
        self._dash_label_map: np.ndarray | None = None
        self._last_time: float | None = None
        self._lost_frames = self._cfg.max_coast_frames + 1
        self._has_lock = False
        self._has_initialized_error = False
        self._has_shown_error = False
        self._jump_cand_count = 0
        self._jump_cand_err: float | None = None
        self._road_bgr: np.ndarray | None = None
        self._lane_half: float | None = None
        self._smoothed_bias = 0.0
        self._smoothed_heading = 0.0
        self._smoothed_turn_in = 0.0
        self._dash_centroids: np.ndarray = np.empty((0, 2))  # (u, v) of dashes in any orientation

    @staticmethod
    def _build_morph_kernel(profile: TrackProfileConfig) -> np.ndarray:
        return cv2.getStructuringElement(cv2.MORPH_RECT, (profile.morph_kernel_width, 3))

    @property
    def profile_name(self) -> str:
        return self._profile_name

    @property
    def surface(self) -> SurfaceInfo:
        """What the detector currently believes it is driving on."""
        road = None if self._road_bgr is None else tuple(int(round(c)) for c in self._road_bgr)
        if self._auto:
            return SurfaceInfo(True, self._surface.road_is_dark, road, round(self._surface.confidence, 3))
        return SurfaceInfo(False, self._profile.polarity == "light_on_dark", road, 1.0)

    @property
    def active_profile(self) -> TrackProfileConfig:
        return self._profile

    def set_profile(self, profile_name: str) -> None:
        if profile_name == AUTO_PROFILE:
            for road_is_dark in (True, False):  # a missing polarity must fail here, not mid-drive
                self._use_surface(road_is_dark=road_is_dark)
            self._auto = True
            self.reset()
            return
        if profile_name not in self._cfg.profiles:
            available = ", ".join(sorted(self._cfg.profiles.keys()))
            raise ValueError(
                f"Unknown track profile '{profile_name}'. Available profiles: {available}"
            )
        self._auto = False
        self._profile_name = profile_name
        self._profile = self._cfg.profiles[profile_name]
        self._morph_kernel = self._build_morph_kernel(self._profile)
        self.reset()

    def set_custom_profile(self, profile: TrackProfileConfig, name: str = "custom") -> None:
        self._auto = False
        self._profile_name = name
        self._profile = profile
        self._morph_kernel = self._build_morph_kernel(self._profile)
        self.reset()

    def reset(self) -> None:
        """Clear temporal smoothing and coasting state."""
        self._smoothed_error = 0.0
        self._shown_error = 0.0
        self._smoothed_curvature = 0.0
        self._smoothed_band_x = None
        self._smoothed_poly = None
        self._last_polyline = ()
        self._last_lookahead = None
        self._path_px = None
        self._last_time = None
        self._lost_frames = self._cfg.max_coast_frames + 1
        self._has_lock = False
        self._has_initialized_error = False
        self._has_shown_error = False
        self._jump_cand_count = 0
        self._jump_cand_err = None
        self._road_bgr = None
        self._lane_half = None
        self._smoothed_bias = 0.0
        self._smoothed_heading = 0.0
        self._smoothed_turn_in = 0.0
        self._surface.reset()
        if self._auto:
            self._use_surface(road_is_dark=False)  # assumed until the first frame is seen

    def _use_surface(self, *, road_is_dark: bool) -> None:
        """Load the parameters of a surface kind."""
        polarity = "light_on_dark" if road_is_dark else "dark_on_light"
        profiles = self._cfg.profiles
        ordered = [profiles.get(_SURFACE_PARAMS[road_is_dark]), *profiles.values()]
        match = next((p for p in ordered if p is not None and p.polarity == polarity), None)
        if match is None:
            raise ValueError(f"The '{AUTO_PROFILE}' profile needs a configured {polarity} profile")
        self._profile = match
        self._profile_name = f"{AUTO_PROFILE}:{'dark' if road_is_dark else 'light'}"
        self._morph_kernel = self._build_morph_kernel(match)

    def _classify_surface(self, roi_bgr: np.ndarray) -> None:
        """Auto profile: update the surface decision and switch polarity when it changes."""
        surface = self._surface
        # Gaps between dashes of the opposite color look like dashes, so dashes alone do not confirm a surface.
        tracked = self._has_lock and self._lost_frames == 0 and not self._dashes_only
        # Once trusted, compare against the color of the driven lane rather than whatever is ahead.
        reference = self._road_bgr if surface.trusted and tracked else None
        score = surface.score(roi_bgr, reference) if surface.due(tracked=tracked) else None
        if surface.update(score, tracked=tracked):
            wanted = "light_on_dark" if surface.road_is_dark else "dark_on_light"
            if self._profile.polarity != wanted:
                self._use_surface(road_is_dark=bool(surface.road_is_dark))
                # Positions and colors measured with the wrong polarity are meaningless now. The
                # smoothed error stays, so the wheel does not jump.
                self._drop_lock()
                self._lost_frames = self._cfg.max_coast_frames + 1
                self._lane_half = None
                self._road_bgr = None
        if not surface.trusted and not self._has_lock:
            self._road_bgr = None  # sampled again on every frame until a lane is found

    def _drop_lock(self) -> None:
        """Forget where the lane was, but keep the smoothed error."""
        self._has_lock = False
        self._smoothed_band_x = None
        self._smoothed_poly = None
        self._last_polyline = ()
        self._last_lookahead = None
        self._path_px = None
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
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Produce (dash_mask, midpoint_border_mask, rail_labels) inside the downscaled ROI."""
        profile = self._profile
        roi_h, roi_w = roi_bgr.shape[:2]

        # Unified polarity pipeline (KISS): invert light_on_dark and always run Black-Hat
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        off_hue_map = self._off_hue_map(roi_bgr, gray)
        if profile.polarity == "light_on_dark":
            gray = 255 - gray
        if self._cfg.blur_kernel_size > 1:
            k = self._cfg.blur_kernel_size
            gray = cv2.GaussianBlur(gray, (k, k), 0)
        if self._cfg.glare_clip_ratio > 0.0 and profile.polarity != "light_on_dark":
            gray = _flatten_glare(gray, self._cfg.glare_clip_ratio)

        enhanced = self._open_gaps(cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, self._morph_kernel))
        _, binary = cv2.threshold(
            enhanced, profile.contrast_threshold, 255, cv2.THRESH_BINARY
        )

        self._dash_centroids = np.empty((0, 2))
        rail_labels = self._find_rails(off_hue_map, gray, enhanced, trap_mask)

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
        row_fill = cv2.reduce(binary, 1, cv2.REDUCE_SUM, dtype=cv2.CV_32F)[:, 0] / 255.0 / row_active
        bad_rows = row_fill > profile.max_row_fill_ratio
        if np.any(bad_rows):
            binary[bad_rows, :] = 0

        # Filter connected components into compact dash candidates vs. continuous solid rails
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        max_stroke_w = profile.max_stroke_width_ratio * roi_w
        max_dash_h = profile.max_dash_height_ratio * roi_h

        off_hue = self._off_hue_labels(off_hue_map, labels, stats[:, cv2.CC_STAT_AREA])
        dash_lut = np.zeros(num_labels, dtype=np.uint8)
        border_lut = np.zeros(num_labels, dtype=np.uint8)
        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            if area < profile.min_component_area or off_hue[lbl]:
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

        dash_mask = _map_labels(dash_lut, labels)
        dash_mask[rail_labels > 0] = 0
        border_mask = _map_labels(border_lut, labels)

        return dash_mask, border_mask, rail_labels

    def _open_gaps(self, contrast: np.ndarray) -> np.ndarray:
        """Blank pixels much weaker than the ink beside them.

        Short gaps between dashes are grey in the small picture. Taken for ink, they join the dashes into
        one long line that passes for a border in the middle of the lane.
        """
        share = self._cfg.gap_contrast_ratio
        if share <= 0.0:
            return contrast
        ink = cv2.convertScaleAbs(cv2.dilate(contrast, _GAP_KERNEL), alpha=share)
        return cv2.subtract(contrast, cv2.compare(contrast, ink, cv2.CMP_LT))

    def _off_hue_map(self, roi_bgr: np.ndarray, gray: np.ndarray) -> np.ndarray | None:
        """Boolean map of pixels whose hue is not explained by legitimate lane paint.

        HSV saturation cannot separate signs from ink here: black ink on a pink board is itself
        highly saturated. Paint is accepted if it is either neutral (white, gray, black) or
        looks like the road color rescaled to its own luminance (translucent ink, shadow).
        """
        limit = self._profile.max_chroma_residual
        if limit is None or self._road_bgr is None:
            return None
        blue, green, red = cv2.split(roi_bgr)
        neutral = cv2.subtract(
            cv2.max(cv2.max(blue, green), red), cv2.min(cv2.min(blue, green), red)
        )
        luma = max(float(self._road_bgr @ _LUMA_BGR), 1.0)
        tinted = [
            cv2.addWeighted(channel, 1.0, gray, -float(road) / luma, 0.0, dtype=cv2.CV_32F)
            for channel, road in zip((blue, green, red), self._road_bgr)
        ]
        spread = cv2.subtract(
            cv2.max(cv2.max(tinted[0], tinted[1]), tinted[2]),
            cv2.min(cv2.min(tinted[0], tinted[1]), tinted[2]),
        )
        off_hue = cv2.bitwise_and(
            cv2.compare(spread, limit, cv2.CMP_GT), cv2.compare(neutral, limit, cv2.CMP_GT)
        )
        return off_hue > 0

    @staticmethod
    def _off_hue_labels(off_hue: np.ndarray | None, labels: np.ndarray, areas: np.ndarray) -> np.ndarray:
        """Flag connected components with a large share of off-hue pixels.

        Voting per pixel matters: averaging would let a sign's black pole hide its colored face.
        """
        if off_hue is None or len(areas) <= 1:
            return np.zeros(len(areas), dtype=bool)
        votes = np.bincount(labels[off_hue], minlength=len(areas))
        flagged = votes > _OFF_HUE_FRACTION * areas
        flagged[0] = False
        return flagged

    def _find_rails(
        self,
        off_hue_map: np.ndarray | None,
        gray: np.ndarray,
        enhanced: np.ndarray,
        trap_mask: np.ndarray,
    ) -> np.ndarray:
        """Label long continuous borders, including ones crossing the view horizontally.

        The wide dash kernel is blind to horizontal strokes, so a tall kernel is added here.
        """
        profile = self._profile
        roi_h, roi_w = gray.shape[:2]
        if not self._cfg.border_tracking or not profile.filter_solid_borders:
            return np.zeros((roi_h, roi_w), dtype=np.int32)
        tall = self._open_gaps(cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, self._border_kernel))
        _, strokes = cv2.threshold(
            cv2.max(enhanced, tall), profile.contrast_threshold, 255, cv2.THRESH_BINARY
        )
        strokes = cv2.bitwise_and(strokes, trap_mask)
        num, labels, stats, centroids = cv2.connectedComponentsWithStats(strokes, connectivity=8)
        long_enough = (stats[:, cv2.CC_STAT_WIDTH] > self._cfg.border_min_width_ratio * roi_w) | (
            stats[:, cv2.CC_STAT_HEIGHT] > profile.max_dash_height_ratio * roi_h
        )
        long_enough[0] = False
        if self._cfg.dash_chain_z > 0.0:
            area = stats[:, cv2.CC_STAT_AREA]
            short = ~long_enough & (area >= profile.min_component_area) & (area <= profile.max_component_area)
            short[0] = False
            short &= ~self._off_hue_labels(off_hue_map, labels, area)
            self._dash_centroids = centroids[short]
            self._dash_ids = np.flatnonzero(short)
            self._dash_label_map = labels
            first_col = stats[short, cv2.CC_STAT_LEFT]
            self._dash_columns = np.column_stack([first_col, first_col + stats[short, cv2.CC_STAT_WIDTH] - 1])
        if not np.any(long_enough):
            return np.zeros((roi_h, roi_w), dtype=np.int32)
        long_enough &= ~self._off_hue_labels(off_hue_map, labels, stats[:, cv2.CC_STAT_AREA])
        lut = np.where(long_enough, np.arange(num), 0).astype(np.int32)
        return _map_labels(lut, labels)

    def _update_road_color(self, roi_bgr: np.ndarray, marking_mask: np.ndarray, *, tracked: bool) -> None:
        """Track the road color from pixels inside the driven lane only.

        Before the first lock the patch right in front of the car is used. Afterwards samples
        follow the tracked centerline and freeze whenever tracking is lost, so floor or shadow
        outside the board never becomes the reference.
        """
        roi_h, roi_w = roi_bgr.shape[:2]
        if self._road_bgr is not None and not tracked:
            return
        rows = np.linspace(roi_h * 0.35, roi_h - 1, num=10).astype(int)
        horizon = self._horizon_row(roi_h)
        half = 0.6 * (self._lane_half or 1.0) * (rows - horizon)
        if tracked and self._smoothed_poly is not None:
            centers = np.polyval(self._smoothed_poly, rows)
        else:
            centers = np.full(len(rows), roi_w * 0.5)
            half = np.minimum(half, roi_w * 0.2)
        samples: list[np.ndarray] = []
        for y, cx, hw in zip(rows, centers, half):
            x1, x2 = int(max(0, cx - hw)), int(min(roi_w, cx + hw))
            if x2 - x1 >= 4:
                line = roi_bgr[y, x1:x2:2]
                samples.append(line[marking_mask[y, x1:x2:2] == 0])
        if not samples:
            return
        px = np.concatenate(samples)
        if len(px) < 40:
            return
        median = np.median(px, axis=0).astype(np.float64)
        self._road_bgr = median if self._road_bgr is None else 0.15 * median + 0.85 * self._road_bgr

    # --- Flat-ground geometry (all distances in camera heights) ---------------------------

    def _horizon_row(self, roi_h: int) -> float:
        """Horizon row relative to the ROI top (negative: above the ROI)."""
        span = self._cfg.roi_bottom_ratio - self._cfg.roi_top_ratio
        return -(self._cfg.roi_top_ratio - self._cfg.horizon_ratio) * roi_h / span

    def _to_ground(
        self, us: np.ndarray, vs: np.ndarray, roi_w: int, roi_h: int
    ) -> tuple[np.ndarray, np.ndarray]:
        depth = np.maximum(np.asarray(vs, dtype=np.float64) - self._horizon_row(roi_h), 1.0)
        focal = self._cfg.focal_ratio * roi_w
        return (np.asarray(us, dtype=np.float64) - roi_w * 0.5) / depth, focal / depth

    def _to_image(
        self, gx: np.ndarray, gz: np.ndarray, roi_w: int, roi_h: int
    ) -> tuple[np.ndarray, np.ndarray]:
        focal = self._cfg.focal_ratio * roi_w
        return roi_w * 0.5 + focal * gx / gz, self._horizon_row(roi_h) + focal / gz

    def _trace_rails(self, rail_labels: np.ndarray) -> list[np.ndarray]:
        """Return one (u, v) polyline per rail, using its lowest (nearest) pixel per column."""
        points = cv2.findNonZero(rail_labels)
        if points is None or len(points) == 0:
            return []
        xs, ys = points.reshape(-1, 2).T  # OpenCV 4 returns (n, 1, 2), OpenCV 5 (n, 2)
        lbl = rail_labels[ys, xs]
        # Points come in row-major order, so the last write per column is the lowest pixel.
        lowest = np.full((int(lbl.max()) + 1, rail_labels.shape[1]), -1, dtype=np.int64)
        lowest[lbl, xs] = ys
        rails: list[np.ndarray] = []
        for low in lowest[np.any(lowest >= 0, axis=1)]:
            us = np.flatnonzero(low >= 0)[::4]
            depth = float(low.max()) - self._horizon_row(rail_labels.shape[0])
            if depth < self._cfg.focal_ratio * rail_labels.shape[1] / _MAX_BORDER_Z:
                continue  # wall base / board edge near the horizon, not a lane border
            if len(us) >= 3:
                rails.append(np.column_stack([us, low[us]]).astype(np.float64))

        # Faint ink splits one border into pieces (typically at a hairpin apex): rejoin them.
        rails.sort(key=lambda rail: rail[0, 0])
        joined: list[np.ndarray] = []
        for rail in rails:
            for i, prev in enumerate(joined):
                du, dv = rail[0] - prev[-1]
                if 0.0 <= du <= _JOIN_GAP_PX and abs(dv) <= 0.35 * _JOIN_GAP_PX:
                    joined[i] = np.vstack([prev, rail])
                    break
            else:
                joined.append(rail)
        return joined

    def _wall_side(self, rails: list[np.ndarray], roi_w: int, roi_h: int) -> float:
        """+1/-1 while the car turns right/left away from a border that already passed the picture centre.

        In a turn taken too wide, the outer border slides across the view to the inner side. Judged by
        its picture position alone it is then the opposite border, and would push the car over itself.
        """
        turn = self._smoothed_error
        if abs(turn) < _WALL_MIN_ERROR:
            return 0.0
        kernel = np.ones(5) / 5.0
        best, side = _EDGE_Z, 0.0
        for rail in rails:
            # Where the bottom row cuts a thick line, its lowest pixels say nothing about its direction.
            rail = rail[rail[:, 1] < roi_h - 2]
            if len(rail) < 8:
                continue
            gx, gz = self._to_ground(rail[:, 0], rail[:, 1], roi_w, roi_h)
            gx, gz = np.convolve(gx, kernel, mode="valid"), np.convolve(gz, kernel, mode="valid")
            near = int(np.argmin(np.hypot(gx, gz)))
            if gz[near] >= best:
                continue
            tx, tz = float(np.gradient(gx)[near]), float(np.gradient(gz)[near])
            norm = max(math.hypot(tx, tz), 1e-6)
            normal_x, normal_z = -tz / norm, tx / norm
            if normal_x * gx[near] + normal_z * gz[near] > 0.0:  # make it point to the car's side
                normal_x = -normal_x
            best = float(gz[near])
            toward = math.copysign(1.0, turn)
            side = toward if toward * normal_x > _WALL_MIN_SLOPE and toward * gx[near] > _WALL_MIN_X else 0.0
        return side

    def _path_from_rail(
        self, rails: list[np.ndarray], roi_w: int, roi_h: int
    ) -> tuple[float, list[float], list[float]] | None:
        """Pure-pursuit target from a single border when no dashes are usable.

        Offsets the border by half a lane toward the car and aims at the point one lookahead
        distance along that path. Works for borders crossing the view (hairpins), where a
        per-row centerline does not exist. Returns (target_x, path_ys, path_xs) in ROI pixels.
        """
        half = self._lane_half or 1.0
        tracks: list[tuple[float, np.ndarray, np.ndarray]] = []
        kernel = np.ones(5) / 5.0
        for rail in rails:
            if len(rail) < 8:
                continue
            gx, gz = self._to_ground(rail[:, 0], rail[:, 1], roi_w, roi_h)
            gx = np.convolve(gx, kernel, mode="valid")
            gz = np.convolve(gz, kernel, mode="valid")
            tracks.append((float(np.min(np.hypot(gx, gz))), gx, gz))
        if not tracks:
            return None
        tracks.sort(key=lambda t: t[0])
        # A border right under the car has an ambiguous side; prefer the other one if visible.
        chosen = tracks[1] if len(tracks) > 1 and tracks[0][0] < 0.35 * half else tracks[0]
        _, gx, gz = chosen
        if gz[0] > gz[-1]:  # walk away from the car
            gx, gz = gx[::-1], gz[::-1]
        tx, tz = np.gradient(gx), np.gradient(gz)
        norm = np.maximum(np.hypot(tx, tz), 1e-6)
        nx, nz = -tz / norm, tx / norm
        side = 1.0 if float(np.median(-(nx * gx + nz * gz))) >= 0.0 else -1.0
        cx, cz = gx + side * half * nx, gz + side * half * nz
        # Continue past the last visible point along the final border direction.
        steps = np.arange(1, 13) * 0.25
        k = min(4, len(cx) - 1)
        dx, dz = gx[-1] - gx[-1 - k], gz[-1] - gz[-1 - k]
        scale = max(math.hypot(dx, dz), 1e-6)
        cx = np.concatenate([cx, cx[-1] + steps * dx / scale])
        cz = np.concatenate([cz, cz[-1] + steps * dz / scale])

        row_la = (1.0 - self._cfg.lookahead_ratio) * max(roi_h - 1, 1)
        focal = self._cfg.focal_ratio * roi_w
        reach = focal / (row_la - self._horizon_row(roi_h))
        dist = np.hypot(cx, cz)
        start = int(np.argmin(dist))
        beyond = np.flatnonzero(dist[start:] >= reach)
        idx = start + int(beyond[0]) if len(beyond) else len(cx) - 1
        bearing = float(np.clip(math.atan2(cx[idx], max(cz[idx], 0.05)), -1.3, 1.3))
        target_x = float(np.clip(roi_w * 0.5 + focal * math.tan(bearing), 0.0, roi_w - 1.0))

        # Overlay points; a single bottom-row marker is used when the path itself is out of view.
        marker = (target_x, [float(roi_h - 1)], [target_x])
        visible = np.flatnonzero(cz[start : idx + 1] > _NEAR_Z) + start
        if len(visible) < 2:
            return marker
        us, vs = self._to_image(cx[visible], cz[visible], roi_w, roi_h)
        ok = (us >= 0) & (us < roi_w) & (vs >= 0) & (vs < roi_h)
        if np.count_nonzero(ok) < 2:
            return marker
        return target_x, [float(v) for v in vs[ok]], [float(u) for u in us[ok]]

    def _learn_lane_half(
        self, rails: list[np.ndarray], ys: list[float], xs: list[float], roi_w: int, roi_h: int
    ) -> None:
        """Learn the lane half-width from dash-to-border distance while both are visible."""
        if not rails or not ys:
            return
        dx, dz = self._to_ground(np.array(xs), np.array(ys), roi_w, roi_h)
        near = dz < 4.0
        if not np.any(near):
            return
        pts = np.vstack(rails)
        gx, gz = self._to_ground(pts[:, 0], pts[:, 1], roi_w, roi_h)
        dists = np.min(np.hypot(gx[:, None] - dx[near], gz[:, None] - dz[near]), axis=0)
        value = float(np.median(dists))
        if 0.6 <= value <= 1.6:
            prev = self._lane_half if self._lane_half is not None else 1.0
            self._lane_half = 0.95 * prev + 0.05 * value

    def _edge_and_preview(
        self,
        rails: list[np.ndarray],
        ys: list[float],
        xs: list[float],
        roi_w: int,
        roi_h: int,
    ) -> tuple[float, float, float, float]:
        """Return (edge_bias, preview_turn, signed heading, turn-in push)."""
        half = self._lane_half or 1.0
        bias = 0.0
        preview = 0.0
        heading = 0.0
        turn_in = 0.0
        if rails:
            pts = np.vstack(rails)
            gx, gz = self._to_ground(pts[:, 0], pts[:, 1], roi_w, roi_h)
            near = gz < _EDGE_Z
            margin = self._cfg.edge_margin_ratio * half
            left = near & (gx < 0.0)
            right = near & (gx >= 0.0)
            push_right = max(0.0, 1.0 + float(np.max(gx[left])) / margin) if np.any(left) else 0.0
            push_left = max(0.0, 1.0 - float(np.min(gx[right])) / margin) if np.any(right) else 0.0
            push = push_right - push_left
            ahead = np.abs(gx) < 0.4 * half
            if np.any(ahead):
                preview = (_FAR_Z - float(np.min(gz[ahead]))) / (_FAR_Z - _BRAKE_Z)
            crossing = self._crossing_push(rails, roi_w, roi_h, half)
            push += crossing
            turn_in = self._cfg.turn_in_bias * crossing
            bias = self._cfg.edge_bias_max * _clamp(push, -1.0, 1.0)
        if len(ys) >= 2:
            gx2, gz2 = self._to_ground(np.array(xs), np.array(ys), roi_w, roi_h)
            i_near, i_far = int(np.argmin(gz2)), int(np.argmax(gz2))
            angle = math.atan2(gx2[i_far] - gx2[i_near], max(gz2[i_far] - gz2[i_near], 1e-3))
            heading = _clamp(angle / (0.25 * math.pi), -1.0, 1.0)
            preview = max(preview, abs(heading))
        return bias, _clamp(preview, 0.0, 1.0), heading, turn_in

    def _clear_ahead(
        self, rails: list[np.ndarray], ys: list[float], xs: list[float], roi_w: int, roi_h: int
    ) -> float:
        """Free road ahead in camera heights: up to a border across it, else up to the farthest lane mark."""
        corridor = 0.4 * (self._lane_half or 1.0)
        crossing = _FAR_Z
        seen = 0.0
        for rail in rails:
            gx, gz = self._to_ground(rail[:, 0], rail[:, 1], roi_w, roi_h)
            seen = max(seen, float(np.max(gz)))
            across = np.abs(gx) < corridor
            if np.any(across):
                crossing = min(crossing, float(np.min(gz[across])))
        if ys:
            seen = max(seen, float(np.max(self._to_ground(np.array(xs), np.array(ys), roi_w, roi_h)[1])))
        return min(crossing, seen)

    def _crossing_push(self, rails: list[np.ndarray], roi_w: int, roi_h: int, half: float) -> float:
        """[-1, 1] push away from a border that crosses in front of the car (outer wall of a turn).

        The border runs from beside the car to the side the lane turns to, so steering starts
        before the dashes at the near lookahead row have moved.
        """
        start_z, full_z = self._cfg.turn_in_start_z, self._cfg.turn_in_full_z
        best_z = start_z
        push = 0.0
        for rail in rails:
            gx, gz = self._to_ground(rail[:, 0], rail[:, 1], roi_w, roi_h)
            ahead = np.abs(gx) < 0.4 * half
            if not np.any(ahead) or gx.min() > -0.4 * half or gx.max() < 0.4 * half:
                continue  # does not span the corridor
            z = float(np.min(gz[ahead]))
            turn_side = -1.0 if gx[int(np.argmin(gz))] > 0.0 else 1.0
            # The car's left turning circle is wider, so a left turn has to start farther out.
            z -= self._cfg.turn_in_left_extra_z if turn_side < 0.0 else 0.0
            if z < best_z:
                best_z = z
                push = turn_side * min(1.0, (start_z - z) / (start_z - full_z))
        return push

    def _dash_chain_heading(
        self, rail_labels: np.ndarray, start: tuple[float, float] | None, roi_w: int, roi_h: int
    ) -> tuple[float, float] | None:
        """Signed bearings (+/-1 = 45 deg) of the lane at the preview and at the wide-entry length.

        Row bands cannot follow a sharp turn: there the next dashes lie almost horizontally and
        beside the nearest one, not above it. Linking dash to dash on the ground plane can.
        """
        pts = self._dash_centroids
        if len(pts) < 2:
            return None
        gx, gz = self._to_ground(pts[:, 0], pts[:, 1], roi_w, roi_h)
        usable = gz < _CHAIN_MAX_Z
        pts, ground = pts[usable], np.column_stack([gx, gz])[usable]
        if len(pts) < 2:
            return None
        if start is not None:
            first = int(np.argmin(np.hypot(pts[:, 0] - start[0], pts[:, 1] - start[1])))
        else:
            first = int(np.argmin(np.hypot(ground[:, 0], ground[:, 1])))
            if self._crosses_rail(rail_labels, 0.5 * roi_w, roi_h - 1.0, *pts[first]):
                return None
        free = np.ones(len(pts), dtype=bool)
        free[first] = False
        path = [np.zeros(2), ground[first]]
        length = float(np.hypot(*ground[first]))
        direction = np.array([0.0, 1.0])
        current = first
        # The wider left turning circle needs the same turn to be seen from farther out.
        left_reach = self._cfg.dash_chain_z + self._cfg.turn_in_left_extra_z
        far_reach = max(left_reach, self._cfg.wide_entry_z if self._cfg.wide_entry_bias > 0.0 else 0.0)
        while length < far_reach:
            step = ground - ground[current]
            dist = np.maximum(np.hypot(step[:, 0], step[:, 1]), 1e-6)
            align = (step @ direction) / dist
            min_align = _CHAIN_MIN_ALIGN if len(path) > 2 else 0.0
            cost = np.where(free & (dist < _CHAIN_MAX_GAP_Z) & (align > min_align), dist * (2.0 - align), np.inf)
            nxt = int(np.argmin(cost))
            if not np.isfinite(cost[nxt]) or self._crosses_rail(rail_labels, *pts[current], *pts[nxt]):
                break
            path.append(ground[nxt])
            length += float(dist[nxt])
            direction = step[nxt] / dist[nxt]
            free[nxt] = False
            current = nxt
        if len(path) < 3:
            return None
        nodes = np.array(path)
        along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(nodes, axis=0).T))])
        reach = np.minimum([self._cfg.dash_chain_z, left_reach, far_reach], along[-1])
        x, z = np.interp(reach, along, nodes[:, 0]), np.interp(reach, along, nodes[:, 1])
        bearing = np.arctan2(x, np.maximum(z, 1e-3)) / (0.25 * math.pi)
        side = 1 if bearing[1] < min(float(bearing[0]), 0.0) else 0
        near, far = np.clip([bearing[side], bearing[2]], -1.0, 1.0)
        return float(near), float(far)

    def _path_from_dashes(
        self, rail_labels: np.ndarray, rails: list[np.ndarray], roi_w: int, roi_h: int
    ) -> tuple[float, list[float], list[float]] | None:
        """Pure-pursuit target from the dashes that continue the last confirmed path.

        When the nearest dash slides out of view in a turn, the next ones are beside it and the row
        bands miss them, although they lie exactly where the path was one frame ago. Each dash also
        shows the direction of the lane. Returns (target_x, path_ys, path_xs) in ROI pixels.
        """
        if self._path_px is None or self._path_age > _PATH_MAX_AGE or not len(self._dash_centroids):
            return None
        pts = self._dash_centroids
        dash = np.column_stack(self._to_ground(pts[:, 0], pts[:, 1], roi_w, roi_h))
        last = np.column_stack(self._to_ground(self._path_px[:, 0], self._path_px[:, 1], roi_w, roi_h))
        t = np.arange(0.0, len(last) - 1 + 1e-6, 0.1)
        line = np.column_stack([np.interp(t, np.arange(len(last)), last[:, k]) for k in (0, 1)])
        off = np.min(np.hypot(dash[:, None, 0] - line[None, :, 0], dash[:, None, 1] - line[None, :, 1]), axis=1)
        usable = (dash[:, 1] < _CHAIN_MAX_Z) & ~self._border_pieces(rails)
        near = np.flatnonzero(usable & (off < _PATH_MATCH_Z))
        if not len(near):
            return None
        ends = None
        for first in near[np.argsort(np.hypot(dash[near, 0], dash[near, 1]))]:  # skip a stub leaving the view
            ends = self._dash_ends(first, last, roi_w, roi_h)
            if ends is not None:
                break
        if ends is None:
            return None
        nodes = [ends[0], ends[1]]
        step = ends[1] - ends[0]
        direction = step / max(float(np.hypot(*step)), 1e-6)
        free = usable
        free[first] = False
        while len(nodes) < 2 + _PATH_MAX_DASHES:
            gap = dash - nodes[-1]
            dist = np.maximum(np.hypot(gap[:, 0], gap[:, 1]), 1e-6)
            align = (gap @ direction) / dist
            cost = np.where(free & (dist < _CHAIN_MAX_GAP_Z) & (align > _PATH_MIN_ALIGN), dist * (2.0 - align), np.inf)
            nxt = int(np.argmin(cost))
            if not np.isfinite(cost[nxt]):
                break
            a = self._to_image(*nodes[-1], roi_w, roi_h)
            if self._crosses_rail(rail_labels, float(a[0]), float(a[1]), *pts[nxt]):
                break
            nodes.append(dash[nxt])
            direction = gap[nxt] / dist[nxt]
            free[nxt] = False
        path = np.array(nodes)
        # Continue along the last known direction, then aim one lookahead distance ahead.
        path = np.vstack([path, path[-1] + direction * np.arange(1, 9)[:, None] * 0.25])
        row_la = (1.0 - self._cfg.lookahead_ratio) * max(roi_h - 1, 1)
        reach = self._cfg.focal_ratio * roi_w / (row_la - self._horizon_row(roi_h))
        beyond = np.flatnonzero(np.hypot(path[:, 0], path[:, 1]) >= reach)
        k = int(beyond[0]) if len(beyond) else len(path) - 1
        aim = path[k]
        if k > 0:
            r0, r1 = np.hypot(*path[k - 1]), np.hypot(*path[k])
            if r1 > r0:
                aim = path[k - 1] + (path[k] - path[k - 1]) * min(1.0, max(0.0, (reach - r0) / (r1 - r0)))
        bearing = float(np.clip(math.atan2(aim[0], max(aim[1], 0.05)), -1.3, 1.3))
        target_x = float(np.clip(roi_w * 0.5 + self._cfg.focal_ratio * roi_w * math.tan(bearing), 0.0, roi_w - 1.0))
        us, vs = self._to_image(path[: len(nodes), 0], path[: len(nodes), 1], roi_w, roi_h)
        return target_x, [float(v) for v in vs], [float(u) for u in us]

    def _border_pieces(self, rails: list[np.ndarray]) -> np.ndarray:
        """Mask of dash-sized blobs that merely continue a border whose ink is broken."""
        found = np.zeros(len(self._dash_centroids), dtype=bool)
        ends = [tuple(rail[i]) for rail in rails for i in (0, -1)]
        left, right = self._dash_columns[:, 0], self._dash_columns[:, 1]
        while ends:
            x, y = ends.pop()
            gap = np.minimum(np.abs(left - x), np.abs(right - x))
            new = ~found & (gap <= _JOIN_GAP_PX) & (np.abs(self._dash_centroids[:, 1] - y) <= _PIECE_MAX_DY_PX)
            found |= new
            for i in np.flatnonzero(new):
                ends += [(left[i], self._dash_centroids[i, 1]), (right[i], self._dash_centroids[i, 1])]
        return found

    def _dash_ends(self, index: int, last: np.ndarray, roi_w: int, roi_h: int) -> tuple[np.ndarray, np.ndarray] | None:
        """Ground positions of the two ends of one dash, ordered the way the last path was driven."""
        ys, xs = np.nonzero(self._dash_label_map == self._dash_ids[index])
        if len(ys) < 4:
            return None
        ground = np.column_stack(self._to_ground(xs, ys, roi_w, roi_h))
        mid = ground.mean(axis=0)
        _, _, axes = np.linalg.svd(ground - mid, full_matrices=False)
        along = (ground - mid) @ axes[0]
        # Which end is ahead: the one the last path was heading to.
        travel = last[-1] - last[0]
        sign = 1.0 if float(axes[0] @ travel) >= 0.0 else -1.0
        half = 0.5 * float(along.max() - along.min())
        if half < _DASH_MIN_HALF_Z:
            return None
        return mid - sign * half * axes[0], mid + sign * half * axes[0]

    @staticmethod
    def _crosses_rail(rail_labels: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> bool:
        """True if the straight segment between two ROI points touches a solid border."""
        steps = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
        h, w = rail_labels.shape[:2]
        t = np.arange(steps) / max(steps - 1, 1)
        xs = np.rint(x0 + t * (x1 - x0)).astype(np.intp)
        ys = np.rint(y0 + t * (y1 - y0)).astype(np.intp)
        return bool(rail_labels[np.minimum(np.maximum(ys, 0), h - 1), np.minimum(np.maximum(xs, 0), w - 1)].any())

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
        keep_order: bool = False,
    ) -> tuple[tuple[tuple[int, int], ...], tuple[int, int], float, float]:
        y_min = float(min(matched_ys)) if matched_ys else 0.0
        y_max = float(max(matched_ys)) if matched_ys else float(max(roi_h - 1, 1))

        # Draw polyline strictly through detected dash centroids (no extrapolation above board edge)
        if matched_ys and matched_xs:
            pts = list(zip(matched_ys, matched_xs))
            if not keep_order:
                pts.sort(key=lambda p: p[0], reverse=True)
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
        c2, c1, c0 = coeffs.tolist()
        x_la = (c2 * y_la + c1) * y_la + c0
        la_fx = int(round(max(0.0, min(orig_w - 1.0, x_la * scale_x))))
        la_fy = int(round(max(0.0, min(orig_h - 1.0, (roi_y1_work + y_la) * scale_y))))

        half_w = max(roi_w * 0.5, 1.0)
        lat_err = _clamp((x_la - half_w) / half_w, -1.0, 1.0)

        # Simple slope-based curvature proxy across detected span (avoids noisy quadratic bend)
        x_top = (c2 * y_min + c1) * y_min + c0
        x_bot = (c2 * y_max + c1) * y_max + c0
        curvature = _clamp((x_top - x_bot) / max(roi_w * 2.0, 1.0), -1.0, 1.0)
        if not math.isfinite(curvature):
            curvature = 0.0

        return tuple(polyline), (la_fx, la_fy), lat_err, curvature

    def _scan_bands(
        self,
        dash_mask: np.ndarray,
        border_mask: np.ndarray,
        rail_labels: np.ndarray,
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
        has_rails = bool(np.any(rail_labels))
        # Last accepted anchor. The first one is checked straight down its own image column rather
        # than from the car: a border may legitimately pass under the bottom-center pixel while
        # the dashes beside it are valid. Skipped without a fresh lock so that a car outside the
        # lane can still reacquire it.
        bottom = float(dash_mask.shape[0] - 1)
        check_first = has_rails and init_band_x is not None and self._lost_frames == 0
        origin: tuple[float, float] | None = None
        horizon = self._horizon_row(dash_mask.shape[0])
        focal = self._cfg.focal_ratio * roi_w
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
            if origin is None and check_first:
                gated = [sx for sx in gated if not self._crosses_rail(rail_labels, sx, bottom, sx, yc)]
            if gated:
                best_x = min(gated, key=lambda sx: abs(sx - ref_x))
                if origin is not None and focal / (yc - horizon) - focal / (origin[1] - horizon) > _BAND_MAX_GAP_Z:
                    break  # no lane marking is this far from the previous dash: wall base or clutter
                if has_rails and origin is not None and self._crosses_rail(rail_labels, *origin, best_x, yc):
                    break  # everything farther up lies beyond a solid border
                origin = (best_x, yc)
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
                        blocked = (
                            has_rails
                            and origin is not None
                            and self._crosses_rail(rail_labels, *origin, mid_x, yc)
                        )
                        if blocked:
                            break
                        if abs(mid_x - ref_x) <= gate_half * 1.4:
                            origin = (mid_x, yc)
                            matched_ys.append(yc)
                            matched_xs.append(mid_x)
                            matched_ws.append(0.5)
                            chained_ref_x = mid_x
                            used_border_fallback = True

        return matched_ys, matched_xs, matched_ws, dash_hits, used_border_fallback

    @staticmethod
    def _border_overlay(
        rails: list[np.ndarray], roi_w: int, roi_y1: int, scale_x: float, scale_y: float
    ) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]:
        """Nearest border on each side in full-frame pixels, classified by its nearest point."""
        sides: list[np.ndarray | None] = [None, None]
        for rail in rails:
            side = 0 if rail[int(np.argmax(rail[:, 1])), 0] < roi_w * 0.5 else 1
            current = sides[side]
            if current is None or rail[:, 1].max() > current[:, 1].max():
                sides[side] = rail
        left, right = (
            ()
            if rail is None
            else tuple(
                zip(
                    np.rint(rail[:, 0] * scale_x).astype(int).tolist(),
                    np.rint((roi_y1 + rail[:, 1]) * scale_y).astype(int).tolist(),
                )
            )
            for rail in sides
        )
        return left, right

    def _confirms(self, raw_err: float) -> bool:
        """Does this picture repeat the jump of the last one?

        In a quick turn the lane sweeps across the picture, so no two pictures agree. Moving on in the same
        direction confirms the jump just as well (confirm_sweep: the farthest it may move per picture).
        """
        assert self._jump_cand_err is not None
        step = raw_err - self._jump_cand_err
        away = self._jump_cand_err - self._smoothed_error
        return abs(step) <= 0.15 or (step * away > 0.0 and abs(step) <= self._cfg.confirm_sweep)

    def _limited_error(self, dt: float) -> float:
        """Smoothed error, moving no faster than the car itself could move the lane in the picture."""
        error = float(np.clip(self._smoothed_error, -1.0, 1.0))
        if self._cfg.max_err_rate > 0.0 and self._has_shown_error:
            limit = self._cfg.max_err_rate * dt
            error = max(self._shown_error - limit, min(self._shown_error + limit, error))
        self._shown_error = error
        self._has_shown_error = self._has_initialized_error
        return error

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
        roi_y1 = int(round(self._cfg.roi_top_ratio * work_h))
        roi_y2 = max(roi_y1 + 4, int(round(self._cfg.roi_bottom_ratio * work_h)))
        roi_y2 = min(work_h, roi_y2)
        roi_bgr = _resize_roi(image, work_w, work_h, roi_y1, roi_y2, interp)
        roi_h, roi_w = roi_bgr.shape[:2]

        full_roi_box = (
            0,
            int(round(roi_y1 * scale_y)),
            orig_w,
            int(round(roi_y2 * scale_y)),
        )

        dt = _NOMINAL_DT_S if self._last_time is None else packet.timestamp - self._last_time
        dt = max(_NOMINAL_DT_S, min(_MAX_DT_S, dt))  # late frames arrive in bursts: never less than nominal
        self._last_time = packet.timestamp
        self._path_age += 1
        trap_mask, row_active = self._get_trapezoid_mask(roi_h, roi_w)
        if self._auto:
            self._classify_surface(roi_bgr)
        if self._road_bgr is None:
            self._update_road_color(roi_bgr, np.zeros((roi_h, roi_w), dtype=np.uint8), tracked=False)
        dash_mask, border_mask, rail_labels = self._segment_markings(roi_bgr, trap_mask, row_active)
        rails = self._trace_rails(rail_labels)

        num_bands = self._cfg.num_scanlines
        band_edges = np.linspace(0, roi_h, num=num_bands + 1, dtype=int)
        gating_mult = 1.0 if (self._has_lock and self._lost_frames == 0) else min(
            1.8, 1.0 + 0.12 * min(self._lost_frames, 6)
        )
        gate_half = self._cfg.gating_width_ratio * roi_w * gating_mult

        init_band_x = self._smoothed_band_x if self._has_lock else None
        matched_ys, matched_xs, matched_ws, _dash_hits, used_border_fallback = self._scan_bands(
            dash_mask, border_mask, rail_labels, band_edges, roi_w, gate_half, init_band_x
        )

        confidence = float(min(1.0, sum(matched_ws) / max(num_bands, 1)))
        from_rail = False
        rail_target_x = 0.0
        weak = len(matched_ys) < 2 or confidence < self._cfg.min_confidence
        # Bands that end below the lookahead row saw only the dash that is about to leave the view.
        short = not weak and min(matched_ys) > (1.0 - self._cfg.lookahead_ratio) * (roi_h - 1) + 0.5 * roi_h / num_bands
        from_dashes = (
            self._path_from_dashes(rail_labels, rails, roi_w, roi_h) if self._has_lock and (weak or short) else None
        )
        self._dashes_only = from_dashes is not None
        if from_dashes is not None:
            rail_target_x, matched_ys, matched_xs = from_dashes
            used_border_fallback, from_rail = False, True
            confidence = max(confidence, self._cfg.min_confidence)
        elif weak:
            if self._has_lock and self._cfg.single_border_fallback:
                rail_path = self._path_from_rail(rails, roi_w, roi_h)
                if rail_path is not None:
                    rail_target_x, matched_ys, matched_xs = rail_path
                    used_border_fallback = from_rail = True
        elif not used_border_fallback:
            self._learn_lane_half(rails, matched_ys, matched_xs, roi_w, roi_h)
        matched_count = min(len(matched_ys), num_bands)
        edge_bias, preview_turn, heading, turn_in = self._edge_and_preview(
            rails, matched_ys, matched_xs, roi_w, roi_h
        )
        clear_ahead = self._clear_ahead(rails, matched_ys, matched_xs, roi_w, roi_h)
        if from_rail and len(matched_ys) < 2:  # only the aim point is known: use its bearing
            bearing = math.atan2(rail_target_x - 0.5 * roi_w, self._cfg.focal_ratio * roi_w)
            heading = float(np.clip(bearing / (0.25 * math.pi), -1.0, 1.0))
        if self._cfg.dash_chain_z > 0.0:
            near = (matched_xs[0], matched_ys[0]) if matched_ys and not used_border_fallback else None
            chained = self._dash_chain_heading(rail_labels, near, roi_w, roi_h)
            if chained is not None:
                heading, far_heading = chained
                turn_in -= self._cfg.wide_entry_bias * float(np.clip(far_heading - heading, -1.0, 1.0))
        wall = self._wall_side(rails, roi_w, roi_h) if self._has_lock else 0.0
        if wall != 0.0:
            # Neither the border's place in the picture nor a dash seen beyond it may undo the turn.
            edge_bias, turn_in, preview_turn = wall * self._cfg.edge_bias_max, 0.0, 1.0
            heading = wall if heading * wall <= 0.0 else heading
        self._smoothed_heading += _HEADING_ALPHA * (heading - self._smoothed_heading)
        self._smoothed_bias += _BIAS_ALPHA * (edge_bias - self._smoothed_bias)
        self._smoothed_turn_in += _TURN_IN_ALPHA * (turn_in - self._smoothed_turn_in)
        edge_bias = self._smoothed_bias + self._smoothed_turn_in
        left_pts, right_pts = self._border_overlay(rails, roi_w, roi_y1, scale_x, scale_y)

        accepted = False
        raw_poly: np.ndarray | None = None
        if from_rail or (matched_count >= 2 and confidence >= self._cfg.min_confidence):
            raw_poly = (
                np.array([0.0, 0.0, rail_target_x])
                if from_rail
                else self._fit_centerline(matched_ys, matched_xs, matched_ws, roi_w, roi_h)
            )
            _, _, raw_err, _ = self._build_full_coords(
                raw_poly, roi_w, roi_h, roi_y1, scale_x, scale_y, orig_w, orig_h,
                matched_ys=matched_ys, matched_xs=matched_xs, keep_order=from_rail,
            )
            # Guard against single-frame snaps to borders/floor: require consecutive confirmation
            if self._has_lock and abs(raw_err - self._smoothed_error) > self._cfg.max_err_jump:
                if (
                    self._jump_cand_err is not None
                    and self._confirms(raw_err)
                ):
                    self._jump_cand_count += 1
                else:
                    self._jump_cand_count = 1
                self._jump_cand_err = raw_err
                if self._jump_cand_count >= self._cfg.reacquire_confirm_frames:
                    # Stay confirmed while measurements agree: the EMA needs several frames to
                    # catch up, and restarting the vote each time would stall the turn-in.
                    accepted = True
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
                matched_ys=matched_ys, matched_xs=matched_xs, keep_order=from_rail,
            )
            self._last_polyline = polyline
            self._last_lookahead = la_pt
            if not used_border_fallback and len(matched_ys) >= 2:
                self._path_px, self._path_age = np.column_stack([matched_xs, matched_ys]), 0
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
            if not from_rail:
                self._update_road_color(
                    roi_bgr, dash_mask | border_mask | (rail_labels > 0).astype(np.uint8), tracked=True
                )

            return LaneEstimate(
                status=TrackingStatus.TRACKING,
                valid=True,
                lateral_error=self._limited_error(dt),
                curvature=float(self._smoothed_curvature),
                confidence=confidence,
                lookahead_point=la_pt,
                centerline_points=polyline,
                preview_point=polyline[-1] if polyline else None,
                roi_box=full_roi_box,
                matched_scanlines=matched_count,
                total_scanlines=num_bands,
                profile_name=self._profile_name,
                used_border_fallback=used_border_fallback,
                left_border_points=left_pts,
                right_border_points=right_pts,
                edge_bias=edge_bias,
                preview_turn=preview_turn,
                preview_heading=self._smoothed_heading,
                clear_ahead=clear_ahead,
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
                lateral_error=self._limited_error(dt),
                curvature=float(self._smoothed_curvature),
                confidence=confidence,
                lookahead_point=self._last_lookahead,
                centerline_points=self._last_polyline,
                roi_box=full_roi_box,
                matched_scanlines=matched_count,
                total_scanlines=num_bands,
                profile_name=self._profile_name,
                used_border_fallback=used_border_fallback,
                left_border_points=left_pts,
                right_border_points=right_pts,
                edge_bias=edge_bias,
                preview_turn=preview_turn,
                preview_heading=self._smoothed_heading,
                clear_ahead=clear_ahead,
            )

        # Prolonged loss: decay smoothly to neutral
        self._smoothed_error *= self._cfg.lost_decay
        self._smoothed_curvature *= self._cfg.lost_decay
        if abs(self._smoothed_error) < 1e-4:
            self._smoothed_error = 0.0
        if abs(self._smoothed_curvature) < 1e-4:
            self._smoothed_curvature = 0.0
        self._drop_lock()

        return LaneEstimate(
            status=TrackingStatus.LOST,
            valid=False,
            lateral_error=self._limited_error(dt),
            curvature=float(self._smoothed_curvature),
            confidence=confidence,
            lookahead_point=None,
            centerline_points=(),
            roi_box=full_roi_box,
            matched_scanlines=matched_count,
            total_scanlines=num_bands,
            profile_name=self._profile_name,
            used_border_fallback=used_border_fallback,
            left_border_points=left_pts,
            right_border_points=right_pts,
        )
