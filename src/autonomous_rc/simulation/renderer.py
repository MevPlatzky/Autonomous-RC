"""Fast 3D perspective planar-homography FPV renderer with optional barrel distortion."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import cv2
import numpy as np

from autonomous_rc.simulation.tracks import TrackWorld


@dataclass(frozen=True)
class LightingProfile:
    """Lightweight per-episode lighting and sensor noise settings."""

    brightness_gain: float = 1.0
    contrast_bias: float = 0.0
    shadow_strength: float = 0.0
    shadow_angle_rad: float = 0.0
    noise_std: float = 0.0

    @classmethod
    def sample(
        cls,
        rng: np.random.Generator,
        *,
        brightness_jitter: float,
        contrast_jitter: float,
        shadow_strength: float,
        noise_std: float,
    ) -> LightingProfile:
        return cls(
            brightness_gain=float(rng.uniform(1.0 - brightness_jitter, 1.0 + brightness_jitter)),
            contrast_bias=float(rng.uniform(-contrast_jitter * 128.0, contrast_jitter * 128.0)),
            shadow_strength=float(rng.uniform(0.0, shadow_strength)),
            shadow_angle_rad=float(rng.uniform(0.0, 2.0 * math.pi)),
            noise_std=float(noise_std),
        )


@dataclass(frozen=True)
class Sprite:
    """A flat upright picture standing in the world: a sign, a figure, the back of a car."""

    x_m: float
    y_m: float
    width_m: float
    height_m: float
    image: np.ndarray  # BGRA
    bottom_m: float = 0.0  # height of its lower edge above the floor
    facing_rad: float | None = None  # direction its front looks to; None: always turned to the camera


_NEAREST_M = 0.02  # closer than this to the lens nothing is drawn


class PerspectiveCameraRenderer:
    """Renders calibrated FPV frames from a top-down TrackWorld texture."""

    def __init__(
        self,
        track: TrackWorld,
        *,
        width: int = 640,
        height: int = 360,
        camera_height_m: float = 0.052,
        camera_pitch_deg: float = 2.5,
        camera_hfov_deg: float = 105.0,
        barrel_k1: float = -0.10,
    ) -> None:
        self._track = track
        self.width = int(width)
        self.height = int(height)
        self._h_cam = float(camera_height_m)
        self._pitch = math.radians(float(camera_pitch_deg))
        self._barrel_k1 = float(barrel_k1)

        half_w = self.width * 0.5
        half_h = self.height * 0.5
        self._fx = half_w / math.tan(math.radians(float(camera_hfov_deg)) * 0.5)
        self._fy = self._fx
        self._cx = half_w
        self._cy = half_h

        self._K = np.array(
            [
                [self._fx, 0.0, self._cx],
                [0.0, self._fy, self._cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self._A_tex = track.tex_to_world_matrix()
        self._floor_bgr = track.floor_bgr

        # Strictly clip ground warp below the horizon to prevent upside-down reflection.
        horizon_exact = self._cy - self._fy * math.tan(self._pitch)
        self._v_horizon = max(0, min(self.height, int(math.ceil(horizon_exact)) + 2))
        self._ground_h = self.height - self._v_horizon
        self._T_shift = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, -float(self._v_horizon)],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self._KA_prefix = self._T_shift @ self._K

        self._wall_strip = self._build_room_wall_strip(self.width, self._v_horizon)
        self._map_x: np.ndarray | None = None
        self._map_y: np.ndarray | None = None
        if abs(self._barrel_k1) > 1e-6:
            self._map_x, self._map_y = self._build_barrel_lut()

        self._shadow_cache: tuple[tuple[float, float], np.ndarray] | None = None
        self._noise_pool: tuple[float, list[np.ndarray]] | None = None

    @property
    def horizon_row(self) -> int:
        return self._v_horizon

    def _build_barrel_lut(self) -> tuple[np.ndarray, np.ndarray]:
        """Precompute inverse radial remap LUT keeping corners strictly inside the frame."""
        ys, xs = np.mgrid[0 : self.height, 0 : self.width].astype(np.float32)
        dx = xs - float(self._cx)
        dy = ys - float(self._cy)
        r_max = math.hypot(self._cx, self._cy)
        nx = dx / r_max
        ny = dy / r_max
        r2 = nx * nx + ny * ny

        # k > 0 produces barrel distortion (straight lines bow outward near edges).
        k = -self._barrel_k1
        if k >= 0.0:
            scale = (1.0 + k * r2) / (1.0 + k)
        else:
            # Pincushion fallback: keep strictly positive radial mapping.
            scale = np.maximum(0.1, 1.0 + k * r2)

        map_x = np.clip(self._cx + nx * scale * r_max, 0.0, self.width - 1.0).astype(np.float32)
        map_y = np.clip(self._cy + ny * scale * r_max, 0.0, self.height - 1.0).astype(np.float32)
        return map_x, map_y

    @staticmethod
    def _build_room_wall_strip(width: int, wall_h: int) -> np.ndarray:
        """Build a subtle horizontal panning indoor wall/baseboard strip for the upper frame."""
        if wall_h <= 0:
            return np.empty((0, width, 3), dtype=np.uint8)
        strip_w = width * 2
        wall = np.zeros((wall_h, strip_w, 3), dtype=np.uint8)
        # Soft vertical gradient (ceiling to baseboard).
        ys = np.linspace(0.0, 1.0, wall_h, dtype=np.float32)[:, None]
        wall[:, :, 0] = np.clip(118.0 - 26.0 * ys, 0, 255).astype(np.uint8)
        wall[:, :, 1] = np.clip(124.0 - 24.0 * ys, 0, 255).astype(np.uint8)
        wall[:, :, 2] = np.clip(130.0 - 22.0 * ys, 0, 255).astype(np.uint8)
        # Subtle vertical room corners/pillars so yaw turns feel natural.
        for x in (int(strip_w * 0.18), int(strip_w * 0.50), int(strip_w * 0.78)):
            cv2.rectangle(wall, (x, 0), (x + 28, wall_h), (96, 102, 108), -1)
        # Baseboard near horizon.
        bb_h = max(4, wall_h // 9)
        wall[wall_h - bb_h :, :] = np.array((74, 80, 88), dtype=np.uint8)
        return wall

    def _get_noise_frame(self, noise_std: float, rng: np.random.Generator) -> np.ndarray:
        if self._noise_pool is None or abs(self._noise_pool[0] - noise_std) > 1e-4:
            pool_rng = np.random.default_rng(12345)
            pool = [
                np.clip(
                    np.round(pool_rng.normal(0.0, noise_std, size=(self.height, self.width, 3))),
                    -32.0,
                    32.0,
                ).astype(np.int16)
                for _ in range(8)
            ]
            self._noise_pool = (noise_std, pool)
        idx = int(rng.integers(0, len(self._noise_pool[1])))
        return self._noise_pool[1][idx]

    def _get_shadow_mask(self, lighting: LightingProfile) -> np.ndarray | None:
        if lighting.shadow_strength <= 1e-4:
            return None
        key = (lighting.shadow_strength, lighting.shadow_angle_rad)
        if self._shadow_cache is not None and self._shadow_cache[0] == key:
            return self._shadow_cache[1]
        ys = np.linspace(-1.0, 1.0, self.height, dtype=np.float32)[:, None]
        xs = np.linspace(-1.0, 1.0, self.width, dtype=np.float32)[None, :]
        proj = xs * math.cos(lighting.shadow_angle_rad) + ys * math.sin(lighting.shadow_angle_rad)
        grad = 1.0 - lighting.shadow_strength * np.clip(0.5 * (proj + 1.0), 0.0, 1.0)
        mask = grad[:, :, None].astype(np.float32)
        self._shadow_cache = (key, mask)
        return mask

    def _draw_sprites(
        self, frame: np.ndarray, view: np.ndarray, sprites: Sequence[Sprite], camera: tuple[float, float]
    ) -> None:
        """Draw upright pictures from far to near; `view` is the 3x4 world-to-camera matrix."""
        near_first = sorted(sprites, key=lambda s: math.hypot(s.x_m - camera[0], s.y_m - camera[1]))
        for s in reversed(near_first):
            to_camera = math.atan2(camera[1] - s.y_m, camera[0] - s.x_m)
            facing = to_camera if s.facing_rad is None else s.facing_rad
            if math.cos(facing - to_camera) < 0.1:  # seen from behind or from the edge
                continue
            # Someone who looks at the picture has its left side at +90 degrees of where it faces, mirrored.
            ax, ay = -math.sin(facing) * 0.5 * s.width_m, math.cos(facing) * 0.5 * s.width_m
            top, low = s.bottom_m + s.height_m, s.bottom_m
            corners = np.array([
                [s.x_m - ax, s.y_m - ay, top, 1.0], [s.x_m + ax, s.y_m + ay, top, 1.0],
                [s.x_m + ax, s.y_m + ay, low, 1.0], [s.x_m - ax, s.y_m - ay, low, 1.0],
            ])
            seen = corners @ view.T
            if seen[:, 2].min() < _NEAREST_M:
                continue
            px = np.column_stack([
                self._fx * seen[:, 0] / seen[:, 2] + self._cx, self._fy * seen[:, 1] / seen[:, 2] + self._cy
            ])
            x1, y1 = np.maximum(np.floor(px.min(axis=0)).astype(int), 0)
            x2, y2 = np.minimum(np.ceil(px.max(axis=0)).astype(int) + 1, (self.width, self.height))
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            image = s.image
            while image.shape[0] > 3.0 * (px[:, 1].max() - px[:, 1].min()) and min(image.shape[:2]) > 8:
                image = cv2.resize(image, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            h, w = image.shape[:2]
            source = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
            warp = cv2.getPerspectiveTransform(source, np.float32(px - (x1, y1)))
            patch = cv2.warpPerspective(image, warp, (int(x2 - x1), int(y2 - y1)), flags=cv2.INTER_LINEAR)
            alpha = patch[:, :, 3:].astype(np.float32) / 255.0
            area = frame[y1:y2, x1:x2]
            area[:] = (patch[:, :, :3] * alpha + area * (1.0 - alpha)).astype(np.uint8)

    def render(
        self,
        x_m: float,
        y_m: float,
        yaw_rad: float,
        *,
        lighting: LightingProfile | None = None,
        rng: np.random.Generator | None = None,
        sprites: Sequence[Sprite] = (),
    ) -> np.ndarray:
        """Render a single BGR FPV image from the car pose (no horizontal mirror)."""
        cy = math.cos(yaw_rad)
        sy = math.sin(yaw_rad)
        cp = math.cos(self._pitch)
        sp = math.sin(self._pitch)

        # World->Camera rotation rows: [x_c (right), y_c (down), z_c (forward)].
        r00, r01, r02 = sy, -cy, 0.0
        r10, r11, r12 = -sp * cy, -sp * sy, -cp
        r20, r21, r22 = cp * cy, cp * sy, -sp

        # t = -R_cw @ C where C = [x_m, y_m, h_cam].
        t0 = -(r00 * x_m + r01 * y_m + r02 * self._h_cam)
        t1 = -(r10 * x_m + r11 * y_m + r12 * self._h_cam)
        t2 = -(r20 * x_m + r21 * y_m + r22 * self._h_cam)

        m_ground = np.array(
            [
                [r00, r01, t0],
                [r10, r11, t1],
                [r20, r21, t2],
            ],
            dtype=np.float64,
        )
        H = self._KA_prefix @ m_ground @ self._A_tex

        frame = np.empty((self.height, self.width, 3), dtype=np.uint8)
        if self._v_horizon > 0:
            strip_w = self._wall_strip.shape[1]
            pan = int(round((-yaw_rad / (2.0 * math.pi)) * strip_w)) % strip_w
            if pan + self.width <= strip_w:
                frame[: self._v_horizon, :] = self._wall_strip[:, pan : pan + self.width]
            else:
                first = strip_w - pan
                frame[: self._v_horizon, :first] = self._wall_strip[:, pan:]
                frame[: self._v_horizon, first:] = self._wall_strip[:, : self.width - first]

        if self._ground_h > 0:
            ground = cv2.warpPerspective(
                self._track.texture_bgr,
                H,
                (self.width, self._ground_h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=self._floor_bgr,
            )
            frame[self._v_horizon :, :] = ground

        if sprites:
            view = np.array([[r00, r01, r02, t0], [r10, r11, r12, t1], [r20, r21, r22, t2]])
            self._draw_sprites(frame, view, sprites, (x_m, y_m))

        if self._map_x is not None and self._map_y is not None:
            frame = cv2.remap(
                frame,
                self._map_x,
                self._map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )

        if lighting is not None:
            shadow = self._get_shadow_mask(lighting)
            need_light = (
                abs(lighting.brightness_gain - 1.0) > 1e-3
                or abs(lighting.contrast_bias) > 0.1
                or shadow is not None
                or lighting.noise_std > 1e-3
            )
            if need_light:
                arr = frame.astype(np.float32) * lighting.brightness_gain + lighting.contrast_bias
                if shadow is not None:
                    arr *= shadow
                if lighting.noise_std > 1e-3 and rng is not None:
                    arr += self._get_noise_frame(lighting.noise_std, rng)
                frame = np.clip(arr, 0.0, 255.0).astype(np.uint8)

        return frame
