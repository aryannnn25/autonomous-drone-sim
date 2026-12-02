"""Simulated GPS-denied onboard sensors in MuJoCo: 3D LiDAR, RGB-D, IMU, Baro, Optical Flow."""

from dataclasses import dataclass
import math
import numpy as np
import mujoco

from sim.config import DRONE_CFG, SENSOR_CFG


@dataclass
class LidarScan:
    points_body: np.ndarray
    horiz_angles: np.ndarray
    horiz_ranges: np.ndarray
    horiz_hits: np.ndarray
    valid: bool = True


@dataclass
class RGBDFrame:
    rgb: np.ndarray
    depth: np.ndarray
    fx: float
    fy: float
    cx: float
    cy: float


@dataclass
class IMUReading:
    accel_body: np.ndarray
    gyro_body: np.ndarray


class SensorSuite:
    """GPS-denied quadrotor sensor simulation using MuJoCo mj_multiRay and Renderer."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, drone_body_id: int, seed: int = 42):
        self.model = model
        self.data = data
        self.drone_id = drone_body_id
        self.rng = np.random.default_rng(seed)

        az = np.linspace(-math.pi, math.pi, SENSOR_CFG.lidar_num_azimuth, endpoint=False)
        el_deg = np.array(SENSOR_CFG.lidar_elevations_deg, dtype=float)
        el = np.deg2rad(el_deg)
        self.horiz_angles = az

        dirs = []
        az_indices = []
        for e in el:
            ce, se = math.cos(e), math.sin(e)
            for a_idx, a in enumerate(az):
                dirs.append([ce * math.cos(a), ce * math.sin(a), se])
                az_indices.append(a_idx)
        self.ray_dirs_body = np.asarray(dirs, dtype=np.float64)
        self.az_indices = np.asarray(az_indices, dtype=int)
        self.n_rays = len(self.ray_dirs_body)

        w, h = SENSOR_CFG.cam_width, SENSOR_CFG.cam_height
        self.onboard_renderer = mujoco.Renderer(self.model, height=h, width=w)
        self.fy = 0.5 * h / math.tan(math.radians(SENSOR_CFG.cam_fov_deg * 0.5))
        self.fx = self.fy
        self.cx = w * 0.5
        self.cy = h * 0.5

        self.gyro_bias = np.array([0.004, -0.003, 0.005], dtype=float)
        self.accel_bias = np.array([0.05, -0.04, 0.03], dtype=float)
        self.baro_bias = 0.02
        self.flow_bias = np.array([0.015, -0.012], dtype=float)
        self.degraded = False

    def set_degradation(self, active: bool):
        self.degraded = active

    def close(self):
        self.onboard_renderer.close()

    def _rot_body(self) -> np.ndarray:
        return self.data.xmat[self.drone_id].reshape(3, 3)

    def read_imu(
        self, rpy_true: np.ndarray, omega_true: np.ndarray, accel_world_true: np.ndarray, dt: float
    ) -> IMUReading:
        rot = self._rot_body()
        g_vec = np.array([0.0, 0.0, -DRONE_CFG.gravity], dtype=float)
        spec_force = rot.T @ (accel_world_true - g_vec)

        self.gyro_bias += self.rng.normal(0.0, 0.0002 * math.sqrt(dt), size=3)
        noise_mult = 4.0 if self.degraded else 1.0
        gyro = omega_true + self.gyro_bias + self.rng.normal(0.0, SENSOR_CFG.gyro_noise_std * noise_mult, size=3)
        accel = spec_force + self.accel_bias + self.rng.normal(0.0, SENSOR_CFG.accel_noise_std * noise_mult, size=3)
        return IMUReading(accel_body=accel, gyro_body=gyro)

    def read_barometer(self, z_true: float, dt: float) -> float:
        self.baro_bias = float(np.clip(self.baro_bias + self.rng.normal(0.0, 0.004 * math.sqrt(dt)), -0.08, 0.08))
        noise_mult = 3.0 if self.degraded else 1.0
        return float(z_true + self.baro_bias + self.rng.normal(0.0, SENSOR_CFG.baro_noise_std * noise_mult))

    def read_optical_flow(self, vel_world_true: np.ndarray, rpy_true: np.ndarray) -> tuple[np.ndarray, bool]:
        if self.degraded:
            corrupted = np.array([0.45, -0.35], dtype=float) + self.rng.normal(0.0, 0.25, size=2)
            return corrupted, False
        rot = self._rot_body()
        vel_body = rot.T @ vel_world_true
        meas = vel_body[:2] + self.flow_bias + self.rng.normal(0.0, SENSOR_CFG.flow_noise_std, size=2)
        return meas, True

    def read_lidar(self, pos_true: np.ndarray, rpy_true: np.ndarray) -> LidarScan:
        n_az = SENSOR_CFG.lidar_num_azimuth
        if self.degraded:
            return LidarScan(
                points_body=np.zeros((0, 3), dtype=float),
                horiz_angles=self.horiz_angles.copy(),
                horiz_ranges=np.full(n_az, SENSOR_CFG.lidar_max_range, dtype=float),
                horiz_hits=np.zeros(n_az, dtype=bool),
                valid=False,
            )

        rot = self._rot_body()
        origin = np.ascontiguousarray(pos_true + rot @ np.array([0.0, 0.0, 0.055]), dtype=np.float64)
        dirs_w = np.ascontiguousarray((rot @ self.ray_dirs_body.T).T, dtype=np.float64)

        geomid = np.empty(self.n_rays, dtype=np.int32)
        dist = np.empty(self.n_rays, dtype=np.float64)
        mujoco.mj_multiRay(
            self.model,
            self.data,
            origin,
            dirs_w.ravel(),
            None,
            1,
            self.drone_id,
            geomid,
            dist,
            self.n_rays,
            SENSOR_CFG.lidar_max_range,
        )

        pts_body = []
        horiz_ranges = np.full(n_az, SENSOR_CFG.lidar_max_range, dtype=float)
        horiz_hits = np.zeros(n_az, dtype=bool)

        for idx in range(self.n_rays):
            d_raw = float(dist[idx])
            if geomid[idx] < 0 or d_raw <= 0.0 or d_raw >= SENSOR_CFG.lidar_max_range - 1e-3:
                continue
            if self.rng.random() < SENSOR_CFG.lidar_dropout_prob:
                continue
            r = float(np.clip(d_raw + self.rng.normal(0.0, SENSOR_CFG.lidar_noise_std), SENSOR_CFG.lidar_min_range, SENSOR_CFG.lidar_max_range))
            d_b = self.ray_dirs_body[idx]
            pt_b = d_b * r + np.array([0.0, 0.0, 0.055])
            pts_body.append(pt_b)

            a_idx = self.az_indices[idx]
            horiz_dist = r * math.hypot(d_b[0], d_b[1])
            pt_world_z = float(pos_true[2] + (rot @ pt_b)[2])
            if 0.35 <= pt_world_z <= 2.15 and horiz_dist < horiz_ranges[a_idx]:
                horiz_ranges[a_idx] = horiz_dist
                horiz_hits[a_idx] = True

        pts_arr = np.asarray(pts_body, dtype=float) if pts_body else np.zeros((0, 3), dtype=float)
        return LidarScan(
            points_body=pts_arr,
            horiz_angles=self.horiz_angles.copy(),
            horiz_ranges=horiz_ranges,
            horiz_hits=horiz_hits,
            valid=True,
        )

    def read_rgbd(self) -> RGBDFrame:
        self.onboard_renderer.disable_depth_rendering()
        self.onboard_renderer.update_scene(self.data, camera="onboard_cam")
        rgb = self.onboard_renderer.render().copy()
        if self.degraded:
            rgb = np.clip(rgb.astype(np.int16) + self.rng.integers(-25, 25, size=rgb.shape), 0, 255).astype(np.uint8)

        self.onboard_renderer.enable_depth_rendering()
        self.onboard_renderer.update_scene(self.data, camera="onboard_cam")
        depth = self.onboard_renderer.render().astype(np.float32)
        self.onboard_renderer.disable_depth_rendering()
        depth = np.clip(depth + self.rng.normal(0.0, 0.005, size=depth.shape).astype(np.float32) * depth, SENSOR_CFG.cam_near, SENSOR_CFG.cam_far)

        return RGBDFrame(rgb=rgb, depth=depth, fx=self.fx, fy=self.fy, cx=self.cx, cy=self.cy)
