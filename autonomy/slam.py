"""GPS-denied SLAM: IMU + Optical Flow + Baro prediction + LiDAR scan-to-map matching + occupancy grid."""

import math
import numpy as np

from sim.config import AUTONOMY_CFG, DRONE_CFG, SENSOR_CFG, WORLD_CFG
from sim.drone import wrap_angle
from sim.sensors import IMUReading, LidarScan


def _blur_occupancy(occ_binary: np.ndarray) -> np.ndarray:
    """Fast 3x3 smoothed likelihood field in pure NumPy."""
    h, w = occ_binary.shape
    pad = np.pad(occ_binary.astype(np.float32), 1, mode="constant", constant_values=0.0)
    center = pad[1 : h + 1, 1 : w + 1]
    card = pad[0:h, 1 : w + 1] + pad[2 : h + 2, 1 : w + 1] + pad[1 : h + 1, 0:w] + pad[1 : h + 1, 2 : w + 2]
    diag = pad[0:h, 0:w] + pad[0:h, 2 : w + 2] + pad[2 : h + 2, 0:w] + pad[2 : h + 2, 2 : w + 2]
    return np.clip(center + 0.35 * np.minimum(card, 1.0) + 0.15 * np.minimum(diag, 1.0), 0.0, 1.0)


class IndoorSLAM:
    """2.5D GPS-denied localization and log-odds occupancy mapping."""

    def __init__(self, start_pos: tuple[float, float, float] | None = None):
        self.res = AUTONOMY_CFG.grid_res
        self.nx = int(round(WORLD_CFG.width / self.res))
        self.ny = int(round(WORLD_CFG.height / self.res))
        self.log_odds = np.zeros((self.ny, self.nx), dtype=np.float32)

        p0 = WORLD_CFG.home_pos if start_pos is None else start_pos
        self.pos_est = np.array(p0, dtype=float)
        self.vel_est = np.zeros(3, dtype=float)
        self.rpy_est = np.zeros(3, dtype=float)
        self.omega_est = np.zeros(3, dtype=float)

        self.prev_baro_z = float(p0[2])
        self.prev_flow_w = np.zeros(2, dtype=float)
        self.flow_accel_w = np.zeros(2, dtype=float)
        self.was_degraded = False
        self.recovery_scans_left = 0
        self.total_scans = 0
        self.last_match_score = 1.0
        self.relocalized_events = 0

    def predict_imu_step(
        self,
        imu: IMUReading,
        baro_z: float | None,
        flow_xy: np.ndarray | None,
        flow_valid: bool,
        dt: float,
    ):
        """High-rate (240 Hz) dead-reckoning update without GPS."""
        self.omega_est = imu.gyro_body.copy()

        # 1. Complementary attitude filter (240 Hz gyro + velocity-compensated tilt correction)
        phi, theta, psi = self.rpy_est
        p_g, q_g, r_g = imu.gyro_body
        c_th = max(0.2, math.cos(theta))
        phi_dot = p_g + q_g * math.sin(phi) * math.tan(theta) + r_g * math.cos(phi) * math.tan(theta)
        theta_dot = q_g * math.cos(phi) - r_g * math.sin(phi)
        psi_dot = (q_g * math.sin(phi) + r_g * math.cos(phi)) / c_th

        phi_pred = phi + phi_dot * dt
        theta_pred = theta + theta_dot * dt
        psi_pred = wrap_angle(psi + psi_dot * dt)

        # Estimate true world acceleration from optical flow velocity derivative when available
        cy, sy = math.cos(psi_pred), math.sin(psi_pred)
        if flow_xy is not None and flow_valid:
            vx_w = cy * flow_xy[0] - sy * flow_xy[1]
            vy_w = sy * flow_xy[0] + cy * flow_xy[1]
            v_flow_w = np.array([vx_w, vy_w], dtype=float)
            dt_flow = 5.0 * dt
            raw_acc_w = (v_flow_w - self.prev_flow_w) / dt_flow
            self.flow_accel_w = 0.85 * self.flow_accel_w + 0.15 * np.clip(raw_acc_w, -6.0, 6.0)
            self.prev_flow_w = v_flow_w

            # Subtract world translational acceleration so accelerometer reveals true tilt
            ax_y = cy * self.flow_accel_w[0] + sy * self.flow_accel_w[1] + (DRONE_CFG.drag_linear / DRONE_CFG.mass) * flow_xy[0]
            ay_y = -sy * self.flow_accel_w[0] + cy * self.flow_accel_w[1] + (DRONE_CFG.drag_linear / DRONE_CFG.mass) * flow_xy[1]
            theta_obs = math.atan2(ax_y, DRONE_CFG.gravity)
            phi_obs = math.atan2(-ay_y, DRONE_CFG.gravity)
            phi_pred = 0.992 * phi_pred + 0.008 * phi_obs
            theta_pred = 0.992 * theta_pred + 0.008 * theta_obs

        self.rpy_est = np.array([phi_pred, theta_pred, psi_pred], dtype=float)

        # 2. World acceleration from body specific force
        cp, sp = math.cos(phi_pred), math.sin(phi_pred)
        ct, st = math.cos(theta_pred), math.sin(theta_pred)
        rot = np.array(
            [
                [cy * ct, cy * st * sp - sy * cp, cy * st * cp + sy * sp],
                [sy * ct, sy * st * sp + cy * cp, sy * st * cp - cy * sp],
                [-st, ct * sp, ct * cp],
            ],
            dtype=float,
        )
        a_world = rot @ imu.accel_body + np.array([0.0, 0.0, -DRONE_CFG.gravity], dtype=float)

        # 3. Velocity propagation + optical flow fusion (or pure IMU drift if flow failed)
        self.vel_est += a_world * dt
        if flow_xy is not None and flow_valid:
            vx_w = cy * flow_xy[0] - sy * flow_xy[1]
            vy_w = sy * flow_xy[0] + cy * flow_xy[1]
            self.vel_est[0] = 0.72 * self.vel_est[0] + 0.28 * vx_w
            self.vel_est[1] = 0.72 * self.vel_est[1] + 0.28 * vy_w
        else:
            self.vel_est[:2] *= (1.0 - 0.35 * dt)

        self.pos_est += self.vel_est * dt

        # 4. Barometer altitude alpha-beta observer (avoids differentiating baro noise)
        if baro_z is not None:
            err_z = baro_z - self.pos_est[2]
            self.pos_est[2] += 0.16 * err_z
            self.vel_est[2] += 1.40 * err_z

        self.pos_est[0] = float(np.clip(self.pos_est[0], 0.1, WORLD_CFG.width - 0.1))
        self.pos_est[1] = float(np.clip(self.pos_est[1], 0.1, WORLD_CFG.height - 0.1))
        self.pos_est[2] = float(np.clip(self.pos_est[2], 0.0, 3.5))

    def _correlative_scan_match(
        self,
        pts_body_xy: np.ndarray,
        score_field: np.ndarray,
        dx_grid: np.ndarray,
        dy_grid: np.ndarray,
        dyaw_grid: np.ndarray,
        prior_weight: float = 0.04,
    ) -> tuple[float, float, float, float]:
        """Vectorized correlative scan-to-map search over (dx, dy, dyaw)."""
        x0, y0 = float(self.pos_est[0]), float(self.pos_est[1])
        yaw0 = float(self.rpy_est[2])
        best_obj = -1e9
        best_raw = 0.0
        best_corr = (0.0, 0.0, 0.0)

        for dyaw in dyaw_grid:
            cy, sy = math.cos(yaw0 + dyaw), math.sin(yaw0 + dyaw)
            rx = cy * pts_body_xy[:, 0] - sy * pts_body_xy[:, 1]
            ry = sy * pts_body_xy[:, 0] + cy * pts_body_xy[:, 1]

            wx = x0 + dx_grid[:, None, None] + rx[None, None, :]
            wy = y0 + dy_grid[None, :, None] + ry[None, None, :]
            gx = np.floor(wx / self.res).astype(int)
            gy = np.floor(wy / self.res).astype(int)

            valid = (gx >= 0) & (gx < self.nx) & (gy >= 0) & (gy < self.ny)
            gx_c = np.clip(gx, 0, self.nx - 1)
            gy_c = np.clip(gy, 0, self.ny - 1)

            vals = np.where(valid, score_field[gy_c, gx_c], 0.0)
            mean_scores = np.mean(vals, axis=2)  # (len(dx), len(dy))

            penalty = prior_weight * (dx_grid[:, None] ** 2 + dy_grid[None, :] ** 2 + 2.5 * dyaw**2)
            obj = mean_scores - penalty
            idx = int(np.argmax(obj))
            ix, iy = divmod(idx, len(dy_grid))
            if float(obj[ix, iy]) > best_obj:
                best_obj = float(obj[ix, iy])
                best_raw = float(mean_scores[ix, iy])
                best_corr = (float(dx_grid[ix]), float(dy_grid[iy]), float(dyaw))

        return best_corr[0], best_corr[1], best_corr[2], best_raw

    def update_lidar(self, scan: LidarScan) -> bool:
        """10 Hz scan-to-map localization and occupancy grid update. Returns True if map updated."""
        if not scan.valid:
            self.was_degraded = True
            return False

        if self.was_degraded:
            self.was_degraded = False
            self.recovery_scans_left = 6
            self.relocalized_events += 1

        self.total_scans += 1
        hit_mask = scan.horiz_hits
        pts_xy = np.column_stack(
            [
                scan.horiz_ranges[hit_mask] * np.cos(scan.horiz_angles[hit_mask]),
                scan.horiz_ranges[hit_mask] * np.sin(scan.horiz_angles[hit_mask]),
            ]
        )

        # Scan-to-map localization once enough static walls exist in map
        occ_cells = self.log_odds > 0.65
        allow_map_update = True
        if int(np.sum(occ_cells)) >= 60 and len(pts_xy) >= 12:
            field = _blur_occupancy(occ_cells)
            if self.recovery_scans_left > 0:
                # Coarse-to-fine wide-area relocalization after sensor degradation
                dx_c, dy_c, dyaw_c, _ = self._correlative_scan_match(
                    pts_xy,
                    field,
                    np.linspace(-1.8, 1.8, 15),
                    np.linspace(-1.8, 1.8, 15),
                    np.linspace(-0.40, 0.40, 9),
                    prior_weight=0.005,
                )
                self.pos_est[0] += dx_c
                self.pos_est[1] += dy_c
                self.rpy_est[2] = wrap_angle(self.rpy_est[2] + dyaw_c)
                dx, dy, dyaw, score = self._correlative_scan_match(
                    pts_xy,
                    field,
                    np.linspace(-0.24, 0.24, 7),
                    np.linspace(-0.24, 0.24, 7),
                    np.linspace(-0.08, 0.08, 5),
                    prior_weight=0.01,
                )
                self.last_match_score = score
                if score > 0.32:
                    self.pos_est[0] += 0.85 * dx
                    self.pos_est[1] += 0.85 * dy
                    self.rpy_est[2] = wrap_angle(self.rpy_est[2] + 0.75 * dyaw)
                    self.recovery_scans_left -= 1
                else:
                    allow_map_update = False
            else:
                dx, dy, dyaw, score = self._correlative_scan_match(
                    pts_xy,
                    field,
                    np.linspace(-0.16, 0.16, 5),
                    np.linspace(-0.16, 0.16, 5),
                    np.linspace(-0.04, 0.04, 5),
                    prior_weight=0.08,
                )
                self.last_match_score = score
                if score > 0.35:
                    self.pos_est[0] += 0.45 * dx
                    self.pos_est[1] += 0.45 * dy
                    self.rpy_est[2] = wrap_angle(self.rpy_est[2] + 0.35 * dyaw)

        if not allow_map_update:
            return False

        # Vectorized occupancy grid raytracing from estimated pose
        x_e, y_e = float(self.pos_est[0]), float(self.pos_est[1])
        yaw_e = float(self.rpy_est[2])
        world_angles = scan.horiz_angles + yaw_e
        cos_a = np.cos(world_angles)
        sin_a = np.sin(world_angles)

        # Sample along every ray up to hit range (or max_range)
        step = self.res * 0.55
        d_samples = np.arange(0.0, SENSOR_CFG.lidar_max_range, step, dtype=float)
        rx = x_e + cos_a[:, None] * d_samples[None, :]
        ry = y_e + sin_a[:, None] * d_samples[None, :]

        is_free = d_samples[None, :] < (scan.horiz_ranges[:, None] - self.res * 0.65)
        gx_f = np.floor(rx[is_free] / self.res).astype(int)
        gy_f = np.floor(ry[is_free] / self.res).astype(int)
        in_f = (gx_f >= 0) & (gx_f < self.nx) & (gy_f >= 0) & (gy_f < self.ny)

        free_mask = np.zeros((self.ny, self.nx), dtype=bool)
        free_mask[gy_f[in_f], gx_f[in_f]] = True

        occ_mask = np.zeros((self.ny, self.nx), dtype=bool)
        if np.any(hit_mask):
            hx = x_e + cos_a[hit_mask] * scan.horiz_ranges[hit_mask]
            hy = y_e + sin_a[hit_mask] * scan.horiz_ranges[hit_mask]
            gx_o = np.floor(hx / self.res).astype(int)
            gy_o = np.floor(hy / self.res).astype(int)
            in_o = (gx_o >= 0) & (gx_o < self.nx) & (gy_o >= 0) & (gy_o < self.ny)
            occ_mask[gy_o[in_o], gx_o[in_o]] = True

        free_mask &= ~occ_mask
        self.log_odds[free_mask] = np.clip(self.log_odds[free_mask] - 0.80, -3.5, 4.0)
        self.log_odds[occ_mask] = np.clip(self.log_odds[occ_mask] + 1.15, -3.5, 4.0)
        return True

    def free_mask(self) -> np.ndarray:
        return self.log_odds < -0.35

    def occupied_mask(self) -> np.ndarray:
        return self.log_odds > 0.65

    def unknown_mask(self) -> np.ndarray:
        return np.abs(self.log_odds) <= 0.35

    def explored_percentage(self, gt_occupied: np.ndarray) -> float:
        """Percentage of navigable indoor free cells discovered."""
        gt_free = ~gt_occupied
        known = ~self.unknown_mask()
        return 100.0 * float(np.sum(known & gt_free)) / max(1, int(np.sum(gt_free)))

    def mapping_accuracy(self, gt_occupied: np.ndarray) -> tuple[float, float]:
        """Return (cell_accuracy_pct, occupied_iou) evaluated over explored cells."""
        known = ~self.unknown_mask()
        if not np.any(known):
            return 0.0, 0.0
        pred_occ = self.occupied_mask()
        correct = np.sum((pred_occ == gt_occupied) & known)
        acc = 100.0 * float(correct) / float(np.sum(known))
        inter = int(np.sum(pred_occ & gt_occupied & known))
        union = int(np.sum((pred_occ | gt_occupied) & known))
        iou = float(inter) / max(1, union)
        return acc, iou
