"""Static and dynamic obstacle tracking + local DWA collision avoidance."""

from dataclasses import dataclass
import math
import numpy as np

from sim.config import AUTONOMY_CFG, DRONE_CFG


@dataclass
class DynamicObstacle:
    pos: np.ndarray
    vel: np.ndarray
    age: float = 0.0


class ObstacleAvoidance:
    """Detects moving obstacles from LiDAR residuals and computes collision-free local commands."""

    def __init__(self):
        self.tracks: list[DynamicObstacle] = []
        self.replan_count = 0
        self.avoidance_events = 0

    def update_tracks(
        self,
        pos_est: np.ndarray,
        yaw_est: float,
        horiz_angles: np.ndarray,
        horiz_ranges: np.ndarray,
        horiz_hits: np.ndarray,
        log_odds: np.ndarray,
        res: float,
        dt_scan: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (all_raw_pts_world_xy, dynamic_cluster_centers) and update velocity tracks."""
        if not np.any(horiz_hits):
            self.tracks = [t for t in self.tracks if t.age < 0.4]
            for t in self.tracks:
                t.age += dt_scan
            return np.zeros((0, 2), dtype=float), np.zeros((0, 2), dtype=float)

        ang_w = horiz_angles[horiz_hits] + yaw_est
        rng = horiz_ranges[horiz_hits]
        pts_w = np.column_stack([pos_est[0] + rng * np.cos(ang_w), pos_est[1] + rng * np.sin(ang_w)])

        # Identify LiDAR points NOT matching confident static walls (potential moving humans)
        ny, nx = log_odds.shape
        static_occ = log_odds > 1.5
        pad = np.pad(static_occ, 1, mode="constant", constant_values=True)
        static_dil = np.zeros_like(static_occ)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                static_dil |= pad[1 + dy : 1 + dy + ny, 1 + dx : 1 + dx + nx]

        gx = np.clip(np.floor(pts_w[:, 0] / res).astype(int), 0, nx - 1)
        gy = np.clip(np.floor(pts_w[:, 1] / res).astype(int), 0, ny - 1)
        near_mask = rng < 4.8
        dyn_pts = pts_w[near_mask & (~static_dil[gy, gx])]

        # Greedy cluster dynamic points
        clusters: list[np.ndarray] = []
        if len(dyn_pts) >= 2:
            used = np.zeros(len(dyn_pts), dtype=bool)
            for i in range(len(dyn_pts)):
                if used[i]:
                    continue
                dists = np.linalg.norm(dyn_pts - dyn_pts[i], axis=1)
                grp = (~used) & (dists < 0.50)
                used |= grp
                if int(np.sum(grp)) >= 2:
                    clusters.append(dyn_pts[grp].mean(axis=0))

        # Associate clusters with existing tracks to estimate velocity
        new_tracks: list[DynamicObstacle] = []
        matched = set()
        for c in clusters:
            best_idx = -1
            best_d = 0.70
            for idx, tr in enumerate(self.tracks):
                if idx in matched:
                    continue
                d = float(np.linalg.norm(c - tr.pos))
                if d < best_d:
                    best_d = d
                    best_idx = idx
            if best_idx >= 0:
                matched.add(best_idx)
                tr = self.tracks[best_idx]
                raw_vel = (c - tr.pos) / max(dt_scan, 0.05)
                if float(np.linalg.norm(raw_vel)) > 2.2:
                    raw_vel = raw_vel / float(np.linalg.norm(raw_vel)) * 2.2
                vel = 0.55 * tr.vel + 0.45 * raw_vel
                new_tracks.append(DynamicObstacle(pos=c, vel=vel, age=0.0))
            else:
                new_tracks.append(DynamicObstacle(pos=c, vel=np.zeros(2), age=0.0))

        for idx, tr in enumerate(self.tracks):
            if idx not in matched and tr.age < 0.35:
                new_tracks.append(DynamicObstacle(pos=tr.pos + tr.vel * dt_scan, vel=tr.vel, age=tr.age + dt_scan))

        self.tracks = new_tracks
        dyn_centers = np.asarray(clusters, dtype=float) if clusters else np.zeros((0, 2), dtype=float)
        return pts_w, dyn_centers

    def dynamic_obstacle_mask(self, nx: int, ny: int, res: float) -> np.ndarray | None:
        """Build transient occupancy mask for dynamic tracks to guide A* replanning."""
        if not self.tracks:
            return None
        mask = np.zeros((ny, nx), dtype=bool)
        xs = (np.arange(nx) + 0.5) * res
        ys = (np.arange(ny) + 0.5) * res
        XX, YY = np.meshgrid(xs, ys)
        for tr in self.tracks:
            # Block current + 0.6s predicted footprint
            for t_pred in (0.0, 0.55):
                pred = tr.pos + tr.vel * t_pred
                mask |= ((XX - pred[0]) ** 2 + (YY - pred[1]) ** 2) <= 0.42**2
        return mask

    def compute_safe_command(
        self,
        pos_xy: np.ndarray,
        goal_xy: np.ndarray,
        path: list[np.ndarray] | None,
        raw_pts_xy: np.ndarray,
        occ_mask: np.ndarray,
        res: float,
    ) -> tuple[np.ndarray, np.ndarray, bool, bool]:
        """Return (cmd_xy, vel_ff_xy, is_avoiding, need_replan)."""
        delta = goal_xy - pos_xy
        dist = float(np.linalg.norm(delta))
        if dist < 1e-4:
            return pos_xy.copy(), np.zeros(2), False, False

        dir_goal = delta / dist
        nom_speed = min(DRONE_CFG.max_speed_xy, max(0.35, dist * 1.3))
        nom_vel = dir_goal * nom_speed

        # Check immediate safety along nominal trajectory
        need_avoid = False
        need_replan = False

        if len(raw_pts_xy) > 0:
            d_raw = np.linalg.norm(raw_pts_xy - pos_xy[None, :], axis=1)
            if float(np.min(d_raw)) < 0.65:
                need_avoid = True
            # Lookahead along path up to 1.5 m
            for t in (0.35, 0.70, 1.05):
                p_chk = pos_xy + nom_vel * t
                if float(np.min(np.linalg.norm(raw_pts_xy - p_chk[None, :], axis=1))) < 0.55:
                    need_avoid = True
                    need_replan = True
                    break

        for tr in self.tracks:
            for t in (0.0, 0.35, 0.75, 1.15, 1.50):
                p_drone = pos_xy + nom_vel * t
                p_obs = tr.pos + tr.vel * t
                if float(np.linalg.norm(p_drone - p_obs)) < 1.15:
                    need_avoid = True
                    need_replan = True
                    break

        if not need_avoid:
            return goal_xy.copy(), nom_vel, False, False

        # Local DWA velocity fan around desired direction (with active max-clearance escape fallback)
        base_ang = math.atan2(dir_goal[1], dir_goal[0])
        ang_offsets = np.deg2rad([0, 22, -22, 45, -45, 70, -70, 95, -95, 125, -125, 155, -155, 180])
        speeds = (0.55, 0.95, 1.35)

        ny, nx = occ_mask.shape
        best_score = -1e9
        best_vel = np.zeros(2, dtype=float)
        found_safe = False
        fallback_score = -1e9
        fallback_vel = np.zeros(2, dtype=float)

        cur_min_raw = float(np.min(np.linalg.norm(raw_pts_xy - pos_xy[None, :], axis=1))) if len(raw_pts_xy) > 0 else 10.0
        raw_thresh = min(0.50, max(0.32, cur_min_raw + 0.02)) if cur_min_raw < 0.50 else 0.50

        for spd in speeds:
            for d_ang in ang_offsets:
                ang = base_ang + float(d_ang)
                v_cand = np.array([spd * math.cos(ang), spd * math.sin(ang)], dtype=float)
                min_raw = 10.0
                min_dyn = 10.0
                wall_hit = False
                for t in (0.15, 0.35, 0.65, 0.95):
                    p_pred = pos_xy + v_cand * t
                    gx = int(math.floor(p_pred[0] / res))
                    gy = int(math.floor(p_pred[1] / res))
                    if not (0 <= gx < nx and 0 <= gy < ny) or occ_mask[gy, gx]:
                        wall_hit = True
                        break
                    if len(raw_pts_xy) > 0:
                        c_raw = float(np.min(np.linalg.norm(raw_pts_xy - p_pred[None, :], axis=1)))
                        min_raw = min(min_raw, c_raw)
                    for tr in self.tracks:
                        c_dyn = float(np.linalg.norm(p_pred - (tr.pos + tr.vel * t)))
                        min_dyn = min(min_dyn, c_dyn)
                if wall_hit:
                    continue

                # Track best escape direction even if currently inside desired safety radius
                esc_score = min(min_dyn, 1.5) + 0.7 * min(min_raw, 1.0) + 0.15 * float(np.dot(v_cand, dir_goal))
                if esc_score > fallback_score:
                    fallback_score = esc_score
                    fallback_vel = v_cand

                if min_raw < raw_thresh or min_dyn < 0.92:
                    continue

                found_safe = True
                align = float(np.dot(v_cand, dir_goal))
                score = 1.4 * align + 1.1 * min(min_raw, 1.5) + 1.5 * min(min_dyn, 2.0)
                if score > best_score:
                    best_score = score
                    best_vel = v_cand

        if not found_safe:
            best_vel = fallback_vel
        cmd_xy = pos_xy + best_vel * 0.65

        self.avoidance_events += 1
        return cmd_xy, best_vel, True, need_replan
