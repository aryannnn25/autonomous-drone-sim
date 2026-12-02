"""Computer vision target detection and 3D localization using onboard RGB-D camera."""

from collections import deque
from dataclasses import dataclass
import math
import numpy as np

from sim.sensors import RGBDFrame


@dataclass
class TargetDetection:
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float
    world_pos: np.ndarray
    distance_m: float


class SARPerception:
    """Detects orange-vested human SAR target in RGB-D frames and localizes in 3D."""

    def __init__(self, confirm_frames: int = 2):
        self.confirm_frames = confirm_frames
        self.recent_estimates: deque[np.ndarray] = deque(maxlen=25)
        self.consecutive_hits = 0
        self.confirmed = False
        self.target_world_est: np.ndarray | None = None
        self.last_detection: TargetDetection | None = None
        self.total_detections = 0
        self.false_positives = 0

    def process_frame(
        self, frame: RGBDFrame, pos_est: np.ndarray, rpy_est: np.ndarray
    ) -> TargetDetection | None:
        rgb = frame.rgb.astype(np.int16)
        r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

        # High-visibility rescue orange segmentation (rejects walls, crates, blue/teal walkers)
        mask = (
            (r > 135)
            & (r > 1.75 * np.maximum(g, 1))
            & (r > 3.0 * np.maximum(b, 1))
            & ((r - g) > 65)
            & (frame.depth >= 0.70)
            & (frame.depth <= 7.8)
        )
        ys, xs = np.where(mask)
        if len(xs) < 16:
            self.consecutive_hits = 0
            self.last_detection = None
            return None

        # Cluster dominant connected region around median pixel to reject stray edge noise
        med_x, med_y = float(np.median(xs)), float(np.median(ys))
        in_cluster = (np.abs(xs - med_x) <= 28) & (np.abs(ys - med_y) <= 36)
        c_xs, c_ys = xs[in_cluster], ys[in_cluster]
        if len(c_xs) < 16:
            self.consecutive_hits = 0
            self.last_detection = None
            return None

        x1, x2 = int(np.min(c_xs)), int(np.max(c_xs))
        y1, y2 = int(np.min(c_ys)), int(np.max(c_ys))
        depths = frame.depth[c_ys, c_xs]
        d = float(np.median(depths))
        if not (0.70 <= d <= 7.5):
            self.consecutive_hits = 0
            self.last_detection = None
            return None

        # Check physical projected size is plausible for human torso (~0.25 - 1.2 m)
        w_m = (x2 - x1 + 1) * d / frame.fx
        h_m = (y2 - y1 + 1) * d / frame.fy
        if w_m > 1.3 or h_m > 1.8:
            self.consecutive_hits = 0
            self.last_detection = None
            return None

        u_c = float(np.mean(c_xs))
        v_c = float(np.mean(c_ys))

        # Pinhole camera frame -> drone body frame (accounting for camera mount & 3.4 deg tilt)
        x_cam = (u_c - frame.cx) * d / frame.fx
        y_cam = (v_c - frame.cy) * d / frame.fy
        z_cam = d

        tilt = math.atan2(0.06, 1.0)
        ct, st = math.cos(tilt), math.sin(tilt)
        x_a, y_a, z_a = z_cam, -x_cam, -y_cam
        pt_body = np.array(
            [
                ct * x_a + st * z_a + 0.18,
                y_a,
                -st * x_a + ct * z_a - 0.02,
            ],
            dtype=float,
        )

        # Body -> world using estimated GPS-denied pose
        phi, theta, psi = float(rpy_est[0]), float(rpy_est[1]), float(rpy_est[2])
        cp, sp = math.cos(phi), math.sin(phi)
        cth, sth = math.cos(theta), math.sin(theta)
        cy, sy = math.cos(psi), math.sin(psi)
        rot = np.array(
            [
                [cy * cth, cy * sth * sp - sy * cp, cy * sth * cp + sy * sp],
                [sy * cth, sy * sth * sp + cy * cp, sy * sth * cp - cy * sp],
                [-sth, cth * sp, cth * cp],
            ],
            dtype=float,
        )
        pt_world = pos_est + rot @ pt_body
        pt_world[2] = float(np.clip(pt_world[2], 0.4, 1.8))

        self.consecutive_hits += 1
        self.total_detections += 1
        self.recent_estimates.append(pt_world)
        if self.consecutive_hits >= self.confirm_frames:
            self.confirmed = True
            self.target_world_est = np.median(np.asarray(self.recent_estimates), axis=0)

        conf = min(0.99, 0.55 + 0.015 * len(c_xs) / max(1.0, d * 0.5))
        det = TargetDetection(
            bbox=(max(0, x1 - 4), max(0, y1 - 8), min(frame.rgb.shape[1] - 1, x2 + 4), min(frame.rgb.shape[0] - 1, y2 + 12)),
            confidence=float(conf),
            world_pos=self.target_world_est.copy() if self.target_world_est is not None else pt_world,
            distance_m=d,
        )
        self.last_detection = det
        return det
