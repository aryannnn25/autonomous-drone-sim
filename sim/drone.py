"""Quadrotor dynamics, 4-motor lag model, aerodynamics, and cascaded PID controller in MuJoCo."""

import math
import numpy as np
import mujoco

from sim.config import DRONE_CFG


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def rot_to_rpy(rot: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to intrinsic ZYX Euler [roll, pitch, yaw]."""
    theta = math.asin(float(np.clip(-rot[2, 0], -1.0, 1.0)))
    phi = math.atan2(float(rot[2, 1]), float(rot[2, 2]))
    psi = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
    return np.array([phi, theta, psi], dtype=float)


class QuadrotorDrone:
    """Simulates quadrotor physics in MuJoCo with 4-motor dynamics, drag, ground effect, and PID."""

    MOTOR_POS = np.array(
        [
            [DRONE_CFG.arm_xy, DRONE_CFG.arm_xy, 0.022],
            [DRONE_CFG.arm_xy, -DRONE_CFG.arm_xy, 0.022],
            [-DRONE_CFG.arm_xy, DRONE_CFG.arm_xy, 0.022],
            [-DRONE_CFG.arm_xy, -DRONE_CFG.arm_xy, 0.022],
        ],
        dtype=float,
    )
    MOTOR_YAW_SIGN = np.array([-1.0, 1.0, 1.0, -1.0], dtype=float)

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, body_id: int):
        self.model = model
        self.data = data
        self.body_id = body_id
        self.inertia = np.array([0.014, 0.014, 0.025], dtype=float)

        self.motor_thrusts = np.zeros(4, dtype=float)
        self.motor_cmds = np.zeros(4, dtype=float)
        self.armed = False

        self.int_vel_xy = np.zeros(2, dtype=float)
        self.int_z = 0.0
        self.int_rate = np.zeros(3, dtype=float)
        self.prev_vel_world = np.zeros(3, dtype=float)
        self.true_accel_world = np.zeros(3, dtype=float)

        self.energy_wh = 0.0
        self.battery_pct = 100.0
        self.sim_time = 0.0

    def reset_controller(self):
        self.int_vel_xy[:] = 0.0
        self.int_z = 0.0
        self.int_rate[:] = 0.0

    def get_ground_truth(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (pos[3], rpy[3], vel_world[3], omega_body[3])."""
        pos = self.data.qpos[0:3].copy()
        rot = self.data.xmat[self.body_id].reshape(3, 3)
        rpy = rot_to_rpy(rot)
        vel_w = self.data.qvel[0:3].copy()
        omega_b = self.data.qvel[3:6].copy()
        return pos, rpy, vel_w, omega_b

    def compute_pid_control(
        self,
        pos_est: np.ndarray,
        vel_est: np.ndarray,
        rpy_est: np.ndarray,
        omega_est: np.ndarray,
        target_pos: np.ndarray,
        target_yaw: float,
        target_vel_ff: np.ndarray | None = None,
        dt: float = 1.0 / 240.0,
    ) -> np.ndarray:
        """Cascaded position -> attitude -> rate -> 4-motor thrust mixer using estimated state."""
        if not self.armed:
            self.motor_cmds[:] = 0.0
            return self.motor_cmds

        ff = np.zeros(3, dtype=float) if target_vel_ff is None else np.asarray(target_vel_ff, dtype=float)

        err_pos = np.asarray(target_pos, dtype=float) - pos_est
        vel_cmd_xy = 1.65 * err_pos[:2] + ff[:2]
        speed_xy = float(np.linalg.norm(vel_cmd_xy))
        if speed_xy > DRONE_CFG.max_speed_xy:
            vel_cmd_xy *= DRONE_CFG.max_speed_xy / speed_xy

        vel_cmd_z = float(np.clip(2.2 * err_pos[2] + ff[2], -DRONE_CFG.max_speed_z, DRONE_CFG.max_speed_z))

        err_vel_xy = vel_cmd_xy - vel_est[:2]
        self.int_vel_xy = np.clip(self.int_vel_xy + err_vel_xy * dt, -1.2, 1.2)
        ax_d, ay_d = 2.75 * err_vel_xy + 0.25 * self.int_vel_xy

        err_vel_z = vel_cmd_z - vel_est[2]
        self.int_z = float(np.clip(self.int_z + err_pos[2] * dt, -0.6, 0.6))
        az_d = 4.2 * err_vel_z + 1.4 * err_pos[2] + 0.55 * self.int_z

        psi = float(rpy_est[2])
        c, s = math.cos(psi), math.sin(psi)
        ax_yaw = c * ax_d + s * ay_d
        ay_yaw = -s * ax_d + c * ay_d

        max_tilt = 0.38
        theta_d = float(np.clip(math.atan2(ax_yaw, DRONE_CFG.gravity), -max_tilt, max_tilt))
        phi_d = float(np.clip(math.atan2(-ay_yaw, DRONE_CFG.gravity), -max_tilt, max_tilt))

        tilt_cos = max(0.55, math.cos(rpy_est[0]) * math.cos(rpy_est[1]))
        total_thrust = DRONE_CFG.mass * (DRONE_CFG.gravity + az_d) / tilt_cos
        total_thrust = float(np.clip(total_thrust, 0.5, 4.0 * DRONE_CFG.max_thrust_per_motor))

        p_d = 6.0 * wrap_angle(phi_d - float(rpy_est[0]))
        q_d = 6.0 * wrap_angle(theta_d - float(rpy_est[1]))
        r_d = float(np.clip(2.8 * wrap_angle(target_yaw - psi), -1.6, 1.6))

        err_rate = np.array([p_d, q_d, r_d], dtype=float) - omega_est
        self.int_rate = np.clip(self.int_rate + err_rate * dt, -0.4, 0.4)
        kp_rate = np.array([15.0, 15.0, 8.0], dtype=float)
        ki_rate = np.array([1.2, 1.2, 0.4], dtype=float)
        torques = self.inertia * (kp_rate * err_rate + ki_rate * self.int_rate)

        d = DRONE_CFG.arm_xy
        kq = DRONE_CFG.yaw_torque_coeff
        tx, ty, tz = torques
        cmds = np.array(
            [
                0.25 * total_thrust + tx / (4 * d) - ty / (4 * d) - tz / (4 * kq),
                0.25 * total_thrust - tx / (4 * d) - ty / (4 * d) + tz / (4 * kq),
                0.25 * total_thrust + tx / (4 * d) + ty / (4 * d) + tz / (4 * kq),
                0.25 * total_thrust - tx / (4 * d) + ty / (4 * d) - tz / (4 * kq),
            ],
            dtype=float,
        )
        self.motor_cmds = np.clip(cmds, 0.0, DRONE_CFG.max_thrust_per_motor)
        return self.motor_cmds

    def step_physics(self, dt: float = 1.0 / 240.0):
        """Apply motor lag, ground effect, aerodynamic drag, and step MuJoCo physics."""
        self.sim_time += dt
        pos, _, vel_w, omega_b = self.get_ground_truth()
        rot = self.data.xmat[self.body_id].reshape(3, 3)

        alpha = 1.0 - math.exp(-dt / DRONE_CFG.motor_tau)
        self.motor_thrusts += alpha * (self.motor_cmds - self.motor_thrusts)
        self.motor_thrusts = np.clip(self.motor_thrusts, 0.0, DRONE_CFG.max_thrust_per_motor)

        clearance = max(0.0, float(pos[2]) - 0.07)
        ge = (
            1.0 + DRONE_CFG.ground_effect_gain * math.exp(-clearance / 0.14)
            if clearance < DRONE_CFG.ground_effect_height
            else 1.0
        )

        f_body = np.zeros(3, dtype=float)
        tau_body = np.zeros(3, dtype=float)
        if self.armed:
            eff_t = self.motor_thrusts * ge
            f_body[2] = float(np.sum(eff_t))
            for i in range(4):
                tau_body += np.cross(self.MOTOR_POS[i], np.array([0.0, 0.0, float(eff_t[i])]))
            tau_body[2] += float(DRONE_CFG.yaw_torque_coeff * np.dot(self.MOTOR_YAW_SIGN, self.motor_thrusts))

        speed = float(np.linalg.norm(vel_w))
        f_drag = -DRONE_CFG.drag_linear * vel_w - DRONE_CFG.drag_quad * speed * vel_w
        f_draft = np.array(
            [
                0.025 * math.sin(0.65 * self.sim_time),
                0.020 * math.cos(0.50 * self.sim_time),
                0.010 * math.sin(1.10 * self.sim_time),
            ],
            dtype=float,
        )
        f_world = rot @ f_body + f_drag + f_draft
        tau_world = rot @ (tau_body - 0.012 * omega_b)

        self.data.xfrc_applied[self.body_id, :3] = f_world
        self.data.xfrc_applied[self.body_id, 3:6] = tau_world

        mujoco.mj_step(self.model, self.data)

        _, _, vel_after, _ = self.get_ground_truth()
        self.true_accel_world = (vel_after - self.prev_vel_world) / dt
        self.prev_vel_world = vel_after

        power_w = DRONE_CFG.avionics_power_w + float(
            np.sum(DRONE_CFG.hover_power_coeff * (np.maximum(self.motor_thrusts, 0.0) ** 1.5))
        )
        self.energy_wh += power_w * (dt / 3600.0)
        self.battery_pct = max(0.0, 100.0 * (1.0 - self.energy_wh / DRONE_CFG.battery_capacity_wh))
