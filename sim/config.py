"""Configuration constants for the autonomous SAR drone simulation."""

from dataclasses import dataclass
from pathlib import Path
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"


@dataclass(frozen=True)
class WorldConfig:
    width: float = 20.0
    height: float = 14.0
    wall_height: float = 2.8
    wall_thickness: float = 0.24
    home_pos: tuple[float, float, float] = (2.0, 2.2, 0.08)
    target_pos: tuple[float, float, float] = (18.0, 11.8, 0.0)
    target_yaw: float = -2.85  # Facing SW toward Room D doorway


@dataclass(frozen=True)
class DroneConfig:
    mass: float = 1.25
    gravity: float = 9.81
    arm_xy: float = 0.1556  # L / sqrt(2) for L = 0.22 m
    motor_tau: float = 0.035  # 1st-order motor lag [s]
    max_thrust_per_motor: float = 7.5  # [N], total 30 N (T/W ~ 2.45)
    yaw_torque_coeff: float = 0.025  # reaction torque per N thrust
    drag_linear: float = 0.28
    drag_quad: float = 0.14
    ground_effect_gain: float = 0.18
    ground_effect_height: float = 0.40
    battery_capacity_wh: float = 66.6  # 4S 4500mAh LiPo
    avionics_power_w: float = 18.0
    hover_power_coeff: float = 14.5  # W / N^1.5 per motor
    cruise_alt: float = 1.25
    takeoff_alt: float = 1.25
    max_speed_xy: float = 1.45
    max_speed_z: float = 0.85


@dataclass(frozen=True)
class SensorConfig:
    lidar_num_azimuth: int = 90  # 4 deg horizontal spacing
    lidar_elevations_deg: tuple[float, ...] = (-10.0, -4.0, 0.0, 5.0)
    lidar_max_range: float = 10.0
    lidar_min_range: float = 0.20
    lidar_noise_std: float = 0.02
    lidar_dropout_prob: float = 0.015

    cam_width: int = 160
    cam_height: int = 120
    cam_fov_deg: float = 72.0
    cam_near: float = 0.15
    cam_far: float = 10.0

    gyro_noise_std: float = 0.008
    accel_noise_std: float = 0.08
    baro_noise_std: float = 0.03
    flow_noise_std: float = 0.035


@dataclass(frozen=True)
class AutonomyConfig:
    grid_res: float = 0.20
    inflation_radius: float = 0.44
    fallback_inflation_radius: float = 0.30
    safety_radius: float = 0.68
    target_standoff_dist: float = 1.35
    sim_dt: float = 1.0 / 240.0
    autonomy_hz: int = 10
    video_fps: int = 10


WORLD_CFG = WorldConfig()
DRONE_CFG = DroneConfig()
SENSOR_CFG = SensorConfig()
AUTONOMY_CFG = AutonomyConfig()
