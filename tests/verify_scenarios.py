"""Automated verification suite covering drone dynamics, sensors, SLAM recovery, avoidance, and mission."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from autonomy.avoidance import ObstacleAvoidance
from autonomy.slam import IndoorSLAM
from run_mission import run_mission
from sim.config import AUTONOMY_CFG, DRONE_CFG, WORLD_CFG
from sim.drone import QuadrotorDrone
from sim.sensors import SensorSuite
from sim.world import IndoorSARWorld


def test_hover_and_motor_lag():
    world = IndoorSARWorld()
    drone = QuadrotorDrone(world.model, world.data, world.drone_body_id)
    sensors = SensorSuite(world.model, world.data, world.drone_body_id, seed=1)
    slam = IndoorSLAM(start_pos=WORLD_CFG.home_pos)

    drone.armed = True
    dt = AUTONOMY_CFG.sim_dt
    target = np.array([WORLD_CFG.home_pos[0], WORLD_CFG.home_pos[1], DRONE_CFG.takeoff_alt])

    # Verify first-order motor lag does not jump instantaneously
    drone.motor_cmds[:] = 4.0
    drone.step_physics(dt)
    assert np.all(drone.motor_thrusts < 1.0), f"Motor lag bypassed: {drone.motor_thrusts}"

    drone.motor_thrusts[:] = 0.0
    alt_errs = []
    for step in range(int(6.0 / dt)):
        pos, rpy, vel, om = drone.get_ground_truth()
        imu = sensors.read_imu(rpy, om, drone.true_accel_world, dt)
        baro = sensors.read_barometer(float(pos[2]), dt) if step % 5 == 0 else None
        fl, fv = sensors.read_optical_flow(vel, rpy) if step % 5 == 0 else (None, False)
        slam.predict_imu_step(imu, baro, fl, fv, dt)
        if step % 24 == 0:
            slam.update_lidar(sensors.read_lidar(pos, rpy))
        drone.compute_pid_control(slam.pos_est, slam.vel_est, slam.rpy_est, slam.omega_est, target, 0.0, dt=dt)
        drone.step_physics(dt)
        if step * dt >= 2.5:
            alt_errs.append(abs(float(pos[2]) - DRONE_CFG.takeoff_alt))
    sensors.close()

    rmse = float(np.sqrt(np.mean(np.square(alt_errs))))
    assert rmse < 0.05, f"Hover altitude RMSE too high: {rmse:.4f} m"
    print(f"[PASS] test_hover_and_motor_lag: hover RMSE = {rmse:.4f} m")


def test_dynamic_obstacle_avoidance():
    avoid = ObstacleAvoidance()
    occ = np.zeros((70, 100), dtype=bool)
    pos = np.array([8.0, 7.2])
    goal = np.array([12.0, 7.2])
    # Simulate moving human directly ahead at (9.0, 7.2) heading toward drone at -0.7 m/s
    angles = np.linspace(-np.pi, np.pi, 90, endpoint=False)
    ranges = np.full(90, 10.0)
    hits = np.zeros(90, dtype=bool)
    # Cluster points around index 45 (angle = 0.0 rad, ~0.9 m directly ahead)
    for idx in (44, 45, 46):
        ranges[idx] = 0.90
        hits[idx] = True

    avoid.update_tracks(pos, 0.0, angles, ranges, hits, np.zeros((70, 100)), 0.20, 0.1)
    raw_pts, _ = avoid.update_tracks(pos, 0.0, angles, np.where(hits, 0.83, 10.0), hits, np.zeros((70, 100)), 0.20, 0.1)
    cmd_xy, v_ff, is_avoid, need_replan = avoid.compute_safe_command(pos, goal, [pos, goal], raw_pts, occ, 0.20)
    assert is_avoid and need_replan, "Dynamic obstacle directly ahead did not trigger avoidance + replan"
    # Must evade laterally or back away cleanly from head-on approaching obstacle
    assert abs(v_ff[1]) > 0.15 or v_ff[0] < -0.30, f"Expected lateral evasion or retreat, got v={v_ff}"
    print(f"[PASS] test_dynamic_obstacle_avoidance: v_cmd = {np.round(v_ff, 3)}")


def test_full_end_to_end_mission():
    metrics = run_mission(record_video=False, max_sim_time_s=150.0, seed=42)
    for k, passed in metrics.scenarios_passed.items():
        assert passed, f"Scenario failed: {k}"
    assert metrics.collision_episodes == 0, f"Unexpected collisions: {metrics.collision_episodes}"
    assert metrics.target_localization_error_m < 0.5, f"Target error too large: {metrics.target_localization_error_m}"
    print("[PASS] test_full_end_to_end_mission: all 10/10 scenarios passed")


if __name__ == "__main__":
    test_hover_and_motor_lag()
    test_dynamic_obstacle_avoidance()
    test_full_end_to_end_mission()
    print("ALL VERIFICATION TESTS PASSED.")
