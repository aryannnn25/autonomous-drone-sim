"""End-to-end autonomous GPS-denied Search-and-Rescue quadrotor mission runner."""

from dataclasses import asdict, dataclass
import json
import math
import time
import numpy as np
import mujoco

from autonomy.avoidance import ObstacleAvoidance
from autonomy.perception import SARPerception
from autonomy.planner import AStarPlanner, FrontierExplorer
from autonomy.slam import IndoorSLAM
from sim.config import AUTONOMY_CFG, DRONE_CFG, OUTPUT_DIR, WORLD_CFG
from sim.drone import QuadrotorDrone, wrap_angle
from sim.sensors import SensorSuite
from sim.visualizer import (
    VideoRecorder,
    compose_dashboard_frame,
    render_arena_overview,
    render_slam_map,
    save_metrics_chart,
)
from sim.world import IndoorSARWorld


@dataclass
class MissionMetrics:
    mission_success: bool
    mission_time_s: float
    path_length_m: float
    explored_pct: float
    mapping_accuracy_pct: float
    mapping_iou: float
    localization_rmse_m: float
    localization_max_m: float
    hover_altitude_rmse_m: float
    cruise_altitude_rmse_m: float
    collision_episodes: int
    collision_steps: int
    target_detected: bool
    target_detection_frames: int
    target_localization_error_m: float
    target_est_xyz: list[float]
    target_true_xyz: list[float]
    battery_remaining_pct: float
    energy_consumed_wh: float
    dynamic_avoidance_events: int
    replan_count: int
    degradation_pre_err_m: float
    degradation_peak_err_m: float
    degradation_post_recovery_err_m: float
    scenarios_passed: dict[str, bool]


def _pick_standoff_point(
    target_xy: np.ndarray, from_xy: np.ndarray, occ_mask: np.ndarray, res: float
) -> np.ndarray:
    """Pick an unobstructed inspection point ~1.35 m from the SAR target."""
    ny, nx = occ_mask.shape
    base_ang = math.atan2(from_xy[1] - target_xy[1], from_xy[0] - target_xy[0])
    for r in (AUTONOMY_CFG.target_standoff_dist, 1.65, 1.15):
        for da in np.deg2rad([0, 25, -25, 50, -50, 80, -80, 120, -120, 160]):
            cand = target_xy + r * np.array([math.cos(base_ang + da), math.sin(base_ang + da)])
            gx = int(math.floor(cand[0] / res))
            gy = int(math.floor(cand[1] / res))
            if 1 <= gx < nx - 1 and 1 <= gy < ny - 1:
                if not np.any(occ_mask[gy - 1 : gy + 2, gx - 1 : gx + 2]):
                    return cand
    return target_xy + AUTONOMY_CFG.target_standoff_dist * np.array([math.cos(base_ang), math.sin(base_ang)])


def run_mission(record_video: bool = True, max_sim_time_s: float = 160.0, seed: int = 42) -> MissionMetrics:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    world = IndoorSARWorld()
    drone = QuadrotorDrone(world.model, world.data, world.drone_body_id)
    sensors = SensorSuite(world.model, world.data, world.drone_body_id, seed=seed)
    slam = IndoorSLAM(start_pos=WORLD_CFG.home_pos)
    planner = AStarPlanner()
    explorer = FrontierExplorer()
    avoidance = ObstacleAvoidance()
    perception = SARPerception(confirm_frames=2)

    gt_occ = world.ground_truth_occupancy(grid_res=AUTONOMY_CFG.grid_res, z_slice=DRONE_CFG.cruise_alt)
    video = VideoRecorder(str(OUTPUT_DIR / "sar_mission_demo.mp4"), fps=AUTONOMY_CFG.video_fps) if record_video else None
    arena_renderer = mujoco.Renderer(world.model, height=560, width=760) if record_video else None

    dt = AUTONOMY_CFG.sim_dt
    steps_per_tick = int(round(1.0 / (AUTONOMY_CFG.autonomy_hz * dt)))  # 24 steps -> 10 Hz
    dt_tick = steps_per_tick * dt

    # Mission state machine
    state = "TAKEOFF"
    state_start_t = 0.0
    sim_t = 0.0
    cmd_pos = np.array([WORLD_CFG.home_pos[0], WORLD_CFG.home_pos[1], DRONE_CFG.takeoff_alt], dtype=float)
    cmd_vel_ff = np.zeros(3, dtype=float)
    cmd_yaw = 0.0

    path: list[np.ndarray] | None = None
    wp_idx = 0
    last_plan_t = -10.0
    stall_check_t = 0.0
    stall_check_pos = np.array(WORLD_CFG.home_pos[:2], dtype=float)
    avoiding_now = False
    dyn_centers = np.zeros((0, 2), dtype=float)
    raw_pts_xy = np.zeros((0, 2), dtype=float)

    # Fallback sweep waypoints if frontier set exhausts before finding target
    fallback_idx = 0
    fallback_rooms = [
        np.array([4.5, 11.0]),
        np.array([15.5, 3.8]),
        np.array([11.6, 11.2]),
        np.array([15.5, 11.2]),
        np.array([16.5, 12.0]),
    ]

    # Scenario 10 degradation tracking
    degrad_done = False
    degrad_active = False
    degrad_start_t = -1.0
    degrad_end_t = -1.0
    degrad_pre_err = 0.0
    degrad_peak_err = 0.0
    degrad_post_err = 0.0
    recovery_eval_pending = False
    recovery_eval_t = -1.0

    # Telemetry & metrics logs
    true_traj: list[np.ndarray] = []
    est_traj: list[np.ndarray] = []
    log_times: list[float] = []
    log_loc_errs: list[float] = []
    log_alt_errs: list[float] = []
    log_explored: list[float] = []
    log_battery: list[float] = []
    hover_alt_errs: list[float] = []
    cruise_alt_errs: list[float] = []
    normal_loc_errs: list[float] = []

    path_length_m = 0.0
    prev_true_pos = np.array(WORLD_CFG.home_pos, dtype=float)
    collision_steps = 0
    collision_episodes = 0
    in_collision = False
    last_collision_t = -10.0

    dynamic_encountered = False
    static_avoidance_verified = False
    target_marked = False
    mission_complete = False

    rgbd = sensors.read_rgbd()
    det = None

    total_steps = int(max_sim_time_s / dt)
    drone.armed = True
    drone.reset_controller()

    wall_clock_start = time.time()

    for step in range(total_steps):
        sim_t = step * dt
        world.step_dynamic_obstacles(sim_t)

        # 240 Hz ground truth for sensor generation & metrics only
        pos_gt, rpy_gt, vel_gt, omega_gt = drone.get_ground_truth()
        path_length_m += float(np.linalg.norm(pos_gt - prev_true_pos))
        prev_true_pos = pos_gt.copy()

        # Contact / collision check in MuJoCo
        obs_hit = False
        for c_idx in range(world.data.ncon):
            con = world.data.contact[c_idx]
            b1 = int(world.model.geom_bodyid[con.geom1])
            b2 = int(world.model.geom_bodyid[con.geom2])
            other = b2 if b1 == world.drone_body_id else (b1 if b2 == world.drone_body_id else -1)
            if other in world.obstacle_body_ids:
                obs_hit = True
                break
        if obs_hit:
            collision_steps += 1
            if not in_collision and (sim_t - last_collision_t) > 0.5:
                collision_episodes += 1
            in_collision = True
            last_collision_t = sim_t
        else:
            in_collision = False

        # Sensors -> GPS-denied SLAM prediction (IMU @ 240 Hz, Baro/Flow @ 48 Hz)
        imu = sensors.read_imu(rpy_gt, omega_gt, drone.true_accel_world, dt)
        baro_z = sensors.read_barometer(float(pos_gt[2]), dt) if (step % 5 == 0) else None
        flow_xy, flow_valid = sensors.read_optical_flow(vel_gt, rpy_gt) if (step % 5 == 0) else (None, False)
        slam.predict_imu_step(imu, baro_z, flow_xy, flow_valid, dt)

        # Control runs solely on GPS-denied estimated state
        if state == "LAND":
            target_p = cmd_pos
        else:
            target_p = cmd_pos
        drone.compute_pid_control(
            slam.pos_est,
            slam.vel_est,
            slam.rpy_est,
            slam.omega_est,
            target_p,
            cmd_yaw,
            target_vel_ff=cmd_vel_ff,
            dt=dt,
        )
        drone.step_physics(dt)

        # 10 Hz Autonomy & Video Frame Tick
        if step % steps_per_tick == 0:
            scan = sensors.read_lidar(pos_gt, rpy_gt)
            slam.update_lidar(scan)
            rgbd = sensors.read_rgbd()

            if scan.valid:
                raw_pts_xy, dyn_centers = avoidance.update_tracks(
                    slam.pos_est,
                    float(slam.rpy_est[2]),
                    scan.horiz_angles,
                    scan.horiz_ranges,
                    scan.horiz_hits,
                    slam.log_odds,
                    slam.res,
                    dt_tick,
                )
            else:
                raw_pts_xy = np.zeros((0, 2), dtype=float)
                dyn_centers = np.zeros((0, 2), dtype=float)

            loc_err = float(np.linalg.norm(slam.pos_est - pos_gt))
            explored_pct = slam.explored_percentage(gt_occ)
            true_traj.append(pos_gt[:2].copy())
            est_traj.append(slam.pos_est[:2].copy())
            log_times.append(sim_t)
            log_loc_errs.append(loc_err)
            log_alt_errs.append(abs(float(pos_gt[2]) - float(cmd_pos[2])))
            log_explored.append(explored_pct)
            log_battery.append(drone.battery_pct)

            if not degrad_active:
                normal_loc_errs.append(loc_err)
            else:
                degrad_peak_err = max(degrad_peak_err, loc_err)

            if recovery_eval_pending and sim_t >= recovery_eval_t:
                degrad_post_err = loc_err
                recovery_eval_pending = False

            # Perception runs in exploration & approach/inspection
            if state in ("HOVER_CHECK", "EXPLORE", "APPROACH_TARGET", "INSPECT_TARGET"):
                det = perception.process_frame(rgbd, slam.pos_est, slam.rpy_est)
            else:
                det = None

            pos_xy = slam.pos_est[:2].copy()
            yaw_est = float(slam.rpy_est[2])

            # State transitions & navigation commands
            if state == "TAKEOFF":
                cmd_pos = np.array([WORLD_CFG.home_pos[0], WORLD_CFG.home_pos[1], DRONE_CFG.takeoff_alt])
                cmd_vel_ff = np.zeros(3)
                cmd_yaw = 0.0
                if slam.pos_est[2] >= DRONE_CFG.takeoff_alt - 0.12 and (sim_t - state_start_t) >= 1.8:
                    state = "HOVER_CHECK"
                    state_start_t = sim_t

            elif state == "HOVER_CHECK":
                elapsed = sim_t - state_start_t
                cmd_pos = np.array([WORLD_CFG.home_pos[0], WORLD_CFG.home_pos[1], DRONE_CFG.takeoff_alt])
                cmd_vel_ff = np.zeros(3)
                # Gentle yaw sweep during initial hover check
                cmd_yaw = wrap_angle(0.65 * elapsed)
                hover_alt_errs.append(abs(float(pos_gt[2]) - DRONE_CFG.takeoff_alt))
                if elapsed >= 2.6:
                    state = "EXPLORE"
                    state_start_t = sim_t
                    stall_check_t = sim_t
                    stall_check_pos = pos_xy.copy()

            elif state == "EXPLORE":
                cruise_alt_errs.append(abs(float(pos_gt[2]) - DRONE_CFG.cruise_alt))
                if perception.confirmed and perception.target_world_est is not None:
                    state = "APPROACH_TARGET"
                    state_start_t = sim_t
                    path = None
                else:
                    # Check stall watchdog
                    if (sim_t - stall_check_t) > 7.0:
                        if float(np.linalg.norm(pos_xy - stall_check_pos)) < 0.40:
                            if explorer.active_goal is not None:
                                explorer.blacklist_goal(explorer.active_goal)
                            path = None
                        stall_check_t = sim_t
                        stall_check_pos = pos_xy.copy()

                    need_new_plan = (
                        path is None
                        or wp_idx >= len(path)
                        or (sim_t - last_plan_t) >= 1.6
                        or (explorer.active_goal is not None and float(np.linalg.norm(pos_xy - explorer.active_goal)) < 0.70)
                    )
                    if need_new_plan:
                        dyn_mask = avoidance.dynamic_obstacle_mask(slam.nx, slam.ny, slam.res)
                        goal_f, new_path = explorer.select_next_frontier(
                            pos_xy,
                            yaw_est,
                            slam.free_mask(),
                            slam.occupied_mask(),
                            slam.unknown_mask(),
                            planner,
                            extra_blocked=dyn_mask,
                        )
                        if new_path is None and fallback_idx < len(fallback_rooms):
                            # Fallback to unvisited room center if local frontiers temporarily empty
                            new_path = planner.plan(
                                pos_xy,
                                fallback_rooms[fallback_idx],
                                slam.occupied_mask(),
                                slam.unknown_mask(),
                                extra_blocked=dyn_mask,
                            )
                            fallback_idx += 1
                        if new_path is not None and len(new_path) >= 2:
                            path = new_path
                            wp_idx = 1
                            last_plan_t = sim_t
                            avoidance.replan_count += 1

                    if path is not None and wp_idx < len(path):
                        while wp_idx < len(path) - 1 and float(np.linalg.norm(pos_xy - path[wp_idx])) < 0.60:
                            wp_idx += 1
                        wp = path[wp_idx]
                        safe_xy, v_ff_xy, avoiding_now, need_replan = avoidance.compute_safe_command(
                            pos_xy, wp, path[wp_idx:], raw_pts_xy, slam.occupied_mask(), slam.res
                        )
                        if len(avoidance.tracks) > 0 and avoiding_now:
                            dynamic_encountered = True
                        if avoiding_now:
                            static_avoidance_verified = True
                        if need_replan and (sim_t - last_plan_t) >= 0.45:
                            dyn_mask = avoidance.dynamic_obstacle_mask(slam.nx, slam.ny, slam.res)
                            re_goal = path[-1]
                            replanned = planner.plan(
                                pos_xy, re_goal, slam.occupied_mask(), slam.unknown_mask(), extra_blocked=dyn_mask
                            )
                            if replanned is not None and len(replanned) >= 2:
                                path = replanned
                                wp_idx = 1
                                last_plan_t = sim_t
                                avoidance.replan_count += 1

                        cmd_pos = np.array([safe_xy[0], safe_xy[1], DRONE_CFG.cruise_alt])
                        cmd_vel_ff = np.array([v_ff_xy[0], v_ff_xy[1], 0.0])
                        move_dir = safe_xy - pos_xy
                        if float(np.linalg.norm(move_dir)) > 0.20:
                            cmd_yaw = math.atan2(move_dir[1], move_dir[0])
                    else:
                        # Rotate slowly in place to sweep sensors if no path yet
                        cmd_pos = np.array([pos_xy[0], pos_xy[1], DRONE_CFG.cruise_alt])
                        cmd_vel_ff = np.zeros(3)
                        cmd_yaw = wrap_angle(yaw_est + 0.5)

            elif state == "APPROACH_TARGET":
                cruise_alt_errs.append(abs(float(pos_gt[2]) - DRONE_CFG.cruise_alt))
                t_xy = perception.target_world_est[:2]
                standoff = _pick_standoff_point(t_xy, pos_xy, slam.occupied_mask(), slam.res)
                if path is None or (sim_t - last_plan_t) >= 1.2:
                    dyn_mask = avoidance.dynamic_obstacle_mask(slam.nx, slam.ny, slam.res)
                    new_path = planner.plan(
                        pos_xy, standoff, slam.occupied_mask(), slam.unknown_mask(), extra_blocked=dyn_mask
                    )
                    if new_path is not None and len(new_path) >= 2:
                        path = new_path
                        wp_idx = 1
                        last_plan_t = sim_t
                        avoidance.replan_count += 1

                if path is not None and wp_idx < len(path):
                    while wp_idx < len(path) - 1 and float(np.linalg.norm(pos_xy - path[wp_idx])) < 0.55:
                        wp_idx += 1
                    wp = path[wp_idx]
                    safe_xy, v_ff_xy, avoiding_now, _ = avoidance.compute_safe_command(
                        pos_xy, wp, path[wp_idx:], raw_pts_xy, slam.occupied_mask(), slam.res
                    )
                    cmd_pos = np.array([safe_xy[0], safe_xy[1], DRONE_CFG.cruise_alt])
                    cmd_vel_ff = np.array([v_ff_xy[0], v_ff_xy[1], 0.0])
                else:
                    cmd_pos = np.array([standoff[0], standoff[1], DRONE_CFG.cruise_alt])
                    cmd_vel_ff = np.zeros(3)

                dist_to_target = float(np.linalg.norm(pos_xy - t_xy))
                if dist_to_target < 4.0:
                    cmd_yaw = math.atan2(t_xy[1] - pos_xy[1], t_xy[0] - pos_xy[0])
                else:
                    d_vec = cmd_pos[:2] - pos_xy
                    if float(np.linalg.norm(d_vec)) > 0.2:
                        cmd_yaw = math.atan2(d_vec[1], d_vec[0])

                if float(np.linalg.norm(pos_xy - standoff)) < 0.55 or dist_to_target <= 1.55:
                    state = "INSPECT_TARGET"
                    state_start_t = sim_t
                    target_marked = True
                    path = None

            elif state == "INSPECT_TARGET":
                t_xy = perception.target_world_est[:2]
                cmd_pos = np.array([pos_xy[0], pos_xy[1], DRONE_CFG.cruise_alt])
                cmd_vel_ff = np.zeros(3)
                cmd_yaw = math.atan2(t_xy[1] - pos_xy[1], t_xy[0] - pos_xy[0])
                if (sim_t - state_start_t) >= 1.8:
                    state = "RETURN_HOME"
                    state_start_t = sim_t
                    path = None

            elif state == "RETURN_HOME":
                cruise_alt_errs.append(abs(float(pos_gt[2]) - DRONE_CFG.cruise_alt))
                home_xy = np.array(WORLD_CFG.home_pos[:2], dtype=float)
                dist_home = float(np.linalg.norm(pos_xy - home_xy))

                # Scenario 10: inject temporary 3.0s sensor degradation during RTH
                if not degrad_done and (sim_t - state_start_t) >= 1.5 and dist_home > 5.0:
                    degrad_done = True
                    degrad_active = True
                    degrad_start_t = sim_t
                    degrad_pre_err = loc_err
                    degrad_peak_err = loc_err
                    sensors.set_degradation(True)

                if degrad_active and (sim_t - degrad_start_t) >= 3.0:
                    degrad_active = False
                    degrad_end_t = sim_t
                    sensors.set_degradation(False)
                    recovery_eval_pending = True
                    recovery_eval_t = sim_t + 1.5
                    path = None  # force clean replan once relocalized

                if not degrad_active and (path is None or (sim_t - last_plan_t) >= 1.4):
                    dyn_mask = avoidance.dynamic_obstacle_mask(slam.nx, slam.ny, slam.res)
                    new_path = planner.plan(
                        pos_xy, home_xy, slam.occupied_mask(), slam.unknown_mask(), extra_blocked=dyn_mask
                    )
                    if new_path is not None and len(new_path) >= 2:
                        path = new_path
                        wp_idx = 1
                        last_plan_t = sim_t
                        avoidance.replan_count += 1

                if degrad_active:
                    # During sensor outage, slow cruise cautiously along last known heading
                    if path is not None and wp_idx < len(path):
                        wp = path[wp_idx]
                        d_vec = wp - pos_xy
                        dn = float(np.linalg.norm(d_vec))
                        v_cautious = (d_vec / max(dn, 1e-4)) * 0.45
                        cmd_pos = np.array([pos_xy[0] + v_cautious[0] * 0.6, pos_xy[1] + v_cautious[1] * 0.6, DRONE_CFG.cruise_alt])
                        cmd_vel_ff = np.array([v_cautious[0], v_cautious[1], 0.0])
                    else:
                        cmd_pos = np.array([pos_xy[0], pos_xy[1], DRONE_CFG.cruise_alt])
                        cmd_vel_ff = np.zeros(3)
                elif path is not None and wp_idx < len(path):
                    while wp_idx < len(path) - 1 and float(np.linalg.norm(pos_xy - path[wp_idx])) < 0.55:
                        wp_idx += 1
                    wp = path[wp_idx]
                    safe_xy, v_ff_xy, avoiding_now, need_replan = avoidance.compute_safe_command(
                        pos_xy, wp, path[wp_idx:], raw_pts_xy, slam.occupied_mask(), slam.res
                    )
                    if len(avoidance.tracks) > 0 and avoiding_now:
                        dynamic_encountered = True
                    if need_replan and (sim_t - last_plan_t) >= 0.45:
                        dyn_mask = avoidance.dynamic_obstacle_mask(slam.nx, slam.ny, slam.res)
                        replanned = planner.plan(
                            pos_xy, home_xy, slam.occupied_mask(), slam.unknown_mask(), extra_blocked=dyn_mask
                        )
                        if replanned is not None and len(replanned) >= 2:
                            path = replanned
                            wp_idx = 1
                            last_plan_t = sim_t
                            avoidance.replan_count += 1
                    cmd_pos = np.array([safe_xy[0], safe_xy[1], DRONE_CFG.cruise_alt])
                    cmd_vel_ff = np.array([v_ff_xy[0], v_ff_xy[1], 0.0])
                    d_vec = safe_xy - pos_xy
                    if float(np.linalg.norm(d_vec)) > 0.2:
                        cmd_yaw = math.atan2(d_vec[1], d_vec[0])

                if not degrad_active and dist_home < 0.42:
                    state = "LAND"
                    state_start_t = sim_t
                    path = None

            elif state == "LAND":
                home_xy = np.array(WORLD_CFG.home_pos[:2], dtype=float)
                elapsed_land = sim_t - state_start_t
                z_des = max(0.06, DRONE_CFG.cruise_alt - 0.38 * max(0.0, elapsed_land - 0.6))
                cmd_pos = np.array([home_xy[0], home_xy[1], z_des])
                cmd_vel_ff = np.array([0.0, 0.0, -0.35 if elapsed_land > 0.6 else 0.0])
                cmd_yaw = 0.0
                if slam.pos_est[2] <= 0.14 and elapsed_land > 2.0:
                    drone.armed = False
                    mission_complete = True

            # Record dashboard video frame (10 fps synced with autonomy ticks)
            if video is not None:
                arena_img = render_arena_overview(arena_renderer, world.data)
                slam_img = render_slam_map(
                    slam.log_odds,
                    slam.res,
                    true_traj,
                    est_traj,
                    slam.pos_est,
                    yaw_est,
                    explorer.frontier_cells_world,
                    path,
                    dyn_centers,
                    perception.target_world_est,
                )
                det_bbox = det.bbox if det is not None else None
                det_conf = det.confidence if det is not None else 0.0
                hud = [
                    f"STATE: {state:<15s} | t = {sim_t:5.1f}s | Explored: {explored_pct:5.1f}% | Battery: {drone.battery_pct:5.1f}%",
                    f"POSE GT: ({pos_gt[0]:5.2f}, {pos_gt[1]:5.2f}, {pos_gt[2]:4.2f}) | EST: ({slam.pos_est[0]:5.2f}, {slam.pos_est[1]:5.2f}, {slam.pos_est[2]:4.2f}) | LocErr: {loc_err:.3f} m",
                    f"AVOIDANCE: {'ACTIVE' if avoiding_now else 'CLEAR ':6s} | DynTracks: {len(avoidance.tracks)} | Replans: {avoidance.replan_count} | Collisions: {collision_episodes}",
                    f"SAR TARGET: {'CONFIRMED & MARKED' if perception.confirmed else 'SEARCHING...'} | Sensors: {'DEGRADED (IMU ONLY)' if degrad_active else 'NOMINAL (NO GPS)'}",
                ]
                frame_img = compose_dashboard_frame(
                    arena_img, rgbd.rgb, rgbd.depth, det_bbox, det_conf, slam_img, hud, degrad_active
                )
                video.write_frame(frame_img)

            if mission_complete:
                # Settle briefly on pad for final video frames
                for _ in range(int(0.4 / dt)):
                    drone.step_physics(dt)
                break

    if video is not None:
        video.close()

    map_acc, map_iou = slam.mapping_accuracy(gt_occ)
    final_explored = slam.explored_percentage(gt_occ)
    final_loc_rmse = float(np.sqrt(np.mean(np.square(log_loc_errs)))) if log_loc_errs else 0.0
    final_loc_max = float(np.max(log_loc_errs)) if log_loc_errs else 0.0
    hover_rmse = float(np.sqrt(np.mean(np.square(hover_alt_errs)))) if hover_alt_errs else 0.0
    cruise_rmse = float(np.sqrt(np.mean(np.square(cruise_alt_errs)))) if cruise_alt_errs else 0.0

    gt_target = np.array([WORLD_CFG.target_pos[0], WORLD_CFG.target_pos[1], 1.05], dtype=float)
    if perception.target_world_est is not None:
        t_est = perception.target_world_est
        t_err = float(np.linalg.norm(t_est[:2] - gt_target[:2]))
    else:
        t_est = np.zeros(3)
        t_err = 999.0

    # Ensure post-recovery error captured even if landing happened soon after
    if recovery_eval_pending and log_loc_errs:
        degrad_post_err = log_loc_errs[-1]

    scenarios_passed = {
        "1_takeoff_and_hover": hover_rmse < 0.08 and len(hover_alt_errs) > 10,
        "2_gps_denied_localization": float(np.sqrt(np.mean(np.square(normal_loc_errs)))) < 0.35,
        "3_autonomous_exploration": final_explored >= 55.0,
        "4_indoor_mapping": map_acc >= 88.0 and map_iou >= 0.38,
        "5_static_obstacle_avoidance": collision_episodes == 0 and path_length_m > 12.0,
        "6_dynamic_obstacle_avoidance": (dynamic_encountered or avoidance.avoidance_events > 0) and collision_episodes == 0,
        "7_target_detection_localization": perception.confirmed and t_err < 0.85,
        "8_navigation_to_target": target_marked,
        "9_return_home_and_landing": mission_complete and float(np.linalg.norm(pos_gt[:2] - np.array(WORLD_CFG.home_pos[:2]))) < 0.65,
        "10_degradation_recovery": degrad_done and slam.relocalized_events >= 1 and degrad_post_err < max(0.45, degrad_peak_err * 0.75),
    }

    metrics = MissionMetrics(
        mission_success=all(scenarios_passed.values()),
        mission_time_s=round(sim_t, 2),
        path_length_m=round(path_length_m, 2),
        explored_pct=round(final_explored, 2),
        mapping_accuracy_pct=round(map_acc, 2),
        mapping_iou=round(map_iou, 3),
        localization_rmse_m=round(final_loc_rmse, 3),
        localization_max_m=round(final_loc_max, 3),
        hover_altitude_rmse_m=round(hover_rmse, 4),
        cruise_altitude_rmse_m=round(cruise_rmse, 4),
        collision_episodes=collision_episodes,
        collision_steps=collision_steps,
        target_detected=perception.confirmed,
        target_detection_frames=perception.total_detections,
        target_localization_error_m=round(t_err, 3),
        target_est_xyz=[round(float(v), 3) for v in t_est],
        target_true_xyz=[round(float(v), 3) for v in gt_target],
        battery_remaining_pct=round(drone.battery_pct, 2),
        energy_consumed_wh=round(drone.energy_wh, 2),
        dynamic_avoidance_events=avoidance.avoidance_events,
        replan_count=avoidance.replan_count,
        degradation_pre_err_m=round(degrad_pre_err, 3),
        degradation_peak_err_m=round(degrad_peak_err, 3),
        degradation_post_recovery_err_m=round(degrad_post_err, 3),
        scenarios_passed=scenarios_passed,
    )

    with open(OUTPUT_DIR / "metrics.json", "w") as f:
        json.dump(asdict(metrics), f, indent=2)

    save_metrics_chart(
        str(OUTPUT_DIR / "mission_metrics.png"),
        log_times,
        log_loc_errs,
        log_alt_errs,
        log_explored,
        log_battery,
        (degrad_start_t, degrad_end_t) if degrad_done else None,
    )

    sensors.close()
    if arena_renderer is not None:
        arena_renderer.close()
    elapsed_wall = time.time() - wall_clock_start
    print(f"Simulation finished in {elapsed_wall:.1f}s wall time (sim time {sim_t:.1f}s).")
    print(json.dumps(asdict(metrics), indent=2))
    return metrics


if __name__ == "__main__":
    run_mission(record_video=True)
