# Autonomous GPS-Denied Search-and-Rescue Drone Simulation

End-to-end 3D physics and autonomy simulation of a quadrotor performing autonomous indoor exploration, SLAM, dynamic obstacle avoidance, visual human target detection, and sensor-failure recovery without GPS.

## Key Capabilities

- **3D Multi-Room Indoor Environment:** `20.0 m × 14.0 m × 2.8 m` facility (`Home Bay`, `Central Corridor`, `NW Pillar Hall`, `SE Furniture Room`, `Mid Hallway`, `NE Target Room D`) with static obstacles, a helipad, a stranded rescue-orange SAR target, and `2` kinematic moving human walkers.
- **Quadrotor Physics (`240 Hz`, MuJoCo RK4):** `1.25 kg` X-configuration drone with 4 independent motor thrust states (`τ = 0.035 s` first-order lag), reaction yaw torque, linear + quadratic aerodynamic drag, ground effect (`z < 0.40 m`), ambient indoor draft, battery Wh integration, and cascaded position/attitude/rate PID control.
- **GPS-Denied Sensor Suite:** `360`-ray batched 3D LiDAR (`4°` azimuth × `4` elevation rings at `10 Hz`), forward `160×120` RGB-D camera (`10 Hz`), drifting/noisy IMU (`240 Hz`), barometer (`48 Hz`), and optical flow (`48 Hz`), plus mid-mission fault injection.
- **Autonomous Navigation & SAR Stack:**
  - **SLAM ([`autonomy/slam.py`](autonomy/slam.py)):** Velocity-compensated IMU/optical-flow/baro state estimator, correlative LiDAR scan-to-map matching (expanding to `±1.8 m, ±0.40 rad` coarse-to-fine relocalization after sensor loss), and vectorized `0.20 m` log-odds occupancy grid.
  - **Exploration & Planning ([`autonomy/planner.py`](autonomy/planner.py)):** Clustered frontier detection with hysteresis & stall blacklisting + 8-connected A\* with string-pulling path smoothing.
  - **Obstacle Avoidance ([`autonomy/avoidance.py`](autonomy/avoidance.py)):** Moving-obstacle velocity tracking from static-map residuals + local DWA collision avoidance with max-clearance escape fallback and dynamic A\* replanning.
  - **SAR Perception ([`autonomy/perception.py`](autonomy/perception.py)):** RGB rescue-orange segmentation + depth/size filtering + 3D world projection + multi-frame confirmation.

## Platform Selection

**Selected Platform:** **MuJoCo 3.2.7** (with `numpy`, `pillow`, and `ffmpeg` for video encoding).

| Platform | Physics Simulation | Onboard Sensors | ROS 2 Compatibility | Compute / Host Fit (macOS arm64) |
|---|---|---|---|---|
| **MuJoCo 3.2.7 (Selected)** | High-accuracy C rigid-body RK4 dynamics (`240 Hz`) with native `xfrc_applied` & contact solver | Native OpenGL offscreen RGB + metric Depth (`Renderer`) and batched 3D raycasting (`mj_multiRay`) | Decoupled Python interfaces (`IMUReading`, `LidarScan`, `RGBDFrame`) portable to `rclpy` nodes | Native macOS arm64 wheel; simulates `49 s` mission in `~3.7 s` headless (`~7.3 s` with `1280×720` video) |
| Gazebo + ROS 2 | ODE / Bullet / DART | Camera, Depth, LiDAR plugins | Native | Not natively available on macOS without Linux container/VM & GL forwarding |
| NVIDIA Isaac Sim | PhysX GPU | RTX raytracing | Native ROS 2 bridge | Requires Linux x86_64 + NVIDIA RTX GPU |
| AirSim | Unreal Engine PhysX | UE camera / LiDAR | ROS wrapper | Heavy UE dependency, deprecated upstream |
| PyBullet | Bullet C++ | TinyRenderer + `rayTestBatch` | Manual `rclpy` wrapper | No macOS arm64 binary wheels (`80.5 MB` source build) |

*Note:* Because ROS 2 is not natively available on macOS, the simulation runs as a self-contained Python pipeline (`sim/` + `autonomy/`) without unverified ROS 2 launch/C++ stubs.

## Project Structure

```text
autonomous_drone_sim/
├── sim/
│   ├── config.py          # World, drone, sensor noise, and autonomy parameters
│   ├── world.py           # MJCF 3D multi-room indoor arena, static/dynamic obstacles, SAR target
│   ├── drone.py           # 4-motor lag dynamics, drag, ground effect, cascaded PID, battery model
│   ├── sensors.py         # 3D LiDAR (mj_multiRay), RGB-D (Renderer), IMU, Baro, Optical Flow + fault injection
│   └── visualizer.py      # Multi-panel MP4 compositor and telemetry plotting
├── autonomy/
│   ├── slam.py            # GPS-denied attitude/velocity estimator, correlative scan-to-map & relocalization, log-odds grid
│   ├── planner.py         # Clustered frontier exploration (hysteresis/blacklist) & 8-connected A* + smoothing
│   ├── avoidance.py       # Moving obstacle velocity tracking & local DWA collision avoidance
│   └── perception.py      # RGB-D orange rescue-vest segmentation & 3D world localization
├── tests/
│   └── verify_scenarios.py
├── outputs/
│   ├── sar_mission_demo.mp4
│   ├── mission_metrics.png
│   └── metrics.json
├── docs/
│   └── TECHNICAL_REPORT.md
├── run_mission.py
└── requirements.txt
```

## Setup & Reproduction

```bash
git clone https://github.com/aryannnn25/autonomous-drone-sim.git
cd autonomous-drone-sim

python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run full autonomous mission and record outputs/sar_mission_demo.mp4 + metrics
python run_mission.py

# Run automated unit & scenario verification tests
python tests/verify_scenarios.py
```

*(Requires `ffmpeg` on `PATH` for MP4 video recording; headless execution without video can be invoked via `run_mission(record_video=False)`.)*

## Quantitative Results (Canonical Run, `seed=42`)

Measured directly from [`outputs/metrics.json`](outputs/metrics.json) and demonstrated in [`outputs/sar_mission_demo.mp4`](outputs/sar_mission_demo.mp4):

![Evaluation Telemetry](outputs/mission_metrics.png)

- **Mission Outcome:** `10 / 10` scenarios passed in `49.0 s` simulated flight (`53.39 m` path length)
- **Localization Error (GPS-Denied):** `0.080 m` RMSE (`0.461 m` peak during forced `3.0 s` sensor outage)
- **Mapping Performance:** `99.72%` navigable area explored, `91.77%` occupancy cell accuracy, `0.498` strict cell IoU
- **Obstacle Collisions:** `0` collision episodes (`0` contact steps) across static walls/furniture and 2 walking humans (`71` dynamic avoidance triggers, `32` replans)
- **SAR Target Detection & Localization:** `62` detection frames, estimated `[17.866, 11.688, 1.101]` vs true `[18.0, 11.8, 1.05]` (`0.175 m` XY error)
- **Flight Stability:** Hover altitude RMSE `0.0142 m`, cruise altitude RMSE `0.0185 m`
- **Battery Consumption:** `4.64 Wh` consumed (`93.03%` remaining on `66.6 Wh` 4S LiPo)
- **Sensor Outage Recovery (Scenario 10):** `0.062 m` pre-outage -> `0.461 m` peak drift -> `0.034 m` post-recovery

Additional 5-seed verification (`seeds 7, 42, 99, 123, 2026`) passed all 10 scenarios on all 5 seeds with `0` collisions (`95.12%–99.90%` explored, `0.077–0.150 m` localization RMSE, `0.175–0.350 m` target localization error).

See [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md) for architecture details, algorithm descriptions, and documented limitations.
