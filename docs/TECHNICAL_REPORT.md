# Technical Report: Autonomous GPS-Denied SAR Drone Simulation

## 1. System Architecture

The simulation strictly isolates ground-truth physics from onboard autonomy:

1. **Physics & World (`240 Hz`, RK4 integrator):** MuJoCo simulates a `1.25 kg` X-configuration quadrotor (`diaginertia = [0.014, 0.014, 0.025] kg·m²`, arm XY offset `0.1556 m`) inside a `20.0 m × 14.0 m × 2.8 m` multi-room indoor floorplan (`Home Bay`, `Central Corridor`, `NW Pillar Hall`, `SE Furniture Room`, `Mid Hallway`, and `NE Target Room D`). Two dynamic human walkers patrol indoor corridors as kinematic `mocap` bodies (`0.72 m/s` and `0.60 m/s`), and a stationary stranded SAR target stands in Room D at `(18.0, 11.8)`.
2. **Quadrotor & Motor Model (`sim/drone.py`):**
   - **Four Motors:** Independent thrust states `[0, 7.5] N` per rotor (`T/W ≈ 2.45`) with first-order exponential motor lag (`τ = 0.035 s`) and reaction yaw torque (`k_q = 0.025 N·m/N`).
   - **Aerodynamics:** Linear (`c_1 = 0.28`) + quadratic (`c_2 = 0.14`) translational drag, rotational air damping, low-altitude ground effect (`z < 0.40 m`), and continuous low-amplitude ambient indoor draft forces.
   - **Cascaded PID Controller:** Outer XY/Z position & velocity loops convert desired accelerations (rotated into yaw-aligned body frame) into desired roll/pitch/thrust; inner attitude P + angular rate PI loops drive an exact 4-motor mixer matrix using **estimated** GPS-denied state only.
   - **Battery Model:** Integrates electrical draw `P = P_avionics + Σ k_p · T_i^1.5` against a `66.6 Wh` (`4S 4500 mAh`) pack.
3. **GPS-Denied Sensors (`sim/sensors.py`):**
   - **IMU (`240 Hz`):** Specific force + gyro rates with random-walk bias and Gaussian noise.
   - **Barometer (`48 Hz`):** Altitude `z` with bounded drift and `σ = 0.03 m` noise.
   - **Optical Flow (`48 Hz`):** Body-frame horizontal velocity with bias and `σ = 0.035 m/s` noise.
   - **3D LiDAR (`10 Hz`):** `90` azimuth rays (`4°` step) × `4` elevation rings (`-10°, -4°, 0°, +5°`) = `360` rays/scan (`10.0 m` max range, `σ = 0.02 m` noise, `1.5%` dropout).
   - **Onboard RGB-D Camera (`10 Hz`):** `160 × 120` forward camera (`72°` FOV, `3.4°` downward pitch) providing RGB and depth frames with range-dependent depth noise.

## 2. Autonomy Algorithms

### A. GPS-Denied Localization & Mapping (`autonomy/slam.py`)
- **Attitude & Velocity Prediction (`240 Hz`):** Gyro integration with a velocity-compensated tilt observer using optical-flow acceleration derivatives (avoiding the classic quadrotor pitfall where body-frame specific force masks tilt during horizontal flight), plus an alpha-beta barometer observer for vertical position/velocity without noise differentiation.
- **Correlative Scan-to-Map Matching (`10 Hz`):** Vectorized multi-pose correlation over `(Δx, Δy, Δψ)` against a `3×3` smoothed likelihood field of confirmed occupied grid cells. Following a sensor failure event, the matcher expands automatically to a coarse-to-fine `±1.8 m, ±0.40 rad` relocalization search and suppresses map writes until match confidence exceeds `0.32`.
- **Log-Odds Occupancy Grid (`0.20 m` resolution, `100 × 70`):** Vectorized ray sampling updates free (`-0.80`) and occupied (`+1.15`) log-odds clamped to `[-3.5, +4.0]`. Stronger free-space decay allows transient moving walkers to clear cleanly while stationary walls persist.

### B. Frontier Exploration & Global Planning (`autonomy/planner.py`)
- **Frontier Clustering:** Free cells adjacent to unknown cells (and clear of `0.44 m` obstacle inflation) are grouped via 8-connected BFS. Clusters are scored by `size^0.75 / (dist + 1.2 + 0.55 · |Δψ|)` with `1.35×` goal hysteresis and a spatial stall/unreachable blacklist (`0.95 m` radius) to avoid local minima and oscillations.
- **Path Planning:** 8-connected A\* (corner-cutting disabled, slight unknown-cell penalty, `0.30 m` fallback inflation) followed by line-of-sight string-pulling smoothing.

### C. Static & Dynamic Obstacle Avoidance (`autonomy/avoidance.py`)
- **Moving Obstacle Tracking:** Incoming LiDAR points inconsistent with confident static map cells (`log_odds > 1.5`) are clustered and associated across scans to estimate `(x, y, v_x, v_y)` tracks.
- **Local DWA & Replanning:** Evaluates a velocity fan (`14` angles × `3` speeds) across `0.15–0.95 s` horizons against raw LiDAR points, static map cells, and predicted dynamic track positions (`min_dyn ≥ 0.92 m`), with an active max-clearance escape fallback so the drone never freezes in the path of an oncoming walker. Dynamic tracks also feed into A\* transient masks for corridor rerouting.

### D. SAR Target Detection & Mission State Machine (`autonomy/perception.py`, `run_mission.py`)
- **Perception:** Segments high-visibility rescue-orange pixels on RGB frames, filters by depth validity (`0.70–7.5 m`), cluster coherence, projected physical torso size, and `2`-frame temporal confirmation. Rejects neutral walls, brown furniture, and blue/teal patrolling humans (`0` false positives observed). Projects centroid `(u, v, d)` via camera intrinsics and estimated pose to 3D world coordinates.
- **Mission Sequence:** `TAKEOFF` -> `HOVER_CHECK` -> `EXPLORE` -> `APPROACH_TARGET` -> `INSPECT_TARGET` (hover standoff + map marker) -> `RETURN_HOME` (with forced `3.0 s` LiDAR + optical-flow blackout and elevated IMU noise) -> `LAND`.

## 3. Verified Scenario & Multi-Seed Evaluation

All tests were executed in `.venv` after the final code edit:

1. **Unit & Scenario Verification (`python tests/verify_scenarios.py`):**
   - `test_hover_and_motor_lag`: Hover RMSE = `0.0137 m` (verified first-order motor lag).
   - `test_dynamic_obstacle_avoidance`: Head-on dynamic encounter triggers avoidance + replan.
   - `test_full_end_to_end_mission`: `10 / 10` scenarios passed.
2. **Multi-Seed Robustness (`seeds 7, 42, 99, 123, 2026`):**

| Seed | Time (s) | Explored (%) | Map Acc (%) | Map IoU | Loc RMSE (m) | Target Err (m) | Collisions | All 10 Pass |
|---|---|---|---|---|---|---|---|---|
| 7 | 62.3 | 99.77 | 88.80 | 0.388 | 0.150 | 0.350 | 0 | Yes |
| 42 | 49.0 | 99.72 | 91.77 | 0.498 | 0.080 | 0.175 | 0 | Yes |
| 99 | 51.2 | 95.12 | 91.25 | 0.480 | 0.077 | 0.183 | 0 | Yes |
| 123 | 66.2 | 99.90 | 90.60 | 0.466 | 0.104 | 0.319 | 0 | Yes |
| 2026 | 52.7 | 99.25 | 93.39 | 0.587 | 0.079 | 0.185 | 0 | Yes |

## 4. Documented Limitations & Assumptions

- **Perception Model:** Human target detection uses color/depth/size segmentation tailored to a high-visibility orange rescue vest rather than a learned neural human detector (e.g., YOLO/MobileNet), which would be required for arbitrary civilian clothing or low-light rubble.
- **2.5D Mapping Assumption:** Navigation and SLAM maintain a `0.20 m` 2D slice (`z ∈ [0.35, 2.15] m`) at a fixed `1.25 m` cruise altitude rather than full 3D volumetric OctoMap planning over multi-level obstacles.
- **Open-Ceiling Arena:** The MJCF environment omits a ceiling slab so the elevated overview camera can observe the entire indoor mission; onboard sensors remain unaffected because LiDAR elevations span `[-10°, +5°]`.
- **Single-Floor Kinematic Walkers:** Moving humans follow deterministic back-and-forth corridor patrols without reactive social avoidance toward the drone.
