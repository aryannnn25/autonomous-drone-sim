"""3D indoor search-and-rescue environment in MuJoCo MJCF."""

from dataclasses import dataclass
import math
import numpy as np
import mujoco

from sim.config import WORLD_CFG


@dataclass(frozen=True)
class BoxObstacle:
    name: str
    cx: float
    cy: float
    sx: float
    sy: float
    sz: float
    rgba: tuple[float, float, float, float]
    category: str = "wall"


@dataclass
class MovingHuman:
    name: str
    mocap_idx: int
    body_id: int
    start: np.ndarray
    end: np.ndarray
    speed: float
    phase: float = 0.0
    pos: np.ndarray = None
    vel: np.ndarray = None

    def __post_init__(self):
        self.start = np.asarray(self.start, dtype=float)
        self.end = np.asarray(self.end, dtype=float)
        self.pos = self.start.copy()
        self.vel = np.zeros(3, dtype=float)


def _lookat_xyaxes(eye: np.ndarray, target: np.ndarray) -> str:
    fwd = target - eye
    fwd = fwd / np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right = right / np.linalg.norm(right)
    up = np.cross(right, fwd)
    return (
        f"{right[0]:.5f} {right[1]:.5f} {right[2]:.5f} "
        f"{up[0]:.5f} {up[1]:.5f} {up[2]:.5f}"
    )


class IndoorSARWorld:
    """Builds the multi-room indoor facility, obstacles, moving humans, SAR target, and quadrotor MJCF."""

    def __init__(self):
        self.static_boxes = self._define_static_boxes()
        xml = self._build_mjcf_xml()
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)

        self.drone_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "drone")
        self.obstacle_body_ids: set[int] = set()
        for b in self.static_boxes:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"body_{b.name}")
            if bid >= 0:
                self.obstacle_body_ids.add(bid)

        target_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "sar_target")
        if target_bid >= 0:
            self.obstacle_body_ids.add(target_bid)

        self.moving_humans: list[MovingHuman] = []
        walker_specs = [
            ("walker_1", [7.2, 7.35, 0.0], [13.0, 7.35, 0.0], 0.72, 0.0),
            ("walker_2", [11.6, 3.4, 0.0], [11.6, 6.2, 0.0], 0.60, 0.35),
        ]
        for name, start, end, speed, phase in walker_specs:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            mocap_idx = int(self.model.body_mocapid[bid])
            self.obstacle_body_ids.add(bid)
            self.moving_humans.append(
                MovingHuman(name=name, mocap_idx=mocap_idx, body_id=bid, start=start, end=end, speed=speed, phase=phase)
            )

        mujoco.mj_forward(self.model, self.data)

    @staticmethod
    def _define_static_boxes() -> list[BoxObstacle]:
        W, H = WORLD_CFG.width, WORLD_CFG.height
        wh = WORLD_CFG.wall_height
        wt = WORLD_CFG.wall_thickness

        wall_col = (0.58, 0.62, 0.68, 1.0)
        inner_wall_col = (0.72, 0.74, 0.78, 1.0)
        pillar_col = (0.42, 0.48, 0.56, 1.0)
        furn_col = (0.55, 0.40, 0.28, 1.0)
        crate_col = (0.68, 0.55, 0.34, 1.0)

        return [
            # Outer perimeter walls
            BoxObstacle("wall_south", W * 0.5, wt * 0.5, W, wt, wh, wall_col, "wall"),
            BoxObstacle("wall_north", W * 0.5, H - wt * 0.5, W, wt, wh, wall_col, "wall"),
            BoxObstacle("wall_west", wt * 0.5, H * 0.5, wt, H, wh, wall_col, "wall"),
            BoxObstacle("wall_east", W - wt * 0.5, H * 0.5, wt, H, wh, wall_col, "wall"),
            # Home Bay (SW: x 0..7.2, y 0..5.6) -> North door x 3.8..7.2, East door y 2.8..5.6
            BoxObstacle("wall_home_n", 2.02, 5.6, 3.56, wt, wh, inner_wall_col, "wall"),
            BoxObstacle("wall_home_e", 7.2, 1.52, wt, 2.56, wh, inner_wall_col, "wall"),
            BoxObstacle("crate_home", 4.8, 1.4, 0.80, 0.80, 1.25, crate_col, "furniture"),
            # NW Pillar Hall (Room B: x 0..9.2, y 8.4..14.0) -> South door x 2.4..5.2, East door y 8.4..11.2
            BoxObstacle("wall_nwb_s1", 1.32, 8.4, 2.16, wt, wh, inner_wall_col, "wall"),
            BoxObstacle("wall_nwb_s2", 7.20, 8.4, 4.00, wt, wh, inner_wall_col, "wall"),
            BoxObstacle("wall_nwb_e", 9.2, 12.48, wt, 2.56, wh, inner_wall_col, "wall"),
            BoxObstacle("pillar_b1", 2.6, 11.5, 0.55, 0.55, wh, pillar_col, "pillar"),
            BoxObstacle("pillar_b2", 6.4, 11.5, 0.55, 0.55, wh, pillar_col, "pillar"),
            BoxObstacle("desk_b", 4.5, 12.7, 1.60, 0.80, 1.35, furn_col, "furniture"),
            # SE Furniture Room (Room C: x 7.2..20.0, y 0..5.6) -> North door x 10.2..13.2
            BoxObstacle("wall_sec_n1", 8.70, 5.6, 3.00, wt, wh, inner_wall_col, "wall"),
            BoxObstacle("wall_sec_n2", 16.48, 5.6, 6.56, wt, wh, inner_wall_col, "wall"),
            BoxObstacle("shelf_c", 10.0, 1.3, 1.80, 0.75, 1.80, furn_col, "furniture"),
            BoxObstacle("pillar_c", 14.2, 2.8, 0.55, 0.55, wh, pillar_col, "pillar"),
            BoxObstacle("crate_c", 17.2, 2.4, 1.50, 1.10, 1.45, crate_col, "furniture"),
            # Central corridor static pillars (offset for >= 1.5 m clear lane)
            BoxObstacle("pillar_corr_w", 8.4, 6.25, 0.55, 0.55, 2.0, pillar_col, "pillar"),
            BoxObstacle("pillar_corr_e", 15.6, 6.45, 0.55, 0.55, wh, pillar_col, "pillar"),
            # Mid Hallway & NE Target Room D (x 9.2..20.0, y 8.4..14.0)
            BoxObstacle("wall_mid_s1", 9.80, 8.4, 1.20, wt, wh, inner_wall_col, "wall"),
            BoxObstacle("wall_mid_s2", 16.48, 8.4, 6.56, wt, wh, inner_wall_col, "wall"),
            BoxObstacle("wall_roomd_w", 13.6, 12.58, wt, 2.36, wh, inner_wall_col, "wall"),
            BoxObstacle("table_d", 16.0, 9.6, 1.40, 0.80, 1.35, furn_col, "furniture"),
        ]

    @staticmethod
    def _human_geoms(shirt_rgba: str, pants_rgba: str = "0.14 0.20 0.34 1") -> str:
        return f"""
      <geom type="cylinder" pos="0 0 0.85" size="0.22 0.82" rgba="0 0 0 0" contype="1" conaffinity="1"/>
      <geom type="box" pos="0 0 0.38" size="0.11 0.16 0.38" rgba="{pants_rgba}" contype="0" conaffinity="0"/>
      <geom type="box" pos="0 0 1.04" size="0.14 0.20 0.30" rgba="{shirt_rgba}" contype="0" conaffinity="0"/>
      <geom type="sphere" pos="0 0 1.48" size="0.13" rgba="0.88 0.72 0.58 1" contype="0" conaffinity="0"/>
      <geom type="box" pos="0 0.26 1.04" size="0.06 0.06 0.25" rgba="{shirt_rgba}" contype="0" conaffinity="0"/>
      <geom type="box" pos="0 -0.26 1.04" size="0.06 0.06 0.25" rgba="{shirt_rgba}" contype="0" conaffinity="0"/>
"""

    def _build_mjcf_xml(self) -> str:
        hx, hy, hz = WORLD_CFG.home_pos
        tx, ty, _ = WORLD_CFG.target_pos
        tyaw = WORLD_CFG.target_yaw

        arena_eye = np.array([3.6, -4.0, 15.8], dtype=float)
        arena_tgt = np.array([10.0, 7.0, 0.8], dtype=float)
        arena_xy = _lookat_xyaxes(arena_eye, arena_tgt)

        # Onboard camera: +x fwd, +y left, pitched down 3.4 deg (0.06)
        cam_xy = _lookat_xyaxes(np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, -0.06]))

        static_xml = []
        for b in self.static_boxes:
            r, g, bl, a = b.rgba
            static_xml.append(
                f'    <body name="body_{b.name}" pos="{b.cx:.3f} {b.cy:.3f} {b.sz * 0.5:.3f}">\n'
                f'      <geom name="geom_{b.name}" type="box" size="{b.sx * 0.5:.3f} {b.sy * 0.5:.3f} {b.sz * 0.5:.3f}" '
                f'rgba="{r:.2f} {g:.2f} {bl:.2f} {a:.2f}" contype="1" conaffinity="1"/>\n'
                f"    </body>"
            )

        return f"""<mujoco model="sar_indoor">
  <compiler angle="radian"/>
  <option timestep="{1.0/240.0:.8f}" gravity="0 0 -9.81" integrator="RK4"/>
  <visual>
    <global offwidth="1280" offheight="720"/>
    <headlight ambient="0.38 0.38 0.38" diffuse="0.72 0.72 0.72" specular="0.1 0.1 0.1"/>
  </visual>
  <asset>
    <texture type="2d" name="floor_tex" builtin="checker" width="512" height="512"
             rgb1="0.86 0.87 0.89" rgb2="0.81 0.83 0.86"/>
    <material name="floor_mat" texture="floor_tex" texrepeat="10 7" texuniform="true" reflectance="0.04"/>
  </asset>
  <worldbody>
    <light pos="10 7 9" dir="0 0 -1" diffuse="0.85 0.85 0.85" castshadow="false"/>
    <camera name="arena_cam" pos="{arena_eye[0]:.2f} {arena_eye[1]:.2f} {arena_eye[2]:.2f}" xyaxes="{arena_xy}" fovy="50"/>
    <geom name="floor" type="plane" pos="10 7 0" size="12 9 0.1" material="floor_mat" contype="1" conaffinity="1"/>

    <!-- Home Helipad -->
    <body name="home_pad" pos="{hx:.2f} {hy:.2f} 0.012">
      <geom type="box" size="0.65 0.65 0.012" rgba="0.18 0.24 0.32 1" contype="1" conaffinity="1"/>
      <geom type="box" pos="-0.28 0 0.015" size="0.06 0.36 0.004" rgba="0.95 0.78 0.12 1" contype="0" conaffinity="0"/>
      <geom type="box" pos="0.28 0 0.015" size="0.06 0.36 0.004" rgba="0.95 0.78 0.12 1" contype="0" conaffinity="0"/>
      <geom type="box" pos="0 0 0.015" size="0.28 0.06 0.004" rgba="0.95 0.78 0.12 1" contype="0" conaffinity="0"/>
    </body>

    <!-- Static Room Walls, Pillars, Furniture -->
{chr(10).join(static_xml)}

    <!-- Designated Search-and-Rescue Target (High-Vis Rescue Orange Vest) -->
    <body name="sar_target" pos="{tx:.2f} {ty:.2f} 0" euler="0 0 {tyaw:.3f}">
{self._human_geoms("0.96 0.26 0.04 1")}
    </body>

    <!-- Dynamic Moving Humans -->
    <body name="walker_1" mocap="true" pos="7.2 7.35 0">
{self._human_geoms("0.12 0.45 0.85 1")}
    </body>
    <body name="walker_2" mocap="true" pos="11.6 3.4 0">
{self._human_geoms("0.10 0.65 0.55 1")}
    </body>

    <!-- Autonomous SAR Quadrotor -->
    <body name="drone" pos="{hx:.2f} {hy:.2f} {hz:.2f}">
      <freejoint name="drone_free"/>
      <inertial pos="0 0 0" mass="1.25" diaginertia="0.014 0.014 0.025"/>
      <geom name="drone_col" type="box" size="0.19 0.19 0.05" rgba="0.14 0.16 0.20 1" contype="1" conaffinity="1"/>
      <geom type="box" pos="0 0 0" size="0.09 0.07 0.03" rgba="0.14 0.16 0.20 1" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="0 0 0.05" size="0.04 0.02" rgba="0.15 0.55 0.90 1" contype="0" conaffinity="0"/>
      <geom type="box" pos="0.10 0 -0.01" size="0.015 0.035 0.015" rgba="0.82 0.84 0.86 1" contype="0" conaffinity="0"/>
      <geom type="box" pos="0 0 0" euler="0 0 0.7854" size="0.22 0.013 0.009" rgba="0.82 0.22 0.18 1" contype="0" conaffinity="0"/>
      <geom type="box" pos="0 0 0" euler="0 0 -0.7854" size="0.22 0.013 0.009" rgba="0.32 0.35 0.40 1" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="0.1556 0.1556 0.022" size="0.105 0.004" rgba="0.95 0.42 0.12 0.85" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="0.1556 -0.1556 0.022" size="0.105 0.004" rgba="0.95 0.42 0.12 0.85" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="-0.1556 0.1556 0.022" size="0.105 0.004" rgba="0.20 0.75 0.85 0.85" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="-0.1556 -0.1556 0.022" size="0.105 0.004" rgba="0.20 0.75 0.85 0.85" contype="0" conaffinity="0"/>
      <geom type="box" pos="0 0.09 -0.045" size="0.12 0.008 0.008" rgba="0.14 0.16 0.20 1" contype="0" conaffinity="0"/>
      <geom type="box" pos="0 -0.09 -0.045" size="0.12 0.008 0.008" rgba="0.14 0.16 0.20 1" contype="0" conaffinity="0"/>
      <camera name="onboard_cam" pos="0.18 0 -0.02" xyaxes="{cam_xy}" fovy="72"/>
    </body>
  </worldbody>
</mujoco>
"""

    def step_dynamic_obstacles(self, sim_time: float):
        """Move walking humans smoothly along corridor/room patrol paths."""
        for h in self.moving_humans:
            delta = h.end - h.start
            dist = float(np.linalg.norm(delta))
            if dist < 1e-6:
                continue
            period = 2.0 * dist / h.speed
            s = (sim_time / period + h.phase) % 1.0
            if s < 0.5:
                alpha = 2.0 * s
                direction = delta / dist
            else:
                alpha = 2.0 * (1.0 - s)
                direction = -delta / dist
            h.pos = h.start + alpha * delta
            h.vel = direction * h.speed
            yaw = math.atan2(direction[1], direction[0])
            bob = 0.025 * abs(math.sin(sim_time * 5.0))
            self.data.mocap_pos[h.mocap_idx] = [float(h.pos[0]), float(h.pos[1]), float(bob)]
            self.data.mocap_quat[h.mocap_idx] = [math.cos(yaw * 0.5), 0.0, 0.0, math.sin(yaw * 0.5)]

    def ground_truth_occupancy(self, grid_res: float = 0.20, z_slice: float = 1.25) -> np.ndarray:
        """Rasterize static obstacles intersecting drone flight altitude into 2D boolean grid (ny, nx)."""
        nx = int(round(WORLD_CFG.width / grid_res))
        ny = int(round(WORLD_CFG.height / grid_res))
        grid = np.zeros((ny, nx), dtype=bool)
        xs = (np.arange(nx) + 0.5) * grid_res
        ys = (np.arange(ny) + 0.5) * grid_res
        XX, YY = np.meshgrid(xs, ys)
        half_cell = 0.5 * grid_res
        for b in self.static_boxes:
            if b.sz < (z_slice - 0.35):
                continue
            grid |= (np.abs(XX - b.cx) < b.sx * 0.5 + half_cell) & (np.abs(YY - b.cy) < b.sy * 0.5 + half_cell)
        return grid
