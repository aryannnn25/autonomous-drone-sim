"""Frontier-based autonomous exploration and 8-connected A* global path planning."""

from collections import deque
import heapq
import math
import numpy as np

from sim.config import AUTONOMY_CFG
from sim.drone import wrap_angle


def inflate_grid(occ_mask: np.ndarray, radius_m: float, res: float) -> np.ndarray:
    """Dilate boolean obstacle grid by circular radius_m using pure NumPy shifts."""
    r = int(math.ceil(radius_m / res))
    if r <= 0:
        return occ_mask.copy()
    h, w = occ_mask.shape
    out = occ_mask.copy()
    pad = np.pad(occ_mask, r, mode="constant", constant_values=True)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r * r:
                out |= pad[r + dy : r + dy + h, r + dx : r + dx + w]
    return out


class AStarPlanner:
    """Grid A* path planner with line-of-sight string-pulling smoothing."""

    MOVES = (
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, 1.41421356),
        (-1, 1, 1.41421356),
        (1, -1, 1.41421356),
        (1, 1, 1.41421356),
    )

    def __init__(self, res: float = AUTONOMY_CFG.grid_res):
        self.res = res

    def _to_cell(self, pos_xy: np.ndarray, nx: int, ny: int) -> tuple[int, int]:
        gx = int(np.clip(math.floor(pos_xy[0] / self.res), 0, nx - 1))
        gy = int(np.clip(math.floor(pos_xy[1] / self.res), 0, ny - 1))
        return gy, gx

    def _to_world(self, gy: int, gx: int) -> np.ndarray:
        return np.array([(gx + 0.5) * self.res, (gy + 0.5) * self.res], dtype=float)

    def _nearest_free(self, cell: tuple[int, int], blocked: np.ndarray, max_r: int = 5) -> tuple[int, int] | None:
        if not blocked[cell]:
            return cell
        ny, nx = blocked.shape
        q = deque([cell])
        seen = {cell}
        while q:
            cy, cx = q.popleft()
            if abs(cy - cell[0]) > max_r or abs(cx - cell[1]) > max_r:
                continue
            if not blocked[cy, cx]:
                return cy, cx
            for dy, dx, _ in self.MOVES:
                ny_i, nx_i = cy + dy, cx + dx
                if 0 <= ny_i < ny and 0 <= nx_i < nx and (ny_i, nx_i) not in seen:
                    seen.add((ny_i, nx_i))
                    q.append((ny_i, nx_i))
        return None

    def _line_free(self, p1: np.ndarray, p2: np.ndarray, blocked: np.ndarray) -> bool:
        dist = float(np.linalg.norm(p2 - p1))
        steps = max(2, int(math.ceil(dist / (self.res * 0.45))))
        ny, nx = blocked.shape
        for i in range(steps + 1):
            t = i / steps
            pt = p1 + t * (p2 - p1)
            gx = int(math.floor(pt[0] / self.res))
            gy = int(math.floor(pt[1] / self.res))
            if not (0 <= gx < nx and 0 <= gy < ny) or blocked[gy, gx]:
                return False
        return True

    def smooth_path(self, pts: list[np.ndarray], blocked: np.ndarray) -> list[np.ndarray]:
        if len(pts) <= 2:
            return pts
        out = [pts[0]]
        anchor = 0
        while anchor < len(pts) - 1:
            furthest = anchor + 1
            for j in range(len(pts) - 1, anchor + 1, -1):
                if self._line_free(pts[anchor], pts[j], blocked):
                    furthest = j
                    break
            out.append(pts[furthest])
            anchor = furthest
        return out

    def plan(
        self,
        start_xy: np.ndarray,
        goal_xy: np.ndarray,
        occ_mask: np.ndarray,
        unknown_mask: np.ndarray,
        extra_blocked: np.ndarray | None = None,
    ) -> list[np.ndarray] | None:
        ny, nx = occ_mask.shape
        raw_occ = occ_mask if extra_blocked is None else (occ_mask | extra_blocked)

        for inf_r in (AUTONOMY_CFG.inflation_radius, AUTONOMY_CFG.fallback_inflation_radius):
            blocked = inflate_grid(raw_occ, inf_r, self.res)
            start_c = self._to_cell(start_xy, nx, ny)
            goal_c = self._to_cell(goal_xy, nx, ny)

            # Clear immediate drone footprint if not actually occupied
            if not raw_occ[start_c]:
                blocked[max(0, start_c[0] - 1) : min(ny, start_c[0] + 2), max(0, start_c[1] - 1) : min(nx, start_c[1] + 2)] &= raw_occ[
                    max(0, start_c[0] - 1) : min(ny, start_c[0] + 2), max(0, start_c[1] - 1) : min(nx, start_c[1] + 2)
                ]

            start_free = self._nearest_free(start_c, blocked, max_r=4)
            goal_free = self._nearest_free(goal_c, blocked, max_r=4)
            if start_free is None or goal_free is None:
                continue

            pq: list[tuple[float, tuple[int, int]]] = [(0.0, start_free)]
            g_cost: dict[tuple[int, int], float] = {start_free: 0.0}
            parent: dict[tuple[int, int], tuple[int, int]] = {}
            closed: set[tuple[int, int]] = set()

            while pq:
                _, curr = heapq.heappop(pq)
                if curr in closed:
                    continue
                if curr == goal_free:
                    cells = [curr]
                    while curr in parent:
                        curr = parent[curr]
                        cells.append(curr)
                    cells.reverse()
                    world_pts = [self._to_world(cy, cx) for cy, cx in cells]
                    world_pts[0] = np.asarray(start_xy, dtype=float)
                    world_pts[-1] = np.asarray(goal_xy, dtype=float)
                    return self.smooth_path(world_pts, blocked)

                closed.add(curr)
                cy, cx = curr
                base_g = g_cost[curr]
                for dy, dx, step in self.MOVES:
                    ny_i, nx_i = cy + dy, cx + dx
                    if not (0 <= ny_i < ny and 0 <= nx_i < nx):
                        continue
                    nxt = (ny_i, nx_i)
                    if blocked[nxt] or nxt in closed:
                        continue
                    # Disallow diagonal corner-cutting across blocked cells
                    if dy != 0 and dx != 0 and (blocked[cy + dy, cx] or blocked[cy, cx + dx]):
                        continue
                    unk_pen = 0.45 if unknown_mask[nxt] else 0.0
                    tentative = base_g + step + unk_pen
                    if tentative < g_cost.get(nxt, 1e18):
                        g_cost[nxt] = tentative
                        parent[nxt] = curr
                        h = math.hypot(goal_free[0] - ny_i, goal_free[1] - nx_i)
                        heapq.heappush(pq, (tentative + h, nxt))
        return None


class FrontierExplorer:
    """Clustered frontier detector with blacklist & hysteresis to avoid local minima."""

    def __init__(self, res: float = AUTONOMY_CFG.grid_res):
        self.res = res
        self.blacklist: list[np.ndarray] = []
        self.active_goal: np.ndarray | None = None
        self.frontier_cells_world: np.ndarray = np.zeros((0, 2), dtype=float)

    def blacklist_goal(self, goal_xy: np.ndarray):
        self.blacklist.append(np.asarray(goal_xy, dtype=float))
        if self.active_goal is not None and float(np.linalg.norm(self.active_goal - goal_xy)) < 0.8:
            self.active_goal = None

    def _is_blacklisted(self, pt_xy: np.ndarray) -> bool:
        return any(float(np.linalg.norm(pt_xy - b)) < 0.95 for b in self.blacklist)

    def select_next_frontier(
        self,
        pos_xy: np.ndarray,
        yaw: float,
        free_mask: np.ndarray,
        occ_mask: np.ndarray,
        unknown_mask: np.ndarray,
        planner: AStarPlanner,
        extra_blocked: np.ndarray | None = None,
    ) -> tuple[np.ndarray | None, list[np.ndarray] | None]:
        ny, nx = free_mask.shape
        raw_occ = occ_mask if extra_blocked is None else (occ_mask | extra_blocked)
        inflated = inflate_grid(raw_occ, AUTONOMY_CFG.inflation_radius, self.res)

        # Free cells adjacent (4-connected) to unknown cells
        pad_unk = np.pad(unknown_mask, 1, mode="constant", constant_values=False)
        adj_unk = (
            pad_unk[0:ny, 1 : nx + 1]
            | pad_unk[2 : ny + 2, 1 : nx + 1]
            | pad_unk[1 : ny + 1, 0:nx]
            | pad_unk[1 : ny + 1, 2 : nx + 2]
        )
        frontier_mask = free_mask & adj_unk & (~inflated)
        ys, xs = np.where(frontier_mask)
        if len(xs) == 0:
            self.frontier_cells_world = np.zeros((0, 2), dtype=float)
            return None, None

        self.frontier_cells_world = np.column_stack([(xs + 0.5) * self.res, (ys + 0.5) * self.res])

        # Connected-component BFS clustering of frontier cells
        visited = np.zeros_like(frontier_mask)
        clusters: list[list[tuple[int, int]]] = []
        for sy, sx in zip(ys.tolist(), xs.tolist()):
            if visited[sy, sx]:
                continue
            comp: list[tuple[int, int]] = []
            q = deque([(sy, sx)])
            visited[sy, sx] = True
            while q:
                cy, cx = q.popleft()
                comp.append((cy, cx))
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        ny_i, nx_i = cy + dy, cx + dx
                        if 0 <= ny_i < ny and 0 <= nx_i < nx and frontier_mask[ny_i, nx_i] and not visited[ny_i, nx_i]:
                            visited[ny_i, nx_i] = True
                            q.append((ny_i, nx_i))
            if len(comp) >= 3:
                clusters.append(comp)

        if not clusters:
            clusters = [[(sy, sx)] for sy, sx in zip(ys.tolist(), xs.tolist())]

        # Score candidate clusters and validate path reachability via A*
        candidates: list[tuple[float, np.ndarray]] = []
        for comp in clusters:
            pts = np.array([[(cx + 0.5) * self.res, (cy + 0.5) * self.res] for cy, cx in comp], dtype=float)
            centroid = pts.mean(axis=0)
            rep_idx = int(np.argmin(np.linalg.norm(pts - centroid[None, :], axis=1)))
            goal = pts[rep_idx]
            if self._is_blacklisted(goal):
                continue
            dist = float(np.linalg.norm(goal - pos_xy))
            if dist < 0.75:
                continue
            bearing = math.atan2(goal[1] - pos_xy[1], goal[0] - pos_xy[0])
            turn_pen = 0.55 * abs(wrap_angle(bearing - yaw))
            gain = len(comp) ** 0.75
            score = gain / (dist + 1.2 + turn_pen)
            if self.active_goal is not None and float(np.linalg.norm(goal - self.active_goal)) < 1.0:
                score *= 1.35  # Hysteresis avoids oscillation between equal frontiers
            candidates.append((score, goal))

        candidates.sort(key=lambda item: item[0], reverse=True)
        for _, goal in candidates[:8]:
            path = planner.plan(pos_xy, goal, occ_mask, unknown_mask, extra_blocked=extra_blocked)
            if path is not None:
                self.active_goal = goal
                return goal, path
            self.blacklist_goal(goal)

        return None, None
