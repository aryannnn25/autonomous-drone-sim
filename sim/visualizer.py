"""Multi-panel simulation renderer (3D arena + RGB-D + SLAM map + telemetry) and summary plots."""

import math
import subprocess
import numpy as np
from PIL import Image, ImageDraw
import mujoco

from sim.config import AUTONOMY_CFG, WORLD_CFG


class VideoRecorder:
    """Pipes 1280x720 RGB frames directly to ffmpeg H.264 MP4 without temporary PNG bloat."""

    def __init__(self, out_path: str, fps: int = AUTONOMY_CFG.video_fps, width: int = 1280, height: int = 720):
        self.width = width
        self.height = height
        self.proc = subprocess.Popen(
            [
                "ffmpeg",
                "-y",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{width}x{height}",
                "-r",
                str(fps),
                "-i",
                "-",
                "-an",
                "-vcodec",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "fast",
                "-crf",
                "20",
                out_path,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def write_frame(self, img: Image.Image):
        if self.proc.stdin is not None:
            self.proc.stdin.write(img.tobytes())

    def close(self):
        if self.proc.stdin is not None:
            self.proc.stdin.close()
        self.proc.wait()


def render_arena_overview(renderer: mujoco.Renderer, data: mujoco.MjData) -> Image.Image:
    """Render angled overhead 3D view of the multi-room indoor building and drone."""
    renderer.disable_depth_rendering()
    renderer.update_scene(data, camera="arena_cam")
    arr = renderer.render()
    return Image.fromarray(arr)


def _depth_to_heatmap(depth: np.ndarray, max_d: float = 10.0) -> Image.Image:
    norm = np.clip(1.0 - (depth - 0.15) / (max_d - 0.15), 0.0, 1.0)
    r = np.clip(255.0 * (1.8 * norm - 0.4), 0, 255).astype(np.uint8)
    g = np.clip(255.0 * (1.5 - 2.2 * np.abs(norm - 0.5)), 0, 255).astype(np.uint8)
    b = np.clip(255.0 * (1.4 * (1.0 - norm) - 0.1), 0, 255).astype(np.uint8)
    rgb = np.stack([r, g, b], axis=-1)
    return Image.fromarray(rgb)


def render_slam_map(
    log_odds: np.ndarray,
    res: float,
    true_traj: list[np.ndarray],
    est_traj: list[np.ndarray],
    pos_est: np.ndarray,
    yaw_est: float,
    frontiers: np.ndarray,
    path: list[np.ndarray] | None,
    dyn_centers: np.ndarray,
    target_est: np.ndarray | None,
    width: int = 500,
    height: int = 350,
) -> Image.Image:
    """Render live 2D SLAM occupancy grid + paths + frontiers + target."""
    ny, nx = log_odds.shape
    base = np.full((ny, nx, 3), 130, dtype=np.uint8)  # Unknown = medium grey
    base[log_odds < -0.35] = [235, 240, 245]  # Free = light
    base[log_odds > 0.65] = [30, 38, 48]      # Occupied = dark slate
    # Flip vertically so +y is up
    base_flip = np.flipud(base)
    img = Image.fromarray(base_flip).resize((width, height), resample=Image.NEAREST)
    draw = ImageDraw.Draw(img)

    sx = width / WORLD_CFG.width
    sy = height / WORLD_CFG.height

    def to_px(xy: np.ndarray) -> tuple[float, float]:
        return float(xy[0] * sx), float(height - xy[1] * sy)

    # Frontier cells
    for pt in frontiers[::2]:
        px, py = to_px(pt)
        draw.rectangle([px - 2, py - 2, px + 2, py + 2], fill=(60, 195, 235))

    # Home marker
    hx, hy = to_px(np.array(WORLD_CFG.home_pos[:2]))
    draw.rectangle([hx - 5, hy - 5, hx + 5, hy + 5], outline=(240, 190, 20), width=2)

    # Planned A* path
    if path and len(path) >= 2:
        pts = [to_px(p_xy) for p_xy in path]
        draw.line(pts, fill=(35, 190, 95), width=2)

    # True vs Estimated trajectories
    if len(true_traj) >= 2:
        draw.line([to_px(p_xy) for p_xy in true_traj[::3]], fill=(120, 145, 230), width=2)
    if len(est_traj) >= 2:
        draw.line([to_px(p_xy) for p_xy in est_traj[::3]], fill=(245, 145, 25), width=2)

    # Tracked dynamic obstacles
    for dc in dyn_centers:
        dx, dy = to_px(dc)
        draw.ellipse([dx - 6, dy - 6, dx + 6, dy + 6], outline=(50, 120, 255), fill=(80, 160, 255), width=2)

    # Estimated SAR target marker
    if target_est is not None:
        tx, ty = to_px(target_est[:2])
        draw.ellipse([tx - 7, ty - 7, tx + 7, ty + 7], outline=(255, 45, 25), width=3)
        draw.line([tx - 6, ty - 6, tx + 6, ty + 6], fill=(255, 45, 25), width=2)
        draw.line([tx - 6, ty + 6, tx + 6, ty - 6], fill=(255, 45, 25), width=2)

    # Estimated drone pose arrow
    px, py = to_px(pos_est[:2])
    hx_dir = px + 11.0 * math.cos(yaw_est)
    hy_dir = py - 11.0 * math.sin(yaw_est)
    draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(245, 145, 25), outline=(20, 20, 20))
    draw.line([px, py, hx_dir, hy_dir], fill=(20, 20, 20), width=2)
    return img


def compose_dashboard_frame(
    arena_img: Image.Image,
    rgb: np.ndarray,
    depth: np.ndarray,
    det_bbox: tuple[int, int, int, int] | None,
    det_conf: float,
    slam_img: Image.Image,
    hud_lines: list[str],
    degraded: bool,
) -> Image.Image:
    """Assemble 1280x720 dashboard frame: 3D view + telemetry (left), RGB-D + SLAM map (right)."""
    canvas = Image.new("RGB", (1280, 720), (18, 22, 28))
    draw = ImageDraw.Draw(canvas)

    # Left: 3D Arena view (760x560) + Telemetry Panel below (760x140)
    canvas.paste(arena_img, (10, 10))
    draw.rectangle([10, 576, 770, 710], fill=(26, 32, 42), outline=(65, 78, 96))
    y_text = 586
    for line in hud_lines:
        col = (255, 110, 90) if ("DEGRADED" in line and degraded) else (228, 236, 245)
        draw.text((22, y_text), line, fill=col)
        y_text += 22

    # Top-right: Onboard RGB + Depth side by side (245x185 each)
    rgb_img = Image.fromarray(rgb)
    if det_bbox is not None:
        d_rgb = ImageDraw.Draw(rgb_img)
        d_rgb.rectangle(list(det_bbox), outline=(255, 65, 30), width=2)
        d_rgb.text((det_bbox[0], max(0, det_bbox[1] - 12)), f"TARGET {det_conf:.0%}", fill=(255, 230, 80))
    rgb_resized = rgb_img.resize((245, 184), resample=Image.BILINEAR)
    depth_resized = _depth_to_heatmap(depth).resize((245, 184), resample=Image.BILINEAR)

    canvas.paste(rgb_resized, (780, 34))
    canvas.paste(depth_resized, (1028, 34))
    draw.text((782, 14), "ONBOARD RGB CAMERA (CV TARGET DETECTOR)", fill=(180, 210, 240))
    draw.text((1030, 14), "ONBOARD DEPTH SENSOR", fill=(180, 210, 240))

    # Bottom-right: SLAM Occupancy Grid (493x345)
    slam_resized = slam_img.resize((493, 345), resample=Image.NEAREST)
    canvas.paste(slam_resized, (780, 250))
    draw.text((782, 230), "LIVE GPS-DENIED SLAM MAP (ORANGE=EST, BLUE=GT, GREEN=A*)", fill=(180, 210, 240))
    draw.text((782, 608), "LEGEND: [Cyan] Frontiers  [Blue Dot] Moving Human  [Red X] SAR Target", fill=(155, 175, 198))
    draw.text((782, 632), "STATUS: GPS = OFF (IMU + OptFlow + Baro + 3D LiDAR + RGB-D)", fill=(130, 225, 165))
    if degraded:
        draw.rectangle([780, 658, 1273, 706], fill=(160, 35, 30))
        draw.text((800, 676), "ALERT: SENSOR DEGRADATION ACTIVE (LIDAR/FLOW LOST - IMU DEAD RECKONING)", fill=(255, 245, 245))
    return canvas


def save_metrics_chart(
    out_path: str,
    times: list[float],
    loc_errors: list[float],
    alt_errors: list[float],
    explored_pcts: list[float],
    battery_pcts: list[float],
    degrad_window: tuple[float, float] | None,
):
    """Draw a clean 2x2 quantitative evaluation chart PNG using Pillow (zero extra dependencies)."""
    W, H = 1200, 760
    img = Image.new("RGB", (W, H), (248, 250, 252))
    draw = ImageDraw.Draw(img)
    draw.text((30, 18), "Autonomous SAR Drone Simulation - Quantitative Evaluation Telemetry", fill=(20, 30, 45))

    panels = [
        (50, 60, 540, 300, "GPS-Denied Localization Error (m)", loc_errors, (220, 65, 45), True),
        (630, 60, 540, 300, "Altitude Tracking Error |z - z_ref| (m)", alt_errors, (35, 120, 210), False),
        (50, 415, 540, 300, "Environment Explored (%)", explored_pcts, (30, 165, 95), False),
        (630, 415, 540, 300, "Battery Remaining (%)", battery_pcts, (180, 110, 25), False),
    ]
    t_max = max(times[-1], 1.0) if times else 1.0

    for px, py, pw, ph, title, vals, color, shade_deg in panels:
        draw.rectangle([px, py, px + pw, py + ph], fill=(255, 255, 255), outline=(180, 190, 205))
        draw.text((px + 10, py - 18), title, fill=(35, 45, 60))
        if not vals:
            continue
        vmin = 0.0 if min(vals) >= 0 else min(vals)
        vmax = max(max(vals) * 1.12, 0.1)
        if "Explored" in title or "Battery" in title:
            vmax = 105.0

        if shade_deg and degrad_window is not None:
            x1 = px + int((degrad_window[0] / t_max) * pw)
            x2 = px + int((degrad_window[1] / t_max) * pw)
            draw.rectangle([x1, py + 1, x2, py + ph - 1], fill=(255, 232, 230))
            draw.text((x1 + 4, py + 8), "Sensor Outage", fill=(185, 40, 35))

        # Horizontal grid lines
        for frac in (0.25, 0.5, 0.75, 1.0):
            gy = py + ph - int(frac * ph)
            draw.line([px, gy, px + pw, gy], fill=(235, 238, 242))
            val_lbl = vmin + frac * (vmax - vmin)
            draw.text((px - 42, gy - 6), f"{val_lbl:.2f}" if vmax < 5 else f"{val_lbl:.0f}", fill=(90, 100, 115))

        pts = []
        for t, v in zip(times, vals):
            x_c = px + (t / t_max) * pw
            y_c = py + ph - ((v - vmin) / max(vmax - vmin, 1e-6)) * ph
            pts.append((x_c, y_c))
        if len(pts) >= 2:
            draw.line(pts, fill=color, width=3)
        draw.text((px + pw - 95, py + ph + 6), f"t = {t_max:.1f}s", fill=(85, 95, 110))

    img.save(out_path)
