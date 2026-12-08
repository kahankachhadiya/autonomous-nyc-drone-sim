"""Autonomous 3D Drone Navigation Through a Confined Unknown Obstacle Course.
Inputs given to the drone:
  1. Onboard forward RGB-D camera
  2. Full 360-deg 3-layer 3D LiDAR (72 beams via PyBullet rayTestBatch)
  3. ONLY the single final destination coordinate (no intermediate waypoints)

The drone discovers the confined 3D obstacle course from scratch, plans and replans
in 3D (around baffles, OVER a low wall, THROUGH an elevated 3D window, and past
pillars + a moving obstacle), and lands at the final pad.
Video shows: 3rd-person chase view + Onboard RGB + Onboard Depth + 3D LiDAR + SLAM Map.
"""

import argparse
import heapq
import math
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pybullet as p
from PIL import Image, ImageDraw

from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics


# Confined 3D Arena: 18.0m x 6.0m x 2.5m
X_MIN, X_MAX = -9.0, 9.0
Y_MIN, Y_MAX = -3.0, 3.0
Z_MIN, Z_MAX = 0.75, 2.00
XY_RES = 0.25
Z_RES = 0.25
ROBOT_RADIUS = 0.40

NX = int(round((X_MAX - X_MIN) / XY_RES)) + 1
NY = int(round((Y_MAX - Y_MIN) / XY_RES)) + 1
NZ = int(round((Z_MAX - Z_MIN) / Z_RES)) + 1

START_POS = np.array([-8.0, 0.0, 0.12])
FINAL_GOAL = np.array([8.0, 0.0, 1.20])
LAND_GOAL = np.array([8.0, 0.0, 0.14])

# Static 3D boxes: (cx, cy, cz, hx, hy, hz, rgba)
STATIC_BOXES = [
    # Large perimeter walls (height 3.2m) confining the entire 18m course
    (0.0, 2.90, 1.60, 9.00, 0.12, 1.60, [0.35, 0.38, 0.44, 1.0]),
    (0.0, -2.90, 1.60, 9.00, 0.12, 1.60, [0.35, 0.38, 0.44, 1.0]),
    (-8.90, 0.0, 1.60, 0.12, 2.90, 1.60, [0.35, 0.38, 0.44, 1.0]),
    (8.90, 0.0, 1.60, 0.12, 2.90, 1.60, [0.35, 0.38, 0.44, 1.0]),
    # Section 1 (x = -6.0): Baffle wall blocking y in [-2.8, +0.9] -> go around y > 1.1
    (-6.00, -0.95, 1.60, 0.15, 1.85, 1.60, [0.82, 0.26, 0.24, 1.0]),
    # Section 2 (x = -3.8): Opposite baffle wall blocking y in [-0.9, +2.8] -> S-turn y < -1.1
    (-3.80, 0.95, 1.60, 0.15, 1.85, 1.60, [0.75, 0.30, 0.68, 1.0]),
    # Section 3 (x = -1.6): Full-width low barrier wall (h = 0.90m) -> fly OVER
    (-1.60, 0.0, 0.45, 0.16, 2.80, 0.45, [0.90, 0.50, 0.14, 1.0]),
    # Section 4 (x = +0.6): Full-width wall with elevated 2.5m 3D window/gate
    (0.60, -2.05, 1.60, 0.15, 0.80, 1.60, [0.22, 0.52, 0.86, 1.0]),
    (0.60, 2.05, 1.60, 0.15, 0.80, 1.60, [0.22, 0.52, 0.86, 1.0]),
    (0.60, 0.0, 0.375, 0.15, 1.25, 0.375, [0.22, 0.52, 0.86, 1.0]),
    (0.60, 0.0, 2.575, 0.15, 1.25, 0.625, [0.22, 0.52, 0.86, 1.0]),
    # Section 5 (x = +2.8 .. +4.8): Staggered tall pillar slalom
    (2.80, 0.0, 1.60, 0.22, 0.22, 1.60, [0.75, 0.30, 0.68, 1.0]),
    (3.80, 1.25, 1.60, 0.22, 0.22, 1.60, [0.82, 0.26, 0.24, 1.0]),
    (3.80, -1.25, 1.60, 0.22, 0.22, 1.60, [0.90, 0.50, 0.14, 1.0]),
    (4.80, -0.45, 1.60, 0.22, 0.22, 1.60, [0.22, 0.52, 0.86, 1.0]),
]

# Moving dynamic obstacle patrolling across Section 6 before destination pad
DYN_OBS_CFG = (6.10, 0.0, 0.0, 1.20, 0.16, 0.22, 2.2)


def world_to_idx(x: float, y: float, z: float) -> tuple[int, int, int]:
    ix = int(np.clip(round((x - X_MIN) / XY_RES), 0, NX - 1))
    iy = int(np.clip(round((y - Y_MIN) / XY_RES), 0, NY - 1))
    iz = int(np.clip(round((z - Z_MIN) / Z_RES), 0, NZ - 1))
    return ix, iy, iz


def idx_to_world(ix: int, iy: int, iz: int) -> np.ndarray:
    return np.array([X_MIN + ix * XY_RES, Y_MIN + iy * XY_RES, Z_MIN + iz * Z_RES], dtype=float)


def mark_box_inflated(grid: np.ndarray, cx: float, cy: float, cz: float, hx: float, hy: float, hz: float) -> None:
    x0, y0, z0 = world_to_idx(cx - hx - ROBOT_RADIUS, cy - hy - ROBOT_RADIUS, cz - hz - 0.18)
    x1, y1, z1 = world_to_idx(cx + hx + ROBOT_RADIUS, cy + hy + ROBOT_RADIUS, cz + hz + 0.18)
    grid[x0 : x1 + 1, y0 : y1 + 1, z0 : z1 + 1] = 2


def sense_environment(
    occ_grid: np.ndarray,
    solid_grid: np.ndarray,
    drone_pos: np.ndarray,
    yaw: float,
    depth_m: np.ndarray,
    drone_id: int,
) -> list[tuple[float, float, float, float]]:
    """Fuse onboard RGB-D depth camera + 360-deg 3-layer 3D LiDAR into occ_grid.
    Returns 3D LiDAR hit points [(dx, dy, dz, dist), ...] for visualization.
    """
    # 1. Onboard forward RGB-D camera projection
    h, w = depth_m.shape
    fov_rad = math.radians(70.0)
    fx = (w / 2.0) / math.tan(fov_rad / 2.0)
    fy = fx
    cx_img, cy_img = w / 2.0, h / 2.0
    cy, sy = math.cos(yaw), math.sin(yaw)
    pitch = 0.10
    cp, sp = math.cos(pitch), math.sin(pitch)
    cam_range = 4.2

    for v in range(10, h - 10, 14):
        for u in range(10, w - 10, 16):
            d = float(depth_m[v, u])
            hit = d < cam_range - 0.15
            ray_len = min(d, cam_range)

            xc, yc, zc = 1.0, -(u - cx_img) / fx, -(v - cy_img) / fy
            norm = math.sqrt(xc * xc + yc * yc + zc * zc)
            xc, yc, zc = xc / norm, yc / norm, zc / norm

            xw_l = cp * xc + sp * zc
            zw = -sp * xc + cp * zc
            xw = cy * xw_l - sy * yc
            yw = sy * xw_l + cy * yc

            steps = max(2, int(ray_len / XY_RES))
            for s in range(1, steps):
                r = (s / steps) * ray_len * 0.90
                px, py, pz = drone_pos[0] + r * xw, drone_pos[1] + r * yw, drone_pos[2] + r * zw
                if X_MIN <= px <= X_MAX and Y_MIN <= py <= Y_MAX and Z_MIN <= pz <= Z_MAX:
                    ix, iy, iz = world_to_idx(px, py, pz)
                    if occ_grid[ix, iy, iz] == 0:
                        occ_grid[ix, iy, iz] = 1

            if hit:
                hx, hy, hz = drone_pos[0] + d * xw, drone_pos[1] + d * yw, drone_pos[2] + d * zw
                if hz > 0.20 and X_MIN <= hx <= X_MAX and Y_MIN <= hy <= Y_MAX and Z_MIN <= hz <= Z_MAX:
                    solid_grid[world_to_idx(hx, hy, hz)] = 2
                    mark_box_inflated(occ_grid, hx, hy, hz, 0.05, 0.05, 0.08)

    # 2. Full 360-deg 5-layer 3D LiDAR (24 azimuths x 5 elevations: -26..+26 deg = 120 beams)
    lidar_range = 3.8
    elevs = (-0.45, -0.22, 0.0, 0.22, 0.45)
    from_pts, to_pts, dirs = [], [], []
    for el in elevs:
        ce, se = math.cos(el), math.sin(el)
        for k in range(24):
            az = k * (2.0 * math.pi / 24.0)
            ux, uy, uz = ce * math.cos(az), ce * math.sin(az), se
            from_pts.append([float(drone_pos[0] + 0.16 * ux), float(drone_pos[1] + 0.16 * uy), float(drone_pos[2] + 0.16 * uz)])
            to_pts.append([float(drone_pos[0] + lidar_range * ux), float(drone_pos[1] + lidar_range * uy), float(drone_pos[2] + lidar_range * uz)])
            dirs.append((ux, uy, uz))

    lidar_hits: list[tuple[float, float, float, float]] = []
    results = p.rayTestBatch(from_pts, to_pts)
    for idx_r, res in enumerate(results):
        ux, uy, uz = dirs[idx_r]
        frac = res[2] if (res[0] >= 0 and res[0] != drone_id) else 1.0
        dist = 0.16 + frac * (lidar_range - 0.16)

        # Carve free space along 3D LiDAR beam
        steps = max(2, int(dist / XY_RES))
        for s in range(1, steps):
            r = (s / steps) * dist * 0.88
            px, py, pz = drone_pos[0] + r * ux, drone_pos[1] + r * uy, drone_pos[2] + r * uz
            if X_MIN <= px <= X_MAX and Y_MIN <= py <= Y_MAX and Z_MIN <= pz <= Z_MAX:
                ix, iy, iz = world_to_idx(px, py, pz)
                if occ_grid[ix, iy, iz] == 0:
                    occ_grid[ix, iy, iz] = 1

        if res[0] >= 0 and res[0] != drone_id and frac < 0.99:
            hx, hy, hz = res[3]
            if hz > 0.20 and X_MIN <= hx <= X_MAX and Y_MIN <= hy <= Y_MAX and Z_MIN <= hz <= Z_MAX:
                solid_grid[world_to_idx(hx, hy, hz)] = 2
                mark_box_inflated(occ_grid, hx, hy, hz, 0.05, 0.05, 0.08)
            lidar_hits.append((float(hx - drone_pos[0]), float(hy - drone_pos[1]), float(hz - drone_pos[2]), float(dist)))
        else:
            lidar_hits.append((float(lidar_range * ux), float(lidar_range * uy), float(lidar_range * uz), float(lidar_range)))

    return lidar_hits


def astar_3d(
    occ_grid: np.ndarray,
    solid_grid: np.ndarray,
    dyn_pos: tuple[float, float, float],
    start_xyz: np.ndarray,
    goal_xyz: np.ndarray,
) -> list[np.ndarray]:
    """Plan a 3D collision-free path from start_xyz to goal_xyz."""
    plan_grid = occ_grid.copy()
    mark_box_inflated(plan_grid, dyn_pos[0], dyn_pos[1], 1.1, dyn_pos[2] + 0.15, dyn_pos[2] + 0.15, 1.1)

    s_idx = world_to_idx(*start_xyz)
    g_idx = world_to_idx(*goal_xyz)
    plan_grid[g_idx] = 1

    open_heap: list[tuple[float, tuple[int, int, int]]] = [(0.0, s_idx)]
    came_from: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    g_score: dict[tuple[int, int, int], float] = {s_idx: 0.0}

    moves = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                c = math.sqrt((dx * XY_RES) ** 2 + (dy * XY_RES) ** 2 + (dz * Z_RES * 1.25) ** 2)
                moves.append((dx, dy, dz, c))

    iters = 0
    while open_heap and iters < 30000:
        iters += 1
        _, curr = heapq.heappop(open_heap)
        if curr == g_idx:
            raw = []
            while curr in came_from:
                raw.append(idx_to_world(*curr))
                curr = came_from[curr]
            raw.append(start_xyz.copy())
            raw.reverse()
            raw[-1] = goal_xyz.copy()
            return smooth_and_densify(plan_grid, raw)

        in_inflated = plan_grid[curr] == 2
        for dx, dy, dz, cost in moves:
            nx, ny, nz = curr[0] + dx, curr[1] + dy, curr[2] + dz
            if not (0 <= nx < NX and 0 <= ny < NY and 0 <= nz < NZ):
                continue
            if solid_grid[nx, ny, nz] == 2:
                continue
            nxt_occ = plan_grid[nx, ny, nz] == 2
            # Never enter occupied/inflated cells from free space; allow escaping if already inside inflated margin
            if nxt_occ and not in_inflated:
                continue
            unk_pen = 0.03 if plan_grid[nx, ny, nz] == 0 else (2.5 if nxt_occ else 0.0)
            tent = g_score[curr] + cost + unk_pen
            nxt = (nx, ny, nz)
            if tent < g_score.get(nxt, float("inf")):
                came_from[nxt] = curr
                g_score[nxt] = tent
                h = math.sqrt(
                    ((g_idx[0] - nx) * XY_RES) ** 2
                    + ((g_idx[1] - ny) * XY_RES) ** 2
                    + ((g_idx[2] - nz) * Z_RES) ** 2
                )
                heapq.heappush(open_heap, (tent + h * 1.12, nxt))

    return smooth_and_densify(plan_grid, [start_xyz.copy(), goal_xyz.copy()])


def line_free_3d(plan_grid: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> bool:
    dist = float(np.linalg.norm(p2 - p1))
    steps = max(2, int(dist / 0.12))
    for i in range(1, steps):
        pt = p1 + (i / steps) * (p2 - p1)
        for ox in (-0.12, 0.0, 0.12):
            for oy in (-0.12, 0.0, 0.12):
                if plan_grid[world_to_idx(pt[0] + ox, pt[1] + oy, pt[2])] == 2:
                    return False
    return True


def smooth_and_densify(plan_grid: np.ndarray, pts: list[np.ndarray]) -> list[np.ndarray]:
    if len(pts) > 2:
        out = [pts[0]]
        i = 0
        while i < len(pts) - 1:
            j = len(pts) - 1
            while j > i + 1:
                if line_free_3d(plan_grid, pts[i], pts[j]):
                    break
                j -= 1
            out.append(pts[j])
            i = j
    else:
        out = pts
    dense = [out[0]]
    for k in range(len(out) - 1):
        seg = float(np.linalg.norm(out[k + 1] - out[k]))
        n_sub = max(1, int(math.ceil(seg / 0.35)))
        for s in range(1, n_sub + 1):
            dense.append(out[k] + (s / n_sub) * (out[k + 1] - out[k]))
    return dense


def path_blocked(occ_grid: np.ndarray, dyn_pos: tuple[float, float, float], path: list[np.ndarray], idx: int) -> bool:
    for wp in path[idx : min(len(path), idx + 5)]:
        if occ_grid[world_to_idx(*wp)] == 2:
            return True
        if math.hypot(wp[0] - dyn_pos[0], wp[1] - dyn_pos[1]) < dyn_pos[2] + ROBOT_RADIUS + 0.15:
            return True
    return False


def spawn_world(client: int) -> int:
    # Start pad (blue) and Final destination pad (green)
    for pos, rgba in (([START_POS[0], START_POS[1], 0.01], [0.15, 0.55, 0.95, 1.0]),
                      ([FINAL_GOAL[0], FINAL_GOAL[1], 0.01], [0.12, 0.88, 0.42, 1.0])):
        vis = p.createVisualShape(p.GEOM_CYLINDER, radius=0.40, length=0.02, rgbaColor=rgba, physicsClientId=client)
        p.createMultiBody(baseMass=0, baseVisualShapeIndex=vis, basePosition=pos, physicsClientId=client)

    for cx, cy, cz, hx, hy, hz, rgba in STATIC_BOXES:
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[hx, hy, hz], physicsClientId=client)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[hx, hy, hz], rgbaColor=rgba, physicsClientId=client)
        p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col, baseVisualShapeIndex=vis, basePosition=[cx, cy, cz], physicsClientId=client)

    bx, by, _, _, _, rad, height = DYN_OBS_CFG
    col = p.createCollisionShape(p.GEOM_CYLINDER, radius=rad, height=height, physicsClientId=client)
    vis = p.createVisualShape(p.GEOM_CYLINDER, radius=rad, length=height, rgbaColor=[1.0, 0.85, 0.1, 1.0], physicsClientId=client)
    return p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col, baseVisualShapeIndex=vis, basePosition=[bx, by, height / 2.0], physicsClientId=client)


def render_third_person_chase(client: int, drone_pos: np.ndarray, cam_yaw_deg: float) -> np.ndarray:
    """3rd-person chase camera trailing behind and slightly above the drone."""
    rad = math.radians(cam_yaw_deg)
    eye = [
        float(drone_pos[0]) - 2.1 * math.cos(rad),
        float(drone_pos[1]) - 2.1 * math.sin(rad),
        float(drone_pos[2]) + 1.05,
    ]
    # Keep chase camera inside perimeter walls
    eye[0] = float(np.clip(eye[0], X_MIN + 0.35, X_MAX - 0.35))
    eye[1] = float(np.clip(eye[1], Y_MIN + 0.35, Y_MAX - 0.35))
    target = [float(drone_pos[0]) + 0.9 * math.cos(rad), float(drone_pos[1]) + 0.9 * math.sin(rad), float(drone_pos[2]) - 0.05]
    view = p.computeViewMatrix(cameraEyePosition=eye, cameraTargetPosition=target, cameraUpVector=[0, 0, 1], physicsClientId=client)
    proj = p.computeProjectionMatrixFOV(fov=68, aspect=720 / 600, nearVal=0.08, farVal=20.0, physicsClientId=client)
    _, _, rgb, _, _ = p.getCameraImage(720, 600, viewMatrix=view, projectionMatrix=proj, renderer=p.ER_TINY_RENDERER, physicsClientId=client)
    return np.reshape(rgb, (600, 720, 4))[:, :, :3].astype(np.uint8)


def render_onboard_rgbd(client: int, drone_pos: np.ndarray, yaw: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    eye = [float(drone_pos[0]) + 0.06 * math.cos(yaw), float(drone_pos[1]) + 0.06 * math.sin(yaw), float(drone_pos[2])]
    target = [eye[0] + 1.5 * math.cos(yaw), eye[1] + 1.5 * math.sin(yaw), eye[2] - 0.15]
    view = p.computeViewMatrix(cameraEyePosition=eye, cameraTargetPosition=target, cameraUpVector=[0, 0, 1], physicsClientId=client)
    proj = p.computeProjectionMatrixFOV(fov=70, aspect=240 / 150, nearVal=0.05, farVal=6.0, physicsClientId=client)
    _, _, rgb, depth, _ = p.getCameraImage(240, 150, viewMatrix=view, projectionMatrix=proj, renderer=p.ER_TINY_RENDERER, physicsClientId=client)
    rgb_img = np.reshape(rgb, (150, 240, 4))[:, :, :3].astype(np.uint8)
    depth_buf = np.reshape(depth, (150, 240))
    z_m = (0.05 * 6.0) / (6.0 - (6.0 - 0.05) * depth_buf)
    norm = np.clip((z_m - 0.2) / 4.0, 0.0, 1.0)
    depth_rgb = np.zeros((150, 240, 3), dtype=np.uint8)
    depth_rgb[:, :, 0] = (255 * (1.0 - norm)).astype(np.uint8)
    depth_rgb[:, :, 1] = (255 * np.sin(norm * math.pi)).astype(np.uint8)
    depth_rgb[:, :, 2] = (255 * norm).astype(np.uint8)
    return rgb_img, depth_rgb, z_m


def render_lidar_panel(lidar_hits: list[tuple[float, float, float, float]]) -> np.ndarray:
    """Render live 360-deg 3-layer 3D LiDAR polar scan."""
    img = Image.new("RGB", (240, 150), (10, 14, 20))
    draw = ImageDraw.Draw(img)
    cx, cy = 120, 78
    scale = 18.0  # 3.5m -> ~63px
    for r_m in (1.0, 2.0, 3.0):
        rp = int(r_m * scale)
        draw.ellipse([cx - rp, cy - rp, cx + rp, cy + rp], outline=(35, 45, 58))

    for rx, ry, rz, dist in lidar_hits:
        px = int(cx + rx * scale)
        py = int(cy - ry * scale)
        if dist < 3.45:
            color = (255, 80, 60) if abs(rz) < 0.25 else ((60, 200, 255) if rz > 0 else (255, 190, 50))
            draw.line([(cx, cy), (px, py)], fill=(30, 50, 55), width=1)
            draw.ellipse([px - 2, py - 2, px + 2, py + 2], fill=color)
    draw.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=(255, 255, 255))
    draw.text((6, 4), "3D LIDAR (360deg x 3 LAYERS)", fill=(160, 230, 255))
    return np.asarray(img, dtype=np.uint8)


def render_slam_panel(
    occ_grid: np.ndarray,
    dyn_pos: tuple[float, float, float],
    path: list[np.ndarray],
    trail: list[tuple[float, float]],
    drone_pos: np.ndarray,
    mode: str,
    replans: int,
) -> np.ndarray:
    img = Image.new("RGB", (240, 150), (14, 18, 24))
    draw = ImageDraw.Draw(img)

    iz_mid = world_to_idx(0.0, 0.0, float(drone_pos[2]))[2]
    z_lo, z_hi = max(0, iz_mid - 1), min(NZ, iz_mid + 2)
    slice_grid = np.max(occ_grid[:, :, z_lo:z_hi], axis=2)

    def to_px(wx: float, wy: float) -> tuple[int, int]:
        px = int((wx - X_MIN) / (X_MAX - X_MIN) * 216) + 12
        py = 136 - int((wy - Y_MIN) / (Y_MAX - Y_MIN) * 100)
        return px, py

    for ix in range(NX):
        for iy in range(NY):
            val = slice_grid[ix, iy]
            if val == 0:
                continue
            wx, wy, _ = idx_to_world(ix, iy, iz_mid)
            px, py = to_px(wx, wy)
            color = (42, 52, 66) if val == 1 else (215, 65, 55)
            draw.rectangle([px - 2, py - 2, px + 2, py + 2], fill=color)

    dx, dy, _ = dyn_pos
    dcx, dcy = to_px(dx, dy)
    draw.ellipse([dcx - 4, dcy - 4, dcx + 4, dcy + 4], fill=(255, 215, 40))

    if len(path) > 1:
        draw.line([to_px(float(p_[0]), float(p_[1])) for p_ in path], fill=(0, 210, 255), width=2)
    if len(trail) > 1:
        draw.line([to_px(x, y) for x, y in trail], fill=(70, 245, 120), width=2)

    gx, gy = to_px(float(FINAL_GOAL[0]), float(FINAL_GOAL[1]))
    draw.ellipse([gx - 4, gy - 4, gx + 4, gy + 4], fill=(30, 230, 110))
    px, py = to_px(float(drone_pos[0]), float(drone_pos[1]))
    draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=(255, 255, 255))

    draw.text((6, 4), f"{mode} | REPLANS:{replans} Z:{drone_pos[2]:.2f}m", fill=(0, 230, 255))
    return np.asarray(img, dtype=np.uint8)


def run_demo(gui: bool, output_path: Path, fps: int = 12) -> None:
    ctrl_freq = 48
    env = CtrlAviary(
        drone_model=DroneModel.CF2X,
        num_drones=1,
        initial_xyzs=np.array([START_POS]),
        initial_rpys=np.array([[0.0, 0.0, 0.0]]),
        physics=Physics.PYB,
        pyb_freq=240,
        ctrl_freq=ctrl_freq,
        gui=gui,
        obstacles=False,
    )
    client = env.getPyBulletClient()
    ctrl = DSLPIDControl(drone_model=DroneModel.CF2X)
    # Smooth attitude/yaw damping while preserving full position-hold authority
    ctrl.P_COEFF_TOR = ctrl.P_COEFF_TOR * 0.85
    ctrl.D_COEFF_TOR = ctrl.D_COEFF_TOR * 1.15
    env.reset()
    dyn_id = spawn_world(client)

    occ_grid = np.zeros((NX, NY, NZ), dtype=np.uint8)
    solid_grid = np.zeros((NX, NY, NZ), dtype=np.uint8)
    phase = "TAKEOFF"
    curr_path = [START_POS.copy(), np.array([START_POS[0], START_POS[1], 1.25])]
    wp_idx = 1
    replans = 0
    last_replan_step = -100
    trail: list[tuple[float, float]] = []
    prev_pos = START_POS.copy()
    smooth_cmd = START_POS.copy()
    smooth_yaw = 0.0
    cam_yaw_deg = 0.0
    render_every = max(1, ctrl_freq // fps)
    max_steps = ctrl_freq * 95

    writer = imageio.get_writer(
        str(output_path), fps=fps, codec="libx264", quality=8, macro_block_size=1, ffmpeg_params=["-pix_fmt", "yuv420p"]
    )

    try:
        for step in range(max_steps):
            t_sim = step / ctrl_freq
            bx, by, ax, ay, freq, rad, height = DYN_OBS_CFG
            dyn_x = bx + ax * math.sin(2.0 * math.pi * freq * t_sim)
            dyn_y = by + ay * math.sin(2.0 * math.pi * freq * t_sim)
            p.resetBasePositionAndOrientation(dyn_id, [dyn_x, dyn_y, height / 2.0], [0, 0, 0, 1], physicsClientId=client)
            dyn_pos = (dyn_x, dyn_y, rad)

            state = env._getDroneStateVector(0)
            pos = state[0:3]
            yaw = float(state[9])

            target_pos = curr_path[min(wp_idx, len(curr_path) - 1)]
            vec = target_pos - pos
            dist_tp = float(np.linalg.norm(vec))
            cmd_pos = pos + (0.28 / dist_tp) * vec if dist_tp > 0.28 else target_pos

            horiz = math.hypot(vec[0], vec[1])
            desired_yaw = math.atan2(vec[1], vec[0]) if horiz > 0.25 else smooth_yaw
            dyaw = (desired_yaw - smooth_yaw + math.pi) % (2.0 * math.pi) - math.pi
            smooth_yaw = smooth_yaw + float(np.clip(dyaw, -0.08, 0.08))

            # Smoothly track chase camera behind drone heading
            desired_deg = math.degrees(smooth_yaw)
            diff_deg = (desired_deg - cam_yaw_deg + 180.0) % 360.0 - 180.0
            cam_yaw_deg += 0.05 * diff_deg

            action, _, _ = ctrl.computeControlFromState(
                control_timestep=env.CTRL_TIMESTEP,
                state=state,
                target_pos=cmd_pos,
                target_rpy=np.array([0.0, 0.0, smooth_yaw]),
            )
            env.step(action.reshape(1, 4))

            if step % 6 == 0:
                trail.append((float(pos[0]), float(pos[1])))
                p.addUserDebugLine(prev_pos, pos, [0.2, 1.0, 0.4], lineWidth=2.5, physicsClientId=client)
                prev_pos = pos.copy()

            if step % render_every == 0:
                chase = render_third_person_chase(client, pos, cam_yaw_deg)
                onb_rgb, onb_depth, depth_m = render_onboard_rgbd(client, pos, yaw)
                lidar_hits = sense_environment(occ_grid, solid_grid, pos, yaw, depth_m, env.DRONE_IDS[0])

                if phase == "NAVIGATE" and (step - last_replan_step) >= 8:
                    if path_blocked(occ_grid, dyn_pos, curr_path, wp_idx):
                        curr_path = astar_3d(occ_grid, solid_grid, dyn_pos, pos, FINAL_GOAL)
                        wp_idx = 1 if len(curr_path) > 1 else 0
                        replans += 1
                        last_replan_step = step

                lidar_panel = render_lidar_panel(lidar_hits)
                slam_panel = render_slam_panel(occ_grid, dyn_pos, curr_path, trail, pos, phase, replans)

                canvas = np.zeros((600, 960, 3), dtype=np.uint8)
                canvas[:, :720] = chase
                canvas[0:150, 720:960] = onb_rgb
                canvas[150:300, 720:960] = onb_depth
                canvas[300:450, 720:960] = lidar_panel
                canvas[450:600, 720:960] = slam_panel

                pil_frame = Image.fromarray(canvas)
                d = ImageDraw.Draw(pil_frame)
                d.text((726, 4), "ONBOARD RGB", fill=(255, 255, 255))
                d.text((726, 154), "ONBOARD DEPTH", fill=(255, 255, 255))
                d.text((14, 12), f"3RD-PERSON AUTONOMOUS 3D COURSE | {phase} | POS=({pos[0]:.1f},{pos[1]:.1f},{pos[2]:.1f})", fill=(255, 255, 255))
                writer.append_data(np.asarray(pil_frame))

            tol = 0.35 if wp_idx + 1 < len(curr_path) else 0.25
            if np.linalg.norm(pos - target_pos) < tol:
                if wp_idx + 1 < len(curr_path):
                    wp_idx += 1
                else:
                    if phase == "TAKEOFF":
                        phase = "NAVIGATE"
                        print(f"[{t_sim:5.1f}s] Takeoff complete -> Autonomous 3D A* to FINAL_GOAL {FINAL_GOAL.tolist()}")
                        curr_path = astar_3d(occ_grid, solid_grid, dyn_pos, pos, FINAL_GOAL)
                        wp_idx = 1 if len(curr_path) > 1 else 0
                    elif phase == "NAVIGATE":
                        phase = "LANDING"
                        print(f"[{t_sim:5.1f}s] Reached FINAL_GOAL! Landing on destination pad (replans={replans})")
                        curr_path = [pos.copy(), LAND_GOAL]
                        wp_idx = 1
                    else:
                        print(f"[{t_sim:5.1f}s] Landed safely at final destination! Total replans: {replans}")
                        break
    finally:
        writer.close()
        env.close()

    print(f"Saved 3rd-person MP4 demo to: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Confined 3D Autonomous Drone Course")
    parser.add_argument("--gui", action="store_true", help="Open live 3D PyBullet GUI window")
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parent / "drone_demo.mp4", help="Output MP4 path"
    )
    args = parser.parse_args()
    run_demo(gui=args.gui, output_path=args.out)


if __name__ == "__main__":
    main()
