"""Max-Realism Autonomous 3D Drone Flight Across OpenStreetMap Midtown Manhattan.

Features:
  1. Forces NVIDIA GeForce RTX 4060 GPU via SHIM_MCCOMPAT + ER_BULLET_HARDWARE_OPENGL + shadows
  2. Custom detailed quadrotor with 4 visibly spinning propellers, 360° LiDAR puck, RGB-D pod & nav LEDs
  3. Geometric SE(3) Tracking Controller (Lee et al.) + Chaikin B-spline smooth trajectory & velocity feedforward
  4. UV-textured Manhattan skyscrapers, sky dome, sidewalks, yellow lane markings, props & moving traffic
  5. Urban canyon wind gusts + noisy RGB-D depth + noisy 360-deg 5-layer 3D LiDAR (1280x720 HD MP4)
"""

import os

# Force Windows Optimus to select the high-performance NVIDIA RTX 4060 GPU for OpenGL
os.environ.setdefault("SHIM_MCCOMPAT", "0x800000001")

import argparse
import heapq
import json
import math
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pybullet as p
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics


# 64m x 64m Times Square / Theater District urban canyon
X_MIN, X_MAX = -32.0, 32.0
Y_MIN, Y_MAX = -32.0, 32.0
Z_MIN, Z_MAX = 0.80, 2.90
XY_RES = 0.45
Z_RES = 0.35
ROBOT_RADIUS = 0.36

NX = int(round((X_MAX - X_MIN) / XY_RES)) + 1
NY = int(round((Y_MAX - Y_MIN) / XY_RES)) + 1
NZ = int(round((Z_MAX - Z_MIN) / Z_RES)) + 1

# Real NYC Open Data endpoints across the 64m x 64m Times Square grid (ONLY FINAL_GOAL given!)
START_POS = np.array([-13.329, -22.782, 0.14])
FINAL_GOAL = np.array([13.631, 26.700, 1.40])
LAND_GOAL = np.array([13.631, 26.700, 0.16])

BUILDING_TEX = ["tex_limestone.png", "tex_brick.png", "tex_glass.png", "tex_steel.png"]


class GeometricSE3Control:
    """Nonlinear Geometric SE(3) Tracking Controller (Lee et al.) for CF2X quadrotor."""

    def __init__(self) -> None:
        self.mass = 0.027
        self.g = 9.8
        self.kf = 3.16e-10
        self.km = 7.94e-12
        self.arm_xy = 0.0397 / math.sqrt(2.0)
        self.kp = np.array([0.34, 0.34, 0.50])
        self.kv = np.array([0.16, 0.16, 0.22])
        self.kr = np.array([0.0085, 0.0085, 0.0040])
        self.kw = np.array([0.0016, 0.0016, 0.0009])
        self.int_err = np.zeros(3)

    def compute(
        self,
        dt: float,
        state: np.ndarray,
        p_ref: np.ndarray,
        v_ref: np.ndarray,
        a_ref: np.ndarray,
        yaw_ref: float,
    ) -> np.ndarray:
        pos = state[0:3]
        quat = state[3:7]  # xyzw
        vel = state[10:13]
        omega_world = state[13:16]

        R = Rotation.from_quat(quat).as_matrix()
        omega_body = R.T @ omega_world

        e_x = pos - p_ref
        e_v = vel - v_ref
        self.int_err = np.clip(self.int_err + e_x * dt, -0.35, 0.35)

        f_d = self.mass * (
            np.array([0.0, 0.0, self.g])
            + a_ref
            - (self.kp / self.mass) * e_x
            - (self.kv / self.mass) * e_v
            - np.array([0.04, 0.04, 0.12]) * self.int_err
        )
        f_d[2] = max(0.05, f_d[2])
        f_norm = float(np.linalg.norm(f_d))
        b3d = f_d / max(1e-6, f_norm)

        b1c = np.array([math.cos(yaw_ref), math.sin(yaw_ref), 0.0])
        b2d = np.cross(b3d, b1c)
        b2n = float(np.linalg.norm(b2d))
        if b2n < 1e-4:
            b2d = np.array([0.0, 1.0, 0.0])
        else:
            b2d /= b2n
        b1d = np.cross(b2d, b3d)
        Rd = np.column_stack((b1d, b2d, b3d))

        e_R_mat = 0.5 * (Rd.T @ R - R.T @ Rd)
        e_R = np.array([e_R_mat[2, 1], e_R_mat[0, 2], e_R_mat[1, 0]])
        tau = -self.kr * e_R - self.kw * omega_body

        thrust = float(np.dot(f_d, R[:, 2]))
        c_yaw = self.km / self.kf
        f_motors = (
            (thrust / 4.0)
            + (tau[0] / (4.0 * self.arm_xy)) * np.array([-1.0, -1.0, 1.0, 1.0])
            + (tau[1] / (4.0 * self.arm_xy)) * np.array([-1.0, 1.0, 1.0, -1.0])
            + (tau[2] / (4.0 * c_yaw)) * np.array([-1.0, 1.0, -1.0, 1.0])
        )
        return np.sqrt(np.clip(f_motors, 0.0, 0.15) / self.kf)


def world_to_idx(x: float, y: float, z: float) -> tuple[int, int, int]:
    ix = int(np.clip(round((x - X_MIN) / XY_RES), 0, NX - 1))
    iy = int(np.clip(round((y - Y_MIN) / XY_RES), 0, NY - 1))
    iz = int(np.clip(round((z - Z_MIN) / Z_RES), 0, NZ - 1))
    return ix, iy, iz


def idx_to_world(ix: int, iy: int, iz: int) -> np.ndarray:
    return np.array([X_MIN + ix * XY_RES, Y_MIN + iy * XY_RES, Z_MIN + iz * Z_RES], dtype=float)


def mark_free_ray(occ_grid: np.ndarray, p0: np.ndarray, p1: np.ndarray) -> None:
    dist = float(np.linalg.norm(p1 - p0))
    steps = max(2, int(dist / (XY_RES * 0.8)))
    for s in range(steps):
        pt = p0 + (s / steps) * (p1 - p0)
        if X_MIN <= pt[0] <= X_MAX and Y_MIN <= pt[1] <= Y_MAX and Z_MIN <= pt[2] <= Z_MAX:
            ix, iy, iz = world_to_idx(*pt)
            if occ_grid[ix, iy, iz] == 0:
                occ_grid[ix, iy, iz] = 1


def mark_obstacle_point(occ_grid: np.ndarray, solid_grid: np.ndarray, wx: float, wy: float, wz: float) -> None:
    if not (X_MIN <= wx <= X_MAX and Y_MIN <= wy <= Y_MAX and 0.45 <= wz <= Z_MAX + 0.35):
        return
    sx, sy, sz = world_to_idx(wx, wy, np.clip(wz, Z_MIN, Z_MAX))
    solid_grid[sx, sy, sz] = 2
    r_xy = int(math.ceil(ROBOT_RADIUS / XY_RES))
    r_z = int(math.ceil(0.24 / Z_RES))
    for dx in range(-r_xy, r_xy + 1):
        for dy in range(-r_xy, r_xy + 1):
            if math.hypot(dx * XY_RES, dy * XY_RES) > ROBOT_RADIUS + 0.04:
                continue
            for dz in range(-r_z, r_z + 1):
                nx, ny, nz = sx + dx, sy + dy, sz + dz
                if 0 <= nx < NX and 0 <= ny < NY and 0 <= nz < NZ:
                    occ_grid[nx, ny, nz] = 2


def sense_city(
    occ_grid: np.ndarray,
    solid_grid: np.ndarray,
    drone_pos: np.ndarray,
    yaw: float,
    depth_m: np.ndarray,
    ignore_ids: set[int],
    rng: np.random.Generator,
) -> list[tuple[float, float, float, float]]:
    """Fuse noisy onboard RGB-D + noisy 360-deg 5-layer 3D LiDAR into SLAM grids."""
    h, w = depth_m.shape
    fov_v = math.radians(70.0)
    fy = (h / 2.0) / math.tan(fov_v / 2.0)
    fx = fy
    cx, cy = w / 2.0, h / 2.0

    fwd = np.array([math.cos(yaw), math.sin(yaw), -0.08])
    fwd /= np.linalg.norm(fwd)
    right = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
    up = np.cross(right, fwd)
    eye = drone_pos + 0.08 * np.array([math.cos(yaw), math.sin(yaw), 0.0])

    for v in range(12, h - 18, 12):
        for u in range(10, w - 10, 14):
            z = float(depth_m[v, u])
            if 0.30 < z < 6.0:
                x_cam = ((u - cx) / fx) * z
                y_cam = ((cy - v) / fy) * z
                world_pt = eye + z * fwd + x_cam * right + y_cam * up
                if world_pt[2] > 0.45:
                    mark_free_ray(occ_grid, drone_pos, world_pt)
                    mark_obstacle_point(occ_grid, solid_grid, *world_pt)
            elif z >= 6.0:
                x_cam = ((u - cx) / fx) * 4.2
                y_cam = ((cy - v) / fy) * 4.2
                far_pt = eye + 4.2 * fwd + x_cam * right + y_cam * up
                mark_free_ray(occ_grid, drone_pos, far_pt)

    # 16-channel VLP-16 style 360-deg 3D LiDAR (120 azimuths x 16 elevations = 1,920 beams, 10m range)
    max_range = 10.0
    elevations_deg = np.linspace(-15.0, 15.0, 16)
    starts, ends, rays = [], [], []
    for k in range(120):
        rel_ang = (2.0 * math.pi * k) / 120.0
        ang = yaw + rel_ang
        ca, sa = math.cos(ang), math.sin(ang)
        for el_idx, el_deg in enumerate(elevations_deg):
            el = math.radians(float(el_deg))
            ce, se = math.cos(el), math.sin(el)
            dx, dy, dz = ce * ca, ce * sa, se
            starts.append(drone_pos.tolist())
            ends.append([
                float(drone_pos[0] + max_range * dx),
                float(drone_pos[1] + max_range * dy),
                float(drone_pos[2] + max_range * dz),
            ])
            rays.append((k, el_idx, rel_ang, el, dx, dy, dz))

    results = p.rayTestBatch(starts, ends)
    lidar_hits: list[tuple[float, float, float, float]] = []
    for (k, el_idx, rel_ang, el, dx, dy, dz), res in zip(rays, results):
        hit_uid = res[0]
        frac = float(res[2])
        if hit_uid in ignore_ids:
            hit_uid = -1
            frac = 1.0
        if hit_uid >= 0 and frac < 0.99 and rng.random() > 0.02:
            dist = max(0.25, frac * max_range + float(rng.normal(0.0, 0.025)))
            hx = float(drone_pos[0] + dist * dx)
            hy = float(drone_pos[1] + dist * dy)
            hz = float(drone_pos[2] + dist * dz)
            # Update occupancy grid on every 2nd azimuth/elevation to keep planner fast
            if k % 2 == 0 and el_idx % 2 == 0 and dist < 7.5:
                mark_free_ray(occ_grid, drone_pos, np.array([hx, hy, hz]))
                if hz > 0.45:
                    mark_obstacle_point(occ_grid, solid_grid, hx, hy, hz)
            if hz > 0.30:
                rx = dist * math.cos(el) * math.cos(rel_ang)
                ry = dist * math.cos(el) * math.sin(rel_ang)
                rz = dist * math.sin(el)
                lidar_hits.append((rx, ry, rz, dist))
        elif k % 3 == 0 and el_idx % 4 == 0:
            far_pt = drone_pos + 4.5 * np.array([dx, dy, dz])
            mark_free_ray(occ_grid, drone_pos, far_pt)

    return lidar_hits


def astar_3d(
    occ_grid: np.ndarray, solid_grid: np.ndarray, start_xyz: np.ndarray, goal_xyz: np.ndarray
) -> list[np.ndarray]:
    s_idx = world_to_idx(*start_xyz)
    g_idx = world_to_idx(*goal_xyz)
    occ_grid[g_idx] = 1

    open_heap: list[tuple[float, tuple[int, int, int]]] = [(0.0, s_idx)]
    came_from: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    g_score: dict[tuple[int, int, int], float] = {s_idx: 0.0}

    moves = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                c = math.sqrt((dx * XY_RES) ** 2 + (dy * XY_RES) ** 2 + (dz * Z_RES * 1.4) ** 2)
                moves.append((dx, dy, dz, c))

    iters = 0
    while open_heap and iters < 75000:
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
            return smooth_and_densify(occ_grid, raw)

        in_inflated = occ_grid[curr] == 2
        for dx, dy, dz, cost in moves:
            nx, ny, nz = curr[0] + dx, curr[1] + dy, curr[2] + dz
            if not (0 <= nx < NX and 0 <= ny < NY and 0 <= nz < NZ):
                continue
            if solid_grid[nx, ny, nz] == 2:
                continue
            nxt_occ = occ_grid[nx, ny, nz] == 2
            if nxt_occ and not in_inflated:
                continue
            unk_pen = 0.03 if occ_grid[nx, ny, nz] == 0 else (2.5 if nxt_occ else 0.0)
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
                heapq.heappush(open_heap, (tent + h * 1.15, nxt))

    return smooth_and_densify(occ_grid, [start_xyz.copy(), goal_xyz.copy()])


def line_free_3d(occ_grid: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> bool:
    dist = float(np.linalg.norm(p2 - p1))
    steps = max(2, int(dist / 0.18))
    for i in range(1, steps):
        pt = p1 + (i / steps) * (p2 - p1)
        for ox in (-0.28, 0.0, 0.28):
            for oy in (-0.28, 0.0, 0.28):
                if occ_grid[world_to_idx(pt[0] + ox, pt[1] + oy, pt[2])] == 2:
                    return False
    return True


def smooth_and_densify(occ_grid: np.ndarray, pts: list[np.ndarray]) -> list[np.ndarray]:
    """Shortcut A* path, then apply Chaikin B-spline corner smoothing & uniform arc resampling."""
    if len(pts) > 2:
        out = [pts[0]]
        i = 0
        while i < len(pts) - 1:
            j = len(pts) - 1
            while j > i + 1:
                if line_free_3d(occ_grid, pts[i], pts[j]):
                    break
                j -= 1
            out.append(pts[j])
            i = j
    else:
        out = pts

    # 1 tight Chaikin pass (0.15/0.85) to keep 90-deg street turns sharp and snappy
    curved = [p_pt.copy() for p_pt in out]
    if len(curved) >= 3:
        nxt = [curved[0]]
        for k in range(len(curved) - 1):
            p0, p1 = curved[k], curved[k + 1]
            c0 = 0.85 * p0 + 0.15 * p1
            c1 = 0.15 * p0 + 0.85 * p1
            if occ_grid[world_to_idx(*c0)] != 2 and occ_grid[world_to_idx(*c1)] != 2:
                nxt.extend([c0, c1])
            else:
                nxt.extend([p0, p1])
        nxt.append(curved[-1])
        curved = nxt

    # Uniform arc-length resampling (~0.18m spacing)
    dense = [curved[0]]
    for k in range(len(curved) - 1):
        seg = float(np.linalg.norm(curved[k + 1] - curved[k]))
        n_sub = max(1, int(math.ceil(seg / 0.18)))
        for s in range(1, n_sub + 1):
            dense.append(curved[k] + (s / n_sub) * (curved[k + 1] - curved[k]))
    return dense


def sample_trajectory_ref(
    path: list[np.ndarray], pos: np.ndarray, wp_idx: int, cruise_speed: float = 1.05
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Advance along smooth spline and return (new_idx, p_ref, v_ref, a_ref) via pure-pursuit."""
    n = len(path)
    best_i = wp_idx
    best_d = float(np.linalg.norm(path[min(wp_idx, n - 1)] - pos))
    for k in range(wp_idx, min(n, wp_idx + 12)):
        d = float(np.linalg.norm(path[k] - pos))
        if d < best_d:
            best_d = d
            best_i = k

    # Lookahead point ~0.42m ahead along spline
    look_i = best_i
    acc = 0.0
    while look_i + 1 < n and acc < 0.42:
        acc += float(np.linalg.norm(path[look_i + 1] - path[look_i]))
        look_i += 1
    p_ref = path[look_i]

    # Tangent velocity & curvature-aware speed modulation
    i_prev = max(0, look_i - 2)
    i_next = min(n - 1, look_i + 2)
    tan = path[i_next] - path[i_prev]
    tan_norm = float(np.linalg.norm(tan))
    if tan_norm > 1e-4 and look_i + 2 < n:
        dir_vec = tan / tan_norm
        # Slow down smoothly near goal or sharp bends
        dist_goal = float(np.linalg.norm(path[-1] - pos))
        speed = min(cruise_speed, max(0.35, dist_goal * 0.9))
        if best_i + 4 < n and best_i >= 2:
            v1 = path[best_i] - path[best_i - 2]
            v2 = path[best_i + 4] - path[best_i]
            n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
            if n1 > 1e-4 and n2 > 1e-4:
                cos_ang = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
                speed *= 0.55 + 0.45 * max(0.0, cos_ang)
        v_ref = speed * dir_vec
    else:
        v_ref = np.zeros(3)

    return best_i, p_ref, v_ref, np.zeros(3)


def path_blocked(
    occ_grid: np.ndarray, solid_grid: np.ndarray, pos: np.ndarray, path: list[np.ndarray], idx: int
) -> bool:
    in_inflated = occ_grid[world_to_idx(*pos)] == 2
    start_k = idx + 4 if in_inflated else idx
    for wp in path[start_k : min(len(path), idx + 16)]:
        c = world_to_idx(*wp)
        if solid_grid[c] == 2 or occ_grid[c] == 2:
            return True
    return False


def create_drone_visual_rig(client: int, drone_id: int) -> tuple[dict, set[int]]:
    """Load real PX4 3DR Iris+ CAD chassis & airfoil propellers from drone_assets/."""
    p.changeVisualShape(drone_id, -1, rgbaColor=[0.0, 0.0, 0.0, 0.0], physicsClientId=client)
    ids: set[int] = {drone_id}
    d_assets = Path(__file__).resolve().parent / "drone_assets"
    scale = 0.65

    body_vis = p.createVisualShape(
        p.GEOM_MESH, fileName=str(d_assets / "iris_body.obj"), meshScale=[scale, scale, scale],
        rgbaColor=[0.17, 0.19, 0.22, 1.0], specularColor=[0.45, 0.45, 0.50], physicsClientId=client
    )
    body_id = p.createMultiBody(baseMass=0, baseVisualShapeIndex=body_vis, basePosition=[0, 0, -10], physicsClientId=client)
    ids.add(body_id)

    def add_cyl(rad: float, length: float, rgba: list[float]) -> int:
        vis = p.createVisualShape(p.GEOM_CYLINDER, radius=rad, length=length, rgbaColor=rgba, physicsClientId=client)
        bid = p.createMultiBody(baseMass=0, baseVisualShapeIndex=vis, basePosition=[0, 0, -10], physicsClientId=client)
        ids.add(bid)
        return bid

    def add_box(half_ext: list[float], rgba: list[float]) -> int:
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half_ext, rgbaColor=rgba, physicsClientId=client)
        bid = p.createMultiBody(baseMass=0, baseVisualShapeIndex=vis, basePosition=[0, 0, -10], physicsClientId=client)
        ids.add(bid)
        return bid

    def add_sphere(rad: float, rgba: list[float]) -> int:
        vis = p.createVisualShape(p.GEOM_SPHERE, radius=rad, rgbaColor=rgba, physicsClientId=client)
        bid = p.createMultiBody(baseMass=0, baseVisualShapeIndex=vis, basePosition=[0, 0, -10], physicsClientId=client)
        ids.add(bid)
        return bid

    # Top VLP-16 style 3D LiDAR puck + front RGB-D camera pod
    lidar_id = add_cyl(0.028, 0.026, [0.14, 0.62, 0.96, 1.0])
    cam_id = add_box([0.018, 0.024, 0.013], [0.06, 0.07, 0.09, 1.0])

    # Exact PX4 Iris rotor shaft positions (scaled by 0.65) + real CAD propellers
    motor_specs = [
        (0.13 * scale, -0.22 * scale, 0.026 * scale, 1, "iris_prop_ccw.obj"),
        (-0.13 * scale, 0.20 * scale, 0.026 * scale, 1, "iris_prop_ccw.obj"),
        (0.13 * scale, 0.22 * scale, 0.026 * scale, -1, "iris_prop_cw.obj"),
        (-0.13 * scale, -0.20 * scale, 0.026 * scale, -1, "iris_prop_cw.obj"),
    ]
    motors = []
    for mx, my, mz, spin_dir, prop_obj in motor_specs:
        prop_vis = p.createVisualShape(
            p.GEOM_MESH, fileName=str(d_assets / prop_obj), meshScale=[scale, scale, scale],
            rgbaColor=[0.08, 0.09, 0.11, 1.0], specularColor=[0.35, 0.35, 0.40], physicsClientId=client
        )
        blade = p.createMultiBody(baseMass=0, baseVisualShapeIndex=prop_vis, basePosition=[0, 0, -10], physicsClientId=client)
        ids.add(blade)
        disc = add_cyl(0.13 * scale, 0.002, [0.72, 0.86, 0.98, 0.18])
        led_col = [0.15, 0.98, 0.35, 1.0] if mx > 0 else [0.98, 0.20, 0.18, 1.0]
        led = add_sphere(0.010, led_col)
        motors.append({"mx": mx, "my": my, "mz": mz, "dir": spin_dir, "blade": blade, "disc": disc, "led": led})

    rig = {"body": body_id, "lidar": lidar_id, "cam": cam_id, "motors": motors}
    return rig, ids


def update_drone_visual_rig(
    client: int, rig: dict, pos: np.ndarray, quat: np.ndarray, rotor_phase: float
) -> None:
    p_l = pos.tolist()
    q_l = quat.tolist()
    p.resetBasePositionAndOrientation(rig["body"], p_l, q_l, physicsClientId=client)

    def place(bid: int, lpos: list[float], lrpy: list[float] = [0.0, 0.0, 0.0]) -> None:
        lq = p.getQuaternionFromEuler(lrpy)
        wp, wq = p.multiplyTransforms(p_l, q_l, lpos, lq)
        p.resetBasePositionAndOrientation(bid, wp, wq, physicsClientId=client)

    place(rig["lidar"], [0.0, 0.0, 0.042])
    place(rig["cam"], [0.105, 0.0, -0.006])

    for m_item in rig["motors"]:
        mx, my, mz, sdir = m_item["mx"], m_item["my"], m_item["mz"], m_item["dir"]
        place(m_item["blade"], [mx, my, mz], [0.0, 0.0, sdir * rotor_phase])
        place(m_item["disc"], [mx, my, mz])
        place(m_item["led"], [mx * 1.08, my * 1.08, -0.008])


def spawn_osm_city(client: int, assets_dir: Path) -> list[dict]:
    """Spawn textured Manhattan buildings, roads, sidewalks, sky dome, props, and moving traffic."""
    p.changeVisualShape(0, -1, rgbaColor=[0.20, 0.22, 0.20, 1.0], physicsClientId=client)

    sky_obj = assets_dir / "sky_dome.obj"
    sky_tex = assets_dir / "tex_sky.png"
    if sky_obj.exists() and sky_tex.exists():
        vis = p.createVisualShape(
            p.GEOM_MESH, fileName=str(sky_obj), rgbaColor=[1.0, 1.0, 1.0, 1.0],
            specularColor=[0.0, 0.0, 0.0], physicsClientId=client
        )
        bid = p.createMultiBody(baseMass=0, baseVisualShapeIndex=vis, basePosition=[0, 0, 0], physicsClientId=client)
        p.changeVisualShape(bid, -1, textureUniqueId=p.loadTexture(str(sky_tex), physicsClientId=client), physicsClientId=client)

    for fname, tex_name, rgba in (
        ("city_sidewalks.obj", "tex_sidewalk.png", [1.0, 1.0, 1.0, 1.0]),
        ("city_roads.obj", "tex_asphalt.png", [1.0, 1.0, 1.0, 1.0]),
        ("city_lanes.obj", None, [0.95, 0.78, 0.18, 1.0]),
    ):
        fpath = assets_dir / fname
        if fpath.exists():
            vis = p.createVisualShape(p.GEOM_MESH, fileName=str(fpath), rgbaColor=rgba, physicsClientId=client)
            bid = p.createMultiBody(baseMass=0, baseVisualShapeIndex=vis, basePosition=[0, 0, 0], physicsClientId=client)
            if tex_name and (assets_dir / tex_name).exists():
                p.changeVisualShape(
                    bid, -1, textureUniqueId=p.loadTexture(str(assets_dir / tex_name), physicsClientId=client),
                    physicsClientId=client,
                )

    for bi, tex_name in enumerate(BUILDING_TEX):
        b_obj = assets_dir / f"city_buildings_{bi}.obj"
        if not b_obj.exists():
            continue
        col = p.createCollisionShape(
            p.GEOM_MESH, fileName=str(b_obj), flags=p.GEOM_FORCE_CONCAVE_TRIMESH, physicsClientId=client
        )
        vis = p.createVisualShape(
            p.GEOM_MESH, fileName=str(b_obj), rgbaColor=[1.0, 1.0, 1.0, 1.0],
            specularColor=[0.25, 0.25, 0.28], physicsClientId=client
        )
        bid = p.createMultiBody(
            baseMass=0, baseCollisionShapeIndex=col, baseVisualShapeIndex=vis, basePosition=[0, 0, 0], physicsClientId=client
        )
        tex_path = assets_dir / tex_name
        if tex_path.exists():
            p.changeVisualShape(bid, -1, textureUniqueId=p.loadTexture(str(tex_path), physicsClientId=client), physicsClientId=client)

    meta_path = assets_dir / "city_meta.json"
    vehicles: list[dict] = []
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for pr in meta.get("props", []):
            px, py = float(pr["x"]), float(pr["y"])
            if pr["kind"] == "lamp":
                pole_v = p.createVisualShape(p.GEOM_CYLINDER, radius=0.025, length=0.9, rgbaColor=[0.18, 0.20, 0.22, 1.0], physicsClientId=client)
                p.createMultiBody(baseMass=0, baseVisualShapeIndex=pole_v, basePosition=[px, py, 0.45], physicsClientId=client)
                bulb_v = p.createVisualShape(p.GEOM_SPHERE, radius=0.06, rgbaColor=[1.0, 0.92, 0.65, 1.0], physicsClientId=client)
                p.createMultiBody(baseMass=0, baseVisualShapeIndex=bulb_v, basePosition=[px, py, 0.92], physicsClientId=client)
            else:
                trunk_v = p.createVisualShape(p.GEOM_CYLINDER, radius=0.04, length=0.45, rgbaColor=[0.38, 0.24, 0.14, 1.0], physicsClientId=client)
                p.createMultiBody(baseMass=0, baseVisualShapeIndex=trunk_v, basePosition=[px, py, 0.22], physicsClientId=client)
                leaf_v = p.createVisualShape(p.GEOM_SPHERE, radius=0.26, rgbaColor=[0.18, 0.48, 0.22, 1.0], physicsClientId=client)
                p.createMultiBody(baseMass=0, baseVisualShapeIndex=leaf_v, basePosition=[px, py, 0.58], physicsClientId=client)

        routes = [r for r in meta.get("road_polylines", []) if len(r) >= 2]
        car_colors = [[0.96, 0.76, 0.08, 1.0], [0.92, 0.92, 0.94, 1.0], [0.16, 0.42, 0.78, 1.0], [0.85, 0.22, 0.18, 1.0]]
        for ci in range(len(routes)):
            if len(vehicles) >= 5:
                break
            route = routes[ci]
            p0, p1 = np.array(route[0]), np.array(route[-1])
            if np.linalg.norm(p1 - p0) < 2.5:
                continue
            if min(np.linalg.norm(p0 - START_POS[:2]), np.linalg.norm(p1 - START_POS[:2]),
                   np.linalg.norm(p0 - FINAL_GOAL[:2]), np.linalg.norm(p1 - FINAL_GOAL[:2])) < 2.2:
                continue
            yaw_car = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
            quat = p.getQuaternionFromEuler([0, 0, yaw_car])
            col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.30, 0.14, 0.11], physicsClientId=client)
            vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.30, 0.14, 0.11], rgbaColor=car_colors[len(vehicles) % len(car_colors)], physicsClientId=client)
            cid = p.createMultiBody(
                baseMass=0, baseCollisionShapeIndex=col, baseVisualShapeIndex=vis,
                basePosition=[float(p0[0]), float(p0[1]), 0.14], baseOrientation=quat, physicsClientId=client
            )
            vehicles.append({"id": cid, "p0": p0, "p1": p1, "yaw": yaw_car, "speed": 1.6 + 0.35 * len(vehicles)})

    for pos, rgba in (([START_POS[0], START_POS[1], 0.04], [0.15, 0.55, 0.98, 1.0]),
                      ([FINAL_GOAL[0], FINAL_GOAL[1], 0.04], [0.10, 0.90, 0.42, 1.0])):
        vis = p.createVisualShape(p.GEOM_CYLINDER, radius=0.45, length=0.02, rgbaColor=rgba, physicsClientId=client)
        p.createMultiBody(baseMass=0, baseVisualShapeIndex=vis, basePosition=pos, physicsClientId=client)

    # NYC Street Obstacle Course (staggered slalom barriers + overhead construction skybridges)
    roadblocks = [
        (-9.2, -14.0, 1.65, 0.42, 1.60, 0.45, 1.60, [0.94, 0.44, 0.10, 1.0]),
        (-5.2,  -9.0, 1.65, 0.42, 1.60, 0.45, 1.60, [0.94, 0.44, 0.10, 1.0]),
        (-2.8,  -3.2, 1.65, 0.42, 1.60, 0.45, 1.60, [0.94, 0.44, 0.10, 1.0]),
        ( 1.2,   2.8, 1.65, 0.42, 1.60, 0.40, 1.60, [0.94, 0.44, 0.10, 1.0]),
        ( 3.2,   8.2, 1.65, 0.42, 1.60, 0.40, 1.60, [0.94, 0.44, 0.10, 1.0]),
        ( 7.2,  14.2, 1.65, 0.42, 1.60, 0.35, 1.60, [0.94, 0.44, 0.10, 1.0]),
        (10.0,  20.5, 1.65, 0.42, 1.60, 0.35, 1.60, [0.94, 0.44, 0.10, 1.0]),
        # Overhead construction skybridges (low-clearance gantries)
        (-4.5,  -6.0, 2.20, 0.45, 0.55, 0.45, 2.45, [0.85, 0.68, 0.12, 1.0]),
        ( 2.2,   5.5, 2.20, 0.45, 0.55, 0.40, 2.45, [0.85, 0.68, 0.12, 1.0]),
        ( 8.6,  17.4, 2.20, 0.45, 0.55, 0.35, 2.45, [0.85, 0.68, 0.12, 1.0]),
    ]
    for rx, ry, hx, hy, hz, yaw_r, cz, rgba in roadblocks:
        q_r = p.getQuaternionFromEuler([0, 0, yaw_r])
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[hx, hy, hz], physicsClientId=client)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[hx, hy, hz], rgbaColor=rgba, physicsClientId=client)
        p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col, baseVisualShapeIndex=vis,
                          basePosition=[rx, ry, cz], baseOrientation=q_r, physicsClientId=client)

    return vehicles


def update_traffic(client: int, vehicles: list[dict], t_sim: float) -> None:
    for v in vehicles:
        seg = v["p1"] - v["p0"]
        length = float(np.linalg.norm(seg))
        if length < 0.5:
            continue
        cycle = (t_sim * v["speed"]) % (2.0 * length)
        frac = cycle / length if cycle <= length else (2.0 * length - cycle) / length
        pos = v["p0"] + frac * seg
        yaw = v["yaw"] if cycle <= length else v["yaw"] + math.pi
        quat = p.getQuaternionFromEuler([0, 0, yaw])
        p.resetBasePositionAndOrientation(v["id"], [float(pos[0]), float(pos[1]), 0.14], quat, physicsClientId=client)


def render_third_person_chase(
    client: int, drone_pos: np.ndarray, cam_yaw_deg: float, ignore_ids: set[int], renderer: int
) -> np.ndarray:
    rad = math.radians(cam_yaw_deg)
    start = np.array([float(drone_pos[0]), float(drone_pos[1]), float(drone_pos[2]) + 0.14])
    desired_eye = np.array([
        float(drone_pos[0]) - 1.05 * math.cos(rad),
        float(drone_pos[1]) - 1.05 * math.sin(rad),
        float(drone_pos[2]) + 0.44,
    ])
    hit = p.rayTest(start.tolist(), desired_eye.tolist(), physicsClientId=client)[0]
    if hit[0] >= 0 and hit[0] not in ignore_ids and hit[2] < 0.95:
        t = max(0.30, float(hit[2]) * 0.85)
        eye = (start + t * (desired_eye - start)).tolist()
    else:
        eye = desired_eye.tolist()
    target = [float(drone_pos[0]) + 0.40 * math.cos(rad), float(drone_pos[1]) + 0.40 * math.sin(rad), float(drone_pos[2]) - 0.02]
    view = p.computeViewMatrix(cameraEyePosition=eye, cameraTargetPosition=target, cameraUpVector=[0, 0, 1], physicsClientId=client)
    proj = p.computeProjectionMatrixFOV(fov=58, aspect=960 / 720, nearVal=0.12, farVal=85.0, physicsClientId=client)
    _, _, rgb, _, _ = p.getCameraImage(960, 720, viewMatrix=view, projectionMatrix=proj, shadow=1, renderer=renderer, physicsClientId=client)
    return np.reshape(rgb, (720, 960, 4))[:, :, :3].astype(np.uint8)


def render_onboard_rgbd(
    client: int, drone_pos: np.ndarray, yaw: float, renderer: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    eye = [float(drone_pos[0]) + 0.14 * math.cos(yaw), float(drone_pos[1]) + 0.14 * math.sin(yaw), float(drone_pos[2])]
    target = [eye[0] + 1.5 * math.cos(yaw), eye[1] + 1.5 * math.sin(yaw), eye[2] - 0.12]
    view = p.computeViewMatrix(cameraEyePosition=eye, cameraTargetPosition=target, cameraUpVector=[0, 0, 1], physicsClientId=client)
    proj = p.computeProjectionMatrixFOV(fov=70, aspect=320 / 180, nearVal=0.05, farVal=85.0, physicsClientId=client)
    _, _, rgb, depth, _ = p.getCameraImage(320, 180, viewMatrix=view, projectionMatrix=proj, shadow=1, renderer=renderer, physicsClientId=client)
    rgb_img = np.reshape(rgb, (180, 320, 4))[:, :, :3].astype(np.uint8)
    depth_buf = np.reshape(depth, (180, 320))
    z_m = (0.05 * 85.0) / (85.0 - (85.0 - 0.05) * depth_buf)
    z_noisy = z_m + rng.normal(0.0, 0.008 * np.clip(z_m, 0.0, 6.0) ** 2, size=z_m.shape)
    drop = rng.random(z_m.shape) < 0.015
    z_noisy[drop] = 0.0
    norm = np.clip((z_noisy - 0.3) / 6.0, 0.0, 1.0)
    depth_rgb = np.zeros((180, 320, 3), dtype=np.uint8)
    depth_rgb[:, :, 0] = (255 * (1.0 - norm)).astype(np.uint8)
    depth_rgb[:, :, 1] = (255 * np.sin(norm * math.pi)).astype(np.uint8)
    depth_rgb[:, :, 2] = (255 * norm).astype(np.uint8)
    depth_rgb[drop] = [10, 10, 14]
    return rgb_img, depth_rgb, np.clip(z_noisy, 0.0, 10.0)


def render_lidar_panel(lidar_hits: list[tuple[float, float, float, float]]) -> np.ndarray:
    img = Image.new("RGB", (320, 180), (10, 14, 20))
    draw = ImageDraw.Draw(img)
    cx, cy = 160, 94
    scale = 8.2  # 10m range -> 82px
    for r_m in (2.5, 5.0, 7.5, 10.0):
        rp = int(r_m * scale)
        draw.ellipse([cx - rp, cy - rp, cx + rp, cy + rp], outline=(28, 38, 50))

    for rx, ry, rz, dist in lidar_hits:
        px = int(cx - ry * scale)
        py = int(cy - rx * scale)
        if 4 <= px < 316 and 20 <= py < 176:
            col = (255, 65, 65) if dist < 1.6 else ((255, 185, 55) if rz > 0.1 else ((90, 210, 255) if rz > -0.2 else (70, 130, 210)))
            draw.point((px, py), fill=col)

    draw.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=(255, 255, 255))
    draw.text((8, 6), f"3D LIDAR VLP-16 (16ch | {len(lidar_hits)} pts)", fill=(200, 230, 255))
    return np.asarray(img)


def render_slam_panel(
    occ_grid: np.ndarray,
    curr_path: list[np.ndarray],
    trail: list[tuple[float, float]],
    drone_pos: np.ndarray,
    phase: str,
    replans: int,
) -> np.ndarray:
    img = Image.new("RGB", (320, 180), (14, 18, 24))
    draw = ImageDraw.Draw(img)
    pad_x, pad_y = 26, 22
    w_map, h_map = 268, 146

    def to_px(wx: float, wy: float) -> tuple[int, int]:
        u = (wx - X_MIN) / (X_MAX - X_MIN)
        v = 1.0 - (wy - Y_MIN) / (Y_MAX - Y_MIN)
        return int(pad_x + u * w_map), int(pad_y + v * h_map)

    iz = world_to_idx(drone_pos[0], drone_pos[1], drone_pos[2])[2]
    slc = occ_grid[:, :, iz]
    for ix in range(0, NX, 2):
        for iy in range(0, NY, 2):
            val = slc[ix, iy]
            if val == 0:
                continue
            wx, wy, _ = idx_to_world(ix, iy, iz)
            px, py = to_px(wx, wy)
            col = (220, 65, 65) if val == 2 else (42, 54, 68)
            draw.rectangle([px - 1, py - 1, px + 1, py + 1], fill=col)

    if len(curr_path) >= 2:
        pts = [to_px(p_pt[0], p_pt[1]) for p_pt in curr_path]
        draw.line(pts, fill=(45, 200, 255), width=2)
    if len(trail) >= 2:
        tpts = [to_px(tx, ty) for tx, ty in trail]
        draw.line(tpts, fill=(60, 255, 130), width=2)

    gx, gy = to_px(FINAL_GOAL[0], FINAL_GOAL[1])
    draw.ellipse([gx - 4, gy - 4, gx + 4, gy + 4], fill=(40, 240, 110))
    dx, dy = to_px(drone_pos[0], drone_pos[1])
    draw.ellipse([dx - 3, dy - 3, dx + 3, dy + 3], fill=(255, 255, 255))
    draw.text((8, 4), f"CITY SLAM | {phase} | RP:{replans}", fill=(90, 220, 255))
    return np.asarray(img)


def run_demo(gui: bool, output_path: Path, fps: int = 15) -> None:
    assets_dir = Path(__file__).resolve().parent / "city_assets"
    ctrl_freq = 48
    rng = np.random.default_rng(7)
    renderer = p.ER_BULLET_HARDWARE_OPENGL if gui else p.ER_TINY_RENDERER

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
    if gui:
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=client)
        p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1, physicsClientId=client)
        p.configureDebugVisualizer(p.COV_ENABLE_RGB_BUFFER_PREVIEW, 0, physicsClientId=client)
        p.configureDebugVisualizer(p.COV_ENABLE_DEPTH_BUFFER_PREVIEW, 0, physicsClientId=client)
        p.configureDebugVisualizer(p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW, 0, physicsClientId=client)

    ctrl = GeometricSE3Control()
    env.reset()
    vehicles = spawn_osm_city(client, assets_dir)
    rig, ignore_ids = create_drone_visual_rig(client, env.DRONE_IDS[0])

    occ_grid = np.zeros((NX, NY, NZ), dtype=np.uint8)
    solid_grid = np.zeros((NX, NY, NZ), dtype=np.uint8)
    phase = "TAKEOFF"
    curr_path = [START_POS.copy(), np.array([START_POS[0], START_POS[1], 1.40])]
    wp_idx = 1
    replans = 0
    last_replan_step = -100
    trail: list[tuple[float, float]] = []
    prev_pos = START_POS.copy()
    smooth_yaw = 0.0
    cam_yaw_deg = 0.0
    rotor_phase = 0.0
    render_every = max(1, ctrl_freq // fps)
    max_steps = ctrl_freq * 160

    writer = imageio.get_writer(
        str(output_path), fps=fps, codec="libx264", quality=9, macro_block_size=1, ffmpeg_params=["-pix_fmt", "yuv420p"]
    )

    try:
        for step in range(max_steps):
            t_sim = step / ctrl_freq
            update_traffic(client, vehicles, t_sim)

            state = env._getDroneStateVector(0)
            pos = state[0:3]
            quat = state[3:7]
            yaw = float(state[9])
            pos_est = pos + np.array([0.012 * math.sin(0.4 * t_sim), 0.012 * math.cos(0.35 * t_sim), 0.0])

            # Spin propellers visibly (~30 rad/frame at 48 Hz)
            rotor_phase += 0.78
            update_drone_visual_rig(client, rig, pos, quat, rotor_phase)

            # Urban canyon wind gusts & eddies (applied once airborne above 0.40m)
            if pos[2] > 0.40:
                wind_x = 0.0035 + 0.0030 * math.sin(0.7 * t_sim + 0.25 * pos[1])
                wind_y = -0.0025 + 0.0030 * math.cos(0.9 * t_sim + 0.20 * pos[0])
                wind_z = 0.0015 * math.sin(1.3 * t_sim)
                p.applyExternalForce(
                    env.DRONE_IDS[0], -1, [wind_x, wind_y, wind_z], pos.tolist(), p.WORLD_FRAME, physicsClientId=client
                )
            else:
                wind_x, wind_y = 0.0, 0.0
            wind_mps = math.hypot(wind_x, wind_y) * 450.0
            batt_pct = max(10.0, 100.0 - t_sim * 0.45)

            if phase == "NAVIGATE":
                wp_idx, p_ref, v_ref, a_ref = sample_trajectory_ref(curr_path, pos_est, wp_idx, cruise_speed=1.05)
            else:
                p_ref = curr_path[min(wp_idx, len(curr_path) - 1)]
                v_ref = np.array([0.0, 0.0, 0.45 if phase == "TAKEOFF" else -0.35])
                a_ref = np.zeros(3)

            vec = p_ref - pos_est
            horiz = math.hypot(vec[0], vec[1])
            desired_yaw = math.atan2(vec[1], vec[0]) if horiz > 0.25 else smooth_yaw
            dyaw = (desired_yaw - smooth_yaw + math.pi) % (2.0 * math.pi) - math.pi
            smooth_yaw = smooth_yaw + float(np.clip(dyaw, -0.12, 0.12))

            desired_deg = math.degrees(smooth_yaw)
            diff_deg = (desired_deg - cam_yaw_deg + 180.0) % 360.0 - 180.0
            cam_yaw_deg += 0.04 * diff_deg

            action = ctrl.compute(env.CTRL_TIMESTEP, state, p_ref, v_ref, a_ref, smooth_yaw)
            env.step(action.reshape(1, 4))

            if step % 6 == 0:
                trail.append((float(pos[0]), float(pos[1])))
                p.addUserDebugLine(prev_pos, pos, [0.2, 1.0, 0.4], lineWidth=2.5, physicsClientId=client)
                prev_pos = pos.copy()

            if step % render_every == 0:
                chase = render_third_person_chase(client, pos, cam_yaw_deg, ignore_ids, renderer)
                onb_rgb, onb_depth, depth_m = render_onboard_rgbd(client, pos, yaw, renderer, rng)
                lidar_hits = sense_city(occ_grid, solid_grid, pos_est, yaw, depth_m, ignore_ids, rng)

                if phase == "NAVIGATE" and (step - last_replan_step) >= 24:
                    if path_blocked(occ_grid, solid_grid, pos_est, curr_path, wp_idx):
                        curr_path = astar_3d(occ_grid, solid_grid, pos_est, FINAL_GOAL)
                        wp_idx = 1 if len(curr_path) > 1 else 0
                        replans += 1
                        last_replan_step = step

                if step % (ctrl_freq * 5) == 0 and step > 0:
                    print(f"[{t_sim:5.1f}s] {phase} pos=({pos[0]:.1f},{pos[1]:.1f},{pos[2]:.1f}) wind={wind_mps:.1f}m/s replans={replans}")

                lidar_panel = render_lidar_panel(lidar_hits)
                slam_panel = render_slam_panel(occ_grid, curr_path, trail, pos, phase, replans)

                canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
                canvas[:, :960] = chase
                canvas[0:180, 960:1280] = onb_rgb
                canvas[180:360, 960:1280] = onb_depth
                canvas[360:540, 960:1280] = lidar_panel
                canvas[540:720, 960:1280] = slam_panel

                pil_frame = Image.fromarray(canvas)
                d = ImageDraw.Draw(pil_frame)
                d.text((968, 6), "ONBOARD RGB", fill=(255, 255, 255))
                d.text((968, 186), "ONBOARD DEPTH (NOISY)", fill=(255, 255, 255))
                d.rectangle([8, 8, 760, 30], fill=(15, 20, 28))
                d.text(
                    (14, 13),
                    f"NYC TIMES SQUARE | SE(3) CTRL | {phase} | POS=({pos[0]:.1f},{pos[1]:.1f},{pos[2]:.1f}) | WIND={wind_mps:.1f}m/s | BATT={batt_pct:.0f}%",
                    fill=(255, 255, 255),
                )
                writer.append_data(np.asarray(pil_frame))

            # Phase transitions (ONLY FINAL_GOAL given)
            if phase == "TAKEOFF" and np.linalg.norm(pos - curr_path[-1]) < 0.25:
                phase = "NAVIGATE"
                print(f"[{t_sim:5.1f}s] Takeoff complete -> Autonomous SE(3) 3D A* to FINAL_GOAL {FINAL_GOAL.tolist()}")
                curr_path = astar_3d(occ_grid, solid_grid, pos_est, FINAL_GOAL)
                wp_idx = 1 if len(curr_path) > 1 else 0
            elif phase == "NAVIGATE" and np.linalg.norm(pos - FINAL_GOAL) < 0.45:
                phase = "LANDING"
                print(f"[{t_sim:5.1f}s] Reached final destination intersection! Landing (replans={replans})")
                curr_path = [pos.copy(), LAND_GOAL]
                wp_idx = 1
            elif phase == "LANDING" and np.linalg.norm(pos - LAND_GOAL) < 0.22:
                print(f"[{t_sim:5.1f}s] Landed safely at destination! Total replans: {replans}")
                break
    finally:
        writer.close()
        env.close()

    print(f"Saved Manhattan street MP4 demo to: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Max-Realism SE(3) Autonomous 3D Drone Flight in OSM Midtown Manhattan")
    parser.add_argument("--no-gui", action="store_true", help="Disable GPU OpenGL window and fall back to CPU TinyRenderer")
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parent / "city_drone_demo.mp4", help="Output MP4 path"
    )
    args = parser.parse_args()
    run_demo(gui=not args.no_gui, output_path=args.out)


if __name__ == "__main__":
    main()
