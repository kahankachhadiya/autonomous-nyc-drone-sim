# Autonomous Urban Drone Simulation (NYC Times Square)

Autonomous 3D quadrotor navigation through a real-world **Times Square / Theater District** (`64m × 64m`) environment built from **NYC Open Data**, using **only the final destination coordinate** (`FINAL_GOAL`), onboard **noisy RGB-D + 16-channel 3D LiDAR**, **live 3D A\* replanning**, and a **Geometric SE(3) Tracking Controller** rendered with **GPU OpenGL**.

## Final Simulation Video

- **Video**: [`city_drone_demo.mp4`](city_drone_demo.mp4) (`1280×720`, `15` fps, `31.7s` autonomous flight)
- **Panels shown**:
  - **Left (`960×720`)**: 3rd-person chase camera (`ER_BULLET_HARDWARE_OPENGL` with dynamic shadows)
  - **Top-Right**: Onboard forward RGB camera (`70°` FOV)
  - **Upper-Mid-Right**: Noisy Onboard Depth (`6.0 m` range, depth-dependent noise + `1.5%` dropout)
  - **Lower-Mid-Right**: 16-channel VLP-16 style 360° 3D LiDAR (`120 × 16 = 1,920` beams, `10.0 m` range)
  - **Bottom-Right**: Live 2D City SLAM occupancy slice + planned path & flight trail

## Key Features

- **Real-World NYC Open Data City (`build_osm_city.py`)**:
  - **Buildings (`5zhs-2jue`)**: `259` surveyed Midtown / Times Square building footprints with real `height_roof` elevations, multi-tier skyscraper setbacks & spires, and `construction_year`-matched architectural facades (brick, limestone, steel, glass).
  - **Streets (`inkn-q76z`)**: Unified asphalt road network, concrete sidewalks, dashed yellow lane markings, streetlights, trees, sky dome, and moving street vehicles.
- **PX4 3DR Iris+ CAD Drone (`drone_assets/`)**:
  - Real `iris.stl` / `iris_prop_cw.dae` / `iris_prop_ccw.dae` CAD meshes converted to `.obj` with 4 visibly spinning CW/CCW propellers, translucent rotor discs, top LiDAR puck, front RGB-D pod, and aviation navigation LEDs.
- **Single-Goal Autonomy & Urban Obstacle Course (`city_drone_demo.py`)**:
  - The drone receives **only** `FINAL_GOAL = [13.631, 26.700, 1.40]` (no intermediate waypoints) starting from `[-13.329, -22.782, 0.14]`.
  - Navigates around **7 staggered street-slalom construction barriers** and **3 low-clearance overhead skybridges**, plus `0.8–2.9 m/s` urban canyon wind gusts, using 3D A* with collision-checked Chaikin smoothing and a Lee et al. **Geometric SE(3) Controller**.
- **GPU OpenGL Rendering**:
  - Configured with `SHIM_MCCOMPAT=0x800000001` for Windows Optimus NVIDIA GPU selection (`ER_BULLET_HARDWARE_OPENGL`, `shadow=1`).

## Project Structure

- `city_drone_demo.py` — Main autonomous NYC Times Square simulation & HD MP4 renderer
- `build_osm_city.py` — Downloads NYC Open Data streets/buildings and exports UV-mapped `.obj` meshes & textures into `city_assets/`
- `autonomous_drone_demo.py` — Earlier confined obstacle-course prototype
- `city_assets/` — Generated NYC Times Square 3D meshes, procedural textures, sky dome, and `city_meta.json`
- `drone_assets/` — PX4 3DR Iris+ body & propeller CAD meshes (`.stl`, `.dae`, `.obj`)
- `city_drone_demo.mp4` — Final `1280×720` simulation video

## Setup & Usage (Windows + `uv`)

```powershell
# 1. Create virtual environment & install dependencies
uv venv .venv --python 3.12
uv pip install pybullet==3.2.7 numpy scipy transforms3d matplotlib gymnasium pillow imageio imageio-ffmpeg osmnx shapely trimesh pyproj

# 2. Clone & install gym-pybullet-drones (editable, no-deps)
git clone https://github.com/utiasDSL/gym-pybullet-drones.git
uv pip install --no-deps -e ./gym-pybullet-drones

# 3. (Optional) Regenerate NYC Open Data 3D city meshes
.\.venv\Scripts\python.exe -u build_osm_city.py

# 4. Run simulation & render city_drone_demo.mp4 (GPU OpenGL)
.\.venv\Scripts\python.exe -u city_drone_demo.py

# CPU TinyRenderer fallback (headless, no GUI window)
.\.venv\Scripts\python.exe -u city_drone_demo.py --no-gui
```
