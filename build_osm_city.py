"""Download real-world OpenStreetMap buildings & streets via osmnx and export textured 3D OBJ meshes + props for PyBullet."""

import json
import math
import urllib.request
from pathlib import Path

import numpy as np
import osmnx as ox
import pyproj
import shapely
import trimesh
from PIL import Image, ImageDraw
from shapely.geometry import MultiPolygon, Polygon, shape


# Times Square / Theater District (64m x 64m NYC Open Data urban canyon)
CENTER_LATLON = (40.7575, -73.9858)
RADIUS_M = 280.0
SCALE = 0.14  # ~64m x 64m PyBullet urban canyon


def generate_textures(out_dir: Path) -> None:
    """Generate procedural architectural, road, sidewalk, and sky dome textures."""
    rng = np.random.default_rng(42)

    def make_facade(name: str, base_rgb: tuple[int, int, int], win_rgb: tuple[int, int, int],
                    mullion_rgb: tuple[int, int, int], cols: int, rows: int, glass_mode: bool = False) -> None:
        w, h = 512, 512
        arr = np.zeros((h, w, 3), dtype=np.uint8)
        arr[:, :] = base_rgb
        noise = rng.integers(-10, 11, size=(h, w, 3))
        arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)
        draw = ImageDraw.Draw(img)

        cw, ch = w // cols, h // rows
        for r in range(rows):
            for c in range(cols):
                x0, y0 = c * cw, r * ch
                x1, y1 = x0 + cw, y0 + ch
                pad_x = 3 if glass_mode else max(6, cw // 5)
                pad_y = 4 if glass_mode else max(8, ch // 4)
                # Window recess / frame
                draw.rectangle([x0 + pad_x - 2, y0 + pad_y - 2, x1 - pad_x + 2, y1 - pad_y + 2], fill=mullion_rgb)
                # Subtle floor-to-floor brightness variation (lit offices)
                lit = rng.random() < 0.22
                wcol = (min(255, win_rgb[0] + 75), min(255, win_rgb[1] + 65), min(255, win_rgb[2] + 35)) if lit else win_rgb
                draw.rectangle([x0 + pad_x, y0 + pad_y, x1 - pad_x, y1 - pad_y], fill=wcol)
                # Window reflection highlight band
                draw.line([x0 + pad_x + 2, y0 + pad_y + 3, x1 - pad_x - 2, y0 + pad_y + 3],
                          fill=(min(255, wcol[0] + 40), min(255, wcol[1] + 45), min(255, wcol[2] + 55)), width=2)
            # Horizontal floor ledge
            draw.line([0, r * ch, w, r * ch], fill=mullion_rgb, width=2)
        img.save(out_dir / name)

    make_facade("tex_limestone.png", (196, 188, 172), (48, 66, 86), (138, 130, 118), cols=6, rows=6)
    make_facade("tex_brick.png", (156, 84, 66), (42, 54, 68), (210, 202, 190), cols=6, rows=6)
    make_facade("tex_glass.png", (72, 108, 142), (96, 146, 186), (42, 52, 64), cols=8, rows=8, glass_mode=True)
    make_facade("tex_steel.png", (74, 80, 90), (54, 72, 92), (45, 48, 55), cols=8, rows=6, glass_mode=True)

    # Asphalt road texture
    asph = np.full((256, 256, 3), 36, dtype=np.int16)
    asph += rng.integers(-8, 9, size=(256, 256, 3))
    Image.fromarray(np.clip(asph, 0, 255).astype(np.uint8)).save(out_dir / "tex_asphalt.png")

    # Sidewalk concrete paver texture
    sw = np.full((256, 256, 3), 152, dtype=np.int16)
    sw += rng.integers(-7, 8, size=(256, 256, 3))
    sw_img = Image.fromarray(np.clip(sw, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(sw_img)
    for k in range(0, 256, 32):
        d.line([k, 0, k, 256], fill=(122, 122, 122), width=2)
        d.line([0, k, 256, k], fill=(122, 122, 122), width=2)
    sw_img.save(out_dir / "tex_sidewalk.png")

    # Golden-hour / crisp Manhattan sky dome gradient
    sky_w, sky_h = 1024, 512
    sky = np.zeros((sky_h, sky_w, 3), dtype=np.uint8)
    for y in range(sky_h):
        t = y / (sky_h - 1)  # 0=top zenith, 1=horizon
        r = int(42 + 165 * (t ** 1.6))
        g = int(102 + 122 * (t ** 1.4))
        b = int(188 + 56 * (t ** 1.1))
        sky[y, :, :] = [min(255, r), min(255, g), min(255, b)]
    sky_img = Image.fromarray(sky)
    sd = ImageDraw.Draw(sky_img)
    for _ in range(38):
        cx = int(rng.integers(40, sky_w - 40))
        cy = int(rng.integers(140, 420))
        rx = int(rng.integers(45, 130))
        ry = int(rng.integers(10, 26))
        sd.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(238, 242, 248))
    sky_img.save(out_dir / "tex_sky.png")


def create_sky_dome(out_path: Path, radius: float = 65.0, rings: int = 16, segs: int = 32) -> None:
    """Create an inward-facing hemisphere sky dome with spherical UV mapping."""
    verts = []
    uvs = []
    faces = []
    for i in range(rings + 1):
        phi = (math.pi / 2.0) * (1.0 - i / rings)  # pi/2 (zenith) -> 0 (horizon)
        z = radius * math.sin(phi) - 1.0
        r_xy = radius * math.cos(phi)
        v = i / rings  # 0 at zenith, 1 at horizon
        for j in range(segs + 1):
            theta = 2.0 * math.pi * (j / segs)
            x = r_xy * math.cos(theta)
            y = r_xy * math.sin(theta)
            u = j / segs
            verts.append([x, y, z])
            uvs.append([u, 1.0 - v])
    stride = segs + 1
    for i in range(rings):
        for j in range(segs):
            a = i * stride + j
            b = a + 1
            c = (i + 1) * stride + j
            d = c + 1
            # Inward-facing winding
            faces.append([a, b, d])
            faces.append([a, d, c])
    mesh = trimesh.Trimesh(
        vertices=np.array(verts),
        faces=np.array(faces),
        visual=trimesh.visual.TextureVisuals(uv=np.array(uvs)),
        process=False,
    )
    mesh.export(out_path)


def extrude_poly_to_mesh(
    poly: Polygon, height: float, z_base: float = 0.0, uv_scale: float = 0.45
) -> trimesh.Trimesh:
    """Extrude a 2D Shapely Polygon to a watertight, UV-mapped, outward-facing 3D Trimesh."""
    poly = shapely.geometry.polygon.orient(poly, sign=1.0)
    coords = list(poly.exterior.coords)[:-1]
    n = len(coords)
    verts = []
    uvs = []
    faces = []

    # Side walls (split vertices per quad so horizontal UVs wrap cleanly without seam distortion)
    u_acc = 0.0
    for i in range(n):
        j = (i + 1) % n
        x0, y0 = coords[i]
        x1, y1 = coords[j]
        seg_len = math.hypot(x1 - x0, y1 - y0)
        u0 = u_acc * uv_scale
        u1 = (u_acc + seg_len) * uv_scale
        v0 = 0.0
        v1 = height * uv_scale
        u_acc += seg_len

        idx = len(verts)
        verts.extend([
            [x0, y0, z_base],
            [x1, y1, z_base],
            [x1, y1, z_base + height],
            [x0, y0, z_base + height],
        ])
        uvs.extend([[u0, v0], [u1, v0], [u1, v1], [u0, v1]])
        faces.append([idx, idx + 1, idx + 2])
        faces.append([idx, idx + 2, idx + 3])

    # Top and bottom caps via Shapely constrained Delaunay
    tris = shapely.constrained_delaunay_triangles(poly)
    for tri in tris.geoms:
        tc = list(tri.exterior.coords)[:-1]
        if len(tc) != 3:
            continue
        p0, p1, p2 = tc[0], tc[1], tc[2]
        cross_z = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
        if cross_z < 0:
            p1, p2 = p2, p1

        t_idx = len(verts)
        for px, py in (p0, p1, p2):
            verts.append([px, py, z_base + height])
            uvs.append([px * 0.25, py * 0.25])
        faces.append([t_idx, t_idx + 1, t_idx + 2])

        b_idx = len(verts)
        for px, py in (p0, p2, p1):
            verts.append([px, py, z_base])
            uvs.append([px * 0.25, py * 0.25])
        faces.append([b_idx, b_idx + 1, b_idx + 2])

    mesh = trimesh.Trimesh(
        vertices=np.array(verts),
        faces=np.array(faces),
        visual=trimesh.visual.TextureVisuals(uv=np.array(uvs)),
        process=False,
    )
    trimesh.repair.fix_normals(mesh)
    return mesh


def parse_height(row) -> float:
    for key in ("height", "building:levels"):
        val = row.get(key)
        if val is None or (isinstance(val, float) and math.isnan(val)):
            continue
        s = str(val).split(";")[0].strip().lower().replace("m", "").strip()
        try:
            num = float(s)
            return num * 3.5 if key == "building:levels" else num
        except ValueError:
            pass
    return 18.0


def build_city(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    generate_textures(out_dir)
    create_sky_dome(out_dir / "sky_dome.obj")
    print(f"Downloading NYC Open Data streets & 3D buildings around Times Square {CENTER_LATLON}...")

    bbox_where = "$where=within_box(the_geom,40.7545,-73.9898,40.7605,-73.9818)"
    streets_url = f"https://data.cityofnewyork.us/resource/inkn-q76z.geojson?{bbox_where}&$limit=700"
    nyc_url = f"https://data.cityofnewyork.us/resource/5zhs-2jue.geojson?{bbox_where}&$limit=800"

    def fetch_json(url: str) -> dict:
        import time
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                return json.loads(urllib.request.urlopen(req, timeout=30).read().decode("utf-8"))
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2.5)

    streets_gj = fetch_json(streets_url)
    nyc_geojson = fetch_json(nyc_url)

    transformer = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:32618", always_xy=True)
    cx, cy = transformer.transform(CENTER_LATLON[1], CENTER_LATLON[0])

    def to_local(x: float, y: float) -> tuple[float, float]:
        return (x - cx) * SCALE, (y - cy) * SCALE

    # 1. Build unified asphalt road surface, sidewalks, lane markings, and traffic polylines
    road_polys = []
    sidewalk_polys = []
    lane_polys = []
    road_polylines = []
    prop_positions = []
    node_pts: list[tuple[float, float]] = []

    for e_idx, feat in enumerate(streets_gj.get("features", [])):
        geom_raw = feat.get("geometry")
        props = feat.get("properties", {})
        if not geom_raw:
            continue
        geom = shape(geom_raw)
        lines = list(geom.geoms) if geom.geom_type == "MultiLineString" else ([geom] if geom.geom_type == "LineString" else [])
        for l_item in lines:
            coords = [to_local(*transformer.transform(lon, lat)) for lon, lat in l_item.coords]
            if len(coords) < 2:
                continue
            for pt in (coords[0], coords[-1]):
                if -29.0 <= pt[0] <= 29.0 and -29.0 <= pt[1] <= 29.0:
                    if not any(math.hypot(pt[0] - nx, pt[1] - ny) < 1.2 for nx, ny in node_pts):
                        node_pts.append((round(pt[0], 3), round(pt[1], 3)))

            line = shapely.LineString(coords)
            st_name = str(props.get("stname_label", "")).upper()
            width = 1.25 if ("AVE" in st_name or "BROADWAY" in st_name or "42" in st_name) else 0.85
            r_poly = line.buffer(width, cap_style="round", join_style="round")
            s_poly = line.buffer(width + 0.36, cap_style="round", join_style="round")
            if not r_poly.is_empty:
                road_polys.append(r_poly)
                sidewalk_polys.append(s_poly)

            total_len = line.length
            d_cur = 0.6
            while d_cur + 0.5 < total_len:
                p_a = line.interpolate(d_cur)
                p_b = line.interpolate(min(total_len, d_cur + 0.45))
                seg = shapely.LineString([p_a, p_b]).buffer(0.035, cap_style="flat")
                if not seg.is_empty:
                    lane_polys.append(seg)
                d_cur += 1.05

            clipped = [[round(px, 3), round(py, 3)] for px, py in coords if abs(px) <= 30.5 and abs(py) <= 30.5]
            if len(clipped) >= 2:
                road_polylines.append(clipped)

            if total_len > 3.0:
                for frac, kind in ((0.25, "lamp"), (0.50, "tree"), (0.75, "lamp")):
                    pt = line.interpolate(frac * total_len)
                    pt2 = line.interpolate(min(total_len, frac * total_len + 0.2))
                    dx, dy = pt2.x - pt.x, pt2.y - pt.y
                    norm = math.hypot(dx, dy)
                    if norm > 1e-4 and abs(pt.x) < 29.5 and abs(pt.y) < 29.5:
                        nx, ny = -dy / norm, dx / norm
                        side = 1.0 if (e_idx % 2 == 0) else -1.0
                        px = pt.x + side * (width + 0.22) * nx
                        py = pt.y + side * (width + 0.22) * ny
                        prop_positions.append({"kind": kind, "x": round(px, 3), "y": round(py, 3)})

    def export_union(polys_list: list, fname: str, height: float, z_base: float, uv_scale: float) -> None:
        if not polys_list:
            return
        merged = shapely.unary_union(polys_list)
        items = list(merged.geoms) if isinstance(merged, MultiPolygon) else ([merged] if isinstance(merged, Polygon) else [])
        meshes = []
        for it in items:
            if not it.is_empty and it.area > 0.02:
                try:
                    meshes.append(extrude_poly_to_mesh(it, height=height, z_base=z_base, uv_scale=uv_scale))
                except Exception:
                    pass
        if meshes:
            trimesh.util.concatenate(meshes).export(out_dir / fname)

    export_union(sidewalk_polys, "city_sidewalks.obj", height=0.014, z_base=0.002, uv_scale=0.6)
    export_union(road_polys, "city_roads.obj", height=0.020, z_base=0.012, uv_scale=0.4)
    export_union(lane_polys, "city_lanes.obj", height=0.005, z_base=0.033, uv_scale=1.0)
    print("Exported unified sidewalks, asphalt roads, and lane markings.")

    # 2. Build NYC Open Data 3D Buildings (surveyed height_roof + construction_year + setbacks)
    buckets: list[list[trimesh.Trimesh]] = [[], [], [], []]
    b_boxes = []
    for idx, feat in enumerate(nyc_geojson.get("features", [])):
        geom_raw = feat.get("geometry")
        props = feat.get("properties", {})
        if not geom_raw:
            continue
        geom = shape(geom_raw)
        try:
            h_ft = float(props.get("height_roof") or 60.0)
        except (TypeError, ValueError):
            h_ft = 60.0
        h_m = float(np.clip(h_ft * 0.3048 * SCALE, 2.2, 16.0))
        try:
            yr = int(props.get("construction_year") or 1960)
        except (TypeError, ValueError):
            yr = 1960
        bucket_idx = 1 if yr < 1935 else (0 if yr < 1965 else (3 if yr < 1995 else 2))

        polys = list(geom.geoms) if isinstance(geom, MultiPolygon) else ([geom] if isinstance(geom, Polygon) else [])
        for p_item in polys:
            if p_item.is_empty:
                continue
            ext_coords = []
            for lon, lat in p_item.exterior.coords:
                px, py = transformer.transform(lon, lat)
                ext_coords.append(to_local(px, py))
            local_poly = Polygon(ext_coords).simplify(0.05, preserve_topology=True)
            if not local_poly.is_valid:
                local_poly = local_poly.buffer(0)
            if local_poly.is_empty or local_poly.area < 0.12 or not isinstance(local_poly, Polygon):
                continue
            try:
                if h_m > 7.5:
                    base_h = h_m * 0.62
                    mesh = extrude_poly_to_mesh(local_poly, height=base_h, z_base=-0.04, uv_scale=0.45)
                    buckets[bucket_idx].append(mesh)
                    tier2 = local_poly.buffer(-0.22, join_style="mitre")
                    if not tier2.is_empty and isinstance(tier2, Polygon) and tier2.area > 0.10:
                        t2_h = h_m * 0.38
                        buckets[bucket_idx].append(
                            extrude_poly_to_mesh(tier2, height=t2_h, z_base=base_h - 0.05, uv_scale=0.45)
                        )
                        c_pt = tier2.representative_point()
                        spire = shapely.box(c_pt.x - 0.14, c_pt.y - 0.14, c_pt.x + 0.14, c_pt.y + 0.14)
                        if tier2.contains(spire):
                            buckets[3].append(
                                extrude_poly_to_mesh(spire, height=1.2, z_base=h_m - 0.08, uv_scale=0.6)
                            )
                else:
                    mesh = extrude_poly_to_mesh(local_poly, height=h_m, z_base=-0.04, uv_scale=0.45)
                    buckets[bucket_idx].append(mesh)
                    if h_m > 3.8:
                        c_pt = local_poly.representative_point()
                        pent = shapely.box(c_pt.x - 0.32, c_pt.y - 0.32, c_pt.x + 0.32, c_pt.y + 0.32)
                        if local_poly.contains(pent):
                            buckets[3].append(
                                extrude_poly_to_mesh(pent, height=0.50, z_base=h_m - 0.05, uv_scale=0.5)
                            )
                minx, miny, maxx, maxy = local_poly.bounds
                b_boxes.append([
                    round((minx + maxx) / 2, 3),
                    round((miny + maxy) / 2, 3),
                    round((maxx - minx) / 2, 3),
                    round((maxy - miny) / 2, 3),
                    round(h_m, 3),
                ])
            except Exception:
                pass

    for bi, b_list in enumerate(buckets):
        if b_list:
            combined = trimesh.util.concatenate(b_list)
            combined.export(out_dir / f"city_buildings_{bi}.obj")
    print(f"Exported {len(b_boxes)} NYC Open Data surveyed buildings across 4 architectural meshes.")

    clean_props = []
    for pr in prop_positions:
        inside = any(abs(pr["x"] - bx) < hx + 0.15 and abs(pr["y"] - by) < hy + 0.15 for bx, by, hx, hy, _ in b_boxes)
        if not inside:
            clean_props.append(pr)

    intersections = [[x, y] for x, y in node_pts]
    meta = {
        "center_latlon": CENTER_LATLON,
        "radius_m": RADIUS_M,
        "scale": SCALE,
        "num_buildings": len(b_boxes),
        "intersections": intersections,
        "road_polylines": road_polylines,
        "props": clean_props[:75],
    }
    (out_dir / "city_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved city_meta.json ({len(intersections)} intersections, {len(road_polylines)} traffic routes, {len(clean_props[:75])} street props).")


if __name__ == "__main__":
    build_city(Path(__file__).resolve().parent / "city_assets")
