"""Inference camera, back-projection and preview rendering."""

import colorsys
import numpy as np
from numba import njit
from PIL import Image
import trimesh

FOV = np.array([60.0, 60.0])
CAMERA_POSITION = np.array([0.0, 0.0, 4.0])
CAMERA_LOOKAT = np.zeros(3)


@njit(cache=True)
def rasterize_preview(screen, depth, faces, colors, height, width):
    pixels = np.full((height, width, 3), 255, dtype=np.uint8)
    zbuffer = np.full((height, width), np.inf, dtype=np.float32)
    for face_id in range(len(faces)):
        a, b, c = faces[face_id]
        if depth[a] <= 1e-5 or depth[b] <= 1e-5 or depth[c] <= 1e-5:
            continue
        x0, y0 = screen[a, 0], screen[a, 1]
        x1, y1 = screen[b, 0], screen[b, 1]
        x2, y2 = screen[c, 0], screen[c, 1]
        area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if abs(area) < 1e-8:
            continue
        left = max(0, int(np.floor(min(x0, x1, x2))))
        right = min(width - 1, int(np.ceil(max(x0, x1, x2))))
        top = max(0, int(np.floor(min(y0, y1, y2))))
        bottom = min(height - 1, int(np.ceil(max(y0, y1, y2))))
        for y in range(top, bottom + 1):
            py = y + 0.5
            for x in range(left, right + 1):
                px = x + 0.5
                w0 = ((x1 - px) * (y2 - py) - (y1 - py) * (x2 - px)) / area
                w1 = ((x2 - px) * (y0 - py) - (y2 - py) * (x0 - px)) / area
                w2 = 1.0 - w0 - w1
                if w0 < -1e-6 or w1 < -1e-6 or w2 < -1e-6:
                    continue
                inv_depth = w0 / depth[a] + w1 / depth[b] + w2 / depth[c]
                z = 1.0 / inv_depth
                if z < zbuffer[y, x]:
                    zbuffer[y, x] = z
                    pixels[y, x, 0] = colors[face_id, 0]
                    pixels[y, x, 1] = colors[face_id, 1]
                    pixels[y, x, 2] = colors[face_id, 2]
    return pixels


def camera_transform(position, lookat):
    backward = np.asarray(position, dtype=np.float64) - np.asarray(lookat, dtype=np.float64)
    backward /= np.linalg.norm(backward)
    world_up = np.array([0., 1., 0.])
    if abs(np.dot(backward, world_up)) > 0.98:
        world_up = np.array([0., 0., 1.])
    right = np.cross(world_up, backward)
    right /= np.linalg.norm(right)
    up = np.cross(backward, right)
    transform = np.eye(4)
    transform[:3, :3] = np.stack((right, up, backward), axis=1)
    transform[:3, 3] = position
    return transform


def intrinsics(size, fov):
    return size / (2 * np.tan(np.deg2rad(float(fov[0])) / 2)), (size - 1) / 2


def pixel_rays(transform, fov, size):
    focal, principal = intrinsics(size, fov)
    y, x = np.mgrid[:size, :size]
    camera_directions = np.stack(((x - principal) / focal,
                                  -(y - principal) / focal,
                                  -np.ones((size, size))), axis=-1)
    camera_directions /= np.linalg.norm(camera_directions, axis=-1, keepdims=True)
    directions = camera_directions.reshape(-1, 3) @ transform[:3, :3].T
    origins = np.broadcast_to(transform[:3, 3], directions.shape)
    return np.concatenate((origins, directions), axis=1).astype(np.float32)


def back_project(depth, transform, fov):
    size = depth.shape[0]
    rays = pixel_rays(transform, fov, size)
    valid = np.isfinite(depth).reshape(-1)
    points = rays[:, :3] + depth.reshape(-1, 1) * rays[:, 3:]
    ids = np.full(size * size, -1, dtype=np.int32)
    ids[valid] = np.arange(valid.sum(), dtype=np.int32)
    faces = []
    for y in range(size - 1):
        for x in range(size - 1):
            a = y * size + x
            b, c, d = a + 1, a + size + 1, a + size
            quad = (a, b, c, d)
            present = [index for index in quad if valid[index]]
            if len(present) == 3:
                faces.append([ids[index] for index in present])
            elif len(present) == 4:
                if np.linalg.norm(points[a] - points[c]) <= np.linalg.norm(points[b] - points[d]):
                    triangles = ((a, b, c), (a, c, d))
                else:
                    triangles = ((a, b, d), (b, c, d))
                faces.extend([[ids[index] for index in triangle] for triangle in triangles])
    return trimesh.Trimesh(vertices=points[valid].astype(np.float32),
                           faces=np.asarray(faces, dtype=np.int32).reshape(-1, 3), process=False)


def render(mesh, transform, fov, size, path, random_colors=True):
    rng = np.random.default_rng()
    focal, principal = intrinsics(size, fov)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    camera_vertices = (vertices - transform[:3, 3]) @ transform[:3, :3]
    depth = (-camera_vertices[:, 2]).astype(np.float32)
    screen = np.column_stack((focal * camera_vertices[:, 0] / np.maximum(depth, 1e-5) + principal + 0.5,
                              -focal * camera_vertices[:, 1] / np.maximum(depth, 1e-5) + principal + 0.5)).astype(np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    tri = camera_vertices[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    light = rng.normal(size=3) if random_colors else np.array([0.35, 0.5, 0.8])
    light /= np.linalg.norm(light)
    brightness = 0.55 + 0.45 * np.abs(normals @ light)
    if not random_colors and mesh.visual.kind == "vertex":
        colors = np.asarray(mesh.visual.vertex_colors, dtype=np.float32)[faces, :3].mean(axis=1)
        colors = np.clip(colors, 0, 255).astype(np.uint8)
    elif random_colors:
        # Color coherent spatial regions rather than individual triangles.
        region_count = int(rng.integers(2, 9))
        anchors = vertices[rng.choice(len(vertices), size=region_count,
                                      replace=len(vertices) < region_count)]
        palette = []
        color_mode = rng.random()
        shared_hue = rng.random()
        for _ in range(region_count):
            if color_mode < 0.25:  # Fully gray objects are important for real gray JPGs.
                hue, saturation = 0.0, rng.uniform(0, 0.08)
            elif color_mode < 0.45:
                hue = (shared_hue + rng.uniform(-0.04, 0.04)) % 1.0
                saturation = rng.uniform(0.35, 0.9)
            else:
                hue = rng.random()
                saturation = rng.uniform(0.35, 0.95) if rng.random() < 0.75 else rng.uniform(0, 0.15)
            value = rng.uniform(0.45, 0.95)
            palette.append(colorsys.hsv_to_rgb(hue, saturation, value))
        palette = np.asarray(palette, dtype=np.float32) * 255
        region_ids = np.empty(len(faces), dtype=np.intp)
        for begin in range(0, len(faces), 50000):
            end = min(begin + 50000, len(faces))
            centers = vertices[faces[begin:end]].mean(axis=1)
            distances = ((centers[:, None, :] - anchors[None, :, :]) ** 2).sum(axis=2)
            region_ids[begin:end] = distances.argmin(axis=1)
        colors = np.clip(brightness[:, None] * palette[region_ids], 0, 255).astype(np.uint8)
    else:
        colors = np.clip(brightness[:, None] * np.array([115, 165, 220]),
                         0, 255).astype(np.uint8)
    pixels = rasterize_preview(screen, depth, faces, colors, size, size)
    background = int(rng.integers(240, 256)) if random_colors else 255
    pixels[np.all(pixels == 255, axis=2)] = background
    Image.fromarray(pixels).save(path, quality=95)
