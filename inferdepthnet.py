"""Infer depth and ray hits with a pretrained-v2 checkpoint, then export a mesh and JPG preview.

Usage: python3 inferdepthnet.py "test/angle90.jpg[obj|70]#test/dinosaur.png[obj;stl|nonbilateral]"
       python3 inferdepthnet.py "test/dinosaur.png[glb;stl;obj|30%]" --showmask
       python3 inferdepthnet.py "test/dinosaur.png[glb|nonwatertight]"
"""
import argparse
import hashlib
import json
import math
import time
import traceback
from collections import Counter
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from model import PretrainedDepthNet as SmallDepthNet

# =============================================================================
#  01 / INPUTS AND CHECKPOINTS
# =============================================================================
CHECKPOINT_FOLDER = Path(__file__).resolve().with_name("checkpoints_depth_fullres")
HF_MODEL_REPO = "Claude1997/Simple3D"
RESOLUTIONS = (256, 512, 1024)
MESH_TYPES = ("glb", "stl", "obj")
AREA_FILTER_TAU = 0.001
DEFAULT_CAMERA_RAY_DEPTH = 0.05
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

_BANNER_FONT = {
    "S": ("#####", "#....", "#....", "#####", "....#", "....#", "#####"),
    "I": ("#####", "..#..", "..#..", "..#..", "..#..", "..#..", "#####"),
    "M": ("#...#", "##.##", "#.#.#", "#...#", "#...#", "#...#", "#...#"),
    "P": ("####.", "#...#", "#...#", "####.", "#....", "#....", "#...."),
    "L": ("#....", "#....", "#....", "#....", "#....", "#....", "#####"),
    "E": ("#####", "#....", "#....", "####.", "#....", "#....", "#####"),
    "3": ("#####", "....#", "....#", ".####", "....#", "....#", "#####"),
    "D": ("####.", "#...#", "#...#", "#...#", "#...#", "#...#", "####."),
}


def print_banner():
    """Draw SIMPLE3D with a two-row, three-column extruded shadow."""
    word = "SIMPLE3D"
    front = ["  ".join(_BANNER_FONT[letter][row] for letter in word)
             for row in range(7)]
    width = max(map(len, front)) + 3
    canvas = [[" " for _ in range(width)] for _ in range(9)]
    for row, line in enumerate(front):
        for col, char in enumerate(line):
            if char == "#":
                canvas[row + 2][col + 3] = "/"
    for row, line in enumerate(front):
        for col, char in enumerate(line):
            if char == "#":
                canvas[row][col] = "#"
    print("\n".join("".join(row).rstrip() for row in canvas), flush=True)
    print(" " * 12 + "DEPTH  /  MESH  /  SIMPLE3D\n", flush=True)


def is_generated_image(path):
    name = path.name.lower()
    return name.endswith(".inferred.jpg") or name.endswith(".inferred.mask.png")


class InsufficientForegroundError(ValueError):
    """Expected empty or unusable foreground; skip this image."""


def parse_input_entry(value):
    raw = value.strip().strip('"')
    options = {"mesh_types": ("glb",), "reduce": 0.0, "bilateral": True,
               "watertight": True}
    if raw.endswith("]") and "[" in raw:
        raw, option_text = raw.rsplit("[", 1)
        seen = set()
        for part in (option_text[:-1].split("|") if option_text[:-1].strip() else ()):
            part = part.strip().lower()
            if part in ("bilateral", "nonbilateral"):
                category = "bilateral"
                options[category] = part == "bilateral"
            elif part in ("watertight", "nonwatertight"):
                category = "watertight"
                options[category] = part == "watertight"
            elif part in MESH_TYPES or ";" in part:
                category = "mesh_types"
                try:
                    options[category] = parse_mesh_types(part)
                except argparse.ArgumentTypeError as exc:
                    raise ValueError(f"invalid options in {value}: {exc}") from exc
            else:
                category = "reduce"
                try:
                    options[category] = parse_reduce(part)
                except argparse.ArgumentTypeError as exc:
                    raise ValueError(f"invalid options in {value}: {exc}") from exc
            if category in seen:
                raise ValueError(f"duplicate {category} option in {value}")
            seen.add(category)
    if not raw:
        raise ValueError("input path is empty")
    return Path(raw), options


def effective_config(path, options, *, checkpoint=None, resolution=-1,
                     usingbrnet=True, onnx=False, onnxcpu=False, showmask=False,
                     camera_ray_depth=DEFAULT_CAMERA_RAY_DEPTH):
    """Represent the file and effective settings, independent of option order."""
    config = {
        "file": str(path.resolve()).casefold(),
        "mesh_types": sorted(options["mesh_types"]),
        "reduce": options["reduce"],
        "bilateral": options["bilateral"],
        "watertight": options["watertight"],
        "checkpoint": checkpoint.stem if checkpoint is not None else None,
        "resolution": resolution,
        "usingbrnet": usingbrnet,
        "onnx": onnx,
        "onnxcpu": onnxcpu,
        "showmask": showmask,
    }
    if options["watertight"]:
        config["camera_ray_depth"] = camera_ray_depth
    return config


def filter_mesh_by_area(mesh, tau):
    """Discard components by summed triangle area, then clean the mesh."""
    import trimesh
    if not 0 <= tau < 1:
        raise ValueError("area_tau must be in [0, 1)")
    started = time.perf_counter()
    mesh.update_faces(mesh.nondegenerate_faces() & mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    components = list(trimesh.graph.connected_components(
        mesh.face_adjacency, nodes=np.arange(len(mesh.faces))))
    if not components:
        raise InsufficientForegroundError("no triangles remain after mesh cleanup")
    before = (len(components), len(mesh.vertices), len(mesh.faces))
    areas = np.asarray(mesh.area_faces)
    largest = max(areas[index].sum() for index in components)
    keep = np.zeros(len(mesh.faces), dtype=bool)
    kept = 0
    for index in components:
        if areas[index].sum() >= largest * tau:
            keep[index] = True
            kept += 1
    mesh.update_faces(keep)
    mesh.remove_unreferenced_vertices()
    after = (kept, len(mesh.vertices), len(mesh.faces))
    print(f"Area filter (tau={tau:g}): components/vertices/faces "
          f"{before} -> {after} | {time.perf_counter() - started:.2f}s", flush=True)
    return mesh


def split_bowtie_vertices(mesh):
    """Separate triangle fans that meet only at a point."""
    from collections import defaultdict
    import trimesh
    vertices = list(np.asarray(mesh.vertices, dtype=np.float64))
    colors = list(np.asarray(mesh.visual.vertex_colors))
    faces = np.asarray(mesh.faces, dtype=np.int64).copy()
    incident = defaultdict(list)
    for face_id, face in enumerate(faces):
        for vertex in face:
            incident[int(vertex)].append(face_id)
    split_count = 0
    for vertex, face_ids in incident.items():
        groups = []
        for face_id in face_ids:
            neighbors, ids = set(faces[face_id]) - {vertex}, [face_id]
            for group in [group for group in groups if group[0] & neighbors]:
                neighbors |= group[0]
                ids += group[1]
                groups.remove(group)
            groups.append((neighbors, ids))
        for neighbors, ids in groups[1:]:
            center = np.mean([vertices[n] for n in neighbors], axis=0)
            replacement = len(vertices)
            vertices.append(vertices[vertex] + 0.05 * (center - vertices[vertex]))
            colors.append(colors[vertex])
            for face_id in ids:
                faces[face_id, faces[face_id] == vertex] = replacement
            split_count += 1
    result = trimesh.Trimesh(vertices=np.asarray(vertices), faces=faces, process=False)
    result.visual.vertex_colors = np.asarray(colors, dtype=np.uint8)
    return result, split_count


def untangle_camera_projection(vertices, faces, camera, rounds=100):
    """Smooth projected folds while preserving each vertex's depth."""
    depth = camera[2] - vertices[:, 2:]
    if np.any(depth <= 0):
        raise ValueError("camera rays closing needs all vertices in front of the camera")
    projected = (vertices[:, :2] - camera[:2]) / depth
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges = np.concatenate((edges, edges[:, ::-1]))
    sign = None
    remaining = 0
    for _ in range(rounds + 1):
        a = projected[faces[:, 1]] - projected[faces[:, 0]]
        b = projected[faces[:, 2]] - projected[faces[:, 0]]
        area = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        if sign is None:
            sign = np.sign(np.median(area))
            if sign == 0:
                raise ValueError("cannot determine projected mesh orientation")
        bad = np.unique(faces[area * sign <= 0])
        remaining = len(bad)
        if not remaining:
            break
        total = np.zeros_like(projected)
        np.add.at(total, edges[:, 0], projected[edges[:, 1]])
        degrees = np.bincount(edges[:, 0], minlength=len(projected))
        projected[bad] = total[bad] / degrees[bad, None]
    return np.column_stack((camera[:2] + projected * depth, vertices[:, 2])), remaining


def camera_rays_close_mesh(mesh, back_plane_offset=DEFAULT_CAMERA_RAY_DEPTH):
    """Build a flat rear surface along camera rays and stitch the boundary."""
    import trimesh
    from geometry import CAMERA_POSITION
    if not math.isfinite(back_plane_offset) or back_plane_offset <= 0:
        raise ValueError("camera_ray_depth must be positive and finite")
    started = time.perf_counter()
    mesh, split_count = split_bowtie_vertices(mesh)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    camera = np.asarray(CAMERA_POSITION, dtype=np.float64)
    vertices, remaining = untangle_camera_projection(vertices, faces, camera)
    if remaining:
        print(f"Camera rays closing: warning, {remaining:,} folded vertices remain", flush=True)
    back_z = vertices[:, 2].min() - back_plane_offset * np.ptp(vertices, axis=0).max()
    scale = (back_z - camera[2]) / (vertices[:, 2] - camera[2])
    back = camera + scale[:, None] * (vertices - camera)
    _, inverse, counts = np.unique(np.sort(mesh.edges, axis=1), axis=0,
                                   return_inverse=True, return_counts=True)
    if np.any(counts > 2):
        raise ValueError("mesh has non-manifold edges; cannot close along camera rays")
    boundary = np.asarray(mesh.edges)[counts[inverse] == 1]
    n = len(vertices)
    a, b = boundary[:, 0], boundary[:, 1]
    sides = np.empty((len(boundary) * 2, 3), dtype=np.int64)
    sides[0::2] = np.column_stack((b, a, a + n))
    sides[1::2] = np.column_stack((b, a + n, b + n))
    positions = np.vstack((vertices, back))
    triangles = np.vstack((faces, faces[:, ::-1] + n, sides))
    t = positions[triangles]
    if np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() < 0:
        triangles = triangles[:, ::-1]
    result = trimesh.Trimesh(vertices=positions, faces=triangles, process=False)
    result.visual.vertex_colors = np.tile(mesh.visual.vertex_colors, (2, 1))
    _, edge_counts = np.unique(result.edges_sorted, axis=0, return_counts=True)
    boundary_count = int(np.count_nonzero(edge_counts == 1))
    nonmanifold_count = int(np.count_nonzero(edge_counts > 2))
    print(f"Camera rays closing: back plane z={back_z:.6g} | "
          f"split fan vertices={split_count:,} | "
          f"vertices={len(result.vertices):,} faces={len(result.faces):,} | "
          f"boundary edges={boundary_count:,} non-manifold edges={nonmanifold_count:,} "
          f"watertight={result.is_watertight} | "
          f"{time.perf_counter() - started:.2f}s", flush=True)
    if boundary_count or nonmanifold_count or not result.is_watertight:
        raise ValueError("camera rays closing produced an open or non-manifold mesh")
    return result


def collect_images(value, skip_generated_files=True):
    raw_entries = [part for part in value.split("#") if part.strip()]
    if not raw_entries:
        raise ValueError("no input files or folders were supplied")
    found = []
    suffix_counts = Counter()
    file_count = 0
    verified = {}

    def add_file(path, options):
        nonlocal file_count
        file_count += 1
        suffix = path.suffix.lower()
        if suffix not in IMAGE_SUFFIXES:
            return
        if skip_generated_files and is_generated_image(path):
            return
        key = str(path.resolve()).casefold()
        if key not in verified:
            try:
                with Image.open(path) as image:
                    image.verify()
                verified[key] = True
            except (OSError, ValueError, SyntaxError, EOFError):
                verified[key] = False
        if verified[key]:
            suffix_counts[suffix] += 1
            found.append((path, options))

    for raw_entry in raw_entries:
        try:
            entry, options = parse_input_entry(raw_entry)
        except ValueError:
            continue
        if entry.is_dir():
            for path in sorted(entry.rglob("*")):
                if path.is_file():
                    add_file(path, options)
        elif entry.is_file():
            add_file(entry, options)
    unique_by_path = {}
    for path, options in found:
        key = json.dumps(effective_config(path, options), sort_keys=True)
        unique_by_path.setdefault(key, (path, options))
    unique = list(unique_by_path.values())
    return file_count, len(found), unique, suffix_counts


def print_input_summary(file_count, image_count, images, suffix_counts):
    print(f"Files scanned: {file_count:,} | valid images: {image_count:,} | "
          f"unique image/config entries: {len(images):,}", flush=True)
    print("Statistics of valid images")
    print(f"{'Suffix':<12} {'COUNT(1)':>10}")
    print(f"{'-' * 12} {'-' * 10}")
    for suffix, count in sorted(suffix_counts.items()):
        print(f"{suffix:<12} {count:>10,}")
    print(flush=True)


def parse_mesh_types(value):
    types = tuple(part.strip().lower() for part in value.split(";"))
    if not types or any(part not in MESH_TYPES for part in types):
        raise argparse.ArgumentTypeError("mesh type must contain glb, stl, or obj separated by semicolons")
    return tuple(dict.fromkeys(types))


def parse_reduce(value):
    try:
        percent = float(value.strip().removesuffix("%"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("reduce must be a percentage from 0 to less than 100") from exc
    if not math.isfinite(percent) or not 0 <= percent < 100:
        raise argparse.ArgumentTypeError("reduce must be a percentage from 0 to less than 100")
    return percent


def select_resolution(image_size, requested):
    if requested == -1:
        longest_side = max(image_size)
        return min(RESOLUTIONS, key=lambda value: (abs(value - longest_side), value))
    if requested not in RESOLUTIONS:
        raise ValueError("resolution must be -1, 256, 512, or 1024")
    return requested


def find_checkpoint(epoch):
    prefix = "pretrained_small_epoch"
    if epoch != -1:
        path = CHECKPOINT_FOLDER / f"{prefix}{epoch}.pth"
        if path.is_file():
            return path
        filename = path.name
    else:
        paths = [path for path in CHECKPOINT_FOLDER.glob(f"{prefix}*.pth")
                 if path.stem.removeprefix(prefix).isdigit()]
        if paths:
            return max(paths, key=lambda path: int(path.stem.removeprefix(prefix)))
        filename = None

    try:
        from huggingface_hub import HfApi, hf_hub_download
        if filename is None:
            files = HfApi().list_repo_files(HF_MODEL_REPO)
            candidates = [name for name in files
                          if name.startswith(prefix) and name.endswith(".pth")
                          and name[len(prefix):-4].isdigit() and "/" not in name]
            if not candidates:
                raise FileNotFoundError(f"no small checkpoints found in {HF_MODEL_REPO}")
            filename = max(candidates, key=lambda name: int(name[len(prefix):-4]))
        print(f"Downloading {filename} from https://huggingface.co/{HF_MODEL_REPO} ...",
              flush=True)
        return Path(hf_hub_download(repo_id=HF_MODEL_REPO, filename=filename,
                                    local_dir=CHECKPOINT_FOLDER))
    except Exception as exc:
        raise RuntimeError(f"Could not obtain {filename or 'the latest small checkpoint'} "
                           f"from https://huggingface.co/{HF_MODEL_REPO}: {exc}") from exc


def find_onnx_checkpoint(epoch):
    prefix = "correction_pretrained_small_epoch"
    if epoch == -1:
        candidates = [path for path in CHECKPOINT_FOLDER.glob(f"{prefix}*.onnx")
                      if path.stem.removeprefix(prefix).isdigit()]
        if candidates:
            epoch = max(int(path.stem.removeprefix(prefix)) for path in candidates)
        else:
            try:
                from huggingface_hub import HfApi

                files = HfApi().list_repo_files(HF_MODEL_REPO)
            except Exception as exc:
                raise RuntimeError(f"Could not list ONNX models in https://huggingface.co/{HF_MODEL_REPO}: {exc}") from exc
            epochs = [int(name[len(prefix):-5]) for name in files
                      if name.startswith(prefix) and name.endswith(".onnx")
                      and name[len(prefix):-5].isdigit() and "/" not in name]
            if not epochs:
                raise FileNotFoundError(f"no correction ONNX model found in {HF_MODEL_REPO}")
            epoch = max(epochs)
    path = CHECKPOINT_FOLDER / f"{prefix}{epoch}.onnx"
    ensure_onnx_file(path)
    return CHECKPOINT_FOLDER / f"pretrained_small_epoch{epoch}.pth"


def ensure_onnx_file(path):
    if path.is_file():
        return path
    try:
        from huggingface_hub import hf_hub_download

        print(f"Downloading {path.name} from https://huggingface.co/{HF_MODEL_REPO} ...",
              flush=True)
        return Path(hf_hub_download(repo_id=HF_MODEL_REPO, filename=path.name,
                                    local_dir=CHECKPOINT_FOLDER))
    except Exception as exc:
        raise RuntimeError(f"Could not obtain {path.name} from "
                           f"https://huggingface.co/{HF_MODEL_REPO}: {exc}") from exc


# =============================================================================
#  02 / MESH CLEANUP AND COLOR
# =============================================================================

def bilateral_smooth_mesh(mesh, iterations=2):
    """Smooth vertices along their normals using spatial and height weights.

    Connectivity and boundary vertices remain unchanged. Distant neighbors
    across a depth jump receive very small weights.
    """
    if len(mesh.faces) == 0:
        return mesh
    edges, edge_counts = np.unique(mesh.edges_sorted, axis=0, return_counts=True)
    boundary = np.zeros(len(mesh.vertices), dtype=bool)
    boundary[edges[edge_counts == 1].ravel()] = True
    source = np.concatenate((edges[:, 0], edges[:, 1]))
    target = np.concatenate((edges[:, 1], edges[:, 0]))
    vertices = np.asarray(mesh.vertices, dtype=np.float64).copy()
    edge_lengths = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    sigma_spatial = max(2.0 * float(np.median(edge_lengths)), 1e-8)
    for _ in range(iterations):
        mesh.vertices = vertices
        normals = np.asarray(mesh.vertex_normals, dtype=np.float64)
        displacement = vertices[target] - vertices[source]
        height = np.einsum("ij,ij->i", displacement, normals[source])
        sigma_height = max(2.0 * float(np.median(np.abs(height))),
                           0.05 * sigma_spatial)
        weights = np.exp(-np.einsum("ij,ij->i", displacement, displacement)
                         / (2 * sigma_spatial ** 2)
                         - height ** 2 / (2 * sigma_height ** 2))
        numerator = np.bincount(source, weights=weights * height,
                                minlength=len(vertices))
        denominator = np.bincount(source, weights=weights,
                                  minlength=len(vertices))
        update = numerator / np.maximum(denominator, 1e-12)
        vertices[~boundary] += update[~boundary, None] * normals[~boundary]
    mesh.vertices = vertices
    return mesh


def remove_discontinuity_faces(mesh, max_edge_length=None):
    """Remove grid triangles that bridge a large 3D depth discontinuity."""
    if len(mesh.faces) == 0:
        return mesh, 0, max_edge_length
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    if max_edge_length is None:
        edges = mesh.edges_unique
        lengths = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
        max_edge_length = 8.0 * float(np.median(lengths))
    faces = np.asarray(mesh.faces)
    edge_lengths = np.stack((
        np.linalg.norm(vertices[faces[:, 0]] - vertices[faces[:, 1]], axis=1),
        np.linalg.norm(vertices[faces[:, 1]] - vertices[faces[:, 2]], axis=1),
        np.linalg.norm(vertices[faces[:, 2]] - vertices[faces[:, 0]], axis=1),
    ), axis=1)
    keep = np.all(np.isfinite(edge_lengths) & (edge_lengths <= max_edge_length), axis=1)
    removed = int(np.count_nonzero(~keep))
    if removed:
        mesh.update_faces(keep)
    return mesh, removed, max_edge_length


def fit_boundary_to_brnet_contour(mesh, valid_pixels, probability, transform, fov):
    """Move mesh boundary rays onto BiRefNet's 0.5 marching-squares contour."""
    from scipy.spatial import cKDTree
    from skimage.measure import find_contours
    from geometry import intrinsics

    contours = find_contours(probability, 0.5)
    if not contours:
        return 0
    contour_xy = np.concatenate([part[:, ::-1] for part in contours if len(part) > 1])
    edges, counts = np.unique(mesh.edges_sorted, axis=0, return_counts=True)
    boundary_ids = np.unique(edges[counts == 1])
    pixel_yx = np.argwhere(valid_pixels)
    if len(pixel_yx) != len(mesh.vertices):
        raise ValueError("mesh vertices no longer match the valid depth pixels")
    distance, nearest = cKDTree(contour_xy).query(pixel_yx[boundary_ids, ::-1])
    nearby = distance <= 1.5
    ids = boundary_ids[nearby]
    if len(ids) == 0:
        return 0
    xy = contour_xy[nearest[nearby]]
    focal, principal = intrinsics(probability.shape[0], fov)
    camera_directions = np.column_stack(((xy[:, 0] - principal) / focal,
                                         -(xy[:, 1] - principal) / focal,
                                         -np.ones(len(xy))))
    camera_directions /= np.linalg.norm(camera_directions, axis=1, keepdims=True)
    directions = camera_directions @ transform[:3, :3].T
    vertices = np.asarray(mesh.vertices, dtype=np.float64).copy()
    origin = transform[:3, 3]
    ray_distance = np.linalg.norm(vertices[ids] - origin, axis=1)
    vertices[ids] = origin + ray_distance[:, None] * directions
    mesh.vertices = vertices
    return len(ids)


def color_vertices_from_rgb(mesh, rgb, transform, fov):
    """Sample the input image at each vertex's current projected position."""
    from scipy.ndimage import map_coordinates
    from geometry import intrinsics

    size = rgb.shape[0]
    focal, principal = intrinsics(size, fov)
    camera_vertices = (np.asarray(mesh.vertices) - transform[:3, 3]) @ transform[:3, :3]
    z = np.maximum(-camera_vertices[:, 2], 1e-8)
    x = focal * camera_vertices[:, 0] / z + principal
    y = -focal * camera_vertices[:, 1] / z + principal
    coordinates = np.vstack((np.clip(y, 0, size - 1), np.clip(x, 0, size - 1)))
    colors = np.column_stack([
        map_coordinates(rgb[:, :, channel].astype(np.float32), coordinates,
                        order=1, mode="nearest") for channel in range(3)
    ])
    rgba = np.column_stack((np.clip(np.rint(colors), 0, 255).astype(np.uint8),
                            np.full(len(colors), 255, dtype=np.uint8)))
    mesh.visual.vertex_colors = rgba


@lru_cache(maxsize=1)
# =============================================================================
#  03 / PYTORCH INFERENCE
# =============================================================================

def load_brnet_model(device):
    from transformers import AutoModelForImageSegmentation
    print("Loading ZhengPeng7/BiRefNet_lite...", flush=True)
    model = AutoModelForImageSegmentation.from_pretrained(
        "ZhengPeng7/BiRefNet_lite", trust_remote_code=True
    ).to(device).eval()
    model.requires_grad_(False)
    return model


def predict_brnet_mask(image, device, output_size):
    """BiRefNet_lite foreground probability at the depth model's resolution."""
    from torchvision import transforms
    model = load_brnet_model(device)
    preprocess = transforms.Compose([
        transforms.Resize((1024, 1024)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    inputs = preprocess(image).unsqueeze(0).to(device)
    with torch.inference_mode():
        logits = model(inputs)[-1]
        probability = logits.float().sigmoid()
        if probability.shape[-2:] != (1024, 1024):
            probability = F.interpolate(probability, size=(1024, 1024),
                                        mode="bilinear", align_corners=False)
        # Average 2x2 probabilities: 0, 1, or 2 steps for 1024, 512, 256.
        while probability.shape[-2:] != output_size and probability.shape[-1] > output_size[1]:
            probability = F.avg_pool2d(probability, kernel_size=2, stride=2)
        if probability.shape[-2:] != output_size:
            raise ValueError(f"BiRefNet mask size {probability.shape[-2:]} != {output_size}")
    return probability[0, 0].cpu().numpy()

@lru_cache(maxsize=1)
def load_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    task = checkpoint.get("task")
    if task != "pretrained_depth_mask_v2":
        raise ValueError(f"not a pretrained-v2 checkpoint: {checkpoint_path}")
    checkpoint_size = checkpoint.get("size", "small")
    if checkpoint_size != "small":
        raise ValueError(f"checkpoint is {checkpoint_size}, expected small: {checkpoint_path}")
    model = SmallDepthNet()
    incompatible = model.load_state_dict(checkpoint["model"], strict=False)
    if incompatible.unexpected_keys or any(
            not key.startswith("backbone.") for key in incompatible.missing_keys):
        raise ValueError(f"incompatible model weights in {checkpoint_path}: {incompatible}")
    return model.to(device).eval()


# =============================================================================
#  04 / ONNX INFERENCE
# =============================================================================

@lru_cache(maxsize=1)
def prepare_onnx_runtime():
    import onnxruntime as ort

    ort.preload_dlls()
    return ort


@lru_cache(maxsize=6)
def load_onnx_session(path, force_cpu=False):
    ort = prepare_onnx_runtime()
    path = ensure_onnx_file(path)
    providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                 if not force_cpu and "CUDAExecutionProvider" in ort.get_available_providers()
                 else ["CPUExecutionProvider"])
    session = ort.InferenceSession(str(path), providers=providers)
    print(f"Loaded ONNX: {path} | provider={session.get_providers()[0]}", flush=True)
    return session


@lru_cache(maxsize=1)
def load_onnx_depth_processor():
    from transformers import AutoImageProcessor

    return AutoImageProcessor.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf")


def predict_onnx(rgb, brnet_image, checkpoint_path, force_cpu=False):
    """Return correction mask, depth, and optional BiRefNet mask at RGB resolution."""
    height, width = rgb.shape[:2]
    processor = load_onnx_depth_processor()
    pixels = processor(images=Image.fromarray(rgb), return_tensors="np").pixel_values
    backbone = load_onnx_session(CHECKPOINT_FOLDER / "depth_anything_v2_small.onnx", force_cpu)
    used_cuda = "CUDAExecutionProvider" in backbone.get_providers()
    feature = backbone.run(None, {"pixel_values": pixels.astype(np.float32)})[0]
    feature = F.interpolate(torch.from_numpy(feature), size=(height, width),
                            mode="bicubic", align_corners=False).numpy()
    correction = load_onnx_session(
        CHECKPOINT_FOLDER / f"correction_{checkpoint_path.stem}.onnx", force_cpu)
    used_cuda |= "CUDAExecutionProvider" in correction.get_providers()
    rgb_input = rgb.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    mask, depth = correction.run(None, {"rgb": rgb_input, "depth_feature": feature})
    brnet_mask = None
    if brnet_image is not None:
        resized = brnet_image.resize((1024, 1024), Image.Resampling.BILINEAR)
        brnet_input = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[None, :, None, None]
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[None, :, None, None]
        brnet_input = (brnet_input - mean) / std
        brnet = load_onnx_session(CHECKPOINT_FOLDER / "birefnet_lite.onnx", force_cpu)
        used_cuda |= "CUDAExecutionProvider" in brnet.get_providers()
        brnet_mask = brnet.run(None, {"pixel_values": brnet_input})[0]
        while brnet_mask.shape[-2:] != (height, width) and brnet_mask.shape[-1] > width:
            brnet_mask = F.avg_pool2d(torch.from_numpy(brnet_mask), 2, 2).numpy()
        if brnet_mask.shape[-2:] != (height, width):
            raise ValueError(f"BiRefNet ONNX mask size {brnet_mask.shape[-2:]} != {(height, width)}")
        brnet_mask = brnet_mask[0, 0]
    return mask[0, 0], depth[0, 0], brnet_mask, used_cuda


# =============================================================================
#  05 / IMAGE TO MESH AND OUTPUT FILES
# =============================================================================

def infer(checkpoint_path, image_path, output=None, usingbrnet=True,
          bilateral=True, resolution=-1, mesh_types=("glb",), reduce=0.0,
          showmask=False, onnx=False, output_tag="", onnxcpu=False,
          camera_ray_depth=DEFAULT_CAMERA_RAY_DEPTH, watertight=True):
    # Keep the training camera FOV; intrinsics scale with the chosen square size.
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        selected_resolution = select_resolution(image.size, resolution)
        print(f"Input image: {image.width}x{image.height} | inference resolution: "
              f"{selected_resolution}x{selected_resolution}", flush=True)
        brnet_image = image.copy() if usingbrnet else None
        rgb = np.asarray(image.resize((selected_resolution, selected_resolution), Image.Resampling.BICUBIC),
                         dtype=np.uint8).copy()
    resolution = selected_resolution
    height, width = rgb.shape[:2]
    if onnx:
        mask_probability, depth, foreground_probability, used_cuda = predict_onnx(
            rgb, brnet_image, checkpoint_path, force_cpu=onnxcpu)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        used_cuda = device.type == "cuda"
        model = load_model(checkpoint_path, device)
        tensor = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(device)
        with torch.inference_mode():
            mask_probability, predicted_depth = model(tensor)
        depth = predicted_depth[0, 0].float().cpu().numpy()
        mask_probability = mask_probability[0, 0].float().cpu().numpy()
        foreground_probability = (predict_brnet_mask(brnet_image, device, (height, width))
                                  if usingbrnet else None)
    if usingbrnet:
        hit = foreground_probability >= 0.5
        print(f"BiRefNet foreground pixels: {int(hit.sum()):,}/{hit.size:,}", flush=True)
    else:
        hit = mask_probability >= 0.5
    valid_pixels = hit & np.isfinite(depth) & (depth > 0)
    valid_count = int(np.count_nonzero(valid_pixels))
    if valid_count < 3:
        raise InsufficientForegroundError(
            f"only {valid_count} pixels have both a predicted hit and positive depth; need at least 3")
    depth = np.where(valid_pixels, depth, np.inf).astype(np.float32)
    from geometry import (CAMERA_POSITION, CAMERA_LOOKAT, FOV,
                       camera_transform, back_project, render)
    transform = camera_transform(CAMERA_POSITION, CAMERA_LOOKAT)
    mesh = back_project(depth, transform, FOV)
    if len(mesh.faces) == 0:
        raise InsufficientForegroundError("valid pixels did not form any mesh faces")
    mesh, removed, max_edge_length = remove_discontinuity_faces(mesh)
    print(f"Depth discontinuity filter: removed {removed:,} triangles "
          f"(edge limit={max_edge_length:.5f})", flush=True)
    if len(mesh.faces) == 0:
        raise InsufficientForegroundError("all triangles crossed a depth discontinuity")
    if bilateral:
        print("Applying bilateral mesh smoothing...", flush=True)
        mesh = bilateral_smooth_mesh(mesh)
        if usingbrnet:
            moved = fit_boundary_to_brnet_contour(
                mesh, valid_pixels, foreground_probability, transform, FOV)
            print(f"Marching squares 0.5 contour: adjusted {moved:,} boundary vertices", flush=True)
    mesh.remove_unreferenced_vertices()
    if reduce:
        original_faces = len(mesh.faces)
        mesh = mesh.simplify_quadric_decimation(percent=reduce / 100.0)
        print(f"Reduced mesh: {original_faces:,} -> {len(mesh.faces):,} faces "
              f"(requested {reduce:g}%)", flush=True)
    mesh, removed_after, _ = remove_discontinuity_faces(mesh, max_edge_length)
    if removed_after:
        mesh.remove_unreferenced_vertices()
        print(f"Post-processing: removed {removed_after:,} stretched triangles", flush=True)
    if len(mesh.faces) == 0:
        raise InsufficientForegroundError("no triangles remain after mesh filtering")
    # Simplification creates new vertices, so sample their RGB after reducing.
    color_vertices_from_rgb(mesh, rgb, transform, FOV)
    mesh = filter_mesh_by_area(mesh, AREA_FILTER_TAU)
    if watertight:
        mesh = camera_rays_close_mesh(mesh, camera_ray_depth)
    output_dir = Path(output) if output is not None else image_path.parent
    if output_dir.exists() and not output_dir.is_dir():
        raise ValueError(f"output must be a directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    variant = (f".{resolution}" if resolution != 256 else "")
    if onnx:
        variant += ".onnx"
        if onnxcpu:
            variant += ".cpu"
    if used_cuda:
        variant += ".cuda"
    variant += output_tag
    variant += (".brnet" if usingbrnet else "") + (".bilateral" if bilateral else "")
    if reduce:
        variant += ".reduce" + f"{reduce:g}".replace(".", "p")
    variant += ".area" + f"{AREA_FILTER_TAU:g}".replace(".", "p")
    if watertight:
        variant += ".rays" + f"{camera_ray_depth:g}".replace(".", "p")
    else:
        variant += ".nonwatertight"
    base = output_dir / (image_path.stem + "." + checkpoint_path.stem + variant + ".inferred")
    if usingbrnet and showmask:
        mask_path = Path(str(base) + ".mask.png")
        Image.fromarray((hit.astype(np.uint8) * 255)).save(mask_path)
        print(f"mask={mask_path}", flush=True)
    mesh_paths = []
    for mesh_type in mesh_types:
        mesh_path = Path(str(base) + f".{mesh_type}")
        mesh.export(mesh_path)
        mesh_paths.append(mesh_path)
        print(f"mesh={mesh_path} | vertices={len(mesh.vertices)} faces={len(mesh.faces)}")
    preview = Path(str(base) + ".jpg")
    render(mesh, transform, FOV, height, preview, random_colors=False)
    print(f"render={preview}")
    return mesh_paths, preview


# =============================================================================
#  06 / COMMAND LINE AND BATCH PROCESSING
# =============================================================================

def main():
    print_banner()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", help='files/folders separated by #, or a JSON configuration file')
    parser.add_argument("--epoch", type=int, default=-1,
                        help="small checkpoint epoch; -1 selects the latest (default: -1)")
    parser.add_argument("--resolution", type=int, choices=(-1, *RESOLUTIONS), default=-1,
                        help="square inference size; -1 selects the size closest to the input's longest side (default: -1)")
    parser.add_argument("--usingbrnet", action="store_true", default=True,
                        help="use BiRefNet_lite foreground mask at 0.5 threshold (enabled by default)")
    parser.add_argument("--showmask", action="store_true", default=False,
                        help="save the predicted mask PNG (default: disabled)")
    parser.add_argument("--onnx", action="store_true", default=False,
                        help="use ONNX Runtime models from checkpoints_depth_fullres (default: disabled)")
    parser.add_argument("--onnxcpu", action="store_true", default=False,
                        help="use ONNX Runtime on CPU only; implies --onnx (default: disabled)")
    parser.add_argument("--onnxcuda", action="store_true", default=False,
                        help="use ONNX Runtime with CUDA; implies --onnx")
    parser.add_argument("--skip-generated-files", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="skip inferdepthnet preview JPGs and mask PNGs (default: True)")
    parser.add_argument("-o", "--output", type=Path, help="output directory (default: JPG directory)")
    parser.set_defaults(camera_ray_depth=DEFAULT_CAMERA_RAY_DEPTH)
    args = parser.parse_args()
    if sum((args.onnx, args.onnxcpu, args.onnxcuda)) > 1:
        parser.error("onnx, onnxcpu, and onnxcuda cannot be enabled together")
    if args.image.lower().endswith(".json"):
        config_path = Path(args.image)
        try:
            with config_path.open("r", encoding="utf-8-sig") as stream:
                config = json.load(stream)
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            parser.error(f"cannot read JSON configuration {config_path}: {exc}")
        if not isinstance(config, dict):
            parser.error("JSON configuration must be an object")
        if not isinstance(config.get("pathstr"), str) or not config["pathstr"].strip():
            parser.error("JSON configuration requires a nonempty 'pathstr' string")
        allowed = {"pathstr", "epoch", "resolution", "usingbrnet", "showmask",
                   "onnx", "onnxcpu", "onnxcuda", "skip_generated_files", "output",
                   "camera_ray_depth"}
        if "solidify_thickness" in config:
            parser.error("solidify_thickness was replaced by camera_ray_depth")
        unknown = set(config) - allowed
        if unknown:
            parser.error(f"unknown JSON fields: {', '.join(sorted(unknown))}")
        for key in ("epoch", "resolution"):
            if key in config and (type(config[key]) is not int):
                parser.error(f"JSON field '{key}' must be an integer")
        for key in ("usingbrnet", "showmask", "onnx", "onnxcpu", "onnxcuda",
                    "skip_generated_files"):
            if key in config and type(config[key]) is not bool:
                parser.error(f"JSON field '{key}' must be true or false")
        if "output" in config and config["output"] is not None and not isinstance(config["output"], str):
            parser.error("JSON field 'output' must be a path string or null")
        if "camera_ray_depth" in config:
            value = config["camera_ray_depth"]
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                parser.error("camera_ray_depth must be a finite positive number")
        args.image = config["pathstr"]
        for key in allowed - {"pathstr", "output"}:
            if key in config:
                setattr(args, key, config[key])
        if config.get("output") is not None:
            args.output = Path(config["output"])
    if sum((args.onnx, args.onnxcpu, args.onnxcuda)) > 1:
        parser.error("onnx, onnxcpu, and onnxcuda cannot be enabled together")
    args.onnx = args.onnx or args.onnxcpu or args.onnxcuda
    if args.onnxcuda:
        try:
            if "CUDAExecutionProvider" not in prepare_onnx_runtime().get_available_providers():
                parser.error("onnxcuda requires ONNX Runtime CUDAExecutionProvider")
        except ImportError as exc:
            parser.error(f"onnxcuda requires onnxruntime: {exc}")
    if args.resolution not in (-1, *RESOLUTIONS):
        parser.error("resolution must be -1, 256, 512, or 1024")
    if args.epoch != -1 and args.epoch < 1:
        raise SystemExit("Error: --epoch must be -1 or positive")
    try:
        file_count, found_count, images, suffix_counts = collect_images(
            args.image, skip_generated_files=args.skip_generated_files)
    except ValueError as exc:
        raise SystemExit(f"Input error: {exc}") from exc
    print_input_summary(file_count, found_count, images, suffix_counts)
    if not images:
        print("No valid images to process.", flush=True)
        return
    try:
        checkpoint = (find_onnx_checkpoint(args.epoch) if args.onnx
                      else find_checkpoint(args.epoch))
    except (RuntimeError, OSError) as exc:
        raise SystemExit(f"Checkpoint error: {exc}") from exc
    selected = (CHECKPOINT_FOLDER / f"correction_{checkpoint.stem}.onnx"
                if args.onnx else checkpoint)
    print(f"Selected {'ONNX correction' if args.onnx else 'checkpoint'}: {selected}", flush=True)
    succeeded = 0
    skipped = 0
    failed = 0
    try:
        for index, (image_path, options) in enumerate(images, 1):
            print("\n" + "=" * 72, flush=True)
            print(f"\033[31mImage {index:,}/{len(images):,}\033[0m: {image_path} | "
                  f"type={';'.join(options['mesh_types'])} | reduce={options['reduce']:g}% | "
                  f"bilateral={options['bilateral']} | watertight={options['watertight']}", flush=True)
            print("=" * 72, flush=True)
            try:
                config = effective_config(
                    image_path, options, checkpoint=checkpoint, resolution=args.resolution,
                    usingbrnet=args.usingbrnet, onnx=args.onnx,
                    onnxcpu=args.onnxcpu, showmask=args.showmask,
                    camera_ray_depth=args.camera_ray_depth)
                config_bytes = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
                output_tag = ".cfg" + hashlib.sha256(config_bytes).hexdigest()[:10]
                infer(checkpoint, image_path, args.output, args.usingbrnet,
                      options["bilateral"], args.resolution, options["mesh_types"],
                      options["reduce"], args.showmask, args.onnx, output_tag,
                      args.onnxcpu, args.camera_ray_depth, options["watertight"])
                succeeded += 1
            except InsufficientForegroundError as exc:
                skipped += 1
                print(f"Skipped image {index:,}/{len(images):,}: {image_path} | {exc}", flush=True)
            except Exception:
                failed += 1
                print(f"Failed image {index:,}/{len(images):,}: {image_path}", flush=True)
                traceback.print_exc()
            finally:
                print("=" * 72, flush=True)
    except KeyboardInterrupt:
        print(f"\nInterrupted by Ctrl+C | succeeded={succeeded:,} | "
              f"skipped={skipped:,} | failed={failed:,}.", flush=True)
        raise SystemExit(130) from None
    print(f"Completed {len(images):,} images | succeeded={succeeded:,} | "
          f"skipped={skipped:,} | failed={failed:,}.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted by Ctrl+C.", flush=True)
        raise SystemExit(130) from None
