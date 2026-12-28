"""Reader and writer for COLMAP text scenes with pinhole cameras.

Layout::

    <scene>/images/<name>
    <scene>/sparse/0/{cameras,images,points3D}.txt

Binary models can be converted with ``colmap model_converter --output_type TXT``.
"""
import os
import os.path as osp
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from gard.core.camera import Camera


def qvec_to_rotmat(qvec: np.ndarray) -> np.ndarray:
    """COLMAP quaternion (w, x, y, z) to a 3x3 rotation matrix."""
    w, x, y, z = np.asarray(qvec, np.float64) / np.linalg.norm(qvec)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def rotmat_to_qvec(R: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix to a unit quaternion (w, x, y, z)."""
    R = np.asarray(R, np.float64)
    # Largest of the four components first, so the division is well conditioned.
    diag = np.array([R.trace(), R[0, 0], R[1, 1], R[2, 2]])
    k = int(np.argmax(diag))
    if k == 0:
        q = np.array([1 + R.trace(), R[2, 1] - R[1, 2], R[0, 2] - R[2, 0],
                      R[1, 0] - R[0, 1]])
    else:
        a, b, c = [(0, 1, 2), (1, 2, 0), (2, 0, 1)][k - 1]
        q = np.zeros(4)
        q[0] = R[c, b] - R[b, c]
        q[1 + a] = 1 + R[a, a] - R[b, b] - R[c, c]
        q[1 + b] = R[b, a] + R[a, b]
        q[1 + c] = R[c, a] + R[a, c]
    return q / np.linalg.norm(q)


@dataclass
class View:
    """One image of a scene: its file name and its camera."""

    name: str
    camera: Camera


def read_cameras(sparse_dir: str) -> Dict[int, Tuple[np.ndarray, int, int]]:
    """``cameras.txt`` to {camera_id: (K, width, height)}."""
    cameras = {}
    with open(osp.join(sparse_dir, 'cameras.txt')) as f:
        for line in f:
            tok = line.split()
            if not tok or tok[0].startswith('#'):
                continue
            width, height = int(tok[2]), int(tok[3])
            params = [float(v) for v in tok[4:]]
            if tok[1] == 'PINHOLE':
                fx, fy, cx, cy = params
            elif tok[1] == 'SIMPLE_PINHOLE':
                fx, cx, cy = params
                fy = fx
            else:
                raise ValueError(
                    f"{tok[1]} camera in {sparse_dir}: undistort the images "
                    "first (colmap image_undistorter)")
            K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float64)
            cameras[int(tok[0])] = (K, width, height)
    return cameras


def read_views(scene_dir: str, scale: float = 1.0,
               sort: bool = True) -> List[View]:
    """All views of a scene, sorted by image name or in file order.

    ``scale`` resizes the cameras (0.5 gives half resolution); image files are
    not touched.
    """
    sparse_dir = osp.join(scene_dir, 'sparse', '0')
    if not osp.isfile(osp.join(sparse_dir, 'images.txt')):
        raise FileNotFoundError(f"no COLMAP text model in {sparse_dir}")
    cameras = read_cameras(sparse_dir)
    with open(osp.join(sparse_dir, 'images.txt')) as f:
        lines = [ln.rstrip('\n') for ln in f if not ln.startswith('#')]
    # Two lines per image; the second (2D points) may be empty.
    views = []
    for header in lines[::2]:
        tok = header.split()
        if not tok:
            continue
        w2c = np.eye(4)
        w2c[:3, :3] = qvec_to_rotmat([float(v) for v in tok[1:5]])
        w2c[:3, 3] = [float(v) for v in tok[5:8]]
        K, width, height = cameras[int(tok[8])]
        K = K.copy()
        K[:2] *= scale
        views.append(View(' '.join(tok[9:]),
                          Camera(w2c, K, width * scale, height * scale)))
    if not views:
        raise ValueError(f"no images in {sparse_dir}/images.txt")
    return sorted(views, key=lambda v: v.name) if sort else views


def write_scene(scene_dir: str, views: List[View],
                points: np.ndarray = None, colors: np.ndarray = None) -> None:
    """Write ``sparse/0`` in COLMAP text format.

    ``points`` [M, 3] and ``colors`` [M, 3] uint8 are optional.
    """
    sparse_dir = osp.join(scene_dir, 'sparse', '0')
    os.makedirs(sparse_dir, exist_ok=True)
    camera_ids = {}
    with open(osp.join(sparse_dir, 'images.txt'), 'w') as f:
        f.write('# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME\n')
        f.write('# POINTS2D[] as (X, Y, POINT3D_ID)\n')
        for i, view in enumerate(views, start=1):
            cam = view.camera
            key = (cam.width, cam.height, cam.K[0, 0], cam.K[1, 1],
                   cam.K[0, 2], cam.K[1, 2])
            cam_id = camera_ids.setdefault(key, len(camera_ids) + 1)
            pose = [*rotmat_to_qvec(cam.w2c[:3, :3]), *cam.w2c[:3, 3]]
            f.write(f"{i} {' '.join(f'{v:.17g}' for v in pose)} "
                    f"{cam_id} {view.name}\n\n")
    with open(osp.join(sparse_dir, 'cameras.txt'), 'w') as f:
        f.write('# CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]\n')
        for key, cam_id in camera_ids.items():
            f.write(f"{cam_id} PINHOLE {key[0]} {key[1]} "
                    f"{' '.join(f'{v:.17g}' for v in key[2:])}\n")
    with open(osp.join(sparse_dir, 'points3D.txt'), 'w') as f:
        f.write('# POINT3D_ID X Y Z R G B ERROR TRACK[]\n')
        if points is not None:
            for i, (p, c) in enumerate(zip(points, colors), start=1):
                f.write(f"{i} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} "
                        f"{c[0]} {c[1]} {c[2]} 1.0 0\n")
