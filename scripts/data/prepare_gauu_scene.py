"""A GauU-Scene scene as train and test scenes, with LiDAR depth for the test views.

    python scripts/data/prepare_gauu_scene.py \
        --colmap GauU_Scene/SMBU/colmap_metrics \
        --lidar GauU_Scene/SMBU/LiDAR.ply --out data/gauu_smbu

- The split holds out a random 10% of the images with a fixed seed.
- The ground-truth depth of a test view is the LiDAR point cloud projected with
  a z-buffer; pixels up to 4 px from a projected point take its depth.

Cameras and LiDAR already share one metric frame; nothing is rescaled.
"""
import json
import os
import os.path as osp
import random
from dataclasses import dataclass

import numpy as np
import tyro
from scipy import ndimage
from tqdm import tqdm

from gard.core.camera import Camera
from gard.datasets.depth import write_depth
from gard.datasets.scene import read_views, write_scene
from gard.eval.pointcloud import read_ply_points

SPLIT_SEED = 42
TEST_FRACTION = 0.1
DILATE_PX = 4
Z_MIN, Z_MAX = 0.1, 2000.0


@dataclass
class Args:
    colmap: str
    """Scene folder with images/ and sparse/0/ in COLMAP text format."""
    lidar: str
    out: str


def split_views(views: list) -> tuple:
    """(train, test) with the split used in the paper.

    The draw depends on the order of images.txt, not on the sorted names.
    """
    order = list(range(len(views)))
    random.Random(SPLIT_SEED).shuffle(order)
    test = set(order[:max(1, int(round(len(views) * TEST_FRACTION)))])
    return ([v for i, v in enumerate(views) if i not in test],
            [v for i, v in enumerate(views) if i in test])


def project(points: np.ndarray, camera: Camera,
            dilate_px: int = DILATE_PX) -> np.ndarray:
    """Depth map [H, W] of a point cloud; 0 where no point is near."""
    H, W = camera.height, camera.width
    cam = points @ camera.w2c[:3, :3].T + camera.w2c[:3, 3]
    cam = cam[(cam[:, 2] > Z_MIN) & (cam[:, 2] < Z_MAX)]
    z = cam[:, 2]
    K = camera.K
    u = np.rint(K[0, 0] * cam[:, 0] / z + K[0, 2]).astype(np.int64)
    v = np.rint(K[1, 1] * cam[:, 1] / z + K[1, 2]).astype(np.int64)
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    depth = np.full((H, W), np.inf, np.float32)
    np.minimum.at(depth, (v[ok], u[ok]), z[ok].astype(np.float32))
    hit = np.isfinite(depth)
    if not hit.any():
        return np.zeros((H, W), np.float32)
    if dilate_px > 0:
        distance, (iy, ix) = ndimage.distance_transform_edt(
            ~hit, return_indices=True)
        depth = np.where(distance <= dilate_px, depth[iy, ix], np.inf)
    return np.where(np.isfinite(depth), depth, 0).astype(np.float32)


def main(args: Args) -> None:
    train, test = split_views(read_views(args.colmap, sort=False))
    for name, views in (('train', train), ('test', test)):
        scene = osp.join(args.out, name)
        write_scene(scene, views)
        link = osp.join(scene, 'images')
        if osp.lexists(link):
            os.remove(link)
        os.symlink(osp.abspath(osp.join(args.colmap, 'images')), link)
        print(f'{name}: {len(views)} views -> {scene}')

    points = read_ply_points(args.lidar)
    scene = osp.join(args.out, 'test')
    os.makedirs(osp.join(scene, 'depth'), exist_ok=True)
    files = {}
    for view in tqdm(test, desc='project LiDAR'):
        files[view.name] = osp.splitext(osp.basename(view.name))[0] + '.npz'
        write_depth(osp.join(scene, 'depth', files[view.name]),
                    project(points, view.camera))
    with open(osp.join(scene, 'depth_index.json'), 'w') as f:
        json.dump({'root': 'depth', 'scale': 1.0, 'frames': files}, f, indent=1)


if __name__ == '__main__':
    main(tyro.cli(Args))
