"""Crop volume for ``eval_mesh.py``: the part of a point cloud the cameras see.

    python scripts/data/make_crop_volume.py --gt LiDAR.ply \
        --scene data/my_scene/train --out my_scene_crop.json

The volumes behind the numbers of the paper are in ``assets/crop_volumes``. Use
this script for other scenes.

A point is kept if enough training views have it in their field of view. The
volume is the convex hull of the kept points in the xy plane, over the full
height range of the point cloud.
"""
import json
from dataclasses import dataclass
from typing import Optional

import numpy as np
import tyro
from scipy.spatial import ConvexHull
from tqdm import tqdm

from gard.datasets.scene import read_views
from gard.eval.pointcloud import read_ply_points


@dataclass
class Args:
    gt: str
    scene: str
    out: str
    gt_scale: float = 1.0
    """Ground-truth units to metres."""
    min_views: Optional[int] = None
    """Keep points seen by more views than this. Default: 12% of the views,
    or the 88th percentile of the counts if that is lower."""


def count_views(points: np.ndarray, views: list,
                chunk: int = 16_000_000) -> np.ndarray:
    """Number of views whose image contains each point (occlusion ignored)."""
    count = np.zeros(len(points), np.int32)
    for view in tqdm(views, desc='count views'):
        cam = view.camera
        R, t = (x.astype(np.float32)
                for x in (cam.w2c[:3, :3], cam.w2c[:3, 3]))
        for s in range(0, len(points), chunk):
            p = points[s:s + chunk] @ R.T + t
            z = np.where(p[:, 2] > 0, p[:, 2], np.nan)
            u = cam.K[0, 0] * p[:, 0] / z + cam.K[0, 2]
            v = cam.K[1, 1] * p[:, 1] / z + cam.K[1, 2]
            count[s:s + chunk] += ((u >= 0) & (u < cam.width) & (v >= 0) &
                                   (v < cam.height))
    return count


def main(args: Args) -> None:
    points = read_ply_points(args.gt, args.gt_scale)
    z_min, z_max = float(points[:, 2].min()), float(points[:, 2].max())
    points = points.astype(np.float32)
    views = read_views(args.scene)
    count = count_views(points, views)
    threshold = args.min_views
    if threshold is None:
        seen = count[count > 0]
        if len(seen) == 0:
            raise SystemExit('no point is visible; check --gt-scale')
        threshold = min(max(2, round(0.12 * len(views))),
                        max(2, int(np.quantile(seen, 0.88))))
    kept = count > threshold
    if kept.sum() < 100:
        raise SystemExit(f'only {kept.sum()} points seen by more than '
                         f'{threshold} views; lower --min-views')
    xy = points[kept][:, :2]
    hull = xy[ConvexHull(xy).vertices].astype(float)
    with open(args.out, 'w') as f:
        json.dump({
            'class_name': 'SelectionPolygonVolume',
            'version_major': 1, 'version_minor': 0,
            'orthogonal_axis': 'Z', 'axis_min': z_min, 'axis_max': z_max,
            'bounding_polygon': [[x, y, 0.0] for x, y in hull],
        }, f, indent=1)
    print(f'{kept.mean():.1%} of the points seen by more than {threshold} of '
          f'{len(views)} views -> {args.out}')


if __name__ == '__main__':
    main(tyro.cli(Args))
