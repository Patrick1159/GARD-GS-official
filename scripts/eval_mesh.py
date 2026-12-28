"""Precision, recall and F1 of a mesh against a ground-truth point cloud.

    python scripts/eval_mesh.py --mesh results/aerial_mesh.ply \
        --gt Block_A.ply --gt-scale 100 \
        --crop assets/crop_volumes/matrixcity_aerial.json

Follows the Tanks and Temples evaluation in the form CityGaussianV2 uses for
city scenes: the ground truth is thinned to 0.35 m, and the distance threshold
is 1.5 times its mean nearest-neighbour spacing.
"""
import copy
import json
import os
import os.path as osp
from dataclasses import dataclass
from typing import Optional

import numpy as np
import open3d as o3d
import trimesh
import tyro

from gard.eval.pointcloud import CropVolume, read_ply_points, to_open3d


@dataclass
class Args:
    mesh: str
    gt: str
    """Ground-truth point cloud (.ply)."""
    crop: str
    """Crop volume JSON; mesh and ground truth are scored inside it."""
    gt_scale: float = 1.0
    """Ground-truth units to metres (100 for the MatrixCity point clouds)."""
    icp: bool = True
    """Align the mesh to the ground truth before scoring."""
    gt_voxel: float = 0.35
    out: Optional[str] = None
    """Output JSON file."""


def sample_surface(path: str) -> np.ndarray:
    """Evenly spaced surface samples, one per vertex plus one per face."""
    mesh = trimesh.load_mesh(path, process=False)
    n = len(mesh.vertices) + len(mesh.faces)
    points, _ = trimesh.sample.sample_surface_even(mesh, n, seed=0)
    if len(points) < n / 2:      # rejection removed too many: fill up
        extra, _ = trimesh.sample.sample_surface(mesh, n, seed=0)
        points = np.concatenate([points, extra])[:n]
    return np.asarray(points, np.float64)


def align(source, target, crop: CropVolume, tau: float) -> np.ndarray:
    """Three-stage ICP with scale, coarse to fine, as in Tanks and Temples."""

    def prepare(pcd, voxel, transform=None):
        pcd = copy.deepcopy(pcd)
        if transform is not None:
            pcd.transform(transform)
        inside = crop.contains(np.asarray(pcd.points))
        pcd = pcd.select_by_index(np.flatnonzero(inside))
        if voxel is not None:
            return pcd.voxel_down_sample(voxel)
        n, limit = len(pcd.points), 4_000_000
        return pcd.uniform_down_sample(int(round(n / limit))) if n > limit \
            else pcd

    reg = o3d.pipelines.registration
    T = np.eye(4)
    for voxel, distance in ((tau, 80 * tau), (tau / 2, 20 * tau),
                            (None, 2 * tau)):
        step = reg.registration_icp(
            prepare(source, voxel, T), prepare(target, voxel), distance,
            np.eye(4), reg.TransformationEstimationPointToPoint(True),
            reg.ICPConvergenceCriteria(1e-6, max_iteration=20))
        T = step.transformation @ T
    return T


def main(args: Args) -> None:
    crop = CropVolume(args.crop)
    gt = to_open3d(read_ply_points(args.gt, args.gt_scale))
    gt = gt.voxel_down_sample(args.gt_voxel)
    tau = 1.5 * float(np.mean(gt.compute_nearest_neighbor_distance()))

    def cropped(points):
        return to_open3d(points[crop.contains(points)])

    gt = cropped(np.asarray(gt.points))
    pred = cropped(sample_surface(args.mesh))
    if len(pred.points) == 0 or len(gt.points) == 0:
        raise SystemExit('nothing inside the crop volume; check --gt-scale')
    if args.icp:
        pred.transform(align(pred, gt, crop, tau))

    pred, gt = (p.voxel_down_sample(tau / 2) for p in (pred, gt))
    d_pred = np.asarray(pred.compute_point_cloud_distance(gt))
    d_gt = np.asarray(gt.compute_point_cloud_distance(pred))
    precision, recall = float((d_pred < tau).mean()), float((d_gt < tau).mean())
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)

    print(f'threshold {tau:.3f} m  precision {precision:.4f}  '
          f'recall {recall:.4f}  F1 {f1:.4f}')
    if args.out:
        os.makedirs(osp.dirname(osp.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w') as f:
            json.dump(dict(mesh=osp.basename(args.mesh), icp=args.icp,
                           threshold=tau, precision=precision, recall=recall,
                           f1=f1), f, indent=1)


if __name__ == '__main__':
    main(tyro.cli(Args))
