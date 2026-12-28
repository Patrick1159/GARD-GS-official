"""Mesh of a model: median depth of the training views fused in a TSDF volume.

    python scripts/extract_mesh.py --model matrixcity_aerial.ply \
        --scene data/matrixcity_aerial/train --out results/aerial_mesh.ply

GauU-Scene is fused at half resolution: add ``--scale 0.5``.
"""
import os
import os.path as osp
from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
import open3d as o3d
import torch
import tyro
from tqdm import tqdm

from gard.datasets.scene import read_views
from gard.eval.median_depth import median_render_fn
from gard.eval.tsdf import TSDFVolume, check_open3d, keep_largest_components
from gard.models.loader import load_model


@dataclass
class Args:
    model: str
    """Model file (.ply, .pt), or a CityGaussianV2 .ckpt."""
    scene: str
    """COLMAP text scene with the training cameras; images are not read."""
    out: str
    """Output mesh (.ply)."""
    scale: float = 1.0
    """Camera resolution factor. The paper uses 1 on MatrixCity, 0.5 on GauU-Scene."""
    model_type: Literal['3dgs', 'citygaussianv2'] = '3dgs'
    transform: Optional[str] = None
    """CityGaussianV2 only: JSON similarity into the metric scene frame."""
    voxel_size: float = 1.0
    sdf_trunc: float = 4.0
    max_depth: float = 500.0
    min_alpha: float = 0.5
    """Pixels with a lower rendered opacity get no depth."""
    components: int = 50
    """Number of connected components to keep."""
    max_views: int = 0
    """Fuse only N evenly spaced views (0 = all). For quick checks only."""


def mesh_render_fn(gs):
    """Renderer with the depth cuts used for fusion: 768 between 30 m and 1 km.

    The median depth is computed in 2 x 2 crops, which keeps the 769 depth
    layers of a frame in memory and is how the meshes of the paper were made.
    """
    bounds = np.concatenate([[0.1], np.geomspace(30.0, 1000.0, 769)])
    full = gs.render_fn()
    cropped = median_render_fn(gs, bounds=bounds, refine=1)

    def render(cam):
        out = full(cam)
        W, H = cam.width, cam.height
        out['median'] = torch.cat([
            torch.cat([cropped(cam.crop(x0, y0, x1, y1))['median']
                       for x0, x1 in ((0, W // 2), (W // 2, W))], 1)
            for y0, y1 in ((0, H // 2), (H // 2, H))])
        return out

    return render


def main(args: Args) -> None:
    check_open3d()
    views = read_views(args.scene, scale=args.scale)
    if 0 < args.max_views < len(views):
        keep = np.linspace(0, len(views) - 1, args.max_views).round()
        views = [views[int(i)] for i in keep]
        print(f'WARNING: fusing {len(views)} views only')

    model = load_model(args.model, args.model_type, args.transform)
    render = (model.render_fn() if args.model_type == 'citygaussianv2'
              else mesh_render_fn(model))
    volume = TSDFVolume(args.voxel_size, args.sdf_trunc, args.max_depth)
    for view in tqdm(views, desc='fuse'):
        out = render(view.camera)
        rgb = (out['rgb'].clamp(0, 1) * 255).byte().cpu().numpy()
        depth = torch.where(out['alpha'] < args.min_alpha, 0.0, out['median'])
        depth = torch.nan_to_num(depth, 0.0, 0.0, 0.0).float().cpu().numpy()
        volume.integrate(rgb, depth, view.camera)

    mesh = keep_largest_components(volume.extract(), args.components)
    if len(mesh.vertices) == 0:
        raise SystemExit('the fused mesh is empty; check the cameras')
    os.makedirs(osp.dirname(osp.abspath(args.out)), exist_ok=True)
    o3d.io.write_triangle_mesh(args.out, mesh)
    print(f'{len(mesh.vertices):,} vertices, {len(mesh.triangles):,} '
          f'triangles -> {args.out}')


if __name__ == '__main__':
    main(tyro.cli(Args))
