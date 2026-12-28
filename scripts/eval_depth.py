"""Depth error and image quality of a model on the test views of a scene.

    python scripts/eval_depth.py --model matrixcity_aerial.ply \
        --scene data/matrixcity_aerial/test --out results/aerial.json

``--scene`` is a folder written by one of the ``scripts/data`` tools: a COLMAP
text scene plus ``depth_index.json``, which maps each image name to its ground
truth depth.
"""
import json
import os
import os.path as osp
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Literal, Optional

import imageio.v3 as iio
import numpy as np
import torch
import tyro
from tqdm import tqdm

from gard.datasets.depth import read_depth
from gard.datasets.scene import read_views
from gard.eval.median_depth import median_render_fn
from gard.eval.metrics import average, depth_metrics, masked_psnr
from gard.models.loader import load_model


@dataclass
class Args:
    model: str
    """Model file (.ply, .pt), or a CityGaussianV2 .ckpt."""
    scene: str
    """Test scene folder with images/, sparse/0/ and depth_index.json."""
    out: str
    """Output JSON file."""
    model_type: Literal['3dgs', 'citygaussianv2'] = '3dgs'
    transform: Optional[str] = None
    """CityGaussianV2 only: JSON similarity into the metric scene frame."""
    max_depth: float = 500.0
    """Prediction and ground truth are clipped to this depth (metres)."""
    max_views: int = 0
    """Score only the first N views (0 = all). For quick checks only."""
    workers: int = 4
    """Threads that read images and depth maps ahead of the GPU."""


def main(args: Args) -> None:
    from torchmetrics.image import (PeakSignalNoiseRatio,
                                    StructuralSimilarityIndexMeasure)
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

    with open(osp.join(args.scene, 'depth_index.json')) as f:
        index = json.load(f)
    views = read_views(args.scene)
    n_total = len(views)
    if args.max_views > 0:
        views = views[:args.max_views]
        warnings.warn(f'scoring {len(views)} of {n_total} views')

    psnr = PeakSignalNoiseRatio(data_range=1.0).cuda()
    ssim = StructuralSimilarityIndexMeasure(data_range=1.0).cuda()
    lpips = LearnedPerceptualImagePatchSimilarity(net_type='alex',
                                                  normalize=True).cuda()
    model = load_model(args.model, args.model_type, args.transform)
    render = (model.render_fn() if args.model_type == 'citygaussianv2'
              else median_render_fn(model))

    def read(view):
        image = iio.imread(osp.join(args.scene, 'images', view.name))[..., :3]
        path = osp.join(args.scene, index['root'], index['frames'][view.name])
        return image, read_depth(path, index['scale'])

    frames = []
    with ThreadPoolExecutor(args.workers) as pool:
        pending = []
        for i, view in enumerate(tqdm(views, desc='eval')):
            while len(pending) + i < min(len(views), i + args.workers + 2):
                pending.append(pool.submit(read, views[i + len(pending)]))
            image, gt_depth = pending.pop(0).result()
            size = (view.camera.height, view.camera.width)
            if image.shape[:2] != size or gt_depth.shape != size:
                raise ValueError(f'{view.name}: camera {size}, image '
                                 f'{image.shape[:2]}, depth {gt_depth.shape}')
            out = render(view.camera)
            rgb = out['rgb'].clamp(0, 1)
            target = torch.from_numpy(image.astype(np.float32) / 255.0).cuda()
            gt = torch.from_numpy(gt_depth).cuda()
            p, t = (x.permute(2, 0, 1)[None] for x in (rgb, target))
            frames.append({
                'name': view.name,
                'psnr': float(psnr(p, t)),
                'ssim': float(ssim(p, t)),
                'lpips': float(lpips(p, t)),
                'psnr_no_sky': masked_psnr(rgb, target, gt > 0),
                'expected_depth': depth_metrics(out['depth'], gt,
                                                args.max_depth),
                'median_depth': depth_metrics(out['median'], gt,
                                              args.max_depth),
            })

    if all(f['expected_depth'] is None for f in frames):
        raise SystemExit('no frame has ground-truth depth; check depth_index.json')
    no_sky = [f['psnr_no_sky'] for f in frames if f['psnr_no_sky'] is not None]
    result = {
        'model': osp.basename(args.model),
        'n_gaussians': len(model),
        'n_views': len(frames),
        'n_views_total': n_total,
        'max_depth': args.max_depth,
        'expected_depth': average([f['expected_depth'] for f in frames]),
        'median_depth': average([f['median_depth'] for f in frames]),
        **{k: float(np.mean([f[k] for f in frames]))
           for k in ('psnr', 'ssim', 'lpips')},
        'psnr_no_sky': float(np.mean(no_sky)) if no_sky else None,
        'frames': frames,
    }
    os.makedirs(osp.dirname(osp.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(result, f, indent=1)

    print(f"\n{result['model']}: {len(model):,} Gaussians, "
          f"{len(frames)} views")
    for key in ('expected_depth', 'median_depth'):
        m = result[key]
        print(f"  {key.replace('_', ' '):15s} AbsRel {m['abs_rel']:.4f}  "
              f"d<1.05 {m['d105']:.3f}  RMSE {m['rmse']:.2f} m")
    print(f"  PSNR {result['psnr']:.2f}  no sky {result['psnr_no_sky']:.2f}  "
          f"SSIM {result['ssim']:.3f}  LPIPS {result['lpips']:.3f}")
    print(f'  saved to {args.out}')


if __name__ == '__main__':
    main(tyro.cli(Args))
