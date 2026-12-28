"""Render a model to images, depth maps or a video.

Orbit around the scene; needs nothing but the model file:

    python scripts/render.py --model matrixcity_aerial.ply --out renders/orbit \
        --video

The cameras of a COLMAP text scene:

    python scripts/render.py --model matrixcity_aerial.ply --out renders/test \
        --scene data/matrixcity_aerial/test --depth
"""
import os
import os.path as osp
from dataclasses import dataclass
from typing import List, Optional

import imageio.v2 as imageio
import numpy as np
import torch
import tyro
from tqdm import tqdm

from gard.core.camera import Camera
from gard.core.gaussian import Gaussian
from gard.datasets.scene import View, read_views


@dataclass
class Args:
    model: str
    """Model file (.ply or .pt)."""
    out: str
    """Output folder."""
    scene: Optional[str] = None
    """COLMAP text scene whose cameras are rendered. Default: an orbit."""
    scale: float = 1.0
    """Resolution factor for the cameras of --scene."""
    depth: bool = False
    """Also save the expected depth as float32 .npy, in metres."""
    video: bool = False
    """Write video.mp4 instead of single images."""
    fps: int = 30
    frames: int = 240
    """Number of orbit views."""
    radius: Optional[float] = None
    """Orbit radius in metres. Default: 60% of the horizontal scene extent."""
    elevation: float = 35.0
    """Height of the orbit camera above the horizon, in degrees."""
    width: int = 1920
    height: int = 1080
    fov: float = 50.0
    """Horizontal field of view of the orbit camera, in degrees."""


def look_at(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """World-to-camera transform for a z-up world and OpenCV camera axes."""
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    w2c = np.eye(4)
    w2c[:3, :3] = np.stack([right, np.cross(forward, right), forward])
    w2c[:3, 3] = -w2c[:3, :3] @ eye
    return w2c


def orbit(gs: Gaussian, args: Args) -> List[View]:
    if not 0 < args.elevation < 90:
        raise SystemExit('--elevation must lie between 0 and 90 degrees')
    means = gs.means.numpy()
    low, center, high = np.percentile(means, [2, 50, 98], axis=0)
    radius = args.radius or 0.6 * float((high - low)[:2].max())
    focal = 0.5 * args.width / np.tan(np.radians(args.fov) / 2)
    K = [[focal, 0, args.width / 2], [0, focal, args.height / 2], [0, 0, 1]]
    elevation = np.radians(args.elevation)
    views = []
    for i in range(args.frames):
        a = 2 * np.pi * i / args.frames
        offset = radius * np.array([np.cos(a) * np.cos(elevation),
                                    np.sin(a) * np.cos(elevation),
                                    np.sin(elevation)])
        views.append(View(f'{i:04d}.png', Camera(
            look_at(center + offset, center), K, args.width, args.height)))
    return views


def main(args: Args) -> None:
    gs = Gaussian.load(args.model)
    views = read_views(args.scene, args.scale) if args.scene else orbit(gs, args)
    render = gs.render_fn()
    os.makedirs(args.out, exist_ok=True)
    writer = None
    if args.video:
        writer = imageio.get_writer(osp.join(args.out, 'video.mp4'),
                                    fps=args.fps, macro_block_size=8)
    for view in tqdm(views, desc='render'):
        out = render(view.camera)
        rgb = (out['rgb'].clamp(0, 1) * 255).round().to(torch.uint8)
        rgb = rgb.cpu().numpy()
        stem = osp.join(args.out, osp.splitext(view.name)[0])
        os.makedirs(osp.dirname(stem), exist_ok=True)
        if writer is not None:
            writer.append_data(rgb)
        else:
            imageio.imwrite(stem + '.png', rgb)
        if args.depth:
            np.save(stem + '.npy', out['depth'].cpu().numpy())
    if writer is not None:
        writer.close()
    print(f'{len(views)} views of {len(gs):,} Gaussians -> {args.out}')


if __name__ == '__main__':
    main(tyro.cli(Args))
