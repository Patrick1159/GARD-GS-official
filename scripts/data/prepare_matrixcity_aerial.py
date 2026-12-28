"""MatrixCity Aerial Block_A as COLMAP text scenes, with a ground-truth depth index.

    python scripts/data/prepare_matrixcity_aerial.py \
        --poses MatrixCity/small_city/aerial/pose/block_A \
        --images MatrixCity/small_city/aerial \
        --depth MatrixCity/small_city_depth/aerial/test \
        --out data/matrixcity_aerial

Writes ``train/`` (1,063 views) and ``test/`` (163 views). Images are linked,
not copied. Poses are converted from OpenGL axes and units of 100 m to OpenCV
axes and metres.
"""
import json
import os
import os.path as osp
from dataclasses import dataclass

import numpy as np
import tyro

from gard.core.camera import Camera
from gard.datasets.scene import View, write_scene

UNIT = 100.0          # one pose unit in metres
DEPTH_SCALE = 0.01    # depth maps are in centimetres


@dataclass
class Args:
    poses: str
    """Folder with transforms_train.json and transforms_test.json."""
    images: str
    """Folder with train/ and test/ (block folders, optionally below x/)."""
    depth: str
    """Folder with the <block>_depth folders of the test split."""
    out: str


def find(kind: str, *candidates: str) -> str:
    for path in candidates:
        if osp.isfile(path):
            return osp.abspath(path)
    raise FileNotFoundError(f'{kind} not found, tried: {", ".join(candidates)}')


def main(args: Args) -> None:
    for split in ('train', 'test'):
        with open(osp.join(args.poses, f'transforms_{split}.json')) as f:
            meta = json.load(f)
        K = np.array([[meta['fl_x'], 0, meta['cx']],
                      [0, meta['fl_y'], meta['cy']], [0, 0, 1]], np.float64)
        scene = osp.join(args.out, split)
        os.makedirs(osp.join(scene, 'images'), exist_ok=True)

        views, depth_files = [], {}
        for frame in meta['frames']:
            # Frame numbers restart in every block, so the block joins the name.
            block, file = frame['file_path'].split('/')[-2:]
            stem = osp.splitext(file)[0]
            name = f'{block}__{stem}.png'
            source = find(
                'image',
                osp.join(args.images, split, 'x', block, f'{stem}.png'),
                osp.join(args.images, split, block, f'{stem}.png'))
            link = osp.join(scene, 'images', name)
            if osp.lexists(link):
                os.remove(link)
            os.symlink(source, link)

            c2w = np.array(frame['transform_matrix'], np.float64)
            c2w[:3, 1:3] *= -1          # OpenGL to OpenCV camera axes
            w2c = np.linalg.inv(c2w)
            w2c[:3, 3] *= UNIT
            views.append(View(name, Camera(w2c, K, meta['w'], meta['h'])))
            if split == 'test':
                path = find(
                    'depth',
                    osp.join(args.depth, 'x', f'{block}_depth', f'{stem}.exr'),
                    osp.join(args.depth, f'{block}_depth', f'{stem}.exr'))
                depth_files[name] = osp.relpath(path, osp.abspath(args.depth))

        write_scene(scene, views)
        if split == 'test':
            with open(osp.join(scene, 'depth_index.json'), 'w') as f:
                json.dump({'root': osp.abspath(args.depth),
                           'scale': DEPTH_SCALE, 'frames': depth_files},
                          f, indent=1)
        print(f'{split}: {len(views)} views -> {scene}')


if __name__ == '__main__':
    main(tyro.cli(Args))
