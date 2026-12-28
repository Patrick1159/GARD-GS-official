"""Gaussian Splatting model: file IO and gsplat rendering.

:class:`Gaussian` wraps a splat model (positions, rotations, scales, opacities
and all SH bands) and provides loading, saving and rendering.
"""
import math
import os
import os.path as osp
from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from gard.core import pose as _pose
from gard.core.camera import Camera

# ---------------------------------------------------------------------------
# File formats
# ---------------------------------------------------------------------------


def _load_ply(path: str) -> dict:
    """Load a standard 3DGS .ply into a dict of raw (pre-activation) tensors.

    Properties: x y z | f_dc_{0..2} | f_rest_* | opacity | scale_{0..2} |
    rot_{0..3} (wxyz). ``f_rest`` is colour-major on disk (all R, all G, all B)
    and becomes [N, K-1, 3] here.
    """
    from plyfile import PlyData
    v = PlyData.read(path)['vertex']

    def columns(*names):
        return np.stack([np.asarray(v[n]) for n in names],
                        axis=1).astype(np.float32)

    n = len(v)
    rest = sorted(
        (p.name for p in v.properties if p.name.startswith('f_rest_')),
        key=lambda s: int(s.split('_')[-1]))
    if rest:
        f_rest = columns(*rest).reshape(n, 3, len(rest) // 3)
        sh_rest = torch.from_numpy(
            np.ascontiguousarray(f_rest.transpose(0, 2, 1)))
    else:
        sh_rest = torch.zeros(n, 0, 3)

    return dict(
        means=torch.from_numpy(columns('x', 'y', 'z')),
        quats=torch.from_numpy(columns('rot_0', 'rot_1', 'rot_2', 'rot_3')),
        scales=torch.from_numpy(columns('scale_0', 'scale_1', 'scale_2')),
        opacities=torch.from_numpy(columns('opacity')[:, 0]),
        sh0=torch.from_numpy(columns('f_dc_0', 'f_dc_1',
                                     'f_dc_2')).unsqueeze(1),
        shN=sh_rest)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def _apply_transform(c2w: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Apply a scene transform to a camera-to-world pose, rotation re-normalised."""
    c2w_t = np.einsum("nij, ki -> nkj", c2w[None], T)[0]
    scaling = np.linalg.norm(c2w_t[0, :3])
    if scaling > 1e-8:
        c2w_t[:3, :3] /= scaling
    return c2w_t


@dataclass
class Gaussian:
    """3D Gaussian model. All tensors are stored *before* activation:

    - ``means``     [N, 3]      positions
    - ``quats``     [N, 4]      quaternions (wxyz), not normalised
    - ``scales``    [N, 3]      log scales
    - ``opacities`` [N]         logit opacities
    - ``sh0``       [N, 1, 3]   DC spherical-harmonic coefficients
    - ``shN``       [N, K-1, 3] higher-band SH coefficients (K-1 may be 0)
    - ``transform`` [4, 4]      scene transform applied to every camera pose
      before rendering (identity for the released models)
    """

    means: torch.Tensor
    quats: torch.Tensor
    scales: torch.Tensor
    opacities: torch.Tensor
    sh0: torch.Tensor
    shN: torch.Tensor
    transform: np.ndarray = field(
        default_factory=lambda: np.eye(4, dtype=np.float64))

    _TENSORS = ('means', 'quats', 'scales', 'opacities', 'sh0', 'shN')

    def __len__(self) -> int:
        return self.means.shape[0]

    def to(self, device: str) -> "Gaussian":
        """Copy with every tensor on ``device``."""
        return replace(
            self, **{k: getattr(self, k).to(device) for k in self._TENSORS})

    # -- IO ----------------------------------------------------------------

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "Gaussian":
        """Load a ``.ply`` or gsplat-style ``.pt`` file.

        A ``.pt`` file holds ``{'splats': {...}, 'transform': ...}``. It is read
        with ``weights_only=True``, so a checkpoint cannot execute code.
        """
        suffix = osp.splitext(path)[1].lower()
        if suffix == '.ply':
            gs = cls(**_load_ply(path))
        elif suffix == '.pt':
            ckpt = torch.load(path, map_location='cpu', weights_only=True)
            splats = ckpt['splats']
            tensors = {k: splats[k].detach() for k in cls._TENSORS[:-1]}
            tensors['shN'] = splats.get(
                'shN', torch.zeros(len(splats['means']), 0, 3)).detach()
            transform = np.asarray(ckpt.get('transform', torch.eye(4)),
                                   dtype=np.float64)
            gs = cls(**tensors, transform=transform)
        else:
            raise ValueError(
                f"Unsupported model format {suffix!r}: use .ply or .pt")
        return gs.to(device)

    def save(self, path: str) -> None:
        """Save to ``.ply`` or ``.pt`` (chosen by the suffix).

        Only ``.pt`` keeps ``transform``; ``.ply`` refuses a non-identity one.
        """
        suffix = osp.splitext(path)[1].lower()
        if suffix not in ('.ply', '.pt'):
            raise ValueError(
                f"Unsupported model format {suffix!r}: use .ply or .pt")
        if suffix != '.pt' and not np.allclose(self.transform, np.eye(4)):
            raise ValueError(f"{suffix} cannot store the scene transform; "
                             "save to .pt instead")
        os.makedirs(osp.dirname(osp.abspath(path)), exist_ok=True)
        cpu = self.to('cpu')
        if suffix == '.pt':
            torch.save(
                {
                    'splats': {k: getattr(cpu, k) for k in self._TENSORS},
                    'transform': torch.from_numpy(np.asarray(self.transform)),
                }, path)
        else:
            from gsplat import export_splats
            export_splats(
                **{k: getattr(cpu, k) for k in self._TENSORS},
                format='ply',
                save_to=path)

    # -- Rendering ---------------------------------------------------------

    def activated(self, device: str) -> dict:
        """Activated float32 tensors on ``device``, as gsplat expects them."""
        dev = torch.device(device)
        colors = torch.cat([self.sh0, self.shN], dim=-2).float().to(dev)
        return dict(
            means=self.means.float().to(dev),
            quats=F.normalize(self.quats.float(), p=2, dim=-1).to(dev),
            scales=torch.exp(self.scales.float()).to(dev),
            opacities=torch.sigmoid(self.opacities.float()).to(dev),
            colors=colors,
            sh_degree=int(math.sqrt(colors.shape[-2]) - 1))

    def viewmat(self, camera: Camera, device: str) -> torch.Tensor:
        """World-to-camera matrix [4, 4] with the scene transform applied."""
        c2w = _apply_transform(
            _pose.to_mat44(_pose.pose_inverse(camera.w2c)), self.transform)
        return torch.from_numpy(c2w).float().to(device).inverse()

    def render_fn(self, device: str = "cuda") -> Callable:
        """Return ``render(camera) -> dict`` with the model resident on ``device``.

        The dict holds ``rgb`` [H, W, 3], ``depth`` [H, W] (expected depth: the
        opacity-weighted mean depth of the Gaussians, 0 where nothing is hit)
        and ``alpha`` [H, W].
        """
        from gsplat.rendering import rasterization
        p = self.activated(device)

        @torch.no_grad()
        def render(camera: Camera) -> dict:
            K = torch.from_numpy(camera.K).float().to(device)
            out, alpha, _ = rasterization(
                p['means'], p['quats'], p['scales'], p['opacities'],
                p['colors'], self.viewmat(camera, device)[None], K[None],
                camera.width, camera.height, sh_degree=p['sh_degree'],
                render_mode='RGB+ED')
            return {'rgb': out[0, ..., :3], 'depth': out[0, ..., 3],
                    'alpha': alpha[0, ..., 0]}

        return render

    def render(self, camera: Camera, device: str = "cuda") -> dict:
        """Render one view. Use :meth:`render_fn` to render many."""
        return self.render_fn(device)(camera)
