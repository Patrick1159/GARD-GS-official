"""Official CityGaussianV2 checkpoints (2D Gaussian surfels) under our protocol.

CityGaussianV2 trains in its own coordinate frame. The checkpoint is moved into
the metric frame of the evaluation data with a similarity
``x_metric = s * R @ x_ckpt + t``, then rendered with gsplat's 2DGS rasteriser.
"""
import json
import math
import pickle
import types
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from gard.core.camera import Camera
from gard.datasets.scene import rotmat_to_qvec

_PREFIX = 'gaussian_model.gaussians.'
_FALLBACK_TILES = 4


class _Stub:
    """Stands in for classes of the CityGaussian code base, which is not needed."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass

    def __call__(self, *args, **kwargs):
        return _Stub()


class _Unpickler(pickle.Unpickler):
    """Resolves torch, numpy and basic containers; everything else is a stub.

    A Lightning checkpoint pickles its training configuration next to the
    weights. Only the weights are used, so unknown classes are never imported.
    """

    _BUILTINS = {'set', 'frozenset', 'slice', 'range', 'complex', 'bytearray'}

    def find_class(self, module, name):
        if (module, name) in {
            ('collections', 'OrderedDict'), ('collections', 'defaultdict'),
            ('torch', 'Size'), ('torch', 'device'),
            ('torch._utils', '_rebuild_tensor_v2'),
            ('torch._utils', '_rebuild_parameter'),
        } or (module == 'torch' and
              (name.endswith('Storage') or
               isinstance(getattr(torch, name, None), torch.dtype))) or (
                   module == 'builtins' and name in self._BUILTINS):
            return super().find_class(module, name)
        return type(name, (_Stub,), {'__module__': module})


def _load_state_dict(path: str) -> dict:
    module = types.ModuleType('pickle')
    module.Unpickler, module.load = _Unpickler, pickle.load
    return torch.load(path, map_location='cpu', mmap=True, weights_only=False,
                      pickle_module=module)['state_dict']


def _quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product of wxyz quaternions, a [4], b [N, 4]."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], -1)


def _sh_rotation(R: np.ndarray, n_coeffs: int) -> torch.Tensor:
    """Matrix M such that coefficients M @ c describe the field c rotated by R.

    Solved as Y(d) M = Y(R^T d) on random directions, in gsplat's own SH basis.
    """
    from gsplat.cuda._torch_impl import _eval_sh_bases_fast
    generator = torch.Generator().manual_seed(0)
    d = F.normalize(torch.randn(4096, 3, generator=generator,
                                dtype=torch.float64), dim=-1)
    Y = _eval_sh_bases_fast(n_coeffs, d.float()).double()
    Y_rot = _eval_sh_bases_fast(
        n_coeffs, (d @ torch.as_tensor(R, dtype=torch.float64)).float()).double()
    M = torch.linalg.lstsq(Y, Y_rot).solution
    residual = (Y @ M - Y_rot).abs().max().item()
    if residual > 1e-4:
        raise RuntimeError(f"SH rotation fit failed (residual {residual:.1e})")
    return M.float()


class CityGaussianV2:
    """2DGS surfels of a CityGaussianV2 checkpoint, in the metric scene frame.

    ``transform`` is a JSON file with keys ``s``, ``R`` and ``t``.
    """

    def __init__(self, path: str, transform: str):
        with open(transform) as f:
            T = json.load(f)
        s = float(T['s'])
        R = np.asarray(T['R'], np.float64)
        t = np.asarray(T['t'], np.float64)
        sd = {k[len(_PREFIX):]: v for k, v in _load_state_dict(path).items()
              if k.startswith(_PREFIX)}

        self.means = (s * sd['means'].double() @ torch.from_numpy(R).T +
                      torch.from_numpy(t)).float()
        self.quats = _quat_mul(
            torch.as_tensor(rotmat_to_qvec(R), dtype=torch.float32),
            F.normalize(sd['rotations'].float(), dim=-1))
        self.scales = torch.exp(sd['scales'].float() + math.log(s))
        self.opacities = torch.sigmoid(sd['opacities'].float().reshape(-1))
        coeffs = torch.cat([sd['shs_dc'], sd['shs_rest']], dim=1).float()
        n_coeffs = coeffs.shape[1]
        if n_coeffs > 1 and not np.allclose(R, np.eye(3)):
            coeffs = torch.einsum('jk,nkc->njc', _sh_rotation(R, n_coeffs),
                                  coeffs)
        self.colors = coeffs
        self.sh_degree = int(round(math.sqrt(n_coeffs))) - 1

    def __len__(self) -> int:
        return self.means.shape[0]

    def render_fn(self, device: str = 'cuda') -> Callable[[Camera], dict]:
        """``render(camera)`` giving ``rgb``, ``depth``, ``median`` and ``alpha``.

        ``depth`` is the expected depth, defined as for 3D Gaussians; ``median``
        is the median depth of gsplat's 2DGS rasteriser, which is the depth
        CityGaussianV2 itself uses.
        """
        from gsplat.rendering import rasterization_2dgs
        dev = torch.device(device)
        scales = self.scales
        if scales.shape[1] == 2:            # surfels have no third axis
            scales = F.pad(scales, (0, 1))
        params = [x.to(dev) for x in (
            self.means, F.normalize(self.quats, dim=-1), scales,
            self.opacities, self.colors)]

        def rasterize(cam: Camera) -> dict:
            viewmat = torch.from_numpy(cam.w2c).float().to(dev)
            K = torch.from_numpy(cam.K).float().to(dev)
            out, alpha, _, _, _, median, _ = rasterization_2dgs(
                *params, viewmat[None], K[None], cam.width, cam.height,
                sh_degree=self.sh_degree, render_mode='RGB+ED')
            return {'rgb': out[0, ..., :3], 'depth': out[0, ..., 3],
                    'median': median[0, ..., 0], 'alpha': alpha[0, ..., 0]}

        @torch.no_grad()
        def render(cam: Camera) -> dict:
            try:
                return rasterize(cam)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
            # Views with many large surfels do not fit in one pass at full
            # resolution. Cropped cameras are exact for 2DGS up to rounding.
            n = _FALLBACK_TILES
            xs = np.linspace(0, cam.width, n + 1).round().astype(int)
            ys = np.linspace(0, cam.height, n + 1).round().astype(int)
            rows = []
            for y0, y1 in zip(ys[:-1], ys[1:]):
                tiles = [rasterize(cam.crop(x0, y0, x1, y1))
                         for x0, x1 in zip(xs[:-1], xs[1:])]
                rows.append({k: torch.cat([t[k] for t in tiles], 1)
                             for k in tiles[0]})
            return {k: torch.cat([r[k] for r in rows], 0) for k in rows[0]}

        return render
