"""Median depth of a 3D Gaussian model.

The median depth of a pixel is the depth at which the accumulated opacity
A(z) along its ray reaches half of its final value. gsplat does not return it
for 3D Gaussians, so it is computed here from A(z) sampled at a set of depth
cuts:

1. A(z_k) is rendered directly. Give every Gaussian the "colour" 1 if its
   centre is nearer than z_k and 0 otherwise; the rendered value of that channel
   is then the opacity accumulated in front of z_k.
2. The cut interval in which A crosses half of its final value is found per
   pixel, and the depth is interpolated linearly inside it.

Sampling A at thousands of cuts is slow, so the cuts are visited coarse to
fine: every ``refine``-th cut first, then only the fine cuts inside the coarse
intervals that some pixel crosses. Because A never decreases, this gives the
same result as rendering all fine cuts.
"""
import math
from typing import Callable, Iterator, List, Tuple

import numpy as np
import torch

from gard.core.camera import Camera
from gard.core.gaussian import Gaussian

# Protocol of the paper: 96 coarse x 21 fine = 2016 intervals, 0.1 m to 1 km.
DEPTH_MIN, DEPTH_MAX, N_COARSE, REFINE = 0.1, 1000.0, 96, 21

CHANNELS_PER_PASS = 32       # channels rasterised at once inside gsplat
MAX_COLOR_BYTES = 2**30      # limit for the [N, channels] indicator tensor
MAX_OUTPUT_BYTES = 2**30     # limit for one [channels, H, W] render
MAX_COARSE_BYTES = 4 * 2**30  # limit for the coarse [cuts, H, W] buffer
PIXEL_CHUNK = 1 << 19

# cum_iter(js) yields (offset into js, A at cuts js[offset:offset+k] [k, H, W])
CumIter = Callable[[List[int]], Iterator[Tuple[int, torch.Tensor]]]


def default_bounds() -> np.ndarray:
    """Depth cuts used for every depth number in the paper."""
    return np.geomspace(DEPTH_MIN, DEPTH_MAX, N_COARSE * REFINE + 1)


def coarse_indices(n_fine: int, refine: int) -> np.ndarray:
    """Indices of the coarse cuts [0, r, 2r, ..., n_fine]; the end is included."""
    if n_fine < 1 or refine < 1:
        raise ValueError(f"need n_fine, refine >= 1, got {n_fine}, {refine}")
    return np.asarray(list(range(0, n_fine, refine)) + [n_fine], np.int64)


def _check_bounds(bounds) -> np.ndarray:
    b = np.asarray(bounds, np.float64).ravel()
    if b.size < 2 or (np.diff(b) <= 0).any():
        raise ValueError("depth cuts must be strictly increasing")
    return b


def _cummax_(x: torch.Tensor) -> torch.Tensor:
    """In-place torch.cummax along dim 0, without its index tensor."""
    for k in range(1, x.shape[0]):
        torch.maximum(x[k], x[k - 1], out=x[k])
    return x


def _interpolate(z0, z1, a0, a1, target):
    """Depth in [z0, z1] where A, linear from a0 to a1, equals target (float64)."""
    a0, a1 = a0.double(), a1.double()
    den = a1 - a0
    frac = torch.where(den > 0, (target.double() - a0) /
                       torch.where(den > 0, den, torch.ones_like(den)),
                       torch.zeros_like(den))
    return z0 + frac * (z1 - z0)


def median_from_cumulative(bounds, cum: torch.Tensor) -> torch.Tensor:
    """Median depth from A sampled at every cut.

    Args:
        bounds: [S+1] increasing depth cuts.
        cum: [S, ...] with cum[k] = A(bounds[k+1]), non-decreasing in k.

    Returns:
        [...] float32 depth, 0 where the final opacity is ~0.
    """
    b = _check_bounds(bounds)
    S = b.size - 1
    if cum.shape[0] != S:
        raise ValueError(f"cum has {cum.shape[0]} cuts, expected {S}")
    flat = cum.reshape(S, -1)
    z = torch.as_tensor(b, dtype=torch.float64, device=cum.device)
    out = torch.empty(flat.shape[1], dtype=torch.float32, device=cum.device)
    for p0 in range(0, flat.shape[1], PIXEL_CHUNK):
        c = flat[:, p0:p0 + PIXEL_CHUNK].float()
        final = c[-1]
        target = 0.5 * final
        a = torch.cat([torch.zeros_like(c[:1]), c], 0)
        j = (a < target[None]).sum(0).clamp(max=S)       # first cut >= target
        j0 = (j - 1).clamp(min=0)
        d = _interpolate(z[j0], z[j], a.gather(0, j0[None])[0],
                         a.gather(0, j[None])[0], target)
        out[p0:p0 + PIXEL_CHUNK] = torch.where(final > 1e-8, d,
                                               torch.zeros_like(d)).float()
    return out.reshape(cum.shape[1:])


def median_coarse_to_fine(bounds, refine: int, cum_iter: CumIter,
                          shape: Tuple[int, int], device) -> torch.Tensor:
    """Median depth [H, W] from A evaluated on demand at a subset of the cuts.

    Identical to rendering every cut and calling
    :func:`median_from_cumulative`, see the module docstring.
    """
    b = _check_bounds(bounds)
    ci = coarse_indices(b.size - 1, refine)
    Sc = len(ci) - 1
    H, W = shape
    n = H * W

    # Pass 1: coarse cuts.
    cum = torch.empty(Sc, H, W, dtype=torch.float32, device=device)
    for k0, block in cum_iter(ci[1:].tolist()):
        cum[k0:k0 + block.shape[0]] = block
        del block
    _cummax_(cum)
    if refine == 1:
        return median_from_cumulative(b, cum)

    # Per pixel: fine indices (lo, hi) of the coarse interval that is crossed,
    # and A at both ends.
    z = torch.as_tensor(b, dtype=torch.float64, device=device)
    ci_t = torch.as_tensor(ci, dtype=torch.long, device=device)
    flat = cum.reshape(Sc, -1)
    target = 0.5 * flat[-1]
    valid = flat[-1] > 1e-8
    lo = torch.zeros(n, dtype=torch.long, device=device)
    hi = torch.zeros_like(lo)
    a_lo = torch.zeros(n, dtype=torch.float32, device=device)
    a_hi = torch.zeros_like(a_lo)
    for p0 in range(0, n, PIXEL_CHUNK):
        s = slice(p0, p0 + PIXEL_CHUNK)
        f, tg = flat[:, s], target[s]
        J = ((f < tg[None]).sum(0) + (tg > 0)).clamp(min=1, max=Sc)
        a_lo[s] = torch.where(J > 1, f.gather(0, (J - 2).clamp(min=0)[None])[0],
                              torch.zeros_like(f[0]))
        a_hi[s] = f.gather(0, (J - 1)[None])[0]
        lo[s], hi[s] = ci_t[J - 1], ci_t[J]
    lo, hi = lo * valid, hi * valid
    del flat, cum

    # Pass 2: the fine cuts strictly inside the crossed coarse intervals.
    crossed = torch.unique(torch.bucketize(lo[valid], ci_t[:-1])).tolist()
    js = [j for m in crossed for j in range(int(ci[m]) + 1, int(ci[m + 1]))]
    lo2, hi2, tg2 = lo.view(H, W), hi.view(H, W), target.view(H, W)
    run = a_lo.view(H, W).clone()       # running maximum of A in the interval
    a0 = run.clone()                    # last value below the target
    a1 = torch.full_like(run, float('inf'))   # first value reaching the target
    count = torch.zeros(H, W, dtype=torch.long, device=device)
    neg, pos = torch.full_like(run, -float('inf')), a1.clone()
    for j0, block in (cum_iter(js) if js else ()):
        for i in range(block.shape[0]):
            j = js[j0 + i]
            inside = (lo2 < j) & (j < hi2)
            run = torch.maximum(run, torch.where(inside, block[i], neg))
            below = inside & (run < tg2)
            count += below
            a0 = torch.maximum(a0, torch.where(below, run, neg))
            a1 = torch.minimum(a1, torch.where(inside & ~below, run, pos))
        del block
    a1 = torch.where(torch.isinf(a1), a_hi.view(H, W), a1)

    k = (lo2 + count).reshape(-1)
    d = _interpolate(z[k], z[k + 1], a0.reshape(-1), a1.reshape(-1), target)
    return torch.where(valid, d, torch.zeros_like(d)).float().reshape(H, W)


def _row_bands(n_coarse: int, height: int, width: int) -> List[Tuple[int, int]]:
    """Split the rows so that the coarse buffer of each band stays in budget."""
    need = 4 * n_coarse * height * width
    if need <= MAX_COARSE_BYTES:
        return [(0, height)]
    rows = math.ceil(height / math.ceil(need / MAX_COARSE_BYTES))
    rows = max(16, math.ceil(rows / 16) * 16)
    return [(y, min(height, y + rows)) for y in range(0, height, rows)]


def median_render_fn(gs: Gaussian, device: str = 'cuda', bounds=None,
                     refine: int = REFINE) -> Callable[[Camera], dict]:
    """Like :meth:`Gaussian.render_fn`, with ``median`` [H, W] added to the dict.

    The whole model stays on the GPU; the released models need about 6 GB at
    full resolution.
    """
    from gsplat.rendering import rasterization

    b = _check_bounds(default_bounds() if bounds is None else bounds)
    n_cuts = b.size - 1
    n_coarse = len(coarse_indices(n_cuts, refine)) - 1
    p = gs.activated(device)
    geometry = (p['means'], p['quats'], p['scales'], p['opacities'])
    # Upper edge of interval k; the last one also takes everything beyond it.
    edges = torch.cat([torch.tensor(b[1:-1], dtype=torch.float32),
                       torch.tensor([float('inf')])]).to(device)

    def whole_chunks(n: int) -> int:
        return max(CHANNELS_PER_PASS, n // CHANNELS_PER_PASS * CHANNELS_PER_PASS)

    max_color_channels = whole_chunks(MAX_COLOR_BYTES // (4 * max(1, len(gs))))

    @torch.no_grad()
    def render(camera: Camera) -> dict:
        H, W = camera.height, camera.width
        viewmat = gs.viewmat(camera, device)
        K = torch.from_numpy(camera.K).float().to(device)
        out, alpha, _ = rasterization(
            *geometry, p['colors'], viewmat[None], K[None], W, H,
            sh_degree=p['sh_degree'], render_mode='RGB+ED')
        result = {'rgb': out[0, ..., :3], 'depth': out[0, ..., 3],
                  'alpha': alpha[0, ..., 0]}
        del out

        z = p['means'] @ viewmat[2, :3] + viewmat[2, 3]
        step = min(max_color_channels, n_cuts,
                   whole_chunks(MAX_OUTPUT_BYTES // (4 * H * W)))

        def cum_iter_rows(y0, y1):
            def cum_iter(js):
                for k0 in range(0, len(js), step):
                    e = edges[torch.as_tensor(js[k0:k0 + step],
                                              device=device) - 1]
                    in_front = (z[:, None] < e[None]).float()
                    # Always the full-frame camera: gsplat clamps the projection
                    # Jacobian by image size, so a cropped camera would change
                    # the footprints of Gaussians outside the crop.
                    cum, _, _ = rasterization(
                        *geometry, in_front, viewmat[None], K[None], W, H,
                        sh_degree=None, render_mode='RGB',
                        channel_chunk=CHANNELS_PER_PASS)
                    yield k0, cum[0].permute(2, 0, 1)[:, y0:y1]
            return cum_iter

        result['median'] = torch.cat([
            median_coarse_to_fine(b, refine, cum_iter_rows(y0, y1),
                                  (y1 - y0, W), device)
            for y0, y1 in _row_bands(n_coarse, H, W)])
        return result

    return render
