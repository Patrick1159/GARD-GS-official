"""Per-frame depth and image metrics, computed on the GPU in float64.

Conventions shared by every number in the paper:

- A pixel is scored when the ground truth has a depth there. Holes in the
  prediction (depth 0) are scored as errors: AbsRel 1, delta failed.
- Prediction and ground truth are both clipped to ``max_depth`` (500 m).
- Scene averages weight every frame equally.
"""
from typing import Dict, List, Optional

import numpy as np
import torch

DEPTH_KEYS = ('abs_rel', 'abs_rel_median', 'rmse', 'mae', 'd105', 'd125',
              'valid_ratio')


def depth_metrics(pred: torch.Tensor, gt: torch.Tensor,
                  max_depth: float = 500.0) -> Optional[Dict[str, float]]:
    """Depth errors of one frame, or None if the frame has no ground truth.

    ``abs_rel`` mean of |p - g| / g; ``abs_rel_median`` its median; ``rmse`` and
    ``mae`` in scene units; ``d105`` / ``d125`` share of pixels with
    max(p / g, g / p) below 1.05 / 1.25; ``valid_ratio`` share of pixels scored.
    """
    if pred.shape != gt.shape:
        raise ValueError(f"shape mismatch: {pred.shape} vs {gt.shape}")
    mask = gt > 0
    if not mask.any():
        return None
    p = pred[mask].double().clamp(max=max_depth)
    g = gt[mask].double().clamp(max=max_depth)
    if (p < 0).any():
        raise ValueError("negative predicted depth")
    err = (p - g).abs()
    rel = err / g
    ratio = torch.maximum(p / g, g / p)     # p = 0 gives inf: delta fails
    ordered = rel.sort().values
    n = ordered.numel()
    median = 0.5 * (ordered[(n - 1) // 2] + ordered[n // 2])
    values = torch.stack([
        rel.mean(), median, (err**2).mean().sqrt(), err.mean(),
        (ratio < 1.05).double().mean(), (ratio < 1.25).double().mean(),
        mask.double().mean()
    ]).tolist()
    return dict(zip(DEPTH_KEYS, values))


def masked_psnr(pred: torch.Tensor, target: torch.Tensor,
                mask: torch.Tensor) -> Optional[float]:
    """PSNR of [H, W, 3] images in [0, 1] over the pixels in ``mask``."""
    if not mask.any():
        return None
    mse = float(((pred[mask].double() - target[mask].double())**2).mean())
    return 100.0 if mse <= 0 else float(10.0 * np.log10(1.0 / mse))


def average(frames: List[Optional[Dict[str, float]]]) -> Dict[str, float]:
    """Equal-weight mean over frames; frames without ground truth are skipped.

    ``n_frames`` reports how many frames entered the mean.
    """
    scored = [f for f in frames if f is not None]
    out = {k: float(np.mean([f[k] for f in scored])) if scored else None
           for k in DEPTH_KEYS}
    out['n_frames'] = len(scored)
    return out
