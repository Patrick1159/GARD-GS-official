"""Ground-truth depth maps on disk."""
import os

import numpy as np

os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR', '1')   # read when cv2 loads

EXR_INVALID = 65504.0   # largest half float, marks "no depth" in MatrixCity


def decode_depth(raw: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Raw array [H, W] or [H, W, C] to float32 depth, 0 = no ground truth."""
    d = np.asarray(raw)
    if d.ndim == 3:
        d = d[..., 0]
    d = d.astype(np.float32, copy=True)
    d[~np.isfinite(d) | (d >= EXR_INVALID) | (d <= 0)] = 0.0
    if scale != 1.0:
        d *= np.float32(scale)
    return d


def read_depth(path: str, scale: float = 1.0) -> np.ndarray:
    """Read an .exr (MatrixCity) or .npz (:func:`write_depth`) depth map."""
    if path.endswith('.npz'):
        with np.load(path) as f:
            return decode_depth(f['depth'], scale)
    import cv2
    raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise OSError(f'cannot read depth map {path}')
    return decode_depth(raw, scale)


def write_depth(path: str, depth: np.ndarray) -> None:
    """Save as half float; the relative rounding error is below 0.05%."""
    np.savez_compressed(path, depth=depth.astype(np.float16))
