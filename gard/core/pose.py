"""Minimal pose utilities replacing the legacy Pose helper for 4x4 rigid transforms."""

import numpy as np


def pose_inverse(mat: np.ndarray) -> np.ndarray:
    """Invert a 4x4 rigid transform using rotation transpose and translated origin."""
    mat = np.asarray(mat, dtype=np.float64)
    if mat.shape != (4, 4):
        raise ValueError(f"Expected shape (4, 4), got {mat.shape}")
    rot = mat[:3, :3]
    trans = mat[:3, 3]
    rot_inv = rot.T
    trans_inv = -rot_inv @ trans

    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = rot_inv
    out[:3, 3] = trans_inv
    return out


def to_mat44(mat: np.ndarray) -> np.ndarray:
    """Normalize an input rigid transform matrix to a float64 4x4 matrix."""
    mat = np.asarray(mat, dtype=np.float64)
    if mat.shape == (4, 4):
        return mat.copy()
    if mat.shape == (3, 4):
        out = np.eye(4, dtype=np.float64)
        out[:3, :] = mat
        return out
    raise ValueError(f"Expected shape (4, 4) or (3, 4), got {mat.shape}")
