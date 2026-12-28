"""Pinhole camera passed to every renderer in this repository."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Camera:
    """A pinhole camera.

    - ``w2c``    [4, 4] world-to-camera transform, OpenCV axes
      (x right, y down, z forward), in the units of the scene.
    - ``K``      [3, 3] intrinsics in pixels.
    - ``width``, ``height`` image size in pixels.
    """

    w2c: np.ndarray
    K: np.ndarray
    width: int
    height: int

    def __post_init__(self):
        self.w2c = np.asarray(self.w2c, dtype=np.float64)
        self.K = np.asarray(self.K, dtype=np.float64)
        self.width, self.height = int(self.width), int(self.height)

    def crop(self, x0: int, y0: int, x1: int, y1: int) -> "Camera":
        """Camera that sees only the pixel window [x0, x1) x [y0, y1)."""
        K = self.K.copy()
        K[0, 2] -= x0
        K[1, 2] -= y0
        return Camera(self.w2c, K, x1 - x0, y1 - y0)
