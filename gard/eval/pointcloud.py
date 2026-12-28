"""Point cloud helpers for the mesh score."""
import json

import numpy as np
import open3d as o3d
from matplotlib.path import Path


def read_ply_points(path: str, scale: float = 1.0) -> np.ndarray:
    """Vertex positions of a .ply as [N, 3] float64, multiplied by ``scale``."""
    from plyfile import PlyData
    v = PlyData.read(path)['vertex']
    xyz = np.empty((len(v), 3), np.float64)
    for i, axis in enumerate('xyz'):
        xyz[:, i] = v[axis]
    xyz *= scale
    return xyz


def to_open3d(points: np.ndarray) -> o3d.geometry.PointCloud:
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    return pcd


class CropVolume:
    """Vertical prism: a polygon in the xy plane and a z range.

    Read from an Open3D ``SelectionPolygonVolume`` JSON file.
    """

    def __init__(self, path: str):
        with open(path) as f:
            d = json.load(f)
        self.polygon = Path(np.asarray(d['bounding_polygon'])[:, :2])
        self.z_min, self.z_max = float(d['axis_min']), float(d['axis_max'])

    def contains(self, points: np.ndarray) -> np.ndarray:
        return (self.polygon.contains_points(points[:, :2]) &
                (points[:, 2] >= self.z_min) & (points[:, 2] <= self.z_max))
