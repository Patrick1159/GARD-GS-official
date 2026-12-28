"""TSDF fusion of rendered depth maps into a triangle mesh (Open3D)."""
import copy

import numpy as np
import open3d as o3d

from gard.core.camera import Camera


class TSDFVolume:
    """Scalable TSDF volume fed with rendered colour and depth."""

    def __init__(self, voxel_size: float, sdf_trunc: float, max_depth: float):
        self.max_depth = max_depth
        self._volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=voxel_size, sdf_trunc=sdf_trunc,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)

    def integrate(self, rgb: np.ndarray, depth: np.ndarray,
                  camera: Camera) -> None:
        """Add a view: ``rgb`` uint8 [H, W, 3], ``depth`` float32 [H, W], 0 = none."""
        K = camera.K
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray(rgb)),
            o3d.geometry.Image(np.ascontiguousarray(depth)), depth_scale=1.0,
            depth_trunc=self.max_depth, convert_rgb_to_intensity=False)
        self._volume.integrate(
            rgbd,
            o3d.camera.PinholeCameraIntrinsic(camera.width, camera.height,
                                              K[0, 0], K[1, 1], K[0, 2],
                                              K[1, 2]), camera.w2c)

    def extract(self) -> o3d.geometry.TriangleMesh:
        return self._volume.extract_triangle_mesh()


def check_open3d() -> None:
    """Exit if this Open3D build cannot fuse distant surfaces.

    Open3D 0.20 rescales float depth inside ``ScalableTSDFVolume.integrate``
    and allocates voxels only near the camera, so an aerial scene comes out
    empty without any error. A plane 50 m away shows whether it is affected.
    """
    camera = Camera(np.eye(4), [[50, 0, 32], [0, 50, 24], [0, 0, 1]], 64, 48)
    volume = TSDFVolume(0.5, 2.0, 500.0)
    volume.integrate(np.full((48, 64, 3), 128, np.uint8),
                     np.full((48, 64), 50.2, np.float32), camera)
    if len(volume.extract().vertices) == 0:
        raise SystemExit(f'Open3D {o3d.__version__} cannot fuse distant '
                         'surfaces; install open3d==0.18.0')


def keep_largest_components(mesh: o3d.geometry.TriangleMesh, n: int,
                            min_triangles: int = 50
                            ) -> o3d.geometry.TriangleMesh:
    """Keep the ``n`` largest connected components of at least ``min_triangles``."""
    mesh = copy.deepcopy(mesh)
    labels, sizes, _ = mesh.cluster_connected_triangles()
    labels, sizes = np.asarray(labels), np.asarray(sizes)
    if len(sizes) == 0:
        return mesh
    threshold = max(np.sort(sizes)[::-1][min(n, len(sizes)) - 1],
                    min_triangles)
    mesh.remove_triangles_by_mask(sizes[labels] < threshold)
    mesh.remove_unreferenced_vertices()
    mesh.remove_degenerate_triangles()
    return mesh
