"""CPU tests of the TSDF fusion and the mesh score."""
import json
import subprocess
import sys

import numpy as np
import pytest

o3d = pytest.importorskip('open3d')

from gard.core.camera import Camera  # noqa: E402
from gard.eval.pointcloud import CropVolume  # noqa: E402
from gard.eval.tsdf import (TSDFVolume, check_open3d,  # noqa: E402
                            keep_largest_components)
from test_core import ROOT  # noqa: E402


def test_fusion_recovers_a_plane():
    check_open3d()
    camera = Camera(np.eye(4), [[50, 0, 32], [0, 50, 24], [0, 0, 1]], 64, 48)
    volume = TSDFVolume(0.5, 2.0, 500.0)
    volume.integrate(np.zeros((48, 64, 3), np.uint8),
                     np.full((48, 64), 60.0, np.float32), camera)
    vertices = np.asarray(volume.extract().vertices)
    np.testing.assert_allclose(vertices[:, 2], 60, atol=0.05)


def test_keep_largest_components():
    big = o3d.geometry.TriangleMesh.create_sphere(1.0, 20)
    small = o3d.geometry.TriangleMesh.create_sphere(1.0, 8)
    small.translate([5, 0, 0])
    both = big + small
    assert len(keep_largest_components(both, 1).triangles) == len(big.triangles)
    assert len(keep_largest_components(both, 9).triangles) == len(both.triangles)


@pytest.mark.parametrize('icp', [True, False])
def test_mesh_score(tmp_path, icp):
    mesh = o3d.geometry.TriangleMesh.create_box(20, 20, 4)
    mesh = mesh.subdivide_midpoint(6)
    o3d.io.write_triangle_mesh(str(tmp_path / 'm.ply'), mesh)
    gt = mesh.sample_points_uniformly(60000)
    gt.scale(0.01, center=[0, 0, 0])          # stored in units of 100 m
    o3d.io.write_point_cloud(str(tmp_path / 'gt.ply'), gt)
    crop = dict(axis_min=-1, axis_max=5, bounding_polygon=[
        [-1, -1, 0], [21, -1, 0], [21, 21, 0], [-1, 21, 0]])
    (tmp_path / 'c.json').write_text(json.dumps(crop))
    assert CropVolume(str(tmp_path / 'c.json')).contains(
        np.array([[0, 0, 0], [0, 0, 6.0], [30, 0, 0]])).tolist() == [
            True, False, False]
    subprocess.run([
        sys.executable, f'{ROOT}/scripts/eval_mesh.py', '--mesh',
        str(tmp_path / 'm.ply'), '--gt', str(tmp_path / 'gt.ply'), '--gt-scale',
        '100', '--crop', str(tmp_path / 'c.json'), '--out',
        str(tmp_path / 'r.json'), '--icp' if icp else '--no-icp'], check=True)
    assert json.loads((tmp_path / 'r.json').read_text())['f1'] > 0.99
