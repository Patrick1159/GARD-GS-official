"""CPU tests: file formats, geometry conventions, metrics and the median solver."""
import importlib.util
import os.path as osp

import numpy as np
import pytest
import torch

from gard.core.camera import Camera
from gard.core.gaussian import Gaussian
from gard.datasets.depth import decode_depth, read_depth, write_depth
from gard.datasets.scene import (View, qvec_to_rotmat, read_views,
                                 rotmat_to_qvec, write_scene)
from gard.eval.median_depth import (coarse_indices, median_coarse_to_fine,
                                    median_from_cumulative)
from gard.eval.metrics import average, depth_metrics, masked_psnr

ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))


def load_script(path):
    spec = importlib.util.spec_from_file_location('script', osp.join(ROOT, path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def random_gaussians(n=50, n_rest=0):
    g = torch.Generator().manual_seed(0)

    def r(*shape):
        return torch.randn(*shape, generator=g)

    return Gaussian(r(n, 3), r(n, 4), r(n, 3), r(n), r(n, 1, 3),
                    r(n, n_rest, 3))


@pytest.mark.parametrize('suffix', ['.ply', '.pt'])
@pytest.mark.parametrize('n_rest', [0, 8])
def test_model_round_trip(tmp_path, suffix, n_rest):
    gs = random_gaussians(n_rest=n_rest)
    gs.save(str(tmp_path / f'm{suffix}'))
    back = Gaussian.load(str(tmp_path / f'm{suffix}'))
    for k in Gaussian._TENSORS:
        assert torch.equal(getattr(gs, k), getattr(back, k)), k


def test_ply_refuses_to_drop_the_transform(tmp_path):
    gs = random_gaussians()
    gs.transform = np.diag([2.0, 2.0, 2.0, 1.0])
    with pytest.raises(ValueError):
        gs.save(str(tmp_path / 'm.ply'))


def test_quaternions():
    rng = np.random.default_rng(0)
    for q in [*rng.normal(size=(200, 4)), *np.eye(4)]:
        q = q / np.linalg.norm(q)
        R = qvec_to_rotmat(q)
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
        back = rotmat_to_qvec(R)
        assert abs(abs(back @ q) - 1) < 1e-12


def test_scene_round_trip(tmp_path):
    rng = np.random.default_rng(1)
    views = []
    for name in ('b/2.png', 'a 1.png'):
        w2c = np.eye(4)
        w2c[:3, :3] = qvec_to_rotmat(rng.normal(size=4))
        w2c[:3, 3] = rng.normal(size=3) * 500
        views.append(View(name, Camera(
            w2c, [[900, 0, 320], [0, 910, 240], [0, 0, 1]], 640, 480)))
    write_scene(str(tmp_path), views)
    back = read_views(str(tmp_path))
    assert [v.name for v in back] == ['a 1.png', 'b/2.png']
    assert [v.name for v in read_views(str(tmp_path), sort=False)] == [
        'b/2.png', 'a 1.png']
    np.testing.assert_allclose(back[1].camera.w2c, views[0].camera.w2c,
                               atol=1e-9)
    half = read_views(str(tmp_path), scale=0.5)[0].camera
    assert (half.width, half.height) == (320, 240)
    np.testing.assert_allclose(half.K, [[450, 0, 160], [0, 455, 120],
                                        [0, 0, 1]])


def test_depth_files(tmp_path):
    raw = np.array([[1.0, 65504.0, np.inf], [np.nan, -1.0, 250.0]], np.float32)
    want = np.array([[0.01, 0, 0], [0, 0, 2.5]], np.float32)
    np.testing.assert_allclose(decode_depth(raw, 0.01), want)
    write_depth(str(tmp_path / 'd.npz'), want)
    np.testing.assert_allclose(read_depth(str(tmp_path / 'd.npz')), want,
                               rtol=5e-4)


def test_depth_metrics():
    gt = torch.tensor([[100.0, 100.0, 0.0], [100.0, 900.0, 100.0]])
    pred = torch.tensor([[104.0, 0.0, 7.0], [120.0, 600.0, 100.0]])
    m = depth_metrics(pred, gt)
    # Relative errors 0.04, 1 (hole), 0.2, 0 (both clipped to 500 m), 0.
    assert m['abs_rel'] == pytest.approx(1.24 / 5)
    assert m['abs_rel_median'] == pytest.approx(0.04)
    assert m['d105'] == pytest.approx(3 / 5)
    assert m['d125'] == pytest.approx(4 / 5)
    assert m['valid_ratio'] == pytest.approx(5 / 6)
    assert depth_metrics(pred, torch.zeros_like(gt)) is None
    mean = average([m, None, m])
    assert mean['n_frames'] == 2 and mean['abs_rel'] == m['abs_rel']


def test_masked_psnr():
    a, b = torch.zeros(4, 4, 3), torch.full((4, 4, 3), 0.1)
    b[0] = 1.0
    mask = torch.ones(4, 4, dtype=torch.bool)
    mask[0] = False
    assert masked_psnr(a, b, mask) == pytest.approx(20.0, abs=1e-4)
    assert masked_psnr(a, b, ~mask & False) is None


def test_median_interpolation():
    # A rises linearly from 0 at 10 m to 0.8 at 20 m: half of it lies at 15 m.
    bounds = np.array([10.0, 20.0, 30.0])
    cum = torch.tensor([[0.8, 0.0], [0.8, 0.0]])
    assert median_from_cumulative(bounds, cum).tolist() == [15.0, 0.0]


@pytest.mark.parametrize('n_fine,refine', [(84, 21), (100, 7), (40, 1)])
def test_coarse_to_fine_equals_dense(n_fine, refine):
    g = torch.Generator().manual_seed(n_fine)
    H, W = 9, 11
    bounds = np.geomspace(0.1, 1000, n_fine + 1)
    steps = torch.rand(n_fine, H, W, generator=g)
    steps *= torch.rand(n_fine, H, W, generator=g) > 0.7
    cum = 1 - torch.exp(-0.2 * steps.cumsum(0))
    cum[:, 0, 0] = 0          # empty pixel
    visited = []

    def cum_iter(js):
        visited.extend(js)
        for k in range(0, len(js), 5):
            yield k, cum[[j - 1 for j in js[k:k + 5]]]

    got = median_coarse_to_fine(bounds, refine, cum_iter, (H, W), 'cpu')
    assert torch.equal(got, median_from_cumulative(bounds, cum))
    assert got[0, 0] == 0
    assert set(coarse_indices(n_fine, refine)[1:]) <= set(visited)


def test_lidar_projection():
    project = load_script('scripts/data/prepare_gauu_scene.py').project
    cam = Camera(np.eye(4), [[10, 0, 10], [0, 10, 10], [0, 0, 1]], 21, 21)
    points = np.array([[0, 0, 5.0], [0, 0, 8.0], [0, 0, -3.0]])
    depth = project(points, cam, dilate_px=0)
    assert depth[10, 10] == 5.0 and (depth > 0).sum() == 1
    depth = project(points, cam, dilate_px=4)
    assert depth[10, 14] == 5.0 and depth[10, 15] == 0


def test_orbit_looks_at_the_center():
    look_at = load_script('scripts/render.py').look_at
    w2c = look_at(np.array([30.0, 40.0, 50.0]), np.array([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(w2c[:3, :3] @ w2c[:3, :3].T, np.eye(3),
                               atol=1e-12)
    assert np.linalg.det(w2c[:3, :3]) == pytest.approx(1)
    center = w2c[:3, :3] @ [1.0, 2.0, 3.0] + w2c[:3, 3]
    np.testing.assert_allclose(center[:2], 0, atol=1e-12)
    assert center[2] > 0
    assert (w2c[:3, :3] @ [0, 0, 1.0])[1] < 0      # world up is image up
