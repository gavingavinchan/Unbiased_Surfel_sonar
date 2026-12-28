"""772: declared asymmetric vertical admission (SONAR_ELEVATION_APERTURE_UP_DEG), CPU contracts."""
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.sonar_utils import (SonarConfig, declared_elevation_interval, elevation_bounds,  # noqa: E402
                               sonar_aperture_masks, APERTURE_QUANTUM_RAD)

ENV = "SONAR_ELEVATION_APERTURE_UP_DEG"


@pytest.fixture(autouse=True)
def _restore_modules():
    """Stubs and renderer imports made by this module must not leak into later tests."""
    before = set(sys.modules)
    yield
    for name in set(sys.modules) - before:
        del sys.modules[name]


def _renderer():
    """CPU CI has no compiled CUDA extensions; stub them as tests/test_visibility_770.py does."""
    import importlib.util, types
    def missing(name):
        try:
            return importlib.util.find_spec(name) is None
        except ModuleNotFoundError:
            return True
    if missing('diff_surfel_rasterization'):
        stub = types.ModuleType('diff_surfel_rasterization')
        stub.GaussianRasterizationSettings = stub.GaussianRasterizer = object
        sys.modules['diff_surfel_rasterization'] = stub
    if missing('simple_knn') or missing('simple_knn._C'):
        pkg = types.ModuleType('simple_knn'); ext = types.ModuleType('simple_knn._C')
        ext.distCUDA2 = None; pkg._C = ext
        sys.modules['simple_knn'] = pkg; sys.modules['simple_knn._C'] = ext
    import gaussian_renderer as GR
    return GR


def cfg():
    return SonarConfig(device="cpu")


def test_unset_is_historical_symmetric(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    c = cfg()
    assert declared_elevation_interval(c) is None
    assert elevation_bounds(c) == (-c.half_elevation_rad, c.half_elevation_rad)
    el = torch.linspace(-0.4, 0.4, 20001, dtype=torch.float32)
    az = torch.zeros_like(el)
    _, a = sonar_aperture_masks(az, el, c.half_azimuth_rad, c.half_elevation_rad)
    _, b = c.aperture_masks(az, el)
    assert torch.equal(a, b)
    # the explicit symmetric interval gives the same lattice decision as the historical half-angle form
    _, d = sonar_aperture_masks(az, el, c.half_azimuth_rad, c.half_elevation_rad,
                                (-c.half_elevation_rad, c.half_elevation_rad))
    assert torch.equal(a, d)


@pytest.mark.parametrize("el_up,inside", [(-25.6, False), (-25.4, True), (10.4, True), (10.6, False),
                                          (-25.5, True), (10.5, True), (0.0, True), (-12.0, True), (12.0, False)])
def test_declared_boundaries(monkeypatch, el_up, inside):
    monkeypatch.setenv(ENV, "-25.5,10.5")
    c = cfg()
    lo, hi = declared_elevation_interval(c)
    assert lo == pytest.approx(-math.radians(10.5)) and hi == pytest.approx(math.radians(25.5))
    el = torch.tensor([-math.radians(el_up)], dtype=torch.float64)   # renderer elevation is +down
    _, m = c.aperture_masks(torch.zeros_like(el), el)
    assert bool(m[0]) is inside


def test_declared_closed_boundary_is_lattice_rounded(monkeypatch):
    monkeypatch.setenv(ENV, "-25.5,10.5")
    lo, hi = declared_elevation_interval(cfg())
    q = APERTURE_QUANTUM_RAD
    el = torch.tensor([hi + 0.49 * q, hi + 0.51 * q, lo - 0.49 * q, lo - 0.51 * q], dtype=torch.float64)
    _, m = sonar_aperture_masks(torch.zeros_like(el), el, math.radians(60), math.radians(10), (lo, hi))
    assert m.tolist() == [True, False, True, False]


def test_overlap_bins_partition_declared_interval(monkeypatch):
    monkeypatch.setenv(ENV, "-25.5,10.5")
    GR = _renderer()
    lo, hi = declared_elevation_interval(cfg())
    centre = torch.tensor([0.5 * (lo + hi)], dtype=torch.float64)
    sig = torch.tensor([1e-4], dtype=torch.float64)
    w = GR._elevation_overlap_weights(centre, sig, (lo, hi), 8)
    assert w.shape == (1, 8) and float(w.sum()) == pytest.approx(1.0, abs=1e-9)
    # unchanged historical call signature
    w0 = GR._elevation_overlap_weights(torch.zeros(1, dtype=torch.float64), sig, math.radians(10), 8)
    assert float(w0.sum()) == pytest.approx(1.0, abs=1e-9)


def test_projection_valid_uses_declared_interval(monkeypatch):
    GR = _renderer()
    from types import SimpleNamespace
    pts = []
    for el_up in (-25.6, -25.4, -15.0, 10.4, 10.6):
        e = -math.radians(el_up)
        # sonar frame: x right, y down, z forward; renderer elevation = atan2(down, horiz)
        pts.append([0.0, 1.5 * math.sin(e), 1.5 * math.cos(e)])
    p = torch.tensor(pts, dtype=torch.float32)
    cam = SimpleNamespace(image_height=200, image_width=256, world_view_transform=torch.eye(4))
    c = cfg(); c.pose_mode = "poses_are_sonar"
    monkeypatch.delenv(ENV, raising=False)
    v0 = GR.sonar_project_points(p, cam, c).valid.tolist()
    monkeypatch.setenv(ENV, "-25.5,10.5")
    v1 = GR.sonar_project_points(p, cam, c).valid.tolist()
    assert v0 == [False, False, False, False, False]
    assert v1 == [False, True, True, True, False]
