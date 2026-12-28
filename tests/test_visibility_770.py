"""770: fused certified visibility kernel (CUDA) and deposition activation checkpoint."""
import importlib.util
import os
import sys
from pathlib import Path
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def module(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def scene(count, seed, device):
    new = module('rd770s', ROOT / 'gaussian_renderer/ray_depth_layers.py'); gen = torch.Generator().manual_seed(seed)
    c = torch.randn(count, 3, generator=gen, dtype=torch.float64) * .03 + torch.tensor([1.2, 0, 0])
    u, v = new.quaternion_tangents(torch.randn(count, 4, generator=gen))
    s = torch.full((count, 2), .0084, dtype=torch.float64); rho = torch.ones(count, dtype=torch.float64); rho[0] = 0
    rep = (torch.full((count,), 1e-7, dtype=torch.float64), torch.full((count,), 1e-6, dtype=torch.float64))
    return [x.to(device) for x in (c, u, v, s, rho)], tuple(x.to(device) for x in rep)


def test_kernel_selection_cpu_falls_back_and_rejects_unknown():
    rd = module('rd770k', ROOT / 'gaussian_renderer/ray_depth_layers.py')
    a, rep = scene(16, 770, 'cpu')
    y, d = rd.ray_depth_visibility(*a, representation_error=rep, kernel='fused770')
    assert d['visibility_kernel'] == '768'
    with pytest.raises(ValueError):
        rd.ray_depth_visibility(*a, representation_error=rep, kernel='bogus')


def test_deposition_checkpoint_matches_plain_cpu():
    os.environ.update(SONAR_DEPOSITION_CONTRACT='intrinsic_screen_mass_c1_456_v1', SONAR_RASTER_FOOTPRINT_NORM='mass',
                      SONAR_USE_CUDA_RASTERIZER='0')
    # CPU CI has no compiled CUDA extensions; the pure-Torch matched deposition never calls them.
    import types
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
    gen = torch.Generator().manual_seed(1)
    n = 40
    mu0 = torch.rand(n, 2, generator=gen, dtype=torch.float64) * torch.tensor([30., 20.])
    L = torch.randn(n, 2, 2, generator=gen, dtype=torch.float64)
    sig0 = L @ L.transpose(1, 2) + 2 * torch.eye(2, dtype=torch.float64)
    rng = torch.rand(n, generator=gen, dtype=torch.float64) + .5
    ev_idx = torch.arange(n).repeat(2); ev_ray = torch.randint(0, 8, (2 * n,), generator=gen)
    ret = torch.rand(2 * n, generator=gen, dtype=torch.float64); share = torch.rand(2 * n, generator=gen, dtype=torch.float64)
    res = []
    for ck in ('0', '1'):
        os.environ['SONAR_DEPOSITION_CHECKPOINT'] = ck
        mu = mu0.clone().requires_grad_(True); sig = sig0.clone().requires_grad_(True); r = ret.clone().requires_grad_(True)
        a, b, c, _ = GR._rasterize_sonar_event_volume_matched_fallback(mu, sig, rng, ev_idx, ev_ray, r, share, 32, 24, 8, chunk=7)
        y = (a * torch.cos(torch.arange(a.numel(), dtype=torch.float64)).reshape(a.shape)).sum() + b.square().sum()
        res.append((a.detach(), torch.autograd.grad(y, (mu, sig, r))))
    os.environ.pop('SONAR_DEPOSITION_CHECKPOINT')
    assert torch.equal(res[0][0], res[1][0])
    for g0, g1 in zip(res[0][1], res[1][1]):
        assert torch.allclose(g0, g1, rtol=0, atol=1e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='fused770 kernel requires CUDA (Triton)')
def test_fused_matches_768_on_dense_clusters_cuda():
    import gaussian_renderer.ray_depth_layers as rd
    for seed in (771, 772, 773):
        a, rep = scene(64, seed, 'cuda')
        y0, d0 = rd.ray_depth_visibility(*a, representation_error=rep, return_decisions=True, kernel='768')
        y1, d1 = rd.ray_depth_visibility(*a, representation_error=rep, return_decisions=True, kernel='fused770')
        assert d1['visibility_kernel'] == 'fused770' and d0['hidden_source_samples'] > 0
        assert torch.equal(y0, y1)
        for k in d0['decisions']:
            assert torch.equal(d0['decisions'][k], d1['decisions'][k])
