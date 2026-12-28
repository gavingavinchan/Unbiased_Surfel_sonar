"""Move2 free-surfel TRAIN fit core (brief 771). Inference only: never reads reference/evaluation files.

Implements COMMON-PROTOCOL "Loss, optimizer and equal opportunity" with review S1:
  * target: own-frame positive grey above the row median, 3x3 box blur (675/742 own-frame treatment), grey/255;
  * prediction: blur3(a_n*narrow + a_f*faint + sum_k a_k*point_k) + blur3(12 range-spline background);
    the 3x3 blur is the same linear operator as the target treatment, applied to every column;
  * full-half NNLS sufficient statistics in bounded frame chunks, declared point penalty 1e-3*sum(a_k^2) as
    extra diagonal rows (streaming_nnls.Statistics.solve), no other ridge;
  * amplitudes refitted on the start, after every complete pass and at the final checkpoint, frozen between (S1);
  * four-frame minibatches from a seed-specific permutation, data term scaled N_half/4, Adam(.9,.999,1e-15),
    lr xyz .005, quaternion .02, logscale .05, opacity-logit .02, point position .005; clamps scale [1,30] mm,
    opacity [.001,.999]; point displacement projected into its 20 mm ball;
  * no-motion arm: centres, quaternions and scales fixed; opacity, amplitudes and point positions free.
"""
import os
import sys
import csv
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.spatial.transform import Rotation

FORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FORK))
import gaussian_renderer as GR  # noqa: E402
import gaussian_renderer.ray_depth_layers as RD  # noqa: E402
from gaussian_renderer.move2_points771 import point_basis  # noqa: E402
from scene.gaussian_model import GaussianModel  # noqa: E402
from utils.sonar_utils import build_debug_sonar_config  # noqa: E402
from move2_fit import streaming_nnls as SN  # noqa: E402

DEV = 'cuda'
BASIS = np.eye(4)
BASIS[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
LR = dict(xyz=.005, rotation=.02, scaling=.05, opacity=.02, points=.005)
LO_S, HI_S = math.log(1e-3), math.log(3e-2)
LO_O, HI_O = math.log(.001 / .999), math.log(.999 / .001)
POINT_BALL = .020
PENALTY = 1e-3


class Memo:
    """Reuse visibility across the two channels of one frame (identical inputs -> identical decisions)."""

    def __init__(self, fn):
        self.fn = fn; self.key = None; self.val = None; self.hits = 0; self.calls = 0

    def __call__(self, *a, **k):
        self.calls += 1
        rep = k.get('representation_error')
        if self.key is not None and len(a[0]) == len(self.key[0][0]) and all(torch.equal(x, y) for x, y in zip(a, self.key[0])) \
                and all(torch.equal(x, y) for x, y in zip(rep, self.key[1])):
            self.hits += 1
            return self.val[0], dict(self.val[1])
        y, d = self.fn(*a, **k)
        self.key = (tuple(x.detach().clone() for x in a), tuple(x.detach().clone() for x in rep)); self.val = (y, d)
        return y, dict(d)


MEMO = Memo(RD.ray_depth_visibility)
RD.ray_depth_visibility = MEMO


def blur3(x):
    """cv2.blur 3x3 with BORDER_REFLECT_101 on (..., H, W)."""
    s = x.shape
    y = F.avg_pool2d(F.pad(x.reshape(-1, 1, s[-2], s[-1]), (1, 1, 1, 1), mode='reflect'), 3, 1)
    return y.reshape(s)


class Half:
    def __init__(self, cfgjson, half):
        C = json.loads(Path(cfgjson).read_text())
        self.C = C; self.half = half
        g = dict(np.load(C['starts'][half]))
        self.g = g; self.N = len(g['timestamps_ms'])
        # 759: dive / frame key / pose timestamp column from the config; defaults reproduce 771-774 (Nov25) exactly.
        dive = C.get('dive', 'nov25'); fkey = C.get('frame_key', 'shared_from_dive')
        rows = list(csv.DictReader(open(C['poses_csv'])))
        if 'timestamp_ms' in rows[0]:
            self.rows = {int(r['timestamp_ms']): r for r in rows}
        else:   # Dec8 ballpose CSVs: ms from the sonar file name (742 lib675.poses convention)
            import re
            self.rows = {int(re.findall(r'(\d+)\.png', r['sonar_path'])[0]): r for r in rows}
        self.S = np.array(json.loads(Path(C['frame_json']).read_text())['dives'][dive][fkey])
        self.son = Path(C['sonar_dir'])
        self.cfg = build_debug_sonar_config({'SONAR_RANGE_ORIGIN': str(C['range_start_m']), 'SONAR_RANGE_SPAN': '3',
                                             'SONAR_PIXEL_CENTER_OFFSET': '.5', 'SONAR_POSE_MODE': 'poses_are_sonar'}, device=DEV)
        self.bearing = float(C['bearing_deg'])
        bg = torch.tensor(SN.background(), dtype=torch.float64, device=DEV)          # 200 x 12
        self.BGX = blur3(bg.T[:, :, None].expand(12, 200, 256).contiguous()).reshape(12, -1).T.contiguous()  # 51200 x 12
        self.K = len(g['points'])

    def camera(self, j, ts=None):
        ms = int(self.g['timestamps_ms'][j]) if ts is None else int(ts)
        r = self.rows[ms]
        T = self.S @ np.array([[float(r[f'T{i}{k}']) for k in range(4)] for i in range(4)])
        J = np.eye(4); J[:3, :3] = Rotation.from_euler('z', self.bearing, degrees=True).as_matrix(); T = T @ J
        return SimpleNamespace(image_height=200, image_width=256,
                               world_view_transform=torch.tensor(np.linalg.inv(T @ BASIS).T, dtype=torch.float32, device=DEV))

    def target(self, j=None, ts=None):
        ms = int(self.g['timestamps_ms'][j]) if ts is None else int(ts)
        if self.C.get('treated_target'):   # 775 matched-law twin: already-treated target (float32, grey/255 units), returned as is
            if not hasattr(self, '_tt'):
                z = np.load(self.C['treated_target'][self.half]); self._tt = {int(m): i for i, m in enumerate(z['ms'])}; self._ttimg = z['target']
            return torch.from_numpy(self._ttimg[self._tt[ms]]).to(DEV).double()
        if self.C.get('synthetic'):   # 763 simulated twin: synthetic raw frame (float16) instead of the PNG; same treatment below
            if not hasattr(self, '_syn'):
                z = np.load(self.C['synthetic'][self.half]); self._syn = {int(m): i for i, m in enumerate(z['ms'])}; self._synimg = z['img']
            im = torch.from_numpy(self._synimg[self._syn[ms]].astype(np.float32)).to(DEV)
        else:
            im = torch.from_numpy(np.asarray(Image.open(self.son / f'sonar_{ms}.png'))[..., 0].astype(np.float32)).to(DEV)
        t = (im - torch.quantile(im, .5, dim=1, keepdim=True)).clamp_min(0).double()
        return blur3(t) / 255.


class Map:
    """Free surfels + endpoint points + frozen amplitudes."""

    def __init__(self, g, motion=True):
        f = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=DEV)
        m = GaussianModel(0)
        m._xyz = f(g['xyz']); m._rotation = f(g['rotation']); m._scaling = f(np.log(g['scale']))
        op = np.asarray(g['opacity'], float); m._opacity = f(np.log(op / (1 - op)))
        m.move2_line_weights = f(g['weights'])
        self.m = m
        self.P0 = torch.tensor(np.asarray(g['points0'] if 'points0' in g else g['points']), dtype=torch.float64, device=DEV)
        self.P = torch.tensor(np.asarray(g['points']), dtype=torch.float64, device=DEV)
        self.motion = motion
        self.coef = None

    def params(self):
        m = self.m
        groups = [('opacity', m._opacity), ('points', self.P)]
        if self.motion:
            groups = [('xyz', m._xyz), ('rotation', m._rotation), ('scaling', m._scaling)] + groups
        return groups

    def channels(self, H, cam, grad=False):
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            out = []
            for ch in ('narrow', 'faint'):
                self.m.move2_channel = ch
                out.append(GR.render_sonar(cam, self.m, torch.zeros(3, device=DEV), H.cfg, use_range_attenuation=False)['render'][0].double())
            pts = point_basis(self.P, cam, H.cfg)
            return out[0], out[1], pts

    def predict(self, H, cam, grad=False):
        In, If, pts = self.channels(H, cam, grad)
        a = self.coef
        K = pts.shape[0]
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            obj = a[0] * In + a[1] * If + torch.tensordot(a[2:2 + K], pts, 1)
            return blur3(obj) + (H.BGX @ a[2 + K:]).reshape(200, 256)

    def state(self):
        m = self.m
        return dict(xyz=m._xyz.detach().cpu().numpy(), rotation=m._rotation.detach().cpu().numpy(),
                    logscale=m._scaling.detach().cpu().numpy(), logit=m._opacity.detach().cpu().numpy(),
                    points=self.P.detach().cpu().numpy())

    def load_state(self, s):
        m = self.m
        with torch.no_grad():
            for k, t in (('xyz', m._xyz), ('rotation', m._rotation), ('logscale', m._scaling), ('logit', m._opacity)):
                t.copy_(torch.as_tensor(np.asarray(s[k]), device=DEV))
            self.P.copy_(torch.as_tensor(np.asarray(s['points']), device=DEV))


def profile(H, M, frames, guard=None, log=None, chunk_ckpt=None):
    """Full-half TRAIN NNLS profile over `frames` in bounded chunks (one frame at a time). Returns coef, info, stats."""
    K = H.K; ncol = 2 + K + 12
    G = torch.zeros(ncol, ncol, dtype=torch.float64, device=DEV); c = torch.zeros(ncol, dtype=torch.float64, device=DEV)
    energy = 0.; rows = 0; t0 = time.monotonic(); ft = []
    for i, j in enumerate(frames):
        if guard: guard()
        ta = time.monotonic()
        cam = H.camera(j)
        In, If, pts = M.channels(H, cam)
        X = torch.cat([blur3(In).reshape(-1, 1), blur3(If).reshape(-1, 1), blur3(pts).reshape(K, -1).T, H.BGX], 1)
        y = H.target(j).reshape(-1)
        G += X.T @ X; c += X.T @ y; energy += float(y @ y); rows += len(y)
        torch.cuda.synchronize(); ft.append(time.monotonic() - ta)
        if log and (i + 1) % 100 == 0:
            log(f'profile {H.half} {i + 1}/{len(frames)} {time.monotonic() - t0:.1f}s')
    S = SN.Statistics(ncol); S.G = G.cpu().numpy(); S.c = c.cpu().numpy(); S.energy = energy; S.rows = rows
    ts = time.monotonic()
    v, info = S.solve(point_columns=list(range(2, 2 + K)))
    info = {k: (int(x) if isinstance(x, np.integer) else x) for k, x in info.items()}
    info.update(nnls_s=time.monotonic() - ts, pass_s=time.monotonic() - t0, frame_median_s=float(np.median(ft)),
                frame_max_s=float(max(ft)), frames=len(frames), energy=energy)
    loss = 0.5 * (v @ S.G @ v - 2 * v @ S.c + energy) / energy + PENALTY * float(np.square(v[2:2 + K]).sum())
    info['loss'] = float(loss)
    M.coef = torch.tensor(v, dtype=torch.float64, device=DEV)
    return v, info, S


class Trainer:
    def __init__(self, H, M, seed, energy):
        self.H, self.M, self.seed, self.E = H, M, seed, energy
        for _, t in M.params():
            t.requires_grad_(True)
        # 777: optional config key geometry_eps = {half: {xyz|rotation|scaling: eps}} sets Adam eps of the geometry groups only.
        # Absent -> the 771 construction exactly (every group eps=1e-15). Opacity/points never take a geometry eps.
        ge = (getattr(H, 'C', None) or {}).get('geometry_eps')
        ge = ge[H.half] if ge else {}
        assert set(ge) <= {'xyz', 'rotation', 'scaling', 'opacity'}, ge
        self.geometry_eps = dict(ge)
        self.opt = torch.optim.Adam([dict(params=[t], lr=LR[k], name=k, **({'eps': float(ge[k])} if k in ge else {})) for k, t in M.params()],
                                    betas=(.9, .999), eps=1e-15)
        self.updates = 0
        self.perm_epoch = -1
        self.clamp_hits = dict(scale=0, opacity=0, points=0)

    def batch(self, u):
        N = self.H.N
        per_epoch = (N + 3) // 4
        ep, b = divmod(u, per_epoch)
        perm = np.random.default_rng([self.seed, ep]).permutation(N) if ep else np.random.default_rng(self.seed).permutation(N)
        return perm[b * 4:(b + 1) * 4].tolist(), ep

    def step(self):
        H, M = self.H, self.M
        b, ep = self.batch(self.updates)
        self.opt.zero_grad(set_to_none=True)
        tot = 0.
        for j in b:
            pred = M.predict(H, H.camera(j), grad=True)
            loss = 0.5 * (pred - H.target(j)).square().sum() / self.E * H.N / len(b)
            loss.backward(); tot += float(loss)
        x0 = M.m._xyz.detach().clone()
        if self.geometry_eps:   # 777 repair (only with geometry_eps): a non-finite gradient entry (renderer backward edge case) is zeroed, that entry skips this update
            with torch.no_grad():
                for _, t in M.params():
                    if t.grad is None: continue
                    bad = ~torch.isfinite(t.grad)
                    if bad.any():
                        self.clamp_hits['nonfinite_grad'] = self.clamp_hits.get('nonfinite_grad', 0) + int(bad.sum()); t.grad[bad] = 0.
        self.opt.step()
        with torch.no_grad():
            m = M.m
            if M.motion:
                self.clamp_hits['scale'] += int(((m._scaling < LO_S) | (m._scaling > HI_S)).sum())
                m._scaling.clamp_(LO_S, HI_S)
            self.clamp_hits['opacity'] += int(((m._opacity < LO_O) | (m._opacity > HI_O)).sum())
            m._opacity.clamp_(LO_O, HI_O)
            d = M.P - M.P0; n = d.norm(dim=1, keepdim=True)
            over = n[:, 0] > POINT_BALL
            self.clamp_hits['points'] += int(over.sum())
            M.P.copy_(torch.where(n > POINT_BALL, M.P0 + d * (POINT_BALL / n.clamp_min(1e-30)), M.P))
            disp = (m._xyz - x0).norm(dim=1)
        self.updates += 1
        pen = PENALTY * float(M.coef[2:2 + H.K].square().sum())
        return dict(u=self.updates, batch=b, epoch=ep, loss_batch_est=tot / H.N * len(b) + pen,
                    disp_median_mm=float(disp.median()) * 1e3, disp_p95_mm=float(torch.quantile(disp.float(), .95)) * 1e3)

    def save(self, path, extra):
        blob = dict(state=self.M.state(), coef=self.M.coef.cpu().numpy(), optimizer=self.opt.state_dict(),
                    updates=self.updates, clamp_hits=self.clamp_hits, cuda_rng=torch.cuda.get_rng_state(),
                    cpu_rng=torch.get_rng_state(), **extra)
        tmp = Path(str(path) + '.tmp')
        with open(tmp, 'wb') as fh:
            torch.save(blob, fh); fh.flush(); os.fsync(fh.fileno())
        os.replace(tmp, path)
        dfd = os.open(Path(path).parent, os.O_RDONLY); os.fsync(dfd); os.close(dfd)

    def restore(self, path):
        blob = torch.load(path, weights_only=False)
        self.M.load_state(blob['state']); self.M.coef = torch.tensor(blob['coef'], dtype=torch.float64, device=DEV)
        self.opt.load_state_dict(blob['optimizer']); self.updates = blob['updates']; self.clamp_hits = dict(blob['clamp_hits'])
        torch.cuda.set_rng_state(blob['cuda_rng']); torch.set_rng_state(blob['cpu_rng'])
        return blob


def export_npz(path, H, M, info):
    s = M.state(); a = M.coef.cpu().numpy(); g = H.g
    op = 1 / (1 + np.exp(-s['logit'].astype(np.float64)))
    np.savez_compressed(path, xyz=s['xyz'].astype(np.float64), rotation=s['rotation'].astype(np.float64),
                        scale=np.exp(s['logscale'].astype(np.float64)), opacity=op, weights=g['weights'], ids=g['ids'],
                        points=s['points'], points0=g['points'], coef=a, obj_strength=op[:, 0] * float(a[0] + a[1]),
                        timestamps_ms=g['timestamps_ms'], frame_index=g['frame_index'], info=json.dumps(info))
