"""Endpoint point-nuisance returns for the Move2 free-surfel fit (brief 771).

Explicit point-to-surface depth convention (COMMON-PROTOCOL "Explicit acoustic law and parity"):
  * A point echo neither occludes nor is occluded by surfels: it does not enter the ray-depth
    visibility rule. It is an additive nuisance return, never part of surface/axis export.
  * Range is |p - o| measured from the sonar origin, mapped to rows with the same range origin,
    span and pixel-centre offset as the surfel path (``sonar_project_points``). No pipe-radius
    correction is applied (none is applied on physical skin either).
  * Incidence is isotropic: no mirror lobe, no cosine, no angular-size factor.
  * The frozen 730 soft beam ``exp(-0.5((elev_up + 7.5deg)/9deg)^2)`` multiplies the return,
    with the same sign convention as the Move2 surfel event value; native hard fan admission
    (``SonarProjection.valid``) is applied, exactly as for surfel centres.
  * Unit-amplitude mass is deposited bilinearly at the native pixel-centre coordinates
    (row, col), clamped to the border sample after membership like the native renderer.
Amplitudes are supplied by the caller (nonnegative NNLS columns); this module returns basis images.
"""
import torch

from . import _transform_world_points_to_sonar_frame, sonar_project_points


def point_beam_and_coords(points_world, viewpoint_camera, sonar_config):
    proj = sonar_project_points(points_world, viewpoint_camera, sonar_config)
    pv, _ = _transform_world_points_to_sonar_frame(points_world.to(torch.float64), viewpoint_camera)
    right, down, forward = pv[:, 0], pv[:, 1], pv[:, 2]
    elevation = torch.atan2(down, torch.sqrt(right ** 2 + forward ** 2).clamp_min(1e-8))
    beam = torch.exp(-0.5 * ((torch.rad2deg(-elevation) + 7.5) / 9).square())
    return proj, beam


def point_basis(points_world, viewpoint_camera, sonar_config):
    """Return (K, H, W) float64 unit-amplitude point images, differentiable in point positions."""
    H, W = int(viewpoint_camera.image_height), int(viewpoint_camera.image_width)
    K = points_world.shape[0]
    proj, beam = point_beam_and_coords(points_world, viewpoint_camera, sonar_config)
    value = beam * proj.valid.to(beam.dtype)
    row = proj.row.clamp(0, H - 1)
    col = proj.col.clamp(0, W - 1)
    r0 = torch.floor(row).clamp(0, H - 2)
    c0 = torch.floor(col).clamp(0, W - 2)
    fr = row - r0
    fc = col - c0
    r0 = r0.long()
    c0 = c0.long()
    out = torch.zeros(K, H * W, dtype=torch.float64, device=points_world.device)
    k = torch.arange(K, device=points_world.device)
    for dr, dc, w in ((0, 0, (1 - fr) * (1 - fc)), (1, 0, fr * (1 - fc)), (0, 1, (1 - fr) * fc), (1, 1, fr * fc)):
        idx = (r0 + dr) * W + (c0 + dc)
        out = out.index_put((k, idx), value * w, accumulate=True)
    return out.reshape(K, H, W)
