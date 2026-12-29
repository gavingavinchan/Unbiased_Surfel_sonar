from pathlib import Path
p=Path('fork/gaussian_renderer/__init__.py');s=p.read_text()
s=s.replace('    returns_aer = torch.nan_to_num(returns_aer, nan=0.0, posinf=0.0, neginf=0.0)', '''    # 785 optional emission decomposition AFTER full-scene visibility; no blocker removed.
    diagnostic785 = None
    labels785 = getattr(pc, 'emission_labels785', None)
    if labels785 is not None:
        if not _can_use_sonar_cuda_rasterizer(device):
            raise RuntimeError('785 diagnostic requires identical CUDA raster path')
        parts785 = []
        for pipe785 in range(12):
            if visible_idx.numel() and 'event_returns' in locals():
                keep785 = labels785[visible_idx[event_surfel_idx]] == pipe785
                rr785, _, _, _ = _rasterize_sonar_event_volume(
                    vis_mu, vis_sigma, vis_range, event_surfel_idx[keep785],
                    event_ray_ids[keep785], event_returns[keep785], event_share[keep785],
                    W, H, int(runtime_contract['elev_bins']))
                ew785 = _elevation_bin_weights(int(runtime_contract['elev_bins']), runtime_contract['elev_weight_mode'], device=device, dtype=viewspace_points.dtype)
                if runtime_contract['elev_model'] == 'overlap_sum': ew785 = torch.ones_like(ew785)
                parts785.append(marginalize_elevation_bins(rr785, elev_weights=ew785).T)
            else:
                parts785.append(viewspace_points.new_zeros((H,W)))
        diagnostic785 = torch.stack(parts785)

    returns_aer = torch.nan_to_num(returns_aer, nan=0.0, posinf=0.0, neginf=0.0)''',1)
s=s.replace('        "ray_depth_diagnostics": ray_depth_diagnostics,','        "emissions785": diagnostic785,\n        "ray_depth_diagnostics": ray_depth_diagnostics,',1)
p.write_text(s)
