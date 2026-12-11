"""Fused Warp kernel for the physical sonar's per-ray stage (incidence, energy, footprint splat into range x beam
bins). Same math as ImagingSonar._physical_torch, one launch instead of ~a dozen full-resolution torch ops."""

from __future__ import annotations

import torch
import warp as wp

wp.config.quiet = True
wp.init()


@wp.func
def _ray_ok(d: float, pw: float) -> bool:
    return pw > 0.0 and d > 0.0 and wp.isfinite(d)


@wp.kernel
def _splat_kernel(
    dist: wp.array3d(dtype=float),  # (E, H, W)
    normals: wp.array4d(dtype=float),  # (E, H, W, >=3), world frame
    refl: wp.array3d(dtype=float),
    rot: wp.array(dtype=wp.mat33),  # (E,) camera "world" convention -> world
    dirs: wp.array3d(dtype=float),  # (H, W, 3) camera-frame ray directions
    pixel_w: wp.array2d(dtype=float),
    beam: wp.array2d(dtype=wp.int32),  # azimuth bin per pixel, -1 outside
    range_min: float,
    range_res: float,
    absorb: float,  # natural-log two-way absorption per metre
    inv_cell: float,
    footprint_max: float,
    num_samples: int,
    out: wp.array3d(dtype=float),  # (E, nr, na), zeroed
):
    e, v, u = wp.tid()
    pw = pixel_w[v, u]
    d = dist[e, v, u]
    a = beam[v, u]
    if not _ray_ok(d, pw) or a < 0:
        return
    dw = rot[e] * wp.vec3(dirs[v, u, 0], dirs[v, u, 1], dirs[v, u, 2])
    c = -(dw[0] * normals[e, v, u, 0] + dw[1] * normals[e, v, u, 1] + dw[2] * normals[e, v, u, 2])
    if c <= 0.0:
        return
    r = wp.max(d, range_min)
    energy = refl[e, v, u] * c * pw * inv_cell / (r * r) * wp.exp(-absorb * r)
    # footprint range extent: smaller one-sided step to a valid vertical neighbour
    H = dist.shape[1]
    ext = float(1.0e30)
    if v > 0:
        dn = dist[e, v - 1, u]
        if _ray_ok(dn, pixel_w[v - 1, u]):
            ext = wp.min(ext, wp.abs(d - dn))
    if v < H - 1:
        dn = dist[e, v + 1, u]
        if _ray_ok(dn, pixel_w[v + 1, u]):
            ext = wp.min(ext, wp.abs(dn - d))
    if ext > 1.0e29:
        ext = 0.0
    ext = wp.min(ext, footprint_max)
    nr = out.shape[1]
    w = energy / float(num_samples)
    for k in range(num_samples):
        rr = d + ((float(k) + 0.5) / float(num_samples) - 0.5) * ext
        ri = int(wp.floor((rr - range_min) / range_res))
        if ri >= 0 and ri < nr:
            wp.atomic_add(out, e, ri, a, w)


def splat(dist, normals, refl, rot, dirs, pixel_w, beam, nr, na, range_min, range_res, absorb, inv_cell,
          footprint_max, num_samples) -> torch.Tensor:
    """dist (E, H, W), normals (E, H, W, C>=3), refl (E, H, W), rot (E, 3, 3) -> (E, nr, na) power."""
    E, H, W = dist.shape
    out = torch.zeros(E, nr, na, device=dist.device, dtype=torch.float32)
    dev = wp.device_from_torch(dist.device)
    wp.launch(_splat_kernel, dim=(E, H, W), device=dev, inputs=[
        wp.from_torch(dist.float(), dtype=wp.float32), wp.from_torch(normals.float(), dtype=wp.float32),
        wp.from_torch(refl.float(), dtype=wp.float32), wp.from_torch(rot.float().contiguous(), dtype=wp.mat33),
        wp.from_torch(dirs, dtype=wp.float32), wp.from_torch(pixel_w, dtype=wp.float32), wp.from_torch(beam, dtype=wp.int32),
        float(range_min), float(range_res), float(absorb), float(inv_cell), float(footprint_max), int(num_samples),
        wp.from_torch(out, dtype=wp.float32)])
    return out
