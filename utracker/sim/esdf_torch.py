"""Batched distance-field queries on the GPU: the ESDFs of all scenes in use, resampled to one resolution and packed
back to back into one flat buffer (per-scene offset and dims; padding every scene to the largest one took 11 GB instead
of 3.4 GB for the 128 scenes); each env carries the index of its scene and its env origin."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F  # noqa: F401  (resampling in __init__)

from .esdf import load_esdf


def seal_enclosed(d: torch.Tensor, res: float) -> torch.Tensor:
    """The ESDFs are unsigned: the inside of a closed shell (a wreck's hull, a hollow structure) looks like free water.
    Free voxels whose connected region neither touches the grid boundary nor is the largest region are enclosed: mark
    them occupied (distance 0) so that spawn sampling, rays and obstacle placement treat them as solid."""
    from scipy import ndimage

    free = (d > 0.5 * res).numpy()
    lab, n = ndimage.label(free)
    if n <= 1:
        return d
    border = np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel(),
                                       lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]))
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    keep = np.zeros(n + 1, dtype=bool)
    keep[border] = True
    keep[int(sizes.argmax())] = True
    keep[0] = True  # occupied voxels stay as they are
    enclosed = torch.from_numpy(~keep[lab])
    return torch.where(enclosed, torch.zeros_like(d), d)


class SceneESDF:
    def __init__(self, scene_paths: list[str], device, res: float = 0.2, clip: float = 4.0):
        self.res, self.clip, self.device = res, clip, device
        grids, origins = [], []
        for p in scene_paths:
            e = load_esdf(p)
            d = torch.from_numpy(e["dist"].astype(np.float32))[None, None]
            scale = float(e["res"]) / res
            if abs(scale - 1) > 1e-3:
                size = [max(2, int(round(s * scale))) for s in d.shape[2:]]
                d = F.interpolate(d, size=size, mode="trilinear", align_corners=True)
            grids.append(seal_enclosed(d[0, 0].clamp(max=clip), res))
            origins.append(e["origin"])
        sizes = [g.numel() for g in grids]
        self.flat = torch.cat([g.reshape(-1) for g in grids]).to(device)  # scene s: (Z, Y, X) at offset[s]
        self.offset = torch.tensor(np.concatenate([[0], np.cumsum(sizes)[:-1]]), dtype=torch.int32, device=device)
        self.dims = torch.tensor([list(g.shape[::-1]) for g in grids], dtype=torch.int32, device=device)  # (S, 3) X, Y, Z
        self.dims_f = self.dims.float()
        self.origin = torch.tensor(np.array(origins), dtype=torch.float32, device=device)  # (S, 3)
        self.use_warp = False
        if torch.device(device).type == "cuda":
            try:
                import warp as wp

                from . import esdf_warp  # noqa: F401

                self._wp_flat = wp.from_torch(self.flat, dtype=wp.float32)
                self._wp_off = wp.from_torch(self.offset, dtype=wp.int32)
                self._wp_dims = wp.from_torch(self.dims, dtype=wp.int32)
                self._wp_origin = wp.from_torch(self.origin.contiguous(), dtype=wp.vec3)
                self.use_warp = True
            except ImportError:
                pass

    def rays(self, scene_idx, origin, R, dirs_body, max_range=5.0, iters=10, eps=0.05):
        """Sphere-traced hit distances (E, K) along body-frame rays (see perception.esdf_rays)."""
        if self.use_warp:
            from .esdf_warp import rays

            return rays(self, scene_idx, origin, R, dirs_body, max_range, iters, eps)
        from .perception import esdf_rays

        return esdf_rays(lambda p: self.query(p, scene_idx), origin, R, dirs_body, max_range, iters, eps)

    def query(self, p_local: torch.Tensor, scene_idx: torch.Tensor) -> torch.Tensor:
        """p_local (E, K, 3) points in each env's local frame, scene_idx (E,) -> distances (E, K), trilinear;
        outside the grid -> clip."""
        if self.use_warp and p_local.is_cuda:
            from .esdf_warp import query

            return query(self, p_local, scene_idx)
        return self.query_torch(p_local, scene_idx)

    def query_torch(self, p_local: torch.Tensor, scene_idx: torch.Tensor) -> torch.Tensor:
        E, K, _ = p_local.shape
        sidx = scene_idx.long()
        dims = self.dims_f[sidx][:, None]  # (E, 1, 3)
        v = (p_local - self.origin[sidx][:, None]) / self.res  # voxel coordinates (x, y, z)
        inside = ((v >= 0) & (v <= dims - 1)).all(-1)
        v = torch.minimum(v.clamp_min(0), dims - 1.001)
        i0 = v.floor().long()
        f = v - i0
        X = self.dims[sidx, 0].long()[:, None]
        Y = self.dims[sidx, 1].long()[:, None]
        flat = self.flat
        base = self.offset[sidx].long()[:, None]
        out = torch.zeros(E, K, device=p_local.device)
        for dx in (0, 1):  # gather the 8 corners from the packed buffer: no per-env grid copies
            wx = f[..., 0] if dx else 1 - f[..., 0]
            for dy in (0, 1):
                wy = f[..., 1] if dy else 1 - f[..., 1]
                for dz in (0, 1):
                    wz = f[..., 2] if dz else 1 - f[..., 2]
                    idx = base + ((i0[..., 2] + dz) * Y + (i0[..., 1] + dy)) * X + (i0[..., 0] + dx)
                    out += wx * wy * wz * flat[idx]
        return torch.where(inside, out, torch.full_like(out, self.clip))

    def gradient(self, p_local: torch.Tensor, scene_idx: torch.Tensor, h: float | None = None) -> torch.Tensor:
        """Central-difference gradient (E, K, 3) (points away from the nearest surface)."""
        h = h or self.res
        offs = torch.eye(3, device=p_local.device) * h
        pts = torch.cat([p_local[:, :, None] + offs, p_local[:, :, None] - offs], 2)  # (E, K, 6, 3)
        d = self.query(pts.view(p_local.shape[0], -1, 3), scene_idx).view(*p_local.shape[:2], 6)
        return (d[..., :3] - d[..., 3:]) / (2 * h)
