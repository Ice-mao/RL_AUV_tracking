"""Warp kernels for the scene distance fields: batched trilinear lookup and sphere-traced rays, one launch each (the
torch versions in esdf_torch.py / perception.py are the reference)."""

from __future__ import annotations

import torch
import warp as wp

wp.config.quiet = True
wp.init()


@wp.func
def _sample(grid: wp.array4d(dtype=float), s: int, origin: wp.vec3, res: float, nx: int, ny: int, nz: int,
            clip: float, p: wp.vec3) -> float:
    v = (p - origin) / res
    if v[0] < 0.0 or v[1] < 0.0 or v[2] < 0.0 or v[0] > float(nx - 1) or v[1] > float(ny - 1) or v[2] > float(nz - 1):
        return clip
    x0 = wp.min(int(wp.floor(v[0])), nx - 2)
    y0 = wp.min(int(wp.floor(v[1])), ny - 2)
    z0 = wp.min(int(wp.floor(v[2])), nz - 2)
    fx = v[0] - float(x0)
    fy = v[1] - float(y0)
    fz = v[2] - float(z0)
    c000 = grid[s, z0, y0, x0]
    c100 = grid[s, z0, y0, x0 + 1]
    c010 = grid[s, z0, y0 + 1, x0]
    c110 = grid[s, z0, y0 + 1, x0 + 1]
    c001 = grid[s, z0 + 1, y0, x0]
    c101 = grid[s, z0 + 1, y0, x0 + 1]
    c011 = grid[s, z0 + 1, y0 + 1, x0]
    c111 = grid[s, z0 + 1, y0 + 1, x0 + 1]
    c00 = c000 * (1.0 - fx) + c100 * fx
    c10 = c010 * (1.0 - fx) + c110 * fx
    c01 = c001 * (1.0 - fx) + c101 * fx
    c11 = c011 * (1.0 - fx) + c111 * fx
    return (c00 * (1.0 - fy) + c10 * fy) * (1.0 - fz) + (c01 * (1.0 - fy) + c11 * fy) * fz


@wp.func
def _scene(flat: wp.array(dtype=float), offs: wp.array(dtype=wp.int32), dims: wp.array2d(dtype=wp.int32), s: int,
           origin: wp.vec3, res: float, clip: float, p: wp.vec3) -> float:
    """Trilinear lookup in scene s of the packed scene ESDFs (outside its grid: clip)."""
    nx, ny, nz = dims[s, 0], dims[s, 1], dims[s, 2]
    v = (p - origin) / res
    if v[0] < 0.0 or v[1] < 0.0 or v[2] < 0.0 or v[0] > float(nx - 1) or v[1] > float(ny - 1) or v[2] > float(nz - 1):
        return clip
    x0 = wp.min(int(wp.floor(v[0])), nx - 2)
    y0 = wp.min(int(wp.floor(v[1])), ny - 2)
    z0 = wp.min(int(wp.floor(v[2])), nz - 2)
    fx = v[0] - float(x0)
    fy = v[1] - float(y0)
    fz = v[2] - float(z0)
    o = offs[s]
    i = o + (z0 * ny + y0) * nx + x0
    c000 = flat[i]
    c100 = flat[i + 1]
    c010 = flat[i + nx]
    c110 = flat[i + nx + 1]
    c001 = flat[i + nx * ny]
    c101 = flat[i + nx * ny + 1]
    c011 = flat[i + nx * ny + nx]
    c111 = flat[i + nx * ny + nx + 1]
    c00 = c000 * (1.0 - fx) + c100 * fx
    c10 = c010 * (1.0 - fx) + c110 * fx
    c01 = c001 * (1.0 - fx) + c101 * fx
    c11 = c011 * (1.0 - fx) + c111 * fx
    return (c00 * (1.0 - fy) + c10 * fy) * (1.0 - fz) + (c01 * (1.0 - fy) + c11 * fy) * fz


@wp.kernel
def _query(flat: wp.array(dtype=float), offs: wp.array(dtype=wp.int32), dims: wp.array2d(dtype=wp.int32),
           origins: wp.array(dtype=wp.vec3), res: float, clip: float,
           scene_idx: wp.array(dtype=wp.int32), pts: wp.array2d(dtype=wp.vec3), out: wp.array2d(dtype=float)):
    e, k = wp.tid()
    s = scene_idx[e]
    out[e, k] = _scene(flat, offs, dims, s, origins[s], res, clip, pts[e, k])


@wp.kernel
def _rays(flat: wp.array(dtype=float), offs: wp.array(dtype=wp.int32), dims: wp.array2d(dtype=wp.int32),
          origins: wp.array(dtype=wp.vec3), res: float, clip: float,
          scene_idx: wp.array(dtype=wp.int32), start: wp.array(dtype=wp.vec3), rot: wp.array(dtype=wp.mat33),
          dirs: wp.array(dtype=wp.vec3), max_range: float, iters: int, eps: float, out: wp.array2d(dtype=float)):
    e, k = wp.tid()
    s = scene_idx[e]
    d = rot[e] * dirs[k]
    t = float(0.0)
    for _ in range(iters):
        dist = _scene(flat, offs, dims, s, origins[s], res, clip, start[e] + d * t)
        if dist <= eps:
            break
        t = wp.min(t + dist, max_range)
    out[e, k] = t


def _dev(t: torch.Tensor):
    return wp.device_from_torch(t.device)


def query(esdf, p_local: torch.Tensor, scene_idx: torch.Tensor) -> torch.Tensor:
    E, K, _ = p_local.shape
    out = torch.empty(E, K, device=p_local.device)
    wp.launch(_query, dim=(E, K), device=_dev(p_local), inputs=[
        esdf._wp_flat, esdf._wp_off, esdf._wp_dims, esdf._wp_origin, float(esdf.res), float(esdf.clip), wp.from_torch(scene_idx.int().contiguous(), dtype=wp.int32),
        wp.from_torch(p_local.contiguous(), dtype=wp.vec3), wp.from_torch(out)])
    return out


def rays(esdf, scene_idx, origin: torch.Tensor, R: torch.Tensor, dirs_body: torch.Tensor, max_range: float, iters: int,
         eps: float) -> torch.Tensor:
    E, K = origin.shape[0], dirs_body.shape[0]
    out = torch.empty(E, K, device=origin.device)
    wp.launch(_rays, dim=(E, K), device=_dev(origin), inputs=[
        esdf._wp_flat, esdf._wp_off, esdf._wp_dims, esdf._wp_origin, float(esdf.res), float(esdf.clip), wp.from_torch(scene_idx.int().contiguous(), dtype=wp.int32),
        wp.from_torch(origin.contiguous(), dtype=wp.vec3), wp.from_torch(R.contiguous(), dtype=wp.mat33),
        wp.from_torch(dirs_body.contiguous(), dtype=wp.vec3), float(max_range), int(iters), float(eps), wp.from_torch(out)])
    return out


# ---------------------------------------------------------------------------------------------- + per-env obstacles
@wp.func
def _prim(p: wp.vec3, typ: int, h: wp.vec3) -> float:
    if typ == 1:  # box
        q = wp.vec3(wp.abs(p[0]) - h[0], wp.abs(p[1]) - h[1], wp.abs(p[2]) - h[2])
        return wp.length(wp.vec3(wp.max(q[0], 0.0), wp.max(q[1], 0.0), wp.max(q[2], 0.0))) + wp.min(wp.max(q[0], wp.max(q[1], q[2])), 0.0)
    if typ == 2:  # cylinder along z
        dr = wp.sqrt(p[0] * p[0] + p[1] * p[1]) - h[0]
        dz = wp.abs(p[2]) - h[2]
        return wp.length(wp.vec2(wp.max(dr, 0.0), wp.max(dz, 0.0))) + wp.min(wp.max(dr, dz), 0.0)
    return wp.length(p) - h[0]  # sphere


@wp.func
def _mesh(p: wp.vec3, m: int, h: wp.vec3, mgrid: wp.array4d(dtype=float), morigin: wp.array(dtype=wp.vec3),
          mdims: wp.array2d(dtype=wp.int32), mres: float) -> float:
    """Mesh obstacle m: trilinear in its local grid; outside the grid, distance to its bounding box (lower bound)."""
    nx, ny, nz = mdims[m, 0], mdims[m, 1], mdims[m, 2]
    v = (p - morigin[m]) / mres
    if v[0] < 0.0 or v[1] < 0.0 or v[2] < 0.0 or v[0] > float(nx - 1) or v[1] > float(ny - 1) or v[2] > float(nz - 1):
        q = wp.vec3(wp.max(wp.abs(p[0]) - h[0], 0.0), wp.max(wp.abs(p[1]) - h[1], 0.0), wp.max(wp.abs(p[2]) - h[2], 0.0))
        return wp.length(q)
    return _sample(mgrid, m, morigin[m], mres, nx, ny, nz, 2.0, p)


@wp.func
def _obs_dist(e: int, p: wp.vec3, pos: wp.array2d(dtype=wp.vec3), rot: wp.array2d(dtype=wp.mat33),
              active: wp.array2d(dtype=wp.int32), typ: wp.array(dtype=wp.int32), half: wp.array(dtype=wp.vec3),
              mesh_id: wp.array(dtype=wp.int32), mgrid: wp.array4d(dtype=float), morigin: wp.array(dtype=wp.vec3),
              mdims: wp.array2d(dtype=wp.int32), mres: float, far: float) -> float:
    d = far
    for k in range(pos.shape[1]):
        if active[e, k] != 0:
            q = wp.transpose(rot[e, k]) * (p - pos[e, k])
            if typ[k] == 4:
                d = wp.min(d, _mesh(q, mesh_id[k], half[k], mgrid, morigin, mdims, mres))
            else:
                d = wp.min(d, _prim(q, typ[k], half[k]))
    return d


@wp.kernel
def _query_obs(flat: wp.array(dtype=float), offs: wp.array(dtype=wp.int32), dims: wp.array2d(dtype=wp.int32),
               origins: wp.array(dtype=wp.vec3), res: float, clip: float,
               scene_idx: wp.array(dtype=wp.int32), env_ids: wp.array(dtype=wp.int32), pts: wp.array2d(dtype=wp.vec3),
               pos: wp.array2d(dtype=wp.vec3), rot: wp.array2d(dtype=wp.mat33), active: wp.array2d(dtype=wp.int32),
               typ: wp.array(dtype=wp.int32), half: wp.array(dtype=wp.vec3), mesh_id: wp.array(dtype=wp.int32),
               mgrid: wp.array4d(dtype=float), morigin: wp.array(dtype=wp.vec3), mdims: wp.array2d(dtype=wp.int32),
               mres: float, far: float, out: wp.array2d(dtype=float)):
    i, k = wp.tid()
    e = env_ids[i]
    s = scene_idx[e]
    p = pts[i, k]
    d = _scene(flat, offs, dims, s, origins[s], res, clip, p)
    out[i, k] = wp.min(d, _obs_dist(e, p, pos, rot, active, typ, half, mesh_id, mgrid, morigin, mdims, mres, far))


@wp.kernel
def _rays_obs(flat: wp.array(dtype=float), offs: wp.array(dtype=wp.int32), dims: wp.array2d(dtype=wp.int32),
              origins: wp.array(dtype=wp.vec3), res: float, clip: float,
              scene_idx: wp.array(dtype=wp.int32), env_ids: wp.array(dtype=wp.int32), start: wp.array(dtype=wp.vec3),
              R: wp.array(dtype=wp.mat33), dirs: wp.array(dtype=wp.vec3), max_range: float, iters: int, eps: float,
              pos: wp.array2d(dtype=wp.vec3), rot: wp.array2d(dtype=wp.mat33), active: wp.array2d(dtype=wp.int32),
              typ: wp.array(dtype=wp.int32), half: wp.array(dtype=wp.vec3), mesh_id: wp.array(dtype=wp.int32),
              mgrid: wp.array4d(dtype=float), morigin: wp.array(dtype=wp.vec3), mdims: wp.array2d(dtype=wp.int32),
              mres: float, far: float, out: wp.array2d(dtype=float)):
    i, k = wp.tid()
    e = env_ids[i]
    s = scene_idx[e]
    d = R[i] * dirs[k]
    t = float(0.0)
    for _ in range(iters):
        p = start[i] + d * t
        dist = wp.min(_scene(flat, offs, dims, s, origins[s], res, clip, p),
                      _obs_dist(e, p, pos, rot, active, typ, half, mesh_id, mgrid, morigin, mdims, mres, far))
        if dist <= eps:
            break
        t = wp.min(t + dist, max_range)
    out[i, k] = t


def _obs_inputs(field):
    return [wp.from_torch(field.pos.contiguous(), dtype=wp.vec3), wp.from_torch(field.rot.contiguous(), dtype=wp.mat33),
            wp.from_torch(field.active_i, dtype=wp.int32), wp.from_torch(field.typ.contiguous(), dtype=wp.int32),
            wp.from_torch(field.half.contiguous(), dtype=wp.vec3), wp.from_torch(field.mesh_id, dtype=wp.int32),
            wp.from_torch(field.mgrid.contiguous(), dtype=wp.float32), wp.from_torch(field.morigin.contiguous(), dtype=wp.vec3),
            wp.from_torch(field.mdims.contiguous(), dtype=wp.int32), float(field.mres), float(field.far)]


def query_obstacles(esdf, field, p_local: torch.Tensor, env_ids: torch.Tensor) -> torch.Tensor:
    n, M, _ = p_local.shape
    out = torch.empty(n, M, device=p_local.device)
    wp.launch(_query_obs, dim=(n, M), device=_dev(p_local), inputs=[
        esdf._wp_flat, esdf._wp_off, esdf._wp_dims, esdf._wp_origin, float(esdf.res), float(esdf.clip), wp.from_torch(field.scene_idx_i, dtype=wp.int32),
        wp.from_torch(env_ids.int().contiguous(), dtype=wp.int32), wp.from_torch(p_local.contiguous(), dtype=wp.vec3),
        *_obs_inputs(field), wp.from_torch(out)])
    return out


def rays_obstacles(esdf, field, env_ids, origin: torch.Tensor, R: torch.Tensor, dirs_body: torch.Tensor, max_range: float,
                   iters: int, eps: float) -> torch.Tensor:
    n, M = origin.shape[0], dirs_body.shape[0]
    out = torch.empty(n, M, device=origin.device)
    wp.launch(_rays_obs, dim=(n, M), device=_dev(origin), inputs=[
        esdf._wp_flat, esdf._wp_off, esdf._wp_dims, esdf._wp_origin, float(esdf.res), float(esdf.clip), wp.from_torch(field.scene_idx_i, dtype=wp.int32),
        wp.from_torch(env_ids.int().contiguous(), dtype=wp.int32), wp.from_torch(origin.contiguous(), dtype=wp.vec3),
        wp.from_torch(R.contiguous(), dtype=wp.mat33), wp.from_torch(dirs_body.contiguous(), dtype=wp.vec3), float(max_range),
        int(iters), float(eps), *_obs_inputs(field), wp.from_torch(out)])
    return out
