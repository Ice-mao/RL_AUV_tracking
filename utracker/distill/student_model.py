"""Student policy for the sonar + camera tracker: an rsl_rl 5.5 model (MLPModel interface) usable as the actor of
GuidedPPO / OnPolicyRunner.

  sonar (B, 1, 128, 128) polar image  -> SonarEncoder (conv + range / bearing coordinate channels, spatial softmax
                                          keypoints + global pooling) -> 256
  rgb (B, 3, 72, 128)                 -> ImageEncoder (strided convs, spatial softmax + pooling)               -> 256
  proprio (B, 14), normalized         -> MLP                                                                   -> 64
  gated fusion: g = sigmoid(MLP[z_s, z_c, z_p]) weights the two image features; during updates one modality is
  dropped per trajectory with probability ``modality_dropout`` (never both), so the policy learns to lean on either
  -> GRU or LSTM (rsl_rl RNN, truncated BPTT with the rollout's masks) -> MLP head -> action distribution
  fusion="attn" replaces the encoders + gate by token-level cross-attention (AttentionFusion): stride-8 feature maps
  of both images become tokens (sonar 16 x 16 range x bearing, camera 9 x 16) with geometric position encodings in
  the vehicle frame (bearing / azimuth shared by both sensors, camera elevation, sonar range) and a modality
  embedding; learned queries (FiLM-conditioned on proprio) attend over all tokens (2 layers); a missing modality is
  masked out. The attention of query 0 (the "target query") can be supervised towards the target's token footprint
  (env group "attn_target"); its attention maps project back onto the camera image and the sonar fan.
  aux head on the GRU output -> the env's "aux" group (target offset, geometric visibility, sensor-aligned rays):
  ``aux_loss()`` returns its loss for the last forward pass (GuidedPPO adds it when the actor provides it).
Images may come as uint8 (0-255) or float in [0, 1].
"""

from __future__ import annotations

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict

from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.modules import RNN, HiddenState
from rsl_rl.utils import unpad_trajectories


class SpatialSoftmax(nn.Module):
    """(B, C, H, W) -> (B, 2C) expected (x, y) of each channel's softmax: where the strongest responses are."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        p = torch.softmax(x.flatten(2).float(), -1).view(B, C, H, W)
        ys = torch.linspace(-1, 1, H, device=x.device)
        xs = torch.linspace(-1, 1, W, device=x.device)
        return torch.cat([(p.sum(2) * xs).sum(-1), (p.sum(3) * ys).sum(-1)], -1).to(x.dtype)


def _conv(cin, cout, k, s):
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, k // 2), nn.GroupNorm(8, cout), nn.ELU())


class ImageEncoder(nn.Module):
    def __init__(self, in_ch: int, out_dim: int, chans=(32, 64, 64, 128), coords: bool = False):
        super().__init__()
        self.coords = coords
        c = in_ch + (2 if coords else 0)
        layers = []
        for i, co in enumerate(chans):
            layers.append(_conv(c, co, 5 if i == 0 else 3, 2))
            c = co
        self.net = nn.Sequential(*layers)
        self.kp = nn.Conv2d(c, 32, 1)
        self.ssm = SpatialSoftmax()
        self.out = nn.Sequential(nn.Linear(c + 64, out_dim), nn.ELU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float() / 255.0 if x.dtype == torch.uint8 else x.float()
        if self.coords:  # polar sonar: rows = range (near -> far), columns = bearing
            B, _, H, W = x.shape
            r = torch.linspace(0, 1, H, device=x.device).view(1, 1, H, 1).expand(B, 1, H, W)
            a = torch.linspace(-1, 1, W, device=x.device).view(1, 1, 1, W).expand(B, 1, H, W)
            x = torch.cat([x, r, a], 1)
        f = self.net(x)
        return self.out(torch.cat([f.mean((2, 3)), self.ssm(self.kp(f))], -1))


def _fourier(x: torch.Tensor, n: int) -> torch.Tensor:
    """x in about [-1, 1] -> (..., 2n) sin / cos at frequencies pi/2 * 2^k."""
    f = (2.0 ** torch.arange(n, device=x.device, dtype=torch.float32)) * math.pi / 2
    a = x[..., None] * f
    return torch.cat([torch.sin(a), torch.cos(a)], -1)


def _fourier_ipe(x: torch.Tensor, h, n: int) -> torch.Tensor:
    """Integrated Fourier features: the mean of _fourier over the interval [x - h, x + h] (h: tensor like x, or a float).
    E[sin(f u)] = sin(f x) * sin(f h) / (f h): frequencies finer than the interval fade out, so a coordinate that the
    sensor does not measure (h = half its possible span) keeps only its coarse value, and a measured one is coded at the
    resolution of the token's footprint."""
    f = (2.0 ** torch.arange(n, device=x.device, dtype=torch.float32)) * math.pi / 2
    a = x[..., None] * f
    fh = (h[..., None] if torch.is_tensor(h) else torch.full_like(x, float(h))[..., None]) * f
    w = torch.where(fh.abs() < 1e-4, torch.ones_like(fh), torch.sin(fh) / fh.clamp_min(1e-4))
    return torch.cat([torch.sin(a) * w, torch.cos(a) * w], -1)


def geometric_pe(kind: str, H: int, W: int, hfov_deg: float, rng=(0.2, 6.0), img_hw=None, n: int = 6) -> torch.Tensor:
    """(H * W, 6n + 4) position encoding of a token grid in the vehicle frame (both sensors face forward, level):
    bearing (left +), elevation, range, flags (has elevation, has range, sonar, camera). Sonar grid: rows = range
    near -> far, columns = bearing right -> left. Camera grid: pinhole over the image (img_hw), rows top -> bottom."""
    i = (torch.arange(H) + 0.5) / H
    j = (torch.arange(W) + 0.5) / W
    ii, jj = torch.meshgrid(i, j, indexing="ij")
    hf = math.radians(hfov_deg)
    if os.environ.get("UTD_PE_MODE", "geo") in ("grid", "gridcfg", "gridcfgf", "gridread", "gridbase"):
        # ablation: each sensor's own image grid (column, row in [-1, 1]) + the modality flags; no shared metric
        # bearing axis and no measured / unmeasured distinction (same width, so the rest of the network is unchanged)
        u, v = 1 - 2 * jj, 1 - 2 * ii
        flags = torch.tensor([0.0, 1.0, 1.0, 0.0] if kind == "sonar" else [1.0, 0.0, 0.0, 1.0]).expand(H, W, 4)
        pe = torch.cat([_fourier(u, n), _fourier(v, n), _fourier(torch.zeros_like(u), n), flags], -1)
        return pe.reshape(H * W, -1)
    if kind == "sonar":
        brg = -hf / 2 + jj * hf
        el = torch.zeros_like(brg)
        r = 2 * ii - 1
        flags = torch.tensor([0.0, 1.0, 1.0, 0.0]).expand(H, W, 4)
    else:
        h, w = img_hw
        f = (w / 2) / math.tan(hf / 2)
        du, dv = (jj - 0.5) * w, (ii - 0.5) * h
        brg = torch.atan2(-du, torch.full_like(du, f))
        el = torch.atan2(-dv, torch.sqrt(f * f + du * du))
        r = torch.zeros_like(brg)
        flags = torch.tensor([1.0, 0.0, 0.0, 1.0]).expand(H, W, 4)
    pe = torch.cat([_fourier(brg / (math.pi / 2), n), _fourier(el / (math.pi / 4), n), _fourier(r, n), flags], -1)
    return pe.reshape(H * W, -1)


def geometric_pe_windows(win: torch.Tensor, grid_s, grid_c, sonar_hfov: float, cam_hfov: float, img_hw,
                         n: int = 6, ipe: bool = False, sonar_vfov: float = 20.0) -> torch.Tensor:
    """Per-sample geometric position encoding (N, tokens, 6n + 4) for images that are a window of the base sensor
    images (env option geom_rand): win (N, 8) = camera x0 x1 y0 y1, sonar rows r0 r1 (near -> far) and columns c0 c1, as
    fractions of the base image. A token gets the body-frame bearing / elevation / range of the base-image location it
    shows; range is coded on the base range scale, i.e. metric across range settings. With the full window (0 1 0 1
    0 1 0 1) this is geometric_pe.
    ipe: integrated encoding (_fourier_ipe) over each token's footprint; the coordinate a sensor does not measure is
    integrated over its whole span (sonar: the vertical beam; camera: the range scale) instead of being set to zero."""
    N, dev = win.shape[0], win.device
    lin = lambda k, a, b: a[:, None] + ((torch.arange(k, device=dev) + 0.5) / k)[None] * (b - a)[:, None]  # noqa: E731 (N, k)
    out = []
    if grid_s[0]:
        H, W = grid_s
        hf = math.radians(sonar_hfov)
        brg = (-hf / 2 + lin(W, win[:, 6], win[:, 7]) * hf)[:, None, :].expand(N, H, W)
        r = (2 * lin(H, win[:, 4], win[:, 5]) - 1)[:, :, None].expand(N, H, W)
        flags = torch.tensor([0.0, 1.0, 1.0, 0.0], device=dev).expand(N, H, W, 4)
        if ipe:
            hb = (hf * (win[:, 7] - win[:, 6]) / W / 2)[:, None, None].expand(N, H, W)
            hr = ((win[:, 5] - win[:, 4]) / H)[:, None, None].expand(N, H, W)
            pe = torch.cat([_fourier_ipe(brg / (math.pi / 2), hb / (math.pi / 2), n),
                            _fourier_ipe(torch.zeros_like(brg), math.radians(sonar_vfov / 2) / (math.pi / 4), n),
                            _fourier_ipe(r, hr, n), flags], -1)
        else:
            pe = torch.cat([_fourier(brg / (math.pi / 2), n), _fourier(torch.zeros_like(brg), n), _fourier(r, n), flags], -1)
        out.append(pe.reshape(N, H * W, -1))
    if grid_c[0]:
        H, W = grid_c
        h, w = img_hw
        f = (w / 2) / math.tan(math.radians(cam_hfov) / 2)
        du = ((lin(W, win[:, 0], win[:, 1]) - 0.5) * w)[:, None, :].expand(N, H, W)
        dv = ((lin(H, win[:, 2], win[:, 3]) - 0.5) * h)[:, :, None].expand(N, H, W)
        brg = torch.atan2(-du, torch.full_like(du, f))
        el = torch.atan2(-dv, torch.sqrt(f * f + du * du))
        flags = torch.tensor([1.0, 0.0, 0.0, 1.0], device=dev).expand(N, H, W, 4)
        if ipe:
            hb = (math.radians(cam_hfov) * (win[:, 1] - win[:, 0]) / W / 2)[:, None, None].expand(N, H, W)
            vf = 2 * math.atan((h / 2) / f)
            he = (vf * (win[:, 3] - win[:, 2]) / H / 2)[:, None, None].expand(N, H, W)
            pe = torch.cat([_fourier_ipe(brg / (math.pi / 2), hb / (math.pi / 2), n), _fourier_ipe(el / (math.pi / 4), he / (math.pi / 4), n),
                            _fourier_ipe(torch.zeros_like(brg), 1.0, n), flags], -1)
        else:
            pe = torch.cat([_fourier(brg / (math.pi / 2), n), _fourier(el / (math.pi / 4), n), _fourier(torch.zeros_like(brg), n), flags], -1)
        out.append(pe.reshape(N, H * W, -1))
    return torch.cat(out, 1)


def grid_pe_windows(win: torch.Tensor, grid_s, grid_c, n: int = 6) -> torch.Tensor:
    """The control between the grid encoding and the tags (UTD_PE_MODE=gridbase): (N, tokens, 6n + 4) Fourier features
    of each token's column and row in the BASE image of its own sensor, i.e. the window applied analytically, but in
    image units per sensor: no angles or metres, and no bearing axis shared by the two sensors. With the full window
    this is the grid encoding."""
    N, dev = win.shape[0], win.device
    lin = lambda k, a, b: a[:, None] + ((torch.arange(k, device=dev) + 0.5) / k)[None] * (b - a)[:, None]  # noqa: E731
    out = []
    for (H, W), cols, rows, fl in ((grid_s, (6, 7), (4, 5), [0.0, 1.0, 1.0, 0.0]), (grid_c, (0, 1), (2, 3), [1.0, 0.0, 0.0, 1.0])):
        if not H:
            continue
        u = (1 - 2 * lin(W, win[:, cols[0]], win[:, cols[1]]))[:, None, :].expand(N, H, W)
        v = (1 - 2 * lin(H, win[:, rows[0]], win[:, rows[1]]))[:, :, None].expand(N, H, W)
        flags = torch.tensor(fl, device=dev).expand(N, H, W, 4)
        out.append(torch.cat([_fourier(u, n), _fourier(v, n), _fourier(torch.zeros_like(u), n), flags], -1).reshape(N, H * W, -1))
    return torch.cat(out, 1)


def triangulate(read: torch.Tensor, sonar_range, sonar_pos, cam_pos, thr: float = 0.05) -> torch.Tensor:
    """Target position from the coordinate read-out (AttentionFusion._readout, metric units), in the body frame
    (x forward, y left, z up), with the sensors at their mounts. Both sensors: the point where the camera ray meets the
    sonar's range sphere (closed form). Sonar only: range and bearing in the sonar's plane. Camera only: the ray's
    direction. -> (N, 12): point of both / 5, point of the sonar alone / 5, camera direction, flags (both, sonar,
    camera); a part without its sensor is zero."""
    psi_s, rho, m_s = read[:, 0] * (math.pi / 2), read[:, 1], read[:, 2]
    psi_c, th_c, m_c = read[:, 3] * (math.pi / 2), read[:, 4] * (math.pi / 4), read[:, 5]
    r = sonar_range[0] + (rho + 1) / 2 * (sonar_range[1] - sonar_range[0])
    s0 = read.new_tensor(sonar_pos)[None]
    c0 = read.new_tensor(cam_pos)[None]
    d = torch.stack([torch.cos(th_c) * torch.cos(psi_c), torch.cos(th_c) * torch.sin(psi_c), torch.sin(th_c)], -1)
    o = c0 - s0
    b = (o * d).sum(-1)
    t = -b + torch.sqrt((b * b - (o * o).sum(-1) + r * r).clamp_min(0.0))
    p_both = c0 + t[:, None] * d
    p_son = s0 + r[:, None] * torch.stack([torch.cos(psi_s), torch.sin(psi_s), torch.zeros_like(r)], -1)
    hs, hc = (m_s > thr).float()[:, None], (m_c > thr).float()[:, None]
    return torch.cat([p_both / 5 * hs * hc, p_son / 5 * hs, d * hc, hs * hc, hs, hc], -1)


def token_coords(win: torch.Tensor, grid_s, grid_c, sonar_hfov: float, cam_hfov: float, img_hw, metric: bool = True,
                 offs: torch.Tensor | None = None) -> torch.Tensor:
    """(N, tokens, 2) coordinates of every token for the coordinate read-out (AttentionFusion, UTD_PE_MODE georead /
    gridread / geotri / geosub). metric: what the sensor measures there, in the units of the tags (sonar: bearing /
    (pi/2), range on the base scale in [-1, 1]; camera: bearing / (pi/2), elevation / (pi/4)), for the window each
    sample shows. Not metric: the token's column and row in its own image in [-1, 1], whatever the window (the grid
    counterpart). offs (N, tokens, 2): a shift of each token's (column, row) position in token units before the
    mapping, i.e. a point inside (or next to) the token instead of its centre (sub-token read-out)."""
    N, dev = win.shape[0], win.device
    out, k0 = [], 0
    for kind, (H, W) in (("sonar", grid_s), ("cam", grid_c)):
        if not H:
            continue
        jj = ((torch.arange(W, device=dev) + 0.5)[None, None, :]).expand(N, H, W)
        ii = ((torch.arange(H, device=dev) + 0.5)[None, :, None]).expand(N, H, W)
        if offs is not None:
            o = offs[:, k0:k0 + H * W].reshape(N, H, W, 2)
            jj, ii = jj + o[..., 0], ii + o[..., 1]
        k0 += H * W
        jj, ii = jj / W, ii / H
        if not metric:
            a, b = 1 - 2 * jj, 1 - 2 * ii
        elif kind == "sonar":
            hf = math.radians(sonar_hfov)
            w = win[:, 4:8].reshape(N, 4, 1, 1)
            a = (-hf / 2 + (w[:, 2] + (w[:, 3] - w[:, 2]) * jj) * hf) / (math.pi / 2)
            b = 2 * (w[:, 0] + (w[:, 1] - w[:, 0]) * ii) - 1
        else:
            h, wd = img_hw
            f = (wd / 2) / math.tan(math.radians(cam_hfov) / 2)
            w = win[:, 0:4].reshape(N, 4, 1, 1)
            du = ((w[:, 0] + (w[:, 1] - w[:, 0]) * jj) - 0.5) * wd
            dv = ((w[:, 2] + (w[:, 3] - w[:, 2]) * ii) - 0.5) * h
            a = torch.atan2(-du, torch.full_like(du, f)) / (math.pi / 2)
            b = torch.atan2(-dv, torch.sqrt(f * f + du * du)) / (math.pi / 4)
        out.append(torch.stack([a, b], -1).reshape(N, H * W, 2))
    return torch.cat(out, 1)


def sensor_coords(p: torch.Tensor, sonar_range, sonar_pos, cam_pos) -> torch.Tensor:
    """What the two sensors measure of a body-frame point p (N, 3) [m], in the read-out's units: (N, 4) = sonar bearing
    / (pi/2), sonar range on the base scale in [-1, 1], camera bearing / (pi/2), camera elevation / (pi/4). The
    inverse of triangulate(); the target of the read-out supervision."""
    ds, dc = p - p.new_tensor(sonar_pos)[None], p - p.new_tensor(cam_pos)[None]
    rho = 2 * (ds.norm(dim=-1) - sonar_range[0]) / (sonar_range[1] - sonar_range[0]) - 1
    return torch.stack([torch.atan2(ds[:, 1], ds[:, 0]) / (math.pi / 2), rho,
                        torch.atan2(dc[:, 1], dc[:, 0]) / (math.pi / 2),
                        torch.atan2(dc[:, 2], torch.linalg.norm(dc[:, :2], dim=-1)) / (math.pi / 4)], -1)


class TokenEncoder(nn.Module):
    """(B, C, H, W) image -> (B, ceil(H/8) * ceil(W/8), d) tokens.
    arch "small": three stride-2 convs; "resnet18": the ResNet-18 trunk up to layer2 (stride 8, 128 channels; ImageNet
    weights with ``pretrained``; a 3-channel input: RGB, or sonar intensity + range / bearing coordinates). A 1x1
    projection to d either way."""

    def __init__(self, in_ch: int, d: int, chans=(32, 64, 128), coords: bool = False, arch: str = "small",
                 pretrained: bool = False):
        super().__init__()
        self.coords, self.arch = coords, arch
        c = in_ch + (2 if coords else 0)
        if arch == "resnet18":
            import torchvision

            rn = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
            if c != 3:
                rn.conv1 = nn.Conv2d(c, 64, 7, 2, 3, bias=False)
            self.net = nn.Sequential(rn.conv1, rn.bn1, rn.relu, rn.maxpool, rn.layer1, rn.layer2, nn.Conv2d(128, d, 1))
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)
        else:
            layers = []
            for i, co in enumerate(chans):
                layers.append(_conv(c, co, 5 if i == 0 else 3, 2))
                c = co
            self.net = nn.Sequential(*layers, nn.Conv2d(c, d, 1))

    def forward(self, x: torch.Tensor, win: torch.Tensor | None = None) -> torch.Tensor:
        """win (N, 4) = rows r0 r1, columns c0 c1 of the base image that x shows: the coordinate channels then carry the
        base-image coordinates (UTD_PE_MODE geoin); without it they are the image's own rows and columns."""
        x = x.float() / 255.0 if x.dtype == torch.uint8 else x.float()
        if self.coords:
            B, _, H, W = x.shape
            r = torch.linspace(0, 1, H, device=x.device).view(1, 1, H, 1).expand(B, 1, H, W)
            a = torch.linspace(-1, 1, W, device=x.device).view(1, 1, 1, W).expand(B, 1, H, W)
            if win is not None:
                w = win.float().view(B, 4, 1, 1, 1)
                r = w[:, 0] + (w[:, 1] - w[:, 0]) * r
                a = 2 * (w[:, 2] + (w[:, 3] - w[:, 2]) * (a + 1) / 2) - 1
            x = torch.cat([x, r, a], 1)
        if self.arch == "resnet18" and x.shape[1] == 3:
            x = (x - self.mean) / self.std
        return self.net(x).flatten(2).transpose(1, 2)


def freeze_batchnorm(module: nn.Module) -> nn.Module:
    """Replace every BatchNorm2d by a FrozenBatchNorm2d with its statistics: the student's batches (a rollout of envs,
    then minibatches of padded trajectories) are not the pretraining's i.i.d. batches."""
    from torchvision.ops.misc import FrozenBatchNorm2d

    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            f = FrozenBatchNorm2d(child.num_features, child.eps)
            for k in ("weight", "bias", "running_mean", "running_var"):
                getattr(f, k).copy_(getattr(child, k).detach())
            setattr(module, name, f)
        else:
            freeze_batchnorm(child)
    return module


class _CrossBlock(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.ln_q, self.ln_kv, self.ln_m = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, q, kv, mask):
        kvn = self.ln_kv(kv)
        a, w = self.attn(self.ln_q(q), kvn, kvn, key_padding_mask=mask, need_weights=True, average_attn_weights=True)
        q = q + a
        return q + self.mlp(self.ln_m(q)), w


def _rope(t: torch.Tensor, psi: torch.Tensor) -> torch.Tensor:
    """Rotary encoding of the bearing: t (B, H, L, dh) rotated pairwise by psi (B, L) [units of pi/2] times dh / 2
    frequencies from 1 to 64 per radian, so that a query-key product depends on the bearing difference."""
    dh = t.shape[-1]
    w = torch.logspace(0, 6, dh // 2, base=2.0, device=t.device, dtype=torch.float32)
    ang = (psi.float() * (math.pi / 2))[:, None, :, None] * w
    c, s = torch.cos(ang).to(t.dtype), torch.sin(ang).to(t.dtype)
    t1, t2 = t[..., 0::2], t[..., 1::2]
    return torch.stack([t1 * c - t2 * s, t1 * s + t2 * c], -1).flatten(-2)


def grid_bearing(grid_s, grid_c, B: int, device) -> torch.Tensor:
    """(B, tokens) the column of every token in its own image in [-1, 1], oriented like the bearing (left +) for both
    sensors (sonar columns run right -> left, camera columns left -> right), whatever the sensor configuration: the
    alignment by image position that the grid encodings imply (the control of the bearing alignment of UTD_FUSION)."""
    out = []
    for (H, W), sgn in ((grid_s, 1.0), (grid_c, -1.0)):
        if H:
            jj = (torch.arange(W, device=device) + 0.5) / W
            out.append((sgn * (2 * jj - 1))[None, None].expand(B, H, W).reshape(B, H * W))
    return torch.cat(out, 1)


class _XBlock(nn.Module):
    """Token mixing between the two sensors (AttentionFusion, UTD_FUSION): tokens x attend to tokens y (pre-norm, residual,
    MLP). mode "xgeo": additive attention bias -a_h (d_psi / 10 deg)^2 on the bearing difference, a learned width per
    head (initialised from wide to sharp); "xrope": rotary bearing encoding of queries and keys; otherwise plain
    attention (the correspondence is left to the token encodings). Output projections start at zero, so a block starts
    as the identity (a pretrained network without it is unchanged at initialisation)."""

    def __init__(self, d: int, heads: int, mode: str):
        super().__init__()
        self.h, self.mode = heads, mode
        self.ln_q, self.ln_kv, self.ln_m = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.wq, self.wk, self.wv, self.wo = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        for lin in (self.wo, self.mlp[-1]):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
        if mode == "xgeo":
            a0 = torch.tensor(([0.25, 1.0, 4.0, 16.0] * heads)[:heads])
            self.p = nn.Parameter(torch.log(torch.expm1(a0)))

    def forward(self, x, px, y, py, ymask):
        """x (B, Lx, d) updated from y (B, Ly, d); px, py (B, L): bearings [units of pi/2] (or grid_bearing); ymask
        (B, Ly) True = hidden token. A frame whose y tokens are all hidden gets no attention update."""
        B, Lx, d = x.shape
        Ly, H = y.shape[1], self.h
        yn = self.ln_kv(y)
        q = self.wq(self.ln_q(x)).view(B, Lx, H, d // H).transpose(1, 2)
        k = self.wk(yn).view(B, Ly, H, d // H).transpose(1, 2)
        v = self.wv(yn).view(B, Ly, H, d // H).transpose(1, 2)
        if self.mode == "xrope":
            q, k = _rope(q, px), _rope(k, py)
        dead = ymask.all(1)
        bias = torch.zeros(B, 1, 1, Ly, device=x.device, dtype=q.dtype).masked_fill((ymask & ~dead[:, None])[:, None, None], float("-inf"))
        if self.mode == "xgeo":
            dpsi = (px[:, :, None] - py[:, None, :]).float() / (10.0 / 90.0)
            bias = bias - (F.softplus(self.p)[None, :, None, None] * dpsi[:, None] ** 2).to(q.dtype)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.wo(o.transpose(1, 2).reshape(B, Lx, d)) * (~dead).to(x.dtype)[:, None, None]
        return x + self.mlp(self.ln_m(x))


class AttentionFusion(nn.Module):
    """Learned queries (FiLM-conditioned on the proprio feature) cross-attend over the sonar and camera tokens. Query 0
    is the "target pointer" with its own attention blocks (own key / value projections), so supervising it towards the
    target does not pull the n_queries - 1 context queries (which share theirs) onto the target as well."""

    def __init__(self, sonar_shape, rgb_shape, cond_dim: int, out_dim: int, d: int = 128, n_queries: int = 8,
                 layers: int = 2, heads: int = 4, sonar_hfov: float = 130.0, sonar_range=(0.2, 6.0), cam_hfov: float = 94.0,
                 encoder: str = "small", pretrained: bool = False, pool: bool = False):
        super().__init__()
        # pool: the same tokens (encoders + position encodings) fused by a gated masked mean per modality instead of
        # the query cross-attention (the fusion-mechanism ablation; the attention modules are built but unused)
        self.pool = pool
        cdiv = lambda a: -(-a // 8)  # noqa: E731
        self.enc_s = TokenEncoder(sonar_shape[0], d, coords=True, arch=encoder, pretrained=pretrained) if sonar_shape is not None else None
        self.enc_c = TokenEncoder(rgb_shape[0], d, arch=encoder, pretrained=pretrained) if rgb_shape is not None else None
        self.grid_s = (cdiv(sonar_shape[1]), cdiv(sonar_shape[2])) if sonar_shape is not None else (0, 0)
        self.grid_c = (cdiv(rgb_shape[1]), cdiv(rgb_shape[2])) if rgb_shape is not None else (0, 0)
        pes = []
        if self.enc_s is not None:
            pes.append(geometric_pe("sonar", *self.grid_s, sonar_hfov, sonar_range))
        if self.enc_c is not None:
            pes.append(geometric_pe("cam", *self.grid_c, cam_hfov, img_hw=rgb_shape[1:]))
        self.register_buffer("pe", torch.cat(pes, 0), persistent=False)
        # per-sample encoding of windowed images (forward's ``geom``): only the geometric encoding follows the window; the
        # grid ablation (UTD_PE_MODE=grid) keeps one encoding per image position whatever the sensor configuration
        # "gridcfg": the control between the two - grid encoding, and the configuration (the window) given to every token
        # through a small MLP on [grid code, window], zero-initialised: the network is told the configuration but has to
        # learn what it means for each token
        # "gridcfgf": a stronger form of that control - the window as Fourier features (the frequencies of the grid code),
        # two hidden layers of 256 units, default initialisation
        # further encodings for the position-encoding study (UTD_PE_MODE):
        #   "learned": one free vector per token (the general learned absolute encoding), "none": no encoding;
        #   "geosep": the geometric tags, projected by a separate linear map per sensor (the bearing code is no longer
        #             shared between the sensors: tests the common frame);
        #   "geoipe": the geometric tags as integrated Fourier features (geometric_pe_windows ipe=True)
        self.pe_mode = os.environ.get("UTD_PE_MODE", "geo")
        #   "georead": the geometric tags + the coordinate read-out: the target query's attention over the tokens of each
        #             sensor, times the tokens' measured coordinates (token_coords), gives the target's bearing and range
        #             (sonar) and bearing and elevation (camera) as six numbers added to the fused feature;
        #   "gridread": the grid encoding with the same read-out over image coordinates (the general counterpart)
        #   "gridbase": grid_pe_windows (the configuration applied analytically, image units per sensor);
        #   "geoin": the tags, and the sonar encoder's coordinate channels follow the configuration as well;
        #   "geotri": georead + triangulate(): the read-out turned into a body-frame point with the sensors' mounts
        #   "geosub": geotri with a sub-token read-out: every token predicts where in (or next to) it the target centre
        #             lies (off_head, in token units), and the read-out averages the coordinates of these points
        assert self.pe_mode in ("geo", "grid", "gridcfg", "gridcfgf", "learned", "none", "geosep", "geoipe", "georead", "gridread",
                                "gridbase", "geoin", "geotri", "geosub"), self.pe_mode
        self._sonar_range = tuple(sonar_range)
        self.mounts = ((0.25, 0.03, -0.12), (0.24, -0.06, -0.11))  # sonar, camera in the body frame (StudentSensorsCfg)
        self._geo = (self.grid_s, self.grid_c, sonar_hfov, cam_hfov, tuple(rgb_shape[1:]) if rgb_shape is not None else None)
        self.n_s, self.n_c = self.grid_s[0] * self.grid_s[1], self.grid_c[0] * self.grid_c[1]
        if self.pe_mode == "geoipe":
            full = torch.tensor([[0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]])
            self.register_buffer("pe", geometric_pe_windows(full, *self._geo, ipe=True)[0], persistent=False)
        self.pe_proj = nn.Linear(self.pe.shape[1], d)
        if self.pe_mode == "geosep":
            self.pe_proj_c = nn.Linear(self.pe.shape[1], d)
        if self.pe_mode == "learned":
            self.pe_learn = nn.Parameter(torch.zeros(self.pe.shape[0], d))
            nn.init.trunc_normal_(self.pe_learn, std=0.02)
        self.read_mlp = None
        self.off_head = None
        if self.pe_mode == "geosub":
            self.off_head = nn.Linear(d, 2)
            nn.init.zeros_(self.off_head.weight)
            nn.init.zeros_(self.off_head.bias)
        if self.pe_mode in ("georead", "gridread", "geotri", "geosub"):
            self.read_mlp = nn.Sequential(nn.Linear(18 if self.pe_mode in ("geotri", "geosub") else 6, 64), nn.SiLU(), nn.Linear(64, out_dim))
            nn.init.zeros_(self.read_mlp[-1].weight)
            nn.init.zeros_(self.read_mlp[-1].bias)
        self.last_read = None
        self.cfg_mlp = None
        if os.environ.get("UTD_PE_MODE", "geo") == "gridcfg":
            self.cfg_mlp = nn.Sequential(nn.Linear(self.pe.shape[1] + 8, 128), nn.SiLU(), nn.Linear(128, d))
            nn.init.zeros_(self.cfg_mlp[-1].weight)
            nn.init.zeros_(self.cfg_mlp[-1].bias)
        elif self.pe_mode == "gridcfgf":
            self.cfg_mlp = nn.Sequential(nn.Linear(self.pe.shape[1] + 8 * 12, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(),
                                         nn.Linear(256, d))
        # token mixing between the two sensors before the queries read them (UTD_FUSION; the fusion study): "q" (default)
        # none, the queries read each sensor's tokens as they are; "xattn": per layer, sonar tokens attend to camera tokens
        # and camera tokens to sonar tokens (two _XBlocks); "xgeo": the same with an attention bias on the bearing
        # difference; "xrope": with a rotary bearing encoding; "joint": one self-attention block over all tokens of both
        # sensors. Bearings: the tags' coordinates (token_coords, following the sensor configuration) for the geometric
        # encodings, grid_bearing (image columns) for the others. UTD_XLAYERS layers (default 1).
        self.fusion = os.environ.get("UTD_FUSION", "q")
        assert self.fusion in ("q", "xattn", "xgeo", "xrope", "joint"), self.fusion
        self.xmix = None
        if self.fusion != "q":
            nx = int(os.environ.get("UTD_XLAYERS", "1"))
            k = 1 if self.fusion == "joint" else 2
            self.xmix = nn.ModuleList([nn.ModuleList([_XBlock(d, heads, self.fusion) for _ in range(k)]) for _ in range(nx)])
        self.queries = nn.Parameter(torch.randn(n_queries, d) * 0.02)
        self.film = nn.Linear(cond_dim, 2 * d)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.blocks_tgt = nn.ModuleList([_CrossBlock(d, heads) for _ in range(layers)])
        self.blocks = nn.ModuleList([_CrossBlock(d, heads) for _ in range(layers)])
        self.out = nn.Sequential(nn.LayerNorm(n_queries * d), nn.Linear(n_queries * d, out_dim), nn.ELU())
        self.last_attn = None  # (N, queries, tokens) of the last block, heads averaged
        self.last_gate = None
        if pool:
            self.pool_gate = nn.Sequential(nn.Linear(2 * d + cond_dim, 64), nn.ELU(), nn.Linear(64, 2))
            self.pool_out = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, out_dim), nn.ELU())

    def forward(self, sonar, rgb, cond, keep_s=None, keep_c=None, geom=None):
        toks, masks = [], []
        B = cond.shape[0]
        d = self.pe_proj.out_features
        # a modality masked for the whole batch (real single-modality frames) is not encoded at all: zero placeholder
        # images would otherwise shift the BatchNorm statistics of a ResNet encoder
        if self.enc_s is not None:
            off = keep_s is not None and not bool(keep_s.any())
            ramp = geom[:, 4:8] if geom is not None and self.pe_mode == "geoin" else None
            toks.append(cond.new_zeros(B, self.n_s, d) if off else self.enc_s(sonar, ramp))
            masks.append((~keep_s if keep_s is not None else torch.zeros(B, dtype=torch.bool, device=cond.device))[:, None].expand(B, self.n_s))
        if self.enc_c is not None:
            off = keep_c is not None and not bool(keep_c.any())
            toks.append(cond.new_zeros(B, self.n_c, d) if off else self.enc_c(rgb))
            masks.append((~keep_c if keep_c is not None else torch.zeros(B, dtype=torch.bool, device=cond.device))[:, None].expand(B, self.n_c))
        if self.pe_mode == "none":
            kv = torch.cat(toks, 1)
        elif self.pe_mode == "learned":
            kv = torch.cat(toks, 1) + self.pe_learn[None].to(toks[0].dtype)
        elif self.pe_mode == "gridbase":
            kv = torch.cat(toks, 1) + self.pe_proj(grid_pe_windows(geom.float(), self.grid_s, self.grid_c) if geom is not None else self.pe[None])
        elif self.pe_mode in ("geo", "geosep", "geoipe", "georead", "geoin", "geotri", "geosub"):
            pe = geometric_pe_windows(geom.float(), *self._geo, ipe=self.pe_mode == "geoipe") if geom is not None else self.pe[None]
            if self.pe_mode == "geosep":
                pe = torch.cat([self.pe_proj(pe[:, :self.n_s]), self.pe_proj_c(pe[:, self.n_s:])], 1)
            else:
                pe = self.pe_proj(pe)
            kv = torch.cat(toks, 1) + pe
        else:
            kv = torch.cat(toks, 1) + self.pe_proj(self.pe)[None]
            if self.cfg_mlp is not None:  # (no window given: the full one)
                g = geom.float() if geom is not None else self.pe.new_tensor([0, 1, 0, 1, 0, 1, 0, 1]).expand(B, 8)
                n_tok = self.pe.shape[0]
                if self.pe_mode == "gridcfgf":
                    g = _fourier(2 * g - 1, 6).flatten(-2)
                kv = kv + self.cfg_mlp(torch.cat([self.pe[None].expand(B, -1, -1), g[:, None].expand(-1, n_tok, -1)], -1))
        mask = torch.cat(masks, 1)
        if self.xmix is not None and self.n_s and self.n_c:
            kv = self._mix(kv, mask, geom, B)
        self.last_kv = kv  # token features (perception pretraining heads read them)
        if self.pool:
            m = (~mask).float()[..., None]
            ms, mc = m[:, :self.n_s], m[:, self.n_s:]
            ps = (kv[:, :self.n_s] * ms).sum(1) / ms.sum(1).clamp_min(1)
            pc = (kv[:, self.n_s:] * mc).sum(1) / mc.sum(1).clamp_min(1)
            gate = torch.sigmoid(self.pool_gate(torch.cat([ps, pc, cond], -1))) * torch.cat([ms.amax(1), mc.amax(1)], -1)
            self.last_attn, self.last_gate = None, gate.detach()
            return self.pool_out(torch.cat([ps * gate[:, :1], pc * gate[:, 1:]], -1))
        g, b = self.film(cond).chunk(2, -1)
        q = self.queries[None] * (1 + g[:, None]) + b[:, None]
        qt, qc, wt, wc = self._read(q, kv, mask)
        self.last_attn = torch.cat([wt, wc], 1)
        z = self.out(torch.cat([qt, qc], 1).flatten(1))
        if self.read_mlp is not None:
            offs = 2.0 * torch.tanh(self.off_head(kv).float()) if self.off_head is not None else None
            rd = self._readout(wt[:, 0], geom, B, offs)
            if self.pe_mode in ("geotri", "geosub"):
                rd = torch.cat([rd, triangulate(rd, self._sonar_range, *self.mounts)], -1)
            z = z + self.read_mlp(rd.to(z.dtype))
        return z

    def _mix(self, kv, mask, geom, B):
        """UTD_FUSION token mixing (see __init__): kv (B, tokens, d), mask (B, tokens) True = hidden."""
        if self.pe_mode in ("geo", "geosep", "geoipe", "georead", "geoin", "geotri", "geosub"):
            win = geom.float() if geom is not None else self.pe.new_tensor([0, 1, 0, 1, 0, 1, 0, 1]).expand(B, 8)
            psi = token_coords(win, *self._geo, metric=True)[..., 0]
        else:
            psi = grid_bearing(self.grid_s, self.grid_c, B, kv.device)
        ns = self.n_s
        # in training the blocks are recomputed in the backward pass (activation checkpointing; same values and gradients):
        # their attention bias and probabilities (frames x heads x tokens x tokens) would otherwise stay in memory
        if self.training and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            run = lambda f, *a: checkpoint(f, *a, use_reentrant=False)  # noqa: E731
        else:
            run = lambda f, *a: f(*a)  # noqa: E731
        for blks in self.xmix:
            if self.fusion == "joint":
                kv = run(blks[0], kv, psi, kv, psi, mask)
            else:
                s, c = kv[:, :ns], kv[:, ns:]
                kv = torch.cat([run(blks[0], s, psi[:, :ns], c, psi[:, ns:], mask[:, ns:]),
                                run(blks[1], c, psi[:, ns:], s, psi[:, :ns], mask[:, :ns])], 1)
        return kv

    def _readout(self, w, geom, B, offs=None):
        """Coordinate read-out: per sensor, the attention-weighted mean of the token coordinates and the attention mass
        -> (N, 6) = sonar (bearing, range, mass), camera (bearing, elevation, mass). w: (N, tokens) attention of the
        target query (a masked sensor has no mass; its coordinates then read 0)."""
        win = geom.float() if geom is not None else self.pe.new_tensor([0, 1, 0, 1, 0, 1, 0, 1]).expand(B, 8)
        xy = token_coords(win, *self._geo, metric=self.pe_mode in ("georead", "geotri", "geosub"), offs=offs)
        w = w.float()
        parts = []
        for sl in (slice(0, self.n_s), slice(self.n_s, None)):
            ws = w[:, sl]
            m = ws.sum(1, keepdim=True)
            parts += [(ws[..., None] * xy[:, sl]).sum(1) / m.clamp_min(1e-4) * (m > 1e-4), m]
        self.last_read = torch.cat(parts, -1)
        return self.last_read

    def _read(self, q, kv, mask):
        qt, qc = q[:, :1], q[:, 1:]
        for bt, bc in zip(self.blocks_tgt, self.blocks):
            qt, wt = bt(qt, kv, mask)
            qc, wc = bc(qc, kv, mask)
        return qt, qc, wt, wc


class StudentModel(MLPModel):
    is_recurrent: bool = True

    def __init__(self, obs: TensorDict, obs_groups: dict[str, list[str]], obs_set: str, output_dim: int,
                 hidden_dims=(256, 128), activation: str = "elu", obs_normalization: bool = True,
                 distribution_cfg: dict | None = None, sonar_group: str | None = "sonar", rgb_group: str | None = "rgb",
                 aux_group: str | None = "aux", enc_dim: int = 256, proprio_dim: int = 64, rnn_hidden_dim: int = 256,
                 modality_dropout: float = 0.05, aux_weight: float = 0.2, aux_vel_group: str | None = None,
                 rnn_type: str = "gru", rnn_num_layers: int = 1, aux_extra_groups: list | tuple | None = None,
                 fusion: str = "gate", attn_dim: int = 128, attn_queries: int = 8, attn_layers: int = 2, attn_heads: int = 4,
                 attn_target_group: str | None = "attn_target", attn_weight: float = 0.0, sonar_hfov: float = 130.0,
                 sonar_range: tuple = (0.2, 6.0), cam_hfov: float = 94.0, attn_encoder: str = "small",
                 real_rgbs50: str | None = None, real_uatd: str | None = None, real_weight: float = 0.0,
                 real_batch: int = 64, tok_weight: float = 0.0, perc_group: str | None = "perc_labels") -> None:
        active = obs_groups[obs_set]
        self.sonar_group = sonar_group if sonar_group in active else None
        self.rgb_group = rgb_group if rgb_group in active else None
        self.aux_group = aux_group if aux_group is not None and aux_group in obs.keys() else None
        self.rnn_hidden_dim = rnn_hidden_dim
        super().__init__(obs, obs_groups, obs_set, output_dim, hidden_dims, activation, obs_normalization, distribution_cfg)
        self.fusion = fusion
        self.enc_p = nn.Sequential(nn.Linear(self.obs_dim, proprio_dim), nn.ELU())
        self.enc_m, self.map_input_spec = None, None  # (enable_map_input)
        self.enc_s = self.enc_c = self.gate = self.fuse = None
        n_img = int(self.sonar_group is not None) + int(self.rgb_group is not None)
        if fusion in ("attn", "pool") and n_img:
            self.fuse = AttentionFusion(obs[self.sonar_group].shape[1:] if self.sonar_group else None,
                                        obs[self.rgb_group].shape[1:] if self.rgb_group else None, proprio_dim, enc_dim,
                                        attn_dim, attn_queries, attn_layers, attn_heads, sonar_hfov, sonar_range, cam_hfov,
                                        encoder=attn_encoder, pool=fusion == "pool")
            freeze_batchnorm(self.fuse)  # (no-op for the small encoders: GroupNorm)
            self.fuse_sonar_shape = tuple(obs[self.sonar_group].shape[1:]) if self.sonar_group else (1, 128, 128)
            self.fuse_rgb_shape = tuple(obs[self.rgb_group].shape[1:]) if self.rgb_group else (3, 72, 128)
            fused = enc_dim + proprio_dim
        else:
            self.enc_s = ImageEncoder(obs[self.sonar_group].shape[1], enc_dim, coords=True) if self.sonar_group else None
            self.enc_c = ImageEncoder(obs[self.rgb_group].shape[1], enc_dim) if self.rgb_group else None
            fused = n_img * enc_dim + proprio_dim
            self.gate = nn.Sequential(nn.Linear(fused, 64), nn.ELU(), nn.Linear(64, max(n_img, 1))) if n_img else None
        self.attn_target_group = attn_target_group if self.fuse is not None and attn_target_group in obs.keys() else None
        # real-data co-training (attention fusion): token head (target, scene, real object) of the perception pretraining
        # and real single-modality frames with token labels, kept as non-persistent buffers on the learner device
        self.tok_head = nn.Sequential(nn.LayerNorm(attn_dim), nn.Linear(attn_dim, 3)) if self.fuse is not None else None
        self.real_weight, self.real_batch, self._real_keys = real_weight, real_batch, []
        if self.fuse is not None and real_weight > 0:
            import numpy as np

            for name, d, mods in (("rgbs50", real_rgbs50, ("sonar", "rgb")), ("uatd", real_uatd, ("sonar",))):
                for m in mods if d else ():
                    z = np.load(f"{d}/{m}_train.npz")
                    self.register_buffer(f"real_{name}_{m}_img", torch.from_numpy(z["img"]), persistent=False)
                    self.register_buffer(f"real_{name}_{m}_mask", torch.from_numpy(z["mask"]).float(), persistent=False)
                    self._real_keys.append((name, m))
        self.attn_weight = attn_weight
        self._attn = None
        # sim token supervision as in the pretraining (target footprint + scene labels per token): keeps the encoders'
        # token semantics while the policy gradients flow into them
        self.tok_weight = tok_weight
        self.perc_group = perc_group if self.fuse is not None and tok_weight > 0 and perc_group in obs.keys() else None
        self._tok = None
        self._keep = (None, None)
        self.rnn = RNN(fused, rnn_hidden_dim, rnn_num_layers, rnn_type)
        self.aux_dim = obs[self.aux_group].shape[-1] if self.aux_group else 0
        self.aux_head = nn.Sequential(nn.Linear(rnn_hidden_dim, 128), nn.ELU(), nn.Linear(128, self.aux_dim)) if self.aux_dim else None
        # optional extra decoded quantities (L1 each): e.g. "aux_vel" = the target's relative velocity (motion model
        # through occlusions), "aux_self" = own true velocity + current (state estimation)
        extra = list(aux_extra_groups or []) + ([aux_vel_group] if aux_vel_group else [])
        self.extra_groups = [g for g in dict.fromkeys(extra) if g in obs.keys()]
        self.extra_heads = nn.ModuleDict({g: nn.Sequential(nn.Linear(rnn_hidden_dim, 64), nn.ELU(), nn.Linear(64, obs[g].shape[-1]))
                                          for g in self.extra_groups})
        self._extra = {}
        self.modality_dropout, self.aux_weight = modality_dropout, aux_weight
        self._aux_pred = self._aux_target = None
        self.last_gate = None

    def enable_map_input(self, dim: int, group: str = "aux_map", spec: list | None = None) -> list:
        """Diagnostic upper bounds for an explicit memory: what the teacher carries in its own recursive state becomes an
        input of the student, through a zero-initialised encoder added to the proprio feature (a checkpoint trained
        without it is continued unchanged at the start). ``spec``: [(obs group, first n dims or None), ...]; default the
        teacher's seen-only obstacle map (the "aux_map" group); ("policy", 14) is its EKF belief of the target
        (position, range, velocity, uncertainty, seen flags, time since seen). Returns the new parameters."""
        w = self.enc_p[0].weight
        self.enc_m = nn.Sequential(nn.Linear(dim, 128), nn.ELU(), nn.Linear(128, w.shape[0])).to(w.device)
        nn.init.zeros_(self.enc_m[-1].weight)
        nn.init.zeros_(self.enc_m[-1].bias)
        self.map_input_spec = spec or [(group, None)]
        return list(self.enc_m.parameters())

    # -- groups: 1D groups go through the normalizer + MLP path of the parent; images are handled here
    def _get_obs_dim(self, obs, obs_groups, obs_set):
        groups, dim = [], 0
        for g in obs_groups[obs_set]:
            if obs[g].dim() == 2:
                groups.append(g)
                dim += obs[g].shape[-1]
        return groups, dim

    def _get_latent_dim(self) -> int:
        return self.rnn_hidden_dim

    def _encode(self, obs: TensorDict) -> torch.Tensor:
        lead = obs[self.obs_groups[0]].shape[:-1]  # (B,) or (T, B) when padded for recurrent training
        flat = lambda x: x.reshape(-1, *x.shape[len(lead):])  # noqa: E731
        p_raw = torch.cat([flat(obs[g]) for g in self.obs_groups], -1)
        p = self.obs_normalizer(p_raw)
        zp = self.enc_p(p)
        if self.enc_m is not None:  # diagnostic: the teacher's map and / or target belief as an input
            zp = zp + self.enc_m(torch.cat([flat(obs[g])[:, :n] if n else flat(obs[g]) for g, n in self.map_input_spec], -1).to(zp.dtype))
        if self.fuse is not None:
            keep_s = keep_c = None
            drop = getattr(self, "eval_drop", None)  # evaluation: a sensor out ("sonar" | "rgb") for the whole run
            if drop is not None and not self.training:
                n = flat(obs[self.sonar_group]).shape[0]
                on = torch.ones(n, dtype=torch.bool, device=zp.device)
                keep_s, keep_c = (~on, on) if drop == "sonar" else (on, ~on)
            elif self.training and torch.is_grad_enabled() and self.modality_dropout > 0 and self.fuse.n_s and self.fuse.n_c:
                B = lead[-1]  # one draw per trajectory: a sensor goes missing for a whole sequence (key mask)
                drop = torch.rand(B, device=zp.device) < self.modality_dropout
                which = torch.rand(B, device=zp.device) < 0.5
                keep_s = (~(drop & which)).expand(*lead).reshape(-1)
                keep_c = (~(drop & ~which)).expand(*lead).reshape(-1)
            ko = obs["sensor_keep"] if "sensor_keep" in obs.keys() else None
            if ko is not None and getattr(self, "eval_drop", None) is None and self.fuse.n_s and self.fuse.n_c:
                # sensor outages of the episode (env option sensor_outage_p): the same mask while driving and in the
                # update. All-zero rows are the padding of recurrent batches: nothing masked there
                ko = flat(ko) > 0.5
                ko = ko | ~ko.any(-1, keepdim=True)
                if not bool(ko.all()):
                    full = ko.all(-1)  # the random dropout of the update only where no sensor is out already
                    keep_s = ko[:, 0] if keep_s is None else torch.where(full, keep_s, ko[:, 0])
                    keep_c = ko[:, 1] if keep_c is None else torch.where(full, keep_c, ko[:, 1])
            self._keep = (keep_s, keep_c)
            geom = flat(obs["sensor_geom"]) if "sensor_geom" in obs.keys() else None  # (env option geom_rand)
            z_img = self.fuse(flat(obs[self.sonar_group]) if self.sonar_group else None,
                              flat(obs[self.rgb_group]) if self.rgb_group else None, zp, keep_s, keep_c, geom)
            att = self.fuse.last_attn  # (N, Q, tokens)
            if att is None:  # pool fusion: its gates
                self.last_gate = self.fuse.last_gate
            else:
                self.last_gate = torch.stack([att[:, :, :self.fuse.n_s].sum(-1).mean(-1), att[:, :, self.fuse.n_s:].sum(-1).mean(-1)], -1).detach()
            return torch.cat([z_img, zp], -1).view(*lead, -1)
        feats = []
        if self.enc_s is not None:
            feats.append(self.enc_s(flat(obs[self.sonar_group])))
        if self.enc_c is not None:
            feats.append(self.enc_c(flat(obs[self.rgb_group])))
        if feats:
            g = torch.sigmoid(self.gate(torch.cat(feats + [zp], -1)))  # (N, n_img)
            drop = getattr(self, "eval_drop", None)  # evaluation: a sensor out for the whole run
            if drop is not None and not self.training and len(feats) == 2:
                g = g * torch.tensor([0.0, 1.0] if drop == "sonar" else [1.0, 0.0], device=g.device)
            if self.training and torch.is_grad_enabled() and self.modality_dropout > 0 and len(feats) == 2:
                # one draw per trajectory (recurrent batches are (T, B)): a sensor goes missing for a whole sequence
                B = lead[-1]
                drop = torch.rand(B, device=g.device) < self.modality_dropout
                which = torch.rand(B, device=g.device) < 0.5
                keep = torch.stack([~(drop & which), ~(drop & ~which)], -1).to(g.dtype)  # (B, 2)
                g = (g.view(*lead, -1) * keep).view(-1, g.shape[-1])
            self.last_gate = g.detach()
            feats = [f * g[:, i:i + 1] for i, f in enumerate(feats)]
        z = torch.cat(feats + [zp], -1)
        return z.view(*lead, -1)

    def _tok_slice(self, x: torch.Tensor) -> torch.Tensor:
        """Per-token env labels (sonar tokens, then camera tokens) cut to the tokens of the student's own sensors (a
        single-modality student, --modalities rgb | sonar)."""
        n_s, n_c = self.fuse.n_s, self.fuse.n_c
        if x.shape[-1] == n_s + n_c:
            return x
        return x[..., x.shape[-1] - n_c:] if n_s == 0 else x[..., :n_s]

    def get_latent(self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state: HiddenState = None) -> torch.Tensor:
        z = self._encode(obs)
        self._attn = self._tok = None
        if self.attn_target_group is not None:
            tgt = self._tok_slice(obs[self.attn_target_group])
            valid = masks.reshape(-1).bool() if masks is not None else torch.ones(tgt.reshape(-1, tgt.shape[-1]).shape[0], dtype=torch.bool, device=tgt.device)
            if self.fuse.last_attn is not None:
                self._attn = (self.fuse.last_attn, tgt.reshape(-1, tgt.shape[-1]).float(), valid)
            if self.perc_group is not None:
                lab = self._tok_slice(obs[self.perc_group])
                self._tok = (self.fuse.last_kv, tgt.reshape(-1, tgt.shape[-1]).float(), lab.reshape(-1, lab.shape[-1]).float(), valid)
        latent = self.rnn(z, masks, hidden_state).squeeze(0)
        if self.aux_head is not None:
            aux = obs[self.aux_group]
            if masks is not None:
                aux = unpad_trajectories(aux, masks)
            self._aux_target = aux.reshape(-1, self.aux_dim).float()
            self._aux_pred = self.aux_head(latent).reshape(-1, self.aux_dim)
        self._extra = {}
        for g in self.extra_groups:
            t = obs[g]
            if masks is not None:
                t = unpad_trajectories(t, masks)
            d = t.shape[-1]
            self._extra[g] = (self.extra_heads[g](latent).reshape(-1, d), t.reshape(-1, d).float())
        return latent

    def aux_loss(self) -> tuple[torch.Tensor, dict]:
        """Loss of the aux head for the last forward pass: L1 on the target offset and the rays, BCE on visibility."""
        if self._aux_pred is None:
            return torch.zeros((), device=self.rnn_device), {}
        p, t = self._aux_pred, self._aux_target
        pos = (p[:, :3] - t[:, :3]).abs().mean()
        vis = nn.functional.binary_cross_entropy_with_logits(p[:, 3:5], t[:, 3:5])
        rays = (p[:, 5:] - t[:, 5:]).abs().mean() if p.shape[1] > 5 else torch.zeros((), device=p.device)
        stats = {"aux_pos_m": pos.item() * 5.0, "aux_vis_bce": vis.item(), "aux_rays": rays.item()}
        total = pos + vis + rays
        if self._attn is not None:  # where the attention goes: query 0 vs the target's tokens, sonar vs camera share
            att, tgt, valid = self._attn
            ns = self.fuse.n_s
            vis_t = valid & (tgt.sum(-1) > 0)
            hit = (att[:, 0] * tgt).sum(-1)
            if vis_t.any():
                stats["attn_target_hit_q0"] = hit[vis_t].mean().item()
                stats["attn_target_hit_ctx"] = (att[:, 1:] * tgt[:, None]).sum(-1).mean(-1)[vis_t].mean().item()
                stats["attn_target_frac_tokens"] = (tgt[vis_t].mean(-1)).mean().item()
            stats["attn_sonar_share"] = att[valid][:, :, :ns].sum(-1).mean().item()
            if self.attn_weight > 0 and vis_t.any():
                attn_l = -(hit[vis_t] + 1e-6).log().mean()
                stats["attn_loss"] = attn_l.item()
                total = total + self.attn_weight / max(self.aux_weight, 1e-6) * attn_l
        for g, (pr, tg) in self._extra.items():
            e = (pr - tg).abs().mean()
            total = total + e
            stats[f"{g}_l1"] = e.item()
        if self._tok is not None and self.training and torch.is_grad_enabled():
            kv, tgt, lab, valid = self._tok
            ns = self.fuse.n_s
            ks, kc = self._keep
            n = kv.shape[0]
            on = torch.ones(n, dtype=torch.bool, device=kv.device)
            avail = torch.cat([(ks if ks is not None else on)[:, None].expand(n, ns),
                               (kc if kc is not None else on)[:, None].expand(n, tgt.shape[1] - ns)], 1)
            avail = (avail & valid[:, None]).float()
            tok = self.tok_head(kv)
            bce = nn.functional.binary_cross_entropy_with_logits
            l_t = (bce(tok[..., 0], tgt, pos_weight=torch.tensor(8.0, device=kv.device), reduction="none") * avail).sum() / avail.sum().clamp_min(1)
            l_s = (bce(tok[..., 1], lab, reduction="none") * avail).sum() / avail.sum().clamp_min(1)
            stats["tok_target"], stats["tok_scene"] = l_t.item(), l_s.item()
            total = total + self.tok_weight / max(self.aux_weight, 1e-6) * (l_t + l_s)
        if self._real_keys and self.training and torch.is_grad_enabled():
            l_real, st_real = self._real_loss()
            total = total + self.real_weight / max(self.aux_weight, 1e-6) * l_real
            stats.update(st_real)
        return self.aux_weight * total, stats

    def _real_loss(self):
        """Real frames (one modality, the other masked out): RGBS50 target tokens + the target query's attention on
        them, UATD object tokens; augmented like in the perception pretraining (utracker.distill.perception_aug)."""
        from .perception_aug import aug_rgb, aug_sonar

        dev, ns = self.rnn_device, self.fuse.n_s
        pos_w = torch.tensor(8.0, device=dev)
        total, st = torch.zeros((), device=dev), {}
        for name, m in self._real_keys:
            if (self.fuse.enc_s is None) if m == "sonar" else (self.fuse.enc_c is None):
                continue  # a single-modality student: frames of the other sensor have nothing to train
            img, mask = getattr(self, f"real_{name}_{m}_img"), getattr(self, f"real_{name}_{m}_mask")
            j = torch.randint(0, len(img), (self.real_batch,), device=dev)
            x, t = img[j], mask[j]
            if m == "sonar":
                x, t = aug_sonar(x, t, zoom=(0.6, 1.6) if name == "rgbs50" else (1.0, 1.0), mirror=True)
            else:
                x = aug_rgb(x)
            B = x.shape[0]
            on = torch.ones(B, dtype=torch.bool, device=dev)
            if m == "sonar":
                sonar, rgb, ks, kc, sl = x, torch.zeros(B, *self.fuse_rgb_shape, dtype=torch.uint8, device=dev), on, ~on, slice(0, ns)
            else:
                sonar, rgb, ks, kc, sl = torch.zeros(B, *self.fuse_sonar_shape, dtype=torch.uint8, device=dev), x, ~on, on, slice(ns, None)
            self.fuse(sonar, rgb, torch.zeros(B, self.fuse.film.in_features, device=dev), ks, kc)
            tok = self.tok_head(self.fuse.last_kv)
            if name == "uatd":
                l_ = nn.functional.binary_cross_entropy_with_logits(tok[:, sl, 2], t, pos_weight=pos_w)
            else:
                l_ = nn.functional.binary_cross_entropy_with_logits(tok[:, sl, 0], t, pos_weight=pos_w)
                present = t.sum(1) > 0
                if present.any() and self.attn_weight > 0 and self.fuse.last_attn is not None:  # (attn_weight 0: no attention supervision at all)
                    hit = (self.fuse.last_attn[:, 0, sl] * t).sum(1)
                    l_ = l_ + 0.5 * -(hit[present] + 1e-6).log().mean()
                    st[f"real_{name}_{m}_hit"] = hit[present].mean().item()
            st[f"real_{name}_{m}_loss"] = l_.item()
            total = total + l_
        return total, st

    @property
    def rnn_device(self):
        return next(self.parameters()).device

    def reset(self, dones: torch.Tensor | None = None, hidden_state: HiddenState = None) -> None:
        self.rnn.reset(dones, hidden_state)

    def get_hidden_state(self) -> HiddenState:
        return self.rnn.hidden_state

    def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
        self.rnn.detach_hidden_state(dones)

    def as_jit(self) -> nn.Module:
        raise NotImplementedError("student export: see utracker.distill.export (to be added with deployment)")


def count_parameters(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def _selftest():  # quick shape check on CPU
    E = 4
    obs = TensorDict({"sonar": torch.randint(0, 255, (E, 1, 128, 128), dtype=torch.uint8),
                      "rgb": torch.randint(0, 255, (E, 3, 72, 128), dtype=torch.uint8),
                      "proprio": torch.randn(E, 14), "aux": torch.rand(E, 22), "critic": torch.randn(E, 90)}, batch_size=[E])
    m = StudentModel(obs, {"actor": ["sonar", "rgb", "proprio"], "critic": ["critic"]}, "actor", 4,
                     distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.3})
    a = m(obs, stochastic_output=True)
    loss, st = m.aux_loss()
    print(a.shape, float(loss), st, count_parameters(m), math.isfinite(float(loss)))


if __name__ == "__main__":
    _selftest()
