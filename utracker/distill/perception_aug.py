"""Training-time augmentation of the student's sensor frames (perception pretraining and the real-data co-training
during distillation): sonar range zoom / gain / gamma / speckle / blur / bearing mirror with token labels moved along,
camera colour / noise / blur. Frames are uint8, on any device."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _u(B, dev, lo, hi):
    return lo + (hi - lo) * torch.rand(B, device=dev)


def aug_sonar(img, mask=None, zoom=(1.0, 1.0), mirror=False):
    """Training-time sonar augmentation on (B, 1, 128, 128) uint8 polar frames (+ (B, 256) token masks, moved the same
    way): range zoom (row r <- row r / s: s < 1 compresses the scene into fewer rows, as a longer range setting would),
    gain / gamma, multiplicative speckle, blur, optionally a bearing mirror. Returns uint8 frames."""
    B = img.shape[0]
    x = img.float() / 255.0
    if zoom != (1.0, 1.0):
        s = _u(B, img.device, *zoom)
        rows = torch.arange(128, device=img.device).float()
        src = (rows[None] + 0.5) / s[:, None] - 0.5  # (B, 128) source row of each output row
        gy = (src / 127 * 2 - 1)[:, :, None].expand(B, 128, 128)
        gx = torch.linspace(-1, 1, 128, device=img.device)[None, None].expand(B, 128, 128)
        grid = torch.stack([gx, gy], -1)
        x = F.grid_sample(x, grid, mode="bilinear", align_corners=True, padding_mode="zeros")
        if mask is not None:  # (B, k * 256): k token maps moved together
            m = F.interpolate(mask.view(B, -1, 16, 16), size=(128, 128), mode="nearest")
            m = F.grid_sample(m, grid, mode="nearest", align_corners=True, padding_mode="zeros")
            mask = F.adaptive_max_pool2d(m, (16, 16)).reshape(B, -1)
    gain, gam = _u(B, img.device, 0.7, 1.4)[:, None, None, None], _u(B, img.device, 0.7, 1.4)[:, None, None, None]
    x = (gain * x.clamp_min(0) ** gam).clamp(0, 1)
    sp = (torch.rand(B, device=img.device) < 0.5).float()[:, None, None, None]
    x = (x * (1 + sp * 0.3 * torch.randn_like(x))).clamp(0, 1)
    bl = torch.rand(B, device=img.device) < 0.3
    if bl.any():
        k = torch.tensor([0.25, 0.5, 0.25], device=img.device)
        k2 = (k[:, None] * k[None]).view(1, 1, 3, 3)
        x = torch.where(bl[:, None, None, None], F.conv2d(x, k2, padding=1), x)
    if mirror:
        fl = torch.rand(B, device=img.device) < 0.5
        x = torch.where(fl[:, None, None, None], x.flip(-1), x)
        if mask is not None:
            m2 = mask.view(B, -1, 16, 16)
            mask = torch.where(fl[:, None, None, None], m2.flip(-1), m2).reshape(B, -1)
    return (x * 255).round().to(torch.uint8), mask


def aug_rgb(img):
    """Training-time camera augmentation on (B, 3, 72, 128) uint8: brightness / contrast / saturation / colour cast,
    sensor noise, blur."""
    B = img.shape[0]
    x = img.float() / 255.0
    x = x * _u(B, img.device, 0.6, 1.4)[:, None, None, None]
    mean = x.mean((1, 2, 3), keepdim=True)
    x = (x - mean) * _u(B, img.device, 0.7, 1.3)[:, None, None, None] + mean
    grey = x.mean(1, keepdim=True)
    x = grey + (x - grey) * _u(B, img.device, 0.6, 1.4)[:, None, None, None]
    x = x * (1 + 0.1 * (2 * torch.rand(B, 3, 1, 1, device=img.device) - 1))
    x = x + _u(B, img.device, 0.0, 0.04)[:, None, None, None] * torch.randn_like(x)
    bl = torch.rand(B, device=img.device) < 0.3
    if bl.any():
        k = torch.tensor([0.25, 0.5, 0.25], device=img.device)
        k2 = (k[:, None] * k[None]).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
        x = torch.where(bl[:, None, None, None], F.conv2d(x, k2, padding=1, groups=3), x)
    return (x.clamp(0, 1) * 255).round().to(torch.uint8)
