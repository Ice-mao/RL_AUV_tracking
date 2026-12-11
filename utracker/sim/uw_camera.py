"""Batched underwater image formation on RTX camera output (OceanSim UW_render model, Akkaynak & Treibitz form):

    J = I * exp(-beta_D * d) + B_inf * (1 - exp(-beta_B * d))

per colour channel, with d the per-pixel range. OceanSim's UW_Camera default parameters are the "oceansim" preset;
the other presets and ``sample_water`` give per-env domain randomization of attenuation, veiling light and
backscatter. Optional per-env extras: marine snow (suspended particles in front of the scene, depth-tested, lit by
the veiling light and attenuated with range, blurred by distance) and lens/lighting vignetting.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

# (B_inf RGB in [0, 1], beta_B backscatter coeff RGB [1/m], beta_D attenuation coeff RGB [1/m])
WATER_PRESETS = {
    "oceansim": ((0.0, 0.31, 0.24), (0.05, 0.05, 0.2), (0.05, 0.05, 0.05)),  # OceanSim UW_Camera defaults
    "clear": ((0.05, 0.25, 0.35), (0.03, 0.03, 0.05), (0.25, 0.06, 0.04)),
    "coastal": ((0.08, 0.32, 0.30), (0.08, 0.08, 0.10), (0.40, 0.12, 0.10)),
    "turbid": ((0.15, 0.35, 0.25), (0.25, 0.25, 0.30), (0.60, 0.30, 0.35)),
    # filtered pool water: close to pure-water absorption (red ~0.35-0.45 /m, green ~0.06, blue ~0.02), little scatter
    "pool": ((0.06, 0.32, 0.42), (0.02, 0.025, 0.03), (0.38, 0.07, 0.035)),
}


# Water types (Akkaynak & Treibitz 2018, beam-attenuation basis, wideband RGB for a typical camera (Nikon D90, D65
# illuminant), digitised from the paper's and its supplement's figures, about +-10 %): (beta_D RGB, beta_B RGB,
# veiling-light hue RGB normalized to max 1).
# 5C is interpolated between 3C and 7C (the source's 5C row duplicates 3C); oceanic_ib = 0.6 x oceanic_ii (clearer);
# pool = filtered water at 0.1-0.5 NTU (pure-water absorption + particle scattering), dark veiling light.
WATER_TYPES = {
    "oceanic_ib": ((0.39, 0.30, 0.32), (0.29, 0.26, 0.29), (0.05, 0.40, 1.0)),
    "oceanic_ii": ((0.65, 0.50, 0.53), (0.48, 0.43, 0.49), (0.13, 0.64, 1.0)),
    "oceanic_iii": ((1.30, 1.25, 1.40), (1.10, 1.12, 1.32), (0.20, 0.78, 1.0)),
    "coastal_1c": ((0.70, 0.57, 0.66), (0.53, 0.48, 0.57), (0.25, 0.90, 0.92)),
    "coastal_3c": ((1.42, 1.38, 1.62), (1.18, 1.23, 1.48), (0.30, 1.0, 0.83)),
    "coastal_5c": ((1.58, 1.56, 1.86), (1.31, 1.39, 1.68), (0.35, 1.0, 0.56)),
    "coastal_7c": ((1.75, 1.75, 2.10), (1.45, 1.55, 1.88), (0.50, 1.0, 0.34)),
    "coastal_9c": ((3.60, 4.10, 5.00), (3.10, 3.50, 4.10), (0.93, 1.0, 0.15)),
    "pool": ((0.23, 0.10, 0.07), (0.05, 0.05, 0.06), (0.23, 0.64, 1.0)),
    "pool_turbid": ((0.46, 0.36, 0.37), (0.20, 0.20, 0.22), (0.23, 0.64, 1.0)),
}


def water_from_types(types: list[str], device, generator: torch.Generator | None = None,
                     brightness=(0.08, 0.35), jitter: float = 0.25, clarity=(0.35, 1.0),
                     clarity_values: torch.Tensor | None = None) -> torch.Tensor:
    """(E, 3, 3) water parameters [B_inf (linear, 0-1), beta_B, beta_D] for each env's water type, randomized:
    veiling-light brightness in ``brightness``, +-``jitter`` relative on every coefficient, and a per-env ``clarity``
    factor on both betas (clearer days / places than the type's tabulated values). ``clarity_values`` (E,) gives the
    clarity factors instead of drawing them (e.g. the env's own draw, which also sets the camera detection range)."""
    E = len(types)
    bd = torch.tensor([WATER_TYPES[t][0] for t in types], device=device)
    bb = torch.tensor([WATER_TYPES[t][1] for t in types], device=device)
    hue = torch.tensor([WATER_TYPES[t][2] for t in types], device=device)
    r = lambda *s: torch.rand(*s, device=device, generator=generator)  # noqa: E731
    lo = torch.where(torch.tensor(["pool" in t for t in types], device=device), 0.4, 1.0)[:, None]  # pools: darker
    b = (brightness[0] + (brightness[1] - brightness[0]) * r(E, 1)) * lo
    j = lambda: 1 + jitter * (2 * r(E, 3) - 1)  # noqa: E731
    c = clarity[0] + (clarity[1] - clarity[0]) * r(E, 1) if clarity_values is None else clarity_values.reshape(E, 1).float()
    return torch.stack([hue * b, bb * j() * c, bd * j() * c], 1)


def water_tensor(preset: str, n: int, device) -> torch.Tensor:
    """(n, 3, 3) rows = B_inf, beta_B, beta_D."""
    return torch.tensor(WATER_PRESETS[preset], device=device).expand(n, 3, 3).clone()


def sample_water(n: int, device, generator: torch.Generator | None = None) -> torch.Tensor:
    """Per-env random water: log-uniform interpolation between the clear and turbid presets plus colour jitter."""
    lo = torch.tensor(WATER_PRESETS["clear"], device=device)
    hi = torch.tensor(WATER_PRESETS["turbid"], device=device)
    t = torch.rand(n, 1, 1, device=device, generator=generator)
    w = lo * (hi / lo.clamp_min(1e-3)) ** t  # log interpolation keeps coefficients positive
    jitter = 1 + 0.15 * (2 * torch.rand(n, 3, 3, device=device, generator=generator) - 1)
    return w * jitter


# marine-snow size classes: blur sigma in pixels at the reference image width, and the particle range band [m]
SNOW_CLASSES = ((0.6, (1.5, 4.0)), (1.2, (0.6, 1.5)), (2.5, (0.25, 0.6)))


def sample_extras(n: int, device, generator: torch.Generator | None = None) -> dict:
    """Per-env marine-snow density (particles per 1e4 px), brightness and vignetting strength."""
    r = lambda lo, hi: lo + (hi - lo) * torch.rand(n, device=device, generator=generator)  # noqa: E731
    return {"snow_density": r(0.0, 6.0), "snow_gain": r(0.15, 0.6), "vignette": r(0.0, 0.45)}


def marine_snow(depth: torch.Tensor, water: torch.Tensor, density: torch.Tensor, gain: torch.Tensor,
                generator: torch.Generator | None = None, ref_width: int = 640) -> torch.Tensor:
    """Additive particle layer (E, H, W, 3) in [0, 255] units. Each size class scatters impulses at random pixels
    and ranges, keeps those in front of the scene surface, weights them by the veiling light and the round-trip
    attenuation, and blurs with the class's Gaussian (closer particles: bigger and softer)."""
    E, H, W = depth.shape[:3]
    dev = depth.device
    d_scene = torch.nan_to_num(depth[..., 0].float(), posinf=1e3)
    binf = water[:, 0] * 255.0  # (E, 3)
    beta = water[:, 1:].mean(1)  # (E, 3) mean of backscatter/attenuation coefficients
    out = torch.zeros(E, 3, H, W, device=dev)
    k_max = int(math.ceil(float(density.max()) * H * W / 1e4)) if E else 0
    for sigma, (dmin, dmax) in SNOW_CLASSES:
        if k_max == 0:
            break
        k = k_max // len(SNOW_CLASSES) + 1
        ys = torch.randint(0, H, (E, k), device=dev, generator=generator)
        xs = torch.randint(0, W, (E, k), device=dev, generator=generator)
        dp = dmin + (dmax - dmin) * torch.rand(E, k, device=dev, generator=generator)
        keep = torch.arange(k, device=dev)[None] < (density[:, None] * H * W / 1e4 / len(SNOW_CLASSES))
        keep &= dp < d_scene.view(E, -1).gather(1, ys * W + xs)  # in front of the scene surface
        amp = keep * gain[:, None] * (0.5 + torch.rand(E, k, device=dev, generator=generator))  # (E, k)
        col = (binf[:, None, :] * 0.6 + 255.0 * 0.4) * torch.exp(-dp[..., None] * beta[:, None, :])  # (E, k, 3)
        imp = torch.zeros(E, 3, H * W, device=dev)
        imp.scatter_add_(2, (ys * W + xs)[:, None, :].expand(-1, 3, -1), (amp[..., None] * col).permute(0, 2, 1))
        s = sigma * W / ref_width
        half = max(1, int(math.ceil(3 * s)))
        t = torch.arange(-half, half + 1, device=dev, dtype=torch.float32)
        g = torch.exp(-0.5 * (t / s) ** 2)
        g = g / g.max()  # peak-normalized: a particle's centre pixel gets its full brightness
        imp = imp.view(E * 3, 1, H, W)
        imp = F.conv2d(imp, g.view(1, 1, 1, -1), padding=(0, half))
        imp = F.conv2d(imp, g.view(1, 1, -1, 1), padding=(half, 0))
        out += imp.view(E, 3, H, W)
    return out.permute(0, 2, 3, 1)


def srgb_to_linear(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0, 1)
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def uw_render(rgb: torch.Tensor, depth: torch.Tensor, water: torch.Tensor | None = None, extras: dict | None = None,
              generator: torch.Generator | None = None, linear: bool = True) -> torch.Tensor:
    """rgb (E, H, W, 3|4) uint8 (sRGB), depth (E, H, W, 1) metres (inf = no hit) -> (E, H, W, 3) uint8.

    ``water`` is (E, 3, 3) from ``water_from_types`` / ``water_tensor`` / ``sample_water``; defaults to OceanSim's
    parameters. With ``linear`` the model acts on linear radiance (sRGB decoded, re-encoded after), which is what the
    coefficients mean physically (OceanSim applies them to 8-bit sRGB). ``extras`` adds marine snow and vignetting."""
    E, H, W = rgb.shape[:3]
    if water is None:
        water = water_tensor("oceansim", E, rgb.device)
    d = torch.nan_to_num(depth.float(), posinf=1e3)
    beta_b = water[:, 1][:, None, None, :]
    beta_d = water[:, 2][:, None, None, :]
    img = rgb[..., :3].float() / 255.0
    if linear:
        img = srgb_to_linear(img)
    out = img * torch.exp(-d * beta_d) + water[:, 0][:, None, None, :] * (1 - torch.exp(-d * beta_b))
    if extras is not None:
        out = out + marine_snow(depth, water, extras["snow_density"], extras["snow_gain"], generator) / 255.0
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, H, device=rgb.device), torch.linspace(-1, 1, W, device=rgb.device), indexing="ij")
        r2 = (xx**2 + yy**2) / 2
        out = out * (1 - extras["vignette"][:, None, None, None] * r2[None, ..., None])
    if linear:
        out = linear_to_srgb(out)
    return (out.clamp(0, 1) * 255).round().to(torch.uint8)
