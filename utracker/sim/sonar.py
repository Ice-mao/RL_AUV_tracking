"""Batched forward-looking imaging sonar (FLS) from RTX camera AOVs.

The renderer supplies, per pixel of a pinhole camera covering the sonar's field of view, the ray-traced range
(``distance_to_camera``), the world-frame surface normal and a semantic ``reflectivity`` label. Two image-formation
models turn these into (range bin x beam) images:

``oceansim``  Batched port of OceanSim's ImagingSonarSensor (Warp kernels in
              isaacsim/oceansim/utils/ImagingSonar_kernels.py): reflectivity * cos(incidence) * exp(-a r), summed per
              bin, normalized per range row, multiplicative Gaussian + range-dependent Rayleigh noise with a central
              streak (the HoloOcean IROS'22 noise model). Validated against the original (Pearson 0.99997).

``physical``  FLS image formation (Choi et al. 2021 moved to the image domain):
              - rays kept by their true elevation (asin of the ray's up component; a pinhole camera's vertical
                coverage shrinks toward the azimuth edges, so the render covers ``elev_max`` at the edges) and
                weighted by the two-way elevation beam pattern;
              - per-ray energy mu * cos(incidence) * dOmega / r^2 * 10^(-2 a r / 10): Lambertian backscatter
                (mu cos^2 per unit area times the ray footprint r^2 dOmega / cos), pinhole solid angle
                dOmega ~ cos^3(off-axis), two-way absorption a [dB/m];
              - each (range, beam) cell gets a circular complex-Gaussian amplitude (fully developed speckle),
                convolved with the azimuth beam pattern (sinc-like main lobe and side lobes: cross-talk arcs
                from bright returns) and the range pulse response, then |.|^2;
              - receiver noise N0 * Exp(1) added before the time-varied gain G(r) = (r / r_ref)^n * 10^(0.2 a_tvg r),
                so noise grows with range and shadows bottom out at the gained noise floor;
              - near-range ring-down and min-range blanking;
              - optional volume reverberation (scatterers in the water column; flat in range after the TVG) added to
                the scene power before the speckle, so it has the same grain as the echoes: the grey speckle floor of
                real Oculus images (RGBS50 pool sequences: background median ~17/255, speckle contrast ~0.3);
              - optional boresight streak: the Oculus zero-angle beam artifact (RGBS50: the centre column is ~1.8x
                its neighbours);
              - display: clip(g0 * G * I)^gamma (linear, like Oculus/Gemini exports) or a dB window, then 8-bit
                quantization. No per-row or per-frame max normalization (``row_norm`` > 0 adds OceanSim's row
                normalization to this chain: the control that separates it from OceanSim's noise model).
              Acoustic shadows follow from first-hit ray casting.

Sim-to-real artifacts (``art``, per-env tensors; off by default, see ``S2R_KEYS``), the departures of real FLS frames
from the model above that RGBS50 / UATD frames show and the device and installation leave open:
  - one-bounce multipath (method of images): an echo from range r also arrives via the water surface or the bottom at
    distance h, at the apparent range (r + sqrt(r^2 + 4 h^2)) / 2, weighted by the one-way elevation beam pattern at
    the bounce leg's elevation atan(2 h / r) and the bounce loss;
  - azimuth main-lobe width and side-lobe level, and range pulse length, per env (device mode, platform motion during
    a ping); multi-look speckle: real displays resample finer native cells, which averages 1-4 independent speckle
    realizations per pixel (RGBS50 fans: speckle contrast 0.29 vs 0.36 single-look);
  - near-field TVG under-compensation (the dark region at the apex of real frames) and ring-down level / length;
  - interference rings: in some frames a thin arc at one range across all beams, bright (another active acoustic
    device pinging asynchronously) or dark (a gain step), as in many RGBS50 frames.
Echo strength (target and scene reflectivity scales, per-frame target scintillation) is the caller's: it scales
``refl`` before the binning.

Tensors are batched over envs: dist (E, H, W, 1), normals (E, H, W, 3), refl (E, H, W).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class SonarCfg:
    model: str = "physical"  # "physical" | "oceansim"
    # geometry (defaults: Blueprint Oculus M750d, 750 kHz mode)
    range_min: float = 0.2
    range_max: float = 10.0
    range_res: float = 0.04  # m per range bin
    hfov: float = 130.0  # deg
    vfov: float = 20.0  # deg, elevation beamwidth (-3 dB)
    num_beams: int = 256  # azimuth bins across hfov
    elev_max: float = 15.0  # deg, rays kept up to this |elevation| (beam-pattern tails)
    render_width: int = 512
    # physical model
    beam_width: float = 1.0  # deg, azimuth -3 dB main lobe
    sidelobe_db: float = -28.0  # first side lobe (power), envelope falls ~1/angle
    pulse_res: float = 0.03  # m, range resolution (c tau / 2)
    footprint_samples: int = 4  # range sub-samples per ray across its footprint
    footprint_max: float = 0.5  # m, cap on a ray's range extent
    absorption_db_per_m: float = 0.21  # one-way, 750 kHz sea water (Francois-Garrison)
    noise_db: float = -56.0  # receiver noise N0 (pre-gain), dB re the calibration unit
    tvg_exp: float = 2.0  # G(r) ~ r^n compensates the r^-2 in the per-ray energy when n = 2
    tvg_absorption: bool = True  # gain also compensates absorption
    ringdown_db: float = -45.0
    ringdown_range: float = 0.25
    volume_db: float | None = None  # volume reverberation, mean power after the TVG (dB re the calibration unit)
    streak_gain: float = 0.0  # boresight streak: intensity x (1 + streak_gain) on the centre beam
    streak_width_deg: float = 0.3
    # OceanSim's row normalization inside this chain (0: off): the binned echo power of every range row is divided by
    # its maximum and set so that the row's strongest echo is displayed at this level (OceanSim: 0.5), all else equal
    row_norm: float = 0.0
    # display
    display: str = "linear"
    # gain/noise/gamma defaults fitted to UATD Gemini 1200ik polar frames (sim_eval/sonar_calibrate.py); real frames
    # span a wide gain range, so randomize per env around these (e.g. gain +-6 dB, noise +-8 dB, gamma 0.5-1.0)
    gain_db: float = 14.0
    gamma: float = 0.7
    dyn_range_db: float = 50.0  # log display only
    quantize: bool = True
    # oceansim model
    attenuation: float = 0.1
    gau_noise: float = 0.2
    ray_noise: float = 0.05
    central_peak: float = 2.0
    central_std: float = 0.001

    @property
    def render_height(self) -> int:
        """Square pixels; vertical coverage of +-elev_max at the azimuth edges: tan(v/2) = tan(elev_max)/cos(hfov/2)."""
        tv = math.tan(math.radians(self.elev_max)) / math.cos(math.radians(self.hfov) / 2)
        return max(8, 2 * int(math.ceil(self.render_width / 2 * tv / math.tan(math.radians(self.hfov) / 2))))

    @property
    def num_bins(self) -> int:
        return int(math.ceil((self.range_max - self.range_min) / self.range_res))

    def camera_aperture(self, focal: float = 10.0) -> tuple[float, float]:
        """(focal_length, horizontal_aperture) for a pinhole spanning hfov."""
        return focal, 2 * focal * math.tan(math.radians(self.hfov) / 2)


# per-env sim-to-real artifact parameters of ImagingSonar(..., art=...): all (E,) tensors
#   beam_width [deg], sidelobe_db, pulse_res [m]; ghost_h [m] (<= 0: no multipath), ghost_db (bounce loss);
#   near_r0 [m] (0: no TVG shortfall), ringdown_db, ringdown_range [m]; ring_p (per-frame probability of an
#   interference ring), ring_db (bright ring above the reverberation floor)
#   looks: independent speckle realizations averaged per cell (1-4; a display pixel spanning several native cells)
S2R_KEYS = ("beam_width", "sidelobe_db", "pulse_res", "ghost_h", "ghost_db", "near_r0", "ringdown_db", "ringdown_range",
            "ring_p", "ring_db", "looks")


class ReflectivityLookup:
    """Per-pixel reflectivity from semantic segmentation (raw ids or colorized RGBA packed into int32); default 1.0,
    overridden by a 'reflectivity' label, as in OceanSim's make_indexToProp_array."""

    def __init__(self, info: dict, device):
        keys, vals = [], []
        for k, labels in info.get("idToLabels", {}).items():
            refl = float(labels["reflectivity"]) if isinstance(labels, dict) and "reflectivity" in labels else 1.0
            k = k.strip()
            if k.startswith("("):
                r, g, b, a = (int(x) for x in k.strip("()").split(","))
                code = r | (g << 8) | (b << 16) | (a << 24)
                code = code - (1 << 32) if code >= (1 << 31) else code
            else:
                code = int(k)
            keys.append(code)
            vals.append(refl)
        order = sorted(range(len(keys)), key=lambda i: keys[i])
        self.keys = torch.tensor([keys[i] for i in order] or [0], dtype=torch.int64, device=device)
        self.vals = torch.tensor([vals[i] for i in order] or [1.0], dtype=torch.float32, device=device)

    def __call__(self, seg: torch.Tensor) -> torch.Tensor:
        seg = seg.long()
        idx = torch.searchsorted(self.keys, seg).clamp(max=len(self.keys) - 1)
        return torch.where(self.keys[idx] == seg, self.vals[idx], torch.ones_like(seg, dtype=torch.float32))


def quat_to_matrix_xyzw(q: torch.Tensor) -> torch.Tensor:
    x, y, z, w = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).view(*q.shape[:-1], 3, 3)


def quat_apply_xyzw(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    xyz, v = torch.broadcast_tensors(q[..., :3], v)
    t = xyz.cross(v, dim=-1) * 2
    return v + q[..., 3:4] * t + xyz.cross(t, dim=-1)


class ImagingSonar:
    def __init__(self, cfg: SonarCfg, device, width: int | None = None, height: int | None = None):
        self.cfg = cfg
        self.device = device
        W = width or cfg.render_width
        H = height or cfg.render_height
        f = (W / 2) / math.tan(math.radians(cfg.hfov) / 2)
        u = torch.arange(W, device=device) + 0.5 - W / 2
        v = torch.arange(H, device=device) + 0.5 - H / 2
        vv, uu = torch.meshgrid(v, u, indexing="ij")
        d = torch.stack([torch.ones_like(uu), -uu / f, -vv / f], -1)  # camera "world" convention: x fwd, y left, z up
        self.dirs = d / torch.linalg.norm(d, dim=-1, keepdim=True)  # (H, W, 3)
        self.elev = torch.asin(self.dirs[..., 2].clamp(-1, 1))
        self.azi = torch.atan2(self.dirs[..., 0], -self.dirs[..., 1])  # OceanSim convention: 90 deg = boresight
        self.min_azi = math.radians(90 - cfg.hfov / 2)
        self.nr, self.na = cfg.num_bins, cfg.num_beams
        self.ang_res = math.radians(cfg.hfov) / self.na
        beam = torch.floor((self.azi - self.min_azi) / self.ang_res).int()
        self.beam = torch.where((beam >= 0) & (beam < self.na), beam, torch.full_like(beam, -1))
        self.r_centers = cfg.range_min + (torch.arange(self.nr, device=device) + 0.5) * cfg.range_res
        self.a_centers = self.min_azi + (torch.arange(self.na, device=device) + 0.5) * self.ang_res
        # physical: solid angle ~ cos^3(off-axis) times the two-way elevation beam pattern, |elev| <= elev_max
        el_w = torch.exp(-4 * math.log(2) * (self.elev / math.radians(cfg.vfov)) ** 2)
        keep = self.elev.abs() <= math.radians(cfg.elev_max)
        self.pixel_w = torch.where(keep, self.dirs[..., 0] ** 3 * el_w, torch.zeros_like(el_w))
        # calibration unit: a mu = 1 surface at normal incidence filling one (range, beam) cell has power ~ 1
        self.cell_norm = self.pixel_w.sum() / (self.na * max(1, int(keep.any(1).sum().item()))) * H
        self.dirs, self.pixel_w = self.dirs.contiguous(), self.pixel_w.contiguous()
        self._build_kernels()
        self.use_warp = False
        if torch.device(device).type == "cuda":
            try:
                from . import sonar_warp  # noqa: F401

                self.use_warp = True
            except ImportError:
                pass

    def _build_kernels(self):
        cfg = self.cfg
        k = torch.arange(self.na, device=self.device)
        k = torch.minimum(k, self.na - k).float() * math.degrees(self.ang_res)  # angular offset, deg
        main = torch.exp(-4 * math.log(2) * (k / cfg.beam_width) ** 2)
        k0 = 1.5 * cfg.beam_width
        side = 10 ** (cfg.sidelobe_db / 20) * (k0 / k.clamp_min(k0))
        amp = torch.maximum(main, torch.where(k >= k0, side, torch.zeros_like(side)))
        self.az_kernel_f = torch.fft.fft((amp / amp.square().sum().sqrt()).to(torch.complex64))
        sig = max(cfg.pulse_res / cfg.range_res, 0.3) / 2.355 * math.sqrt(2)  # intensity FWHM -> amplitude sigma
        half = max(1, int(math.ceil(3 * sig)))
        t = torch.arange(-half, half + 1, device=self.device).float()
        rk = torch.exp(-0.5 * (t / sig) ** 2)
        self.r_kernel = (rk / rk.square().sum().sqrt()).view(1, 1, -1, 1)
        r = self.r_centers
        gain = (r / 1.0) ** cfg.tvg_exp
        if cfg.tvg_absorption:
            gain = gain * 10 ** (2 * cfg.absorption_db_per_m * r / 10)
        self.tvg = gain[None, :, None]

    def _bin(self, dist, intensity, keep):
        E = dist.shape[0]
        ri = torch.floor((dist - self.cfg.range_min) / self.cfg.range_res).long()
        ai = self.beam.long().expand_as(ri)
        keep = keep & (ri >= 0) & (ri < self.nr) & (ai >= 0)
        flat = torch.where(keep, ri * self.na + ai, torch.zeros_like(ri)).view(E, -1)
        out = torch.zeros(E, self.nr * self.na, device=self.device)
        out.scatter_add_(1, flat, torch.where(keep, intensity, torch.zeros_like(intensity)).view(E, -1))
        return out.view(E, self.nr, self.na)

    @torch.no_grad()
    def __call__(self, dist, normals, refl, quat_w_world, generator: torch.Generator | None = None,
                 noise: bool = True, gain_db: torch.Tensor | None = None, noise_db: torch.Tensor | None = None,
                 gamma: torch.Tensor | None = None, volume_db: torch.Tensor | None = None,
                 streak: torch.Tensor | None = None, art: dict | None = None) -> torch.Tensor:
        """(E, num_bins, num_beams) in [0, 1]; rows near -> far, columns right -> left (OceanSim order).
        ``gain_db`` / ``noise_db`` / ``gamma`` / ``volume_db`` / ``streak`` (E,) override the cfg values per env
        (domain randomization); ``art`` adds the sim-to-real artifacts (``S2R_KEYS``, physical model only)."""
        self._env_params = (gain_db, noise_db, gamma)
        self._env_extra = (volume_db, streak)
        self._art = art
        if self.cfg.model == "physical" and self.use_warp:
            from .sonar_warp import splat

            cfg = self.cfg
            P = splat(dist[..., 0], normals, refl, quat_to_matrix_xyzw(quat_w_world), self.dirs, self.pixel_w,
                      self.beam, self.nr, self.na, cfg.range_min, cfg.range_res,
                      2 * cfg.absorption_db_per_m * math.log(10) / 10, 1 / float(self.cell_norm),
                      cfg.footprint_max, cfg.footprint_samples)
            return self._speckle(P, noise, generator)
        dist = dist[..., 0]
        valid = torch.isfinite(dist) & (dist > 0)
        dist = torch.where(valid, dist, torch.zeros_like(dist))
        dirs_w = quat_apply_xyzw(quat_w_world[:, None, None, :], self.dirs[None])
        cos_inc = -(dirs_w * normals[..., :3]).sum(-1)
        if self.cfg.model == "oceansim":
            return self._oceansim(dist, valid, refl, cos_inc, noise, generator)
        return self._physical(dist, valid, refl, cos_inc, noise, generator)

    def _oceansim(self, dist, valid, refl, cos_inc, noise, gen):
        cfg = self.cfg
        img = self._bin(dist, refl * cos_inc * torch.exp(-cfg.attenuation * dist), valid)
        row_max = img.amax(-1, keepdim=True).clamp_min(0.0)
        img = torch.where(row_max != 0, img / torch.where(row_max != 0, row_max, torch.ones_like(row_max)), img)
        R, A = self.r_centers[:, None], self.a_centers[None, :]
        if noise:
            gau = cfg.gau_noise * torch.randn(img.shape, device=img.device, generator=gen)
            n1 = torch.randn(img.shape, device=img.device, generator=gen)
            n2 = torch.randn(img.shape, device=img.device, generator=gen)
            ray = (R / cfg.range_max) ** 2 * (1 + cfg.central_peak * torch.exp(-((A - math.pi / 2) ** 2) / cfg.central_std)) \
                * cfg.ray_noise * torch.sqrt(n1 * n1 + n2 * n2)
            img = img * (0.5 + gau) + ray
        else:
            img = img * 0.5
        return img.clamp(0, 1)

    def _physical(self, dist, valid, refl, cos_inc, noise, gen):
        cfg = self.cfg
        a = cfg.absorption_db_per_m
        r = dist.clamp_min(cfg.range_min)
        energy = refl * cos_inc.clamp_min(0) * self.pixel_w[None] / r**2 * 10 ** (-2 * a * r / 10) / self.cell_norm
        keep = valid & (self.pixel_w[None] > 0)
        # A ray stands for its whole footprint, which at grazing incidence spans several range bins; binning only
        # the centre leaves empty bins between pixel rows (iso-range banding). Splat over the footprint's range
        # extent, taken from the smaller one-sided range step to the vertical neighbours (robust at occlusion edges).
        d = torch.where(keep, dist, torch.full_like(dist, float("nan")))
        fwd = (d[:, 1:] - d[:, :-1]).abs()
        inf = torch.full_like(d[:, :1], float("inf"))
        extent = torch.fmin(torch.cat([fwd, inf], 1), torch.cat([inf, fwd], 1))
        extent = torch.nan_to_num(extent, nan=0.0, posinf=0.0).clamp(max=self.cfg.footprint_max)
        K = self.cfg.footprint_samples
        P = sum(self._bin(dist + ((k + 0.5) / K - 0.5) * extent, energy / K, keep) for k in range(K))
        return self._speckle(P, noise, gen)

    def _speckle(self, P, noise, gen):
        """Binned power (E, nr, na) -> coherent speckle, beam pattern, pulse response, noise, TVG, display."""
        cfg = self.cfg
        E = P.shape[0]
        art = getattr(self, "_art", None)
        ex = lambda k: art[k][:, None, None]  # noqa: E731
        vol, streak = getattr(self, "_env_extra", (None, None))
        vol = vol[:, None, None] if vol is not None else cfg.volume_db
        if cfg.row_norm > 0:
            P = self._row_normalize(P)
        if art is not None:  # one-bounce multipath: a weaker copy of the scene's echoes at longer apparent ranges
            P = P + self._multipath(P, art["ghost_h"], art["ghost_db"])
        if noise and vol is not None:  # volume reverberation: flat after the TVG, speckled like the echoes
            P = P + 10 ** (torch.as_tensor(vol, device=P.device) / 10) / self.tvg
        if art is not None:  # per-env beam pattern and pulse response; multi-look: a display cell averages `looks`
            kf = self._az_kernel_env(art["beam_width"], art["sidelobe_db"])[:, None]  # independent resolution cells
            looks = art["looks"].round().clamp(1, 4) if noise and "looks" in art else torch.ones(E, device=P.device)
            I = torch.zeros_like(P)
            for k in range(int(looks.max())):
                if noise:
                    z = torch.sqrt(P / 2) * torch.complex(torch.randn(P.shape, device=P.device, generator=gen),
                                                          torch.randn(P.shape, device=P.device, generator=gen))
                else:
                    z = torch.sqrt(P).to(torch.complex64)
                z = self._range_conv_env(torch.fft.ifft(torch.fft.fft(z, dim=-1) * kf, dim=-1), art["pulse_res"])
                I = I + (k < looks).float()[:, None, None] / looks[:, None, None] * (z.real ** 2 + z.imag ** 2)
        else:
            # ``ablate`` (component study, sim_eval/sonar_s2r_calib.py "fit:...,abl=a+b"): stages left out of the chain
            ab = getattr(self, "ablate", ())
            if noise and "speckle" not in ab:
                z = torch.sqrt(P / 2) * torch.complex(torch.randn(P.shape, device=P.device, generator=gen),
                                                      torch.randn(P.shape, device=P.device, generator=gen))
            else:
                z = torch.sqrt(P).to(torch.complex64)
            if "beam" not in ab:
                z = torch.fft.ifft(torch.fft.fft(z, dim=-1) * self.az_kernel_f, dim=-1)  # azimuth beam pattern
            zr = torch.stack([z.real, z.imag], 1).reshape(E * 2, 1, self.nr, self.na)
            if "pulse" not in ab:
                zr = F.conv2d(zr, self.r_kernel, padding=(self.r_kernel.shape[2] // 2, 0))
            zr = zr.reshape(E, 2, self.nr, self.na)
            I = zr[:, 0] ** 2 + zr[:, 1] ** 2
        R = self.r_centers[None, :, None]
        ab = getattr(self, "ablate", ()) if art is None else ()
        if noise:
            nd = getattr(self, "_env_params", (None, None, None))[1]
            n0 = 10 ** (nd[:, None, None] / 10) if nd is not None else 10 ** (cfg.noise_db / 10)
            if "rxnoise" not in ab:
                I = I + n0 * torch.empty_like(I).exponential_(generator=gen)
            if art is not None:
                ring = 10 ** (ex("ringdown_db") / 10) * torch.exp(-(R - cfg.range_min) / ex("ringdown_range").clamp_min(1e-3))
            else:
                ring = 10 ** (cfg.ringdown_db / 10) * torch.exp(-(R - cfg.range_min) / max(cfg.ringdown_range, 1e-3))
            if "ringdown" not in ab:
                I = I + ring * torch.empty_like(I).exponential_(generator=gen)
        I = I * self.tvg
        if art is not None:
            r0 = ex("near_r0")  # TVG short of the spreading loss near the head: x (1 - exp(-(r - r_min) / r0))^2
            I = I * torch.where(r0 > 1e-3, (1 - torch.exp(-(R - cfg.range_min) / r0.clamp_min(1e-3))) ** 2, torch.ones_like(r0))
            if noise:
                I = self._rings(I, art, vol if vol is not None else -33.0, gen)
        streak = streak[:, None, None] if streak is not None else cfg.streak_gain
        if not (isinstance(streak, float) and streak == 0.0):
            prof = torch.exp(-0.5 * ((self.a_centers - math.pi / 2) / math.radians(cfg.streak_width_deg)) ** 2)
            I = I * (1 + streak * prof[None, None, :])
        self.last_power = I
        return self.display(I)

    def _row_normalize(self, P):
        """Row normalization of the echo power (before reverberation, speckle and noise): every range row / its maximum,
        times the power that ``display`` maps to ``cfg.row_norm`` (per env when gain and display curve are randomized)."""
        cfg = self.cfg
        g_db, _, gam = getattr(self, "_env_params", (None, None, None))
        g_db = g_db[:, None, None] if g_db is not None else cfg.gain_db
        gam = gam[:, None, None] if gam is not None else cfg.gamma
        if cfg.display == "log":
            lvl_db = g_db - cfg.dyn_range_db * (1 - cfg.row_norm)
        else:
            lvl_db = 10 * math.log10(cfg.row_norm) / gam - g_db
        m = P.amax(-1, keepdim=True)
        return torch.where(m > 0, P / m.clamp_min(1e-30) * 10 ** (lvl_db / 10) / self.tvg, P)

    def _multipath(self, P, h, g_db):
        """One bounce off a plane at distance h (E,) (surface or bottom; h <= 0: none): the echo from range r also
        returns at (r + sqrt(r^2 + 4 h^2)) / 2, i.e. apparent range r_g shows the echo of r = (r_g^2 - h^2) / r_g, its
        bounce leg at elevation atan(2 h / r) through the one-way elevation pattern, times the bounce loss g_db."""
        cfg = self.cfg
        Rg = self.r_centers[None, :]
        h = h[:, None]
        rs = (Rg**2 - h**2) / Rg
        f = (rs - cfg.range_min) / cfg.range_res - 0.5
        ok = (h > 0) & (f >= 0) & (f <= self.nr - 1)
        f = f.clamp(0, self.nr - 1)
        i0 = f.floor().long()
        i1 = (i0 + 1).clamp(max=self.nr - 1)
        w = (f - i0)[..., None]
        Pi = P.gather(1, i0[..., None].expand(-1, -1, self.na)) * (1 - w) + P.gather(1, i1[..., None].expand(-1, -1, self.na)) * w
        el = torch.atan2(2 * h.clamp_min(0), rs.clamp_min(1e-3))
        a = 10 ** (g_db[:, None] / 10) * torch.exp(-2 * math.log(2) * (el / math.radians(cfg.vfov)) ** 2)
        return torch.where(ok, a, torch.zeros_like(a))[..., None] * Pi

    def _az_kernel_env(self, bw, sl_db):
        """Per-env azimuth amplitude pattern (main lobe width bw [deg], side lobes sl_db), FFT over the beams: (E, na)."""
        k = torch.arange(self.na, device=self.device)
        k = (torch.minimum(k, self.na - k).float() * math.degrees(self.ang_res))[None]
        bw, sl = bw[:, None], sl_db[:, None]
        main = torch.exp(-4 * math.log(2) * (k / bw) ** 2)
        k0 = 1.5 * bw
        side = 10 ** (sl / 20) * (k0 / torch.maximum(k, k0))
        amp = torch.maximum(main, torch.where(k >= k0, side, torch.zeros_like(side)))
        return torch.fft.fft((amp / amp.square().sum(-1, keepdim=True).sqrt()).to(torch.complex64), dim=-1)

    def _range_conv_env(self, z, pulse_res):
        """Per-env Gaussian range pulse response (intensity FWHM pulse_res [m]) on the complex image, by FFT over range."""
        sig = (pulse_res / self.cfg.range_res).clamp_min(0.3) / 2.355 * math.sqrt(2)  # (E,) amplitude sigma [bins]
        half = max(1, int(math.ceil(3 * float(sig.max()))))
        n = self.nr + half
        t = torch.arange(n, device=self.device)
        t = torch.where(t <= n // 2, t, t - n).float()[None]
        rk = torch.exp(-0.5 * (t / sig[:, None]) ** 2) * (t.abs() <= half)
        rk = rk / rk.square().sum(-1, keepdim=True).sqrt()
        Z = torch.fft.fft(F.pad(z, (0, 0, 0, half)), dim=1) * torch.fft.fft(rk.to(torch.complex64), dim=-1)[..., None]
        return torch.fft.ifft(Z, dim=1)[:, : self.nr]

    def _rings(self, I, art, vol_db, gen):
        """Interference rings (after the TVG): with probability ring_p per frame, up to two thin arcs at random ranges
        across all beams, bright (ring_db above the reverberation floor, speckled) or dark (a 40-80 % gain dip)."""
        cfg = self.cfg
        E = I.shape[0]
        R = self.r_centers[None, :, None]
        ref = 10 ** (torch.as_tensor(vol_db, device=I.device, dtype=torch.float32) / 10)
        u = lambda: torch.rand(E, device=I.device, generator=gen)[:, None, None]  # noqa: E731
        for _ in range(2):
            fire = (u() < art["ring_p"][:, None, None]).float()
            r_c = cfg.range_min + (cfg.range_max - cfg.range_min) * u()
            prof = fire * torch.exp(-0.5 * ((R - r_c) / (cfg.range_res * (0.5 + 1.0 * u()))) ** 2)
            dark = (u() < 0.5).float()
            bright = ref * 10 ** (art["ring_db"][:, None, None] / 10) * prof * torch.empty_like(I).exponential_(generator=gen)
            I = I * (1 - dark * (0.4 + 0.4 * u()) * prof) + (1 - dark) * bright
        return I

    def display(self, I: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        g_db, _, gam = getattr(self, "_env_params", (None, None, None))
        g_db = g_db[:, None, None] if g_db is not None else cfg.gain_db
        gam = gam[:, None, None] if gam is not None else cfg.gamma
        if cfg.display == "log":
            db = 10 * torch.log10(I + 1e-12)
            y = ((db - (g_db - cfg.dyn_range_db)) / cfg.dyn_range_db).clamp(0, 1)
        else:
            y = (I * 10 ** (g_db / 10)).clamp(0, 1) ** gam
        return torch.round(y * 255) / 255 if cfg.quantize else y

    def fan_coords(self):
        """(x right, y forward) of every (range bin, beam) centre."""
        R, A = torch.meshgrid(self.r_centers, self.a_centers, indexing="ij")
        return R * torch.cos(A), R * torch.sin(A)


def fan_image(img: torch.Tensor, cfg: SonarCfg, height: int = 400) -> torch.Tensor:
    """(E, num_bins, num_beams) polar image (columns right -> left) -> (E, height, width) cartesian fan with the apex
    at the bottom centre and the sonar's left on the image left. Bilinear; outside the fan = 0."""
    E = img.shape[0]
    rmax, half = cfg.range_max, math.radians(cfg.hfov) / 2
    width = int(round(2 * height * (math.sin(half) if half < math.pi / 2 else 1.0)))
    Y, X = torch.meshgrid(torch.linspace(rmax, 0, height, device=img.device),
                          torch.linspace(-rmax * math.sin(half), rmax * math.sin(half), width, device=img.device), indexing="ij")
    r = torch.sqrt(X**2 + Y**2)
    th = torch.atan2(-X, Y)  # from boresight, positive = left
    gy = (r - cfg.range_min) / (rmax - cfg.range_min) * 2 - 1
    gx = th / half  # column index grows from right (-half) to left (+half)
    grid = torch.stack([gx, gy], -1)[None].expand(E, -1, -1, -1)
    out = F.grid_sample(img[:, None].float(), grid, mode="bilinear", align_corners=False, padding_mode="zeros")[:, 0]
    return out * ((r >= cfg.range_min) & (r <= rmax) & (th.abs() <= half))
