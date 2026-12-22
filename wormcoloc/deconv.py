"""3D deconvolution for spinning-disk (and widefield) z-stacks.

What it does, in the terms AutoQuant uses:

* **Theoretical PSF** from the optics: objective NA, immersion refractive index,
  emission (and, for a spinning disk, excitation) wavelength, pixel size, z step and
  the pinhole as seen in the sample.  Scalar pupil-function model, computed on a finer
  grid and binned to the camera pixels.  For a spinning disk the PSF is the excitation
  PSF times the emission PSF blurred by the pinhole.
* **Non-blind deconvolution**: Richardson-Lucy maximum-likelihood iterations (the
  Poisson model that fits a photon-counting camera), with a constant background
  (camera offset) term and optional total-variation regularisation ("noise level").
  The total signal is conserved.
* **Blind (adaptive-PSF) deconvolution**: the image and the PSF are improved in turn,
  starting from the theoretical PSF.  After each PSF update the PSF is kept physical:
  non-negative, summing to one, band-limited to what the objective can pass, inside an
  hourglass-shaped support, and (optionally) radially symmetric about the optical axis.
* **Session PSF**: a PSF estimated once (by a blind run on a representative stack, or
  by averaging beads) is saved as a file and used, unchanged, for every stack of that
  imaging session.

This is an open re-implementation of the same family of methods, not AutoQuant's
code: results will be similar in kind but not identical.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
from dataclasses import asdict, dataclass, field

import numpy as np

try:
    import scipy.fft as _fft
    _FFT_KW = {"workers": -1}
except Exception:  # pragma: no cover
    import numpy.fft as _fft
    _FFT_KW = {}

NOISE_LEVELS = {"none": 0.0, "low": 0.0005, "medium": 0.002, "high": 0.006}


# --------------------------------------------------------------------------- #
# optics and the theoretical PSF

@dataclass
class Optics:
    na: float = 1.46
    n_immersion: float = 1.515
    em_nm: float = 519.0
    ex_nm: float = 470.0
    pixel_um: float = 0.11            # in the sample
    z_step_um: float = 0.2
    modality: str = "spinning_disk"   # 'spinning_disk' or 'widefield'
    pinhole_um: float = 60.0          # physical pinhole diameter (spinning disk)
    magnification: float = 100.0      # objective x any relay, for the pinhole in the sample
    crosstalk: float = 0.0            # spinning disk: share of light passing neighbouring pinholes

    def check(self):
        if not (0.1 < self.na < self.n_immersion):
            raise ValueError(f"NA {self.na} must be below the immersion index {self.n_immersion}")
        for k in ("em_nm", "pixel_um", "z_step_um"):
            if not getattr(self, k) or getattr(self, k) <= 0:
                raise ValueError(f"{k} must be positive")
        if self.modality == "spinning_disk" and (self.magnification <= 0 or self.pinhole_um <= 0):
            raise ValueError("spinning disk needs a pinhole size and a magnification")
        if not (0.0 <= float(self.crosstalk) < 0.95):
            raise ValueError("pinhole leak must be between 0 and 0.95")

    def to_dict(self):
        return asdict(self)


def _psf_shape(optics: Optics, nz_max: "int | None" = None) -> tuple:
    """A PSF window that holds the PSF well: about 3x the axial extent of the focus
    and 4 Airy radii laterally, odd in every axis."""
    airy = 0.61 * optics.em_nm / 1000.0 / optics.na
    zr = 2.0 * optics.n_immersion * optics.em_nm / 1000.0 / optics.na ** 2
    nz = int(np.ceil(4.0 * zr / optics.z_step_um)) * 2 + 1
    nz = int(np.clip(nz, 7, 81))
    if nz_max:
        nz = min(nz, nz_max if nz_max % 2 else nz_max - 1)
        nz = max(nz, 1)
    # laterally: the Airy pattern, and the out-of-focus cone over the axial window
    theta = np.arcsin(min(optics.na / optics.n_immersion, 0.999))
    cone = 0.5 * (nz // 2) * optics.z_step_um * np.tan(theta)
    nxy = int(np.ceil(max(4.5 * airy, cone) / optics.pixel_um)) * 2 + 1
    nxy = int(np.clip(nxy, 15, 65))
    return nz, nxy, nxy


def _widefield_intensity(na, n, lam_um, dx_os, n_os, zs, sa_waves=0.0):
    """|amplitude|^2 of the scalar widefield PSF on an (len(zs), n_os, n_os) grid."""
    k = np.fft.fftfreq(n_os, d=dx_os)
    kx, ky = np.meshgrid(k, k, indexing="xy")
    kr2 = kx ** 2 + ky ** 2
    kmax = na / lam_um
    pupil = (kr2 <= kmax ** 2).astype(complex)
    kz = np.sqrt(np.maximum((n / lam_um) ** 2 - kr2, 0.0))
    # aplanatic apodisation sqrt(cos theta)
    cos_t = np.sqrt(np.maximum(1.0 - kr2 * (lam_um / n) ** 2, 1e-6))
    pupil *= np.sqrt(cos_t)
    if sa_waves:
        rho2 = np.clip(kr2 / kmax ** 2, 0, 1)
        z40 = 6 * rho2 ** 2 - 6 * rho2 + 1                       # primary spherical
        pupil *= np.exp(2j * np.pi * sa_waves * z40)
    out = np.empty((len(zs), n_os, n_os), float)
    for i, z in enumerate(zs):
        f = np.fft.ifft2(pupil * np.exp(2j * np.pi * kz * z))
        out[i] = np.abs(np.fft.fftshift(f)) ** 2
    return out


def theoretical_psf(optics: Optics, shape: "tuple | None" = None, oversample: int = 3,
                    sa_waves: float = 0.0) -> np.ndarray:
    """PSF (Z, Y, X) normalised to sum 1, centred on the middle voxel."""
    optics.check()
    nz, ny, nx = shape or _psf_shape(optics)
    os_ = int(oversample) | 1                          # odd, so the centre falls on a voxel
    dx_os = optics.pixel_um / os_
    n_os = max(ny, nx) * os_
    n_fft = int(2 ** np.ceil(np.log2(max(n_os * 2, 64))))   # room against wrap-around
    zs = (np.arange(nz) - nz // 2) * optics.z_step_um
    det = _widefield_intensity(optics.na, optics.n_immersion, optics.em_nm / 1000.0,
                               dx_os, n_fft, zs, sa_waves)
    if optics.modality == "spinning_disk":
        exc = _widefield_intensity(optics.na, optics.n_immersion, optics.ex_nm / 1000.0,
                                   dx_os, n_fft, zs, sa_waves)
        r_pin = optics.pinhole_um / 2.0 / optics.magnification          # in the sample
        c = n_fft // 2
        yy, xx = np.mgrid[:n_fft, :n_fft]
        disk = (((yy - c) * dx_os) ** 2 + ((xx - c) * dx_os) ** 2 <= r_pin ** 2).astype(float)
        if disk.sum() == 0:
            disk[c, c] = 1.0
        D = _fft.fft2(np.fft.ifftshift(disk))
        det = np.real(_fft.ifft2(_fft.fft2(np.fft.ifftshift(det, axes=(1, 2))) * D))
        det = np.fft.fftshift(np.maximum(det, 0), axes=(1, 2))
        psf_os = exc * det
        ct = float(getattr(optics, "crosstalk", 0.0) or 0.0)
        if ct > 0:
            # light passing neighbouring pinholes: excitation is nearly uniform there and
            # detection is widefield, so this part of the PSF is the widefield emission
            # PSF (Wilson; Toomre & Pawley).  ct is its share of the PSF's total.
            wf = _widefield_intensity(optics.na, optics.n_immersion, optics.em_nm / 1000.0,
                                      dx_os, n_fft, zs, sa_waves)
            psf_os = (1 - ct) * psf_os / psf_os.sum() + ct * wf / wf.sum()
    else:
        psf_os = det
    # crop to the window and bin to camera pixels
    c = n_fft // 2
    half = n_os // 2
    psf_os = psf_os[:, c - half:c - half + n_os, c - half:c - half + n_os]
    psf = psf_os.reshape(nz, n_os // os_, os_, n_os // os_, os_).sum(axis=(2, 4))
    psf = psf[:, (psf.shape[1] - ny) // 2:(psf.shape[1] - ny) // 2 + ny,
              (psf.shape[2] - nx) // 2:(psf.shape[2] - nx) // 2 + nx]
    psf = np.maximum(psf, 0)
    return (psf / psf.sum()).astype(np.float32)


def psf_fwhm(psf: np.ndarray, pixel_um: float, z_step_um: float) -> dict:
    """Lateral and axial FWHM (µm) through the brightest voxel, by linear interpolation."""
    z0, y0, x0 = np.unravel_index(int(np.argmax(psf)), psf.shape)

    def fwhm(profile, step):
        p = np.asarray(profile, float)
        p = p - p.min()
        if p.max() <= 0:
            return float("nan")
        half = p.max() / 2
        i = int(np.argmax(p))
        left = i
        while left > 0 and p[left] > half:
            left -= 1
        right = i
        while right < len(p) - 1 and p[right] > half:
            right += 1
        if p[left] > half or p[right] > half:
            return float("nan")
        xl = left + (half - p[left]) / (p[left + 1] - p[left])
        xr = right - 1 + (p[right - 1] - half) / (p[right - 1] - p[right])
        return float((xr - xl) * step)
    lat = np.nanmean([fwhm(psf[z0, y0, :], pixel_um), fwhm(psf[z0, :, x0], pixel_um)])
    ax = fwhm(psf[:, y0, x0], z_step_um)
    return {"lateral_um": float(lat), "axial_um": float(ax)}


# --------------------------------------------------------------------------- #
# PSF constraints (blind deconvolution)

def _radial_symmetrise(psf: np.ndarray) -> np.ndarray:
    nz, ny, nx = psf.shape
    yy, xx = np.mgrid[:ny, :nx]
    r = np.hypot(yy - ny // 2, xx - nx // 2)
    ri = np.floor(r).astype(int)
    fr = r - ri
    out = np.empty_like(psf)
    nb = ri.max() + 2
    for z in range(nz):
        p = psf[z]
        s = np.bincount(ri.ravel(), (p * (1 - fr)).ravel(), nb) + \
            np.bincount((ri + 1).ravel(), (p * fr).ravel(), nb)
        w = np.bincount(ri.ravel(), (1 - fr).ravel(), nb) + \
            np.bincount((ri + 1).ravel(), fr.ravel(), nb)
        prof = s / np.maximum(w, 1e-12)
        out[z] = prof[ri] * (1 - fr) + prof[ri + 1] * fr
    return out


def _hourglass(shape, optics: Optics) -> np.ndarray:
    nz, ny, nx = shape
    zz, yy, xx = np.mgrid[:nz, :ny, :nx]
    z = np.abs(zz - nz // 2) * optics.z_step_um
    r = np.hypot((yy - ny // 2), (xx - nx // 2)) * optics.pixel_um
    theta = np.arcsin(min(optics.na / optics.n_immersion, 0.999))
    r0 = 1.5 * 0.61 * optics.em_nm / 1000.0 / optics.na + optics.pixel_um
    return r <= r0 + z * np.tan(theta) * 1.15


def _bandlimit(psf: np.ndarray, optics: Optics) -> np.ndarray:
    nz, ny, nx = psf.shape
    ky = np.fft.fftfreq(ny, d=optics.pixel_um)[:, None]
    kx = np.fft.rfftfreq(nx, d=optics.pixel_um)[None, :]
    keep = (kx ** 2 + ky ** 2) <= (2 * optics.na / (optics.em_nm / 1000.0) * 1.05) ** 2
    F = _fft.rfft2(psf, axes=(1, 2), **_FFT_KW)
    F *= keep[None]
    return _fft.irfft2(F, s=(ny, nx), axes=(1, 2), **_FFT_KW)


def constrain_psf(psf: np.ndarray, optics: Optics, symmetric: bool = True,
                  support: "np.ndarray | None" = None) -> np.ndarray:
    p = np.maximum(np.asarray(psf, float), 0)
    p = _bandlimit(p, optics)
    p = np.maximum(p, 0)
    if symmetric:
        p = _radial_symmetrise(p)
    if support is None:
        support = _hourglass(p.shape, optics)
    p = p * support
    # keep the peak in the middle of the window
    s = p.sum()
    if s <= 0:
        raise ValueError("PSF estimate collapsed")
    zz, yy, xx = np.indices(p.shape)
    cz, cy, cx = (float((p * zz).sum() / s), float((p * yy).sum() / s), float((p * xx).sum() / s))
    shift = (p.shape[0] // 2 - cz, p.shape[1] // 2 - cy, p.shape[2] // 2 - cx)
    if max(abs(v) for v in shift) > 0.25:
        from scipy.ndimage import shift as _shift
        p = np.maximum(_shift(p, shift, order=1, mode="constant"), 0)
    return (p / p.sum()).astype(np.float32)


# --------------------------------------------------------------------------- #
# Richardson-Lucy

class _Conv:
    """FFT convolution with a fixed PSF on a fixed padded grid."""

    def __init__(self, shape, psf):
        self.shape = tuple(int(_fft.next_fast_len(int(s), real=True)) if hasattr(_fft, "next_fast_len")
                           else int(s) for s in shape)
        self.set_psf(psf)

    def set_psf(self, psf):
        full = np.zeros(self.shape, np.float32)
        pz, py, px = psf.shape
        nz, ny, nx = self.shape
        pz2, py2, px2 = min(pz, nz), min(py, ny), min(px, nx)
        crop = psf[(pz - pz2) // 2:(pz - pz2) // 2 + pz2,
                   (py - py2) // 2:(py - py2) // 2 + py2,
                   (px - px2) // 2:(px - px2) // 2 + px2]
        full[:pz2, :py2, :px2] = crop / crop.sum()
        full = np.roll(full, (-(pz2 // 2), -(py2 // 2), -(px2 // 2)), axis=(0, 1, 2))
        self.kernel = full
        self.otf = _fft.rfftn(full, **_FFT_KW)

    def conv(self, x):
        return _fft.irfftn(_fft.rfftn(x, s=self.shape, **_FFT_KW) * self.otf, s=self.shape, **_FFT_KW)

    def corr(self, x):
        return _fft.irfftn(_fft.rfftn(x, s=self.shape, **_FFT_KW) * np.conj(self.otf),
                           s=self.shape, **_FFT_KW)


def _pad(img, pz, py, px):
    return np.pad(img, ((pz, pz), (py, py), (px, px)), mode="reflect" if min(img.shape) > 1 else "edge")


def _tv_term(est, lam):
    """Divergence of the normalised gradient (Dey et al. RL-TV)."""
    eps = 1e-6
    gz, gy, gx = np.gradient(est)
    norm = np.sqrt(gz ** 2 + gy ** 2 + gx ** 2) + eps
    div = (np.gradient(gz / norm, axis=0) + np.gradient(gy / norm, axis=1)
           + np.gradient(gx / norm, axis=2))
    return np.maximum(1.0 - lam * div, 0.2)


def _initial_estimate(data: np.ndarray, weight: np.ndarray, b: float) -> np.ndarray:
    """Start from the image itself (background removed, lightly smoothed) rather than a
    flat level: empty space then starts near zero, so the signal is right after few
    iterations.  Beyond the edges of the stack the start continues the edge values
    (an object cut by the edge goes on), not the mean level, which would leak light
    into the stack."""
    from scipy.ndimage import gaussian_filter
    inside = weight > 0
    idx = np.nonzero(inside.any(axis=(1, 2)))[0], np.nonzero(inside.any(axis=(0, 2)))[0], \
        np.nonzero(inside.any(axis=(0, 1)))[0]
    z0, z1 = idx[0][0], idx[0][-1] + 1
    y0, y1 = idx[1][0], idx[1][-1] + 1
    x0, x1 = idx[2][0], idx[2][-1] + 1
    sig = gaussian_filter(np.maximum(data[z0:z1, y0:y1, x0:x1] - b, 0), (0.5, 1.0, 1.0))
    floor = 1e-3 * max(float(sig.mean()), 1e-3)
    nz, ny, nx = data.shape
    est = np.pad(sig, ((z0, nz - z1), (y0, ny - y1), (x0, nx - x1)), mode="edge")
    return np.maximum(est, floor).astype(np.float32)


def estimate_background(stack: np.ndarray) -> float:
    """Camera offset plus dark signal.  The darkest part of any fluorescence z-stack is
    background; the stack is smoothed first so that the estimate is the background
    level, not the bottom of its noise."""
    from scipy.ndimage import gaussian_filter
    a = np.asarray(stack, np.float32)
    sm = gaussian_filter(a, (0.5, 2, 2) if a.ndim == 3 else 2)
    return float(np.percentile(sm, 1.0))


# where the deconvolution runs: 'auto' (a GPU when one works) or 'cpu'; set by the
# pipeline from its settings.  LAST_DEVICE records what the last run actually used.
GPU_MODE = "auto"
LAST_DEVICE = ""


def _backend(backend=None):
    from . import accel
    return backend or accel.select(GPU_MODE)


def _tv_term_dev(B, est, lam):
    eps = 1e-6
    gz, gy, gx = B.grad(est, 0), B.grad(est, 1), B.grad(est, 2)
    norm = B.sqrt(gz * gz + gy * gy + gx * gx) + eps
    div = B.grad(gz / norm, 0) + B.grad(gy / norm, 1) + B.grad(gx / norm, 2)
    return B.clamp_min(1.0 - lam * div, 0.2)


def richardson_lucy(stack: np.ndarray, psf: np.ndarray, n_iter: int = 20,
                    background: "float | None" = None, noise: str = "medium",
                    progress=None, accelerate: bool = True, backend=None) -> np.ndarray:
    """Deconvolve a (Z, Y, X) stack.  Returns the estimate of the object (same shape),
    without the background, in the same intensity units (total signal conserved).
    Runs on a GPU when one is available (see ``accel``), otherwise on all CPU cores."""
    global LAST_DEVICE
    img = np.asarray(stack, np.float32)
    if img.ndim == 2:
        img = img[None]
    b = estimate_background(img) if background is None else float(background)
    lam = NOISE_LEVELS.get(noise, float(noise) if not isinstance(noise, str) else 0.0)
    # the object may extend beyond the stack: the estimate lives on a grid larger by
    # the PSF's half-width, and only measured voxels constrain it (no mirrored data)
    pz, py, px = psf.shape[0] // 2, psf.shape[1] // 2, psf.shape[2] // 2
    grid = (img.shape[0] + 2 * pz, img.shape[1] + 2 * py, img.shape[2] + 2 * px)
    C = _Conv(grid, psf)
    shape = C.shape
    data = np.zeros(shape, np.float32)
    data[pz:pz + img.shape[0], py:py + img.shape[1], px:px + img.shape[2]] = img
    weight = np.zeros(shape, np.float32)
    weight[pz:pz + img.shape[0], py:py + img.shape[1], px:px + img.shape[2]] = 1.0
    # voxels the data do not reach (coverage below 0.1%, beyond the PSF's reach from
    # every measured voxel) are not updated: dividing by their near-zero coverage
    # would amplify FFT rounding into a runaway (seen on GPUs, whose FFTs round more)
    cover = C.corr(weight)
    inv_norm = np.where(cover > 1e-3, 1.0 / np.maximum(cover, 1e-3), 0.0).astype(np.float32)
    est0 = _initial_estimate(data, weight, b)

    B = _backend(backend)
    LAST_DEVICE = B.description
    otf = B.rfftn(B.arr(C.kernel))
    otf_c = B.conj(otf)
    data_d = B.arr(data * weight)
    weight_d = B.arr(weight)
    inv_norm_d = B.arr(inv_norm)
    est = B.arr(est0)
    del data, inv_norm, est0
    prev = None          # Biggs-Andrews vector extrapolation
    g1 = g2 = None
    for it in range(int(n_iter)):
        if accelerate and prev is not None and g1 is not None and g2 is not None:
            alpha = B.sum(g1 * g2) / max(B.sum(g2 * g2), 1e-12)
            alpha = min(max(alpha, 0.0), 0.95)
            y = B.clamp_min(est + alpha * (est - prev), 0.0)
        else:
            y = est
        model = B.irfftn(B.rfftn(y) * otf, shape) + b
        ratio = data_d / B.clamp_min(model, 1e-6) * weight_d
        upd = B.irfftn(B.rfftn(ratio) * otf_c, shape) * inv_norm_d
        new = y * upd / _tv_term_dev(B, y, lam) if lam > 0 else y * upd
        new = B.clamp_min(new, 0.0)
        g2, g1 = g1, (new - y)
        prev, est = est, new
        B.materialize(est, prev, g1, g2)
        if progress:
            progress(it + 1, n_iter)
    out = B.np(est)[pz:pz + img.shape[0], py:py + img.shape[1], px:px + img.shape[2]]
    if hasattr(B, "release"):
        del est, prev, g1, g2, y, model, ratio, upd, new, otf, otf_c, data_d, weight_d, inv_norm_d
        B.release()
    return np.ascontiguousarray(out, dtype=np.float32)


def richardson_lucy_tiled(stack, psf, n_iter=20, background=None, noise="medium",
                          tile=512, progress=None):
    """As ``richardson_lucy`` but in overlapping x-y tiles, for large camera frames."""
    img = np.asarray(stack, np.float32)
    if img.ndim == 2:
        img = img[None]
    b = estimate_background(img) if background is None else float(background)
    nz, ny, nx = img.shape
    B = _backend()
    if B.is_gpu:
        # about 16 float32 arrays of the padded grid are alive during an iteration
        need = 16 * 4 * (nz + psf.shape[0]) * (ny + psf.shape[1]) * (nx + psf.shape[2])
        free = B.free_bytes() if hasattr(B, "free_bytes") else 8 * 2 ** 30
        if need < 0.8 * free:
            tile = max(ny, nx)
    if ny <= tile * 1.25 and nx <= tile * 1.25:
        return richardson_lucy(img, psf, n_iter, b, noise, progress)
    ov = max(psf.shape[1], psf.shape[2]) + 8
    out = np.zeros_like(img)
    ys = list(range(0, ny, tile))
    xs = list(range(0, nx, tile))
    n_tiles, k = len(ys) * len(xs), 0
    for y0 in ys:
        for x0 in xs:
            y1, x1 = min(y0 + tile, ny), min(x0 + tile, nx)
            ya, xa = max(y0 - ov, 0), max(x0 - ov, 0)
            yb, xb = min(y1 + ov, ny), min(x1 + ov, nx)
            sub = richardson_lucy(img[:, ya:yb, xa:xb], psf, n_iter, b, noise)
            out[:, y0:y1, x0:x1] = sub[:, y0 - ya:y1 - ya, x0 - xa:x1 - xa]
            k += 1
            if progress:
                progress(k, n_tiles)
    return out


def _signal_crop(img: np.ndarray, size: int) -> tuple:
    """The x-y window of the given size holding the most signal (for PSF estimation)."""
    from scipy.ndimage import uniform_filter
    proj = img.max(axis=0).astype(np.float32)
    proj -= np.percentile(proj, 5)
    ny, nx = proj.shape
    if ny <= size and nx <= size:
        return slice(0, ny), slice(0, nx)
    s = uniform_filter(np.maximum(proj, 0), size=min(size, ny, nx), mode="constant")
    h = size // 2
    s[:min(h, ny), :] = -1
    s[max(ny - h, 0):, :] = -1
    s[:, :min(h, nx)] = -1
    s[:, max(nx - h, 0):] = -1
    cy, cx = np.unravel_index(int(np.argmax(s)), s.shape)
    y0, x0 = int(np.clip(cy - h, 0, max(ny - size, 0))), int(np.clip(cx - h, 0, max(nx - size, 0)))
    return slice(y0, y0 + size), slice(x0, x0 + size)


def blind_deconvolution(stack: np.ndarray, optics: Optics, n_iter: int = 10,
                        psf0: "np.ndarray | None" = None, background: "float | None" = None,
                        noise: str = "medium", symmetric: bool = True,
                        psf_subiter: int = 1, damping: float = 0.5,
                        crop: int = 384, progress=None) -> "tuple[np.ndarray, np.ndarray]":
    """Estimate the PSF from the stack itself, starting from the theoretical PSF.

    The PSF is estimated on the ``crop`` x ``crop`` window with the most signal (the
    PSF does not change across the field), then the whole stack is deconvolved with
    it.  Returns (deconvolved stack, estimated PSF)."""
    img = np.asarray(stack, np.float32)
    if img.ndim == 2:
        raise ValueError("blind deconvolution needs a z-stack")
    b = estimate_background(img) if background is None else float(background)
    psf = theoretical_psf(optics, _psf_shape(optics, nz_max=max(img.shape[0] * 2 - 1, 7))) \
        if psf0 is None else np.asarray(psf0, np.float32)
    support = _hourglass(psf.shape, optics)
    ys, xs = _signal_crop(img, crop)
    sub = img[:, ys, xs]
    lam = NOISE_LEVELS.get(noise, 0.0)
    pz, py, px = psf.shape[0] // 2, psf.shape[1] // 2, psf.shape[2] // 2
    C = _Conv((sub.shape[0] + 2 * pz, sub.shape[1] + 2 * py, sub.shape[2] + 2 * px), psf)
    shape = C.shape
    data = np.zeros(shape, np.float32)
    data[pz:pz + sub.shape[0], py:py + sub.shape[1], px:px + sub.shape[2]] = sub
    weight = np.zeros(shape, np.float32)
    weight[pz:pz + sub.shape[0], py:py + sub.shape[1], px:px + sub.shape[2]] = 1.0
    est = _initial_estimate(data, weight, b)
    PZ, PY, PX = psf.shape
    for it in range(int(n_iter)):
        # object update (RL)
        norm = np.maximum(C.corr(weight), 1e-6)
        ratio = np.where(weight > 0, data / np.maximum(C.conv(est) + b, 1e-6), 0.0)
        upd = C.corr(ratio) / norm
        est = np.maximum(est * upd / (_tv_term(est, lam) if lam > 0 else 1.0), 0).astype(np.float32)
        # PSF update (RL with the roles swapped), then the physical constraints
        for _ in range(int(psf_subiter)):
            ratio = np.where(weight > 0, data / np.maximum(C.conv(est) + b, 1e-6), 0.0)
            Fe = _fft.rfftn(est, s=shape, **_FFT_KW)
            g = _fft.irfftn(_fft.rfftn(ratio, s=shape, **_FFT_KW) * np.conj(Fe), s=shape, **_FFT_KW)
            g = np.roll(g, (PZ // 2, PY // 2, PX // 2), axis=(0, 1, 2))[:PZ, :PY, :PX]
            new = psf * np.maximum(g, 0) / max(float(est.sum()), 1e-6)
            new = constrain_psf(new, optics, symmetric, support)
            psf = constrain_psf((1 - damping) * new + damping * psf, optics, symmetric, support)
            C.set_psf(psf)
        if progress:
            progress(it + 1, n_iter)
    decon = richardson_lucy_tiled(img, psf, n_iter=max(int(n_iter), 10), background=b,
                                  noise=noise)
    return decon, psf


# --------------------------------------------------------------------------- #
# PSF from beads

def psf_from_beads(stack: np.ndarray, optics: Optics, max_beads: int = 30,
                   min_separation_um: float = 3.0, bead_diameter_nm: float = 100.0) -> dict:
    """Average isolated, unsaturated beads into a PSF.  Returns {'psf', 'n_beads',
    'notes'}."""
    from scipy.ndimage import gaussian_filter, maximum_filter, shift as _shift
    img = np.asarray(stack, np.float32)
    if img.ndim != 3 or img.shape[0] < 5:
        raise ValueError("bead images must be a z-stack of at least 5 slices")
    notes = []
    nz, ny, nx = _psf_shape(optics, nz_max=img.shape[0] if img.shape[0] % 2 else img.shape[0] - 1)
    hz, hy, hx = nz // 2, ny // 2, nx // 2
    b = estimate_background(img)
    sm = gaussian_filter(img - b, (1, 1.5, 1.5))
    sat_level = float(img.max())
    is_sat = (img >= sat_level) if np.issubdtype(np.asarray(stack).dtype, np.integer) else np.zeros_like(img, bool)
    peaks = (sm == maximum_filter(sm, size=(3, 5, 5))) & (sm > np.percentile(sm, 99.9) * 0.3)
    cand = np.argwhere(peaks)
    vals = sm[tuple(cand.T)]
    order = np.argsort(vals)[::-1]
    sep_px = min_separation_um / optics.pixel_um
    chosen = []
    for i in order:
        z, y, x = cand[i]
        if not (hz <= z < img.shape[0] - hz and hy <= y < img.shape[1] - hy and hx <= x < img.shape[2] - hx):
            continue
        if is_sat[max(z - 1, 0):z + 2, y - 2:y + 3, x - 2:x + 3].any():
            continue
        if any(np.hypot(y - cy, x - cx) < sep_px for cz, cy, cx in chosen):
            continue
        # isolated: nothing comparably bright nearby
        win = sm[max(z - 2, 0):z + 3, max(y - int(sep_px), 0):y + int(sep_px) + 1,
                 max(x - int(sep_px), 0):x + int(sep_px) + 1]
        if (win > 0.5 * sm[z, y, x]).sum() > 60:
            continue
        chosen.append((z, y, x))
        if len(chosen) >= max_beads:
            break
    if len(chosen) < 3:
        raise ValueError(f"only {len(chosen)} isolated, unsaturated bead(s) found; "
                         f"need at least 3")
    acc = np.zeros((nz, ny, nx), np.float64)
    for z, y, x in chosen:
        sub = img[z - hz:z + hz + 1, y - hy:y + hy + 1, x - hx:x + hx + 1].astype(np.float64) - b
        sub = _recentre(sub, optics)
        acc += sub / max(sub.sum(), 1e-9)
    psf = acc / len(chosen)
    edge = np.concatenate([psf[:, 0, :].ravel(), psf[:, -1, :].ravel(),
                           psf[:, :, 0].ravel(), psf[:, :, -1].ravel()])
    psf = np.maximum(psf - np.median(edge), 0)
    psf = psf / psf.sum()
    airy = 0.61 * optics.em_nm / optics.na
    if bead_diameter_nm > 0.5 * airy:
        notes.append(f"beads of {bead_diameter_nm:.0f} nm are not much smaller than the "
                     f"resolution ({airy:.0f} nm); the PSF will be slightly too wide")
    return {"psf": psf.astype(np.float32), "n_beads": len(chosen), "notes": notes}


# --------------------------------------------------------------------------- #
# PSF files

@dataclass
class PSFRecord:
    psf: np.ndarray
    optics: Optics
    source: str                    # 'theoretical', 'blind run on <file>', 'beads: <file>'
    date: str = ""
    name: str = ""
    path: str = ""
    notes: list = field(default_factory=list)

    def describe(self) -> str:
        f = psf_fwhm(self.psf, self.optics.pixel_um, self.optics.z_step_um)
        return (f"{self.name or 'PSF'}: {self.source}; {self.date}; "
                f"FWHM {f['lateral_um'] * 1000:.0f} nm lateral, "
                f"{f['axial_um'] * 1000:.0f} nm axial; "
                f"{self.optics.pixel_um:g} µm px, {self.optics.z_step_um:g} µm z step")


def save_psf(rec: PSFRecord, path: str) -> str:
    import tifffile
    meta = {"format": "wormendosome_psf", "version": 1, "name": rec.name,
            "source": rec.source, "date": rec.date or _dt.date.today().isoformat(),
            "optics": rec.optics.to_dict(), "notes": rec.notes,
            "fwhm": psf_fwhm(rec.psf, rec.optics.pixel_um, rec.optics.z_step_um)}
    tifffile.imwrite(path, rec.psf.astype(np.float32), description=json.dumps(meta),
                     metadata=None)
    rec.path = path
    return path


def load_psf(path: str) -> PSFRecord:
    import tifffile
    with tifffile.TiffFile(path) as tf:
        psf = tf.asarray().astype(np.float32)
        desc = tf.pages.first.description or ""
    try:
        meta = json.loads(desc)
    except ValueError:
        raise ValueError(f"{os.path.basename(path)} is not a PSF saved by wormcolocAPP")
    if meta.get("format") not in ("wormendosome_psf", "intestinal_gfp_psf"):
        raise ValueError(f"{os.path.basename(path)} is not a PSF saved by wormcolocAPP")
    if psf.ndim == 2:
        psf = psf[None]
    return PSFRecord(psf=psf / psf.sum(), optics=Optics(**meta["optics"]),
                     source=meta.get("source", ""), date=meta.get("date", ""),
                     name=meta.get("name", ""), path=path, notes=meta.get("notes", []))


def resample_psf(psf: np.ndarray, from_optics: Optics, pixel_um: float,
                 z_step_um: float) -> np.ndarray:
    """A saved PSF on another voxel grid (e.g. a stack taken with another z step)."""
    if (abs(from_optics.pixel_um - pixel_um) < 1e-4 * pixel_um and
            abs(from_optics.z_step_um - z_step_um) < 1e-4 * z_step_um):
        return psf
    from scipy.ndimage import zoom
    f = (from_optics.z_step_um / z_step_um, from_optics.pixel_um / pixel_um,
         from_optics.pixel_um / pixel_um)
    out = np.maximum(zoom(psf.astype(np.float64), f, order=1), 0)
    # back to odd sizes with the peak centred
    sl = []
    for n in out.shape:
        m = n if n % 2 else n - 1
        sl.append(slice((n - m) // 2, (n - m) // 2 + m))
    out = out[tuple(sl)]
    return (out / out.sum()).astype(np.float32)


# --------------------------------------------------------------------------- #
# PSF from the stack's own puncta (the blind estimate)

def _sphere_kernel(radius_um, optics, shape):
    nz, ny, nx = shape
    zz, yy, xx = np.indices(shape)
    d2 = (((zz - nz // 2) * optics.z_step_um) ** 2 + ((yy - ny // 2) * optics.pixel_um) ** 2
          + ((xx - nx // 2) * optics.pixel_um) ** 2)
    k = (d2 <= max(radius_um, 1e-6) ** 2).astype(np.float64)
    if k.sum() == 0:
        k[nz // 2, ny // 2, nx // 2] = 1
    return k / k.sum()


def _centre_offset(sub: np.ndarray, optics: Optics) -> tuple:
    """Where a punctum image is centred: the intensity centroid within 0.6 µm of its
    (lightly smoothed) brightest voxel.  Used identically for data and model."""
    from scipy.ndimage import gaussian_filter
    s = np.maximum(sub - np.median(sub), 0)
    c0 = np.array(np.unravel_index(int(np.argmax(gaussian_filter(s, 1))), s.shape), float)
    idx = np.indices(s.shape)
    d = np.sqrt((((idx[0] - c0[0]) * optics.z_step_um) ** 2) + (((idx[1] - c0[1]) * optics.pixel_um) ** 2)
                + (((idx[2] - c0[2]) * optics.pixel_um) ** 2))
    w = s * (d < 0.6)
    tot = max(float(w.sum()), 1e-12)
    return tuple(float((w * g).sum() / tot) for g in idx)


def _recentre(sub: np.ndarray, optics: Optics) -> np.ndarray:
    from scipy.ndimage import shift as _shift
    c = _centre_offset(sub, optics)
    tgt = [n // 2 for n in sub.shape]
    return _shift(sub, [t - ci for t, ci in zip(tgt, c)], order=3, mode="nearest")


def _local_background(img: np.ndarray, optics: Optics, window_um: float = 4.0) -> np.ndarray:
    """Slowly varying background of each plane: a low percentile over a few-micron
    window, computed on binned planes and smoothed back to full size."""
    from scipy.ndimage import percentile_filter, gaussian_filter, zoom
    nz, ny, nx = img.shape
    f = max(int(round(0.5 / optics.pixel_um)), 1)              # bin to ~0.5 um
    by, bx = ny // f * f, nx // f * f
    out = np.empty_like(img, dtype=np.float32)
    k = max(int(round(window_um / (f * optics.pixel_um))) | 1, 3)
    for z in range(nz):
        small = img[z, :by, :bx].reshape(by // f, f, bx // f, f).mean(axis=(1, 3))
        small = gaussian_filter(percentile_filter(small, 20, size=k), k / 4)
        big = zoom(small, (ny / small.shape[0], nx / small.shape[1]), order=1)
        out[z] = big[:ny, :nx]
    return out


def average_puncta(stack: np.ndarray, optics: Optics, shape: tuple, max_n: int = 60,
                   min_separation_um: float = 1.2) -> "tuple[np.ndarray, int]":
    """Average of the brightest isolated small puncta, centred (an 'internal bead'
    image).  Returns (average normalised to sum 1, number averaged)."""
    from scipy.ndimage import gaussian_filter, maximum_filter, shift as _shift
    img = np.asarray(stack, np.float32)
    nz, ny, nx = shape
    hz, hy, hx = nz // 2, ny // 2, nx // 2
    b = estimate_background(img)
    # puncta are found against the local background, since camera frames often have
    # haze that varies across the field
    sm = gaussian_filter(img, (0.7, 1.2, 1.2)) - _local_background(img, optics)
    top = float(img.max())
    saturated = np.issubdtype(np.asarray(stack).dtype, np.integer) and (img >= top).sum() > 3
    mad = float(np.median(np.abs(sm - np.median(sm)))) * 1.4826 + 1e-6
    peaks = (sm == maximum_filter(sm, size=(5, 7, 7))) & (sm > max(np.percentile(sm, 99.5), 6 * mad))
    cand = np.argwhere(peaks)
    order = np.argsort(sm[tuple(cand.T)])[::-1]
    sep = min_separation_um / optics.pixel_um
    chosen = []
    for i in order:
        z, y, x = cand[i]
        if not (hz <= z < img.shape[0] - hz and hy <= y < img.shape[1] - hy and hx <= x < img.shape[2] - hx):
            continue
        if saturated and (img[z - 1:z + 2, y - 2:y + 3, x - 2:x + 3] >= top).any():
            continue
        if any(np.hypot(y - cy, x - cx) < sep and abs(z - cz) < hz for cz, cy, cx in chosen):
            continue
        # isolated: the peak dominates its neighbourhood in this plane
        r = int(max(sep, 3))
        plane = sm[z, max(y - r, 0):y + r + 1, max(x - r, 0):x + r + 1]
        if (plane > 0.5 * sm[z, y, x]).sum() > 0.25 * np.pi * (0.5 / optics.pixel_um) ** 2 * 4:
            continue
        chosen.append((z, y, x))
        if len(chosen) >= max_n:
            break
    if len(chosen) < 5:
        raise ValueError(f"only {len(chosen)} isolated puncta found to estimate the PSF "
                         f"from; use a stack with more small, separate puncta, or beads")
    acc = np.zeros(shape, np.float64)
    windows = []
    for z, y, x in chosen:
        sub = img[z - hz:z + hz + 1, y - hy:y + hy + 1, x - hx:x + hx + 1].astype(np.float64) - b
        sub = _recentre(sub, optics)
        edge = np.median(np.concatenate([sub[:, 0].ravel(), sub[:, -1].ravel(),
                                         sub[:, :, 0].ravel(), sub[:, :, -1].ravel()]))
        sub = sub - edge
        windows.append(sub.astype(np.float32))
        acc += sub / max(sub.sum(), 1e-9)
    avg = np.maximum(acc / len(chosen), 0)
    average_puncta.last_windows = windows
    return (avg / avg.sum()).astype(np.float32), len(chosen)


def fit_psf_to_puncta(avg: np.ndarray, optics: Optics,
                      sa_grid=np.linspace(-1.0, 1.5, 11),
                      radius_grid=(0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4)) -> dict:
    """Fit the optical model (spherical aberration, in waves) together with the
    puncta's own size to the averaged punctum.  Returns {'sa_waves', 'radius_um',
    'misfit'}."""
    shape = avg.shape
    tgt = avg.astype(np.float64)
    cache = {}

    def model(sa, r):
        if sa not in cache:
            cache[sa] = D_theoretical(optics, shape, sa)
        p = cache[sa]
        k = _sphere_kernel(r, optics, shape)
        m = np.real(_fft.ifftn(_fft.fftn(p) * _fft.fftn(np.fft.ifftshift(k))))
        m = np.maximum(m, 0)
        return m / m.sum()

    # compare only the punctum itself (lateral radius 0.8 µm, axial +-1.5 µm), with a
    # free scale and offset: haze and neighbouring puncta fill the rest of the window
    nz, ny, nx = shape
    zz, yy, xx = np.indices(shape)
    region = ((np.hypot((yy - ny // 2) * optics.pixel_um, (xx - nx // 2) * optics.pixel_um) <= 0.8)
              & (np.abs(zz - nz // 2) * optics.z_step_um <= 1.5))
    t = tgt[region]
    t_var = float(np.sum((t - t.mean()) ** 2))

    def misfit(sa, r):
        m = model(sa, r)[region]
        A = np.stack([m, np.ones_like(m)], axis=1)
        coef, *_ = np.linalg.lstsq(A, t, rcond=None)
        if coef[0] <= 0:
            return 1.0
        return float(np.sum((A @ coef - t) ** 2) / t_var)

    best = min(((misfit(sa, r), sa, r) for sa in sa_grid for r in radius_grid))
    # refine spherical aberration around the best grid point
    from scipy.optimize import minimize_scalar
    step = float(sa_grid[1] - sa_grid[0])
    res = minimize_scalar(lambda s: misfit(round(float(s), 3), best[2]),
                          bounds=(best[1] - step, best[1] + step), method="bounded",
                          options={"xatol": 0.02})
    sa = round(float(res.x), 3) if res.fun < best[0] else best[1]
    return {"sa_waves": float(sa), "radius_um": float(best[2]),
            "misfit": float(min(res.fun, best[0]))}


def fit_psf_to_windows(windows: list, optics: Optics,
                       sa_grid=np.linspace(-1.0, 1.0, 21),
                       radius_grid=(0.0, 0.08, 0.12, 0.16, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5)) -> dict:
    """Spherical aberration shared by all puncta; each punctum has its own size,
    brightness and background.  Returns {'sa_waves', 'misfit', 'radii_um'}."""
    shape = windows[0].shape
    nz, ny, nx = shape
    zz, yy, xx = np.indices(shape)
    region = ((np.hypot((yy - ny // 2) * optics.pixel_um, (xx - nx // 2) * optics.pixel_um) <= 0.7)
              & (np.abs(zz - nz // 2) * optics.z_step_um <= 1.75))
    T = np.stack([w[region].astype(np.float64) for w in windows])          # (n, m)
    Tc = T - T.mean(axis=1, keepdims=True)
    tvar = (Tc ** 2).sum(axis=1)
    keep = tvar > 0
    T, Tc, tvar = T[keep], Tc[keep], tvar[keep]
    kernels = [np.fft.ifftshift(_sphere_kernel(r, optics, shape)) for r in radius_grid]
    Fk = [_fft.fftn(k) for k in kernels]

    def score(sa):
        P = _fft.fftn(theoretical_psf(optics, shape, sa_waves=float(sa)).astype(np.float64))
        best = np.full(len(T), np.inf)
        rbest = np.zeros(len(T))
        for r, F in zip(radius_grid, Fk):
            m = _recentre(np.maximum(np.real(_fft.ifftn(P * F)), 0), optics)[region]
            mc = m - m.mean()
            mv = float((mc ** 2).sum())
            # least squares a*m + c for every punctum at once
            a = (Tc @ mc) / max(mv, 1e-18)
            res = tvar - np.where(a > 0, a * (Tc @ mc), 0.0)
            better = res < best
            best = np.where(better, res, best)
            rbest = np.where(better, r, rbest)
        return float(np.median(best / tvar)), rbest

    grid = [(score(sa)[0], sa) for sa in sa_grid]
    m0, sa0 = min(grid)
    from scipy.optimize import minimize_scalar
    step = float(sa_grid[1] - sa_grid[0])
    res = minimize_scalar(lambda v: score(v)[0], bounds=(sa0 - step, sa0 + step),
                          method="bounded", options={"xatol": 0.01})
    sa = float(res.x) if res.fun < m0 else float(sa0)
    mis, radii = score(sa)
    return {"sa_waves": round(sa, 3), "misfit": mis, "radii_um": radii,
            "curve": [(float(b), float(a)) for a, b in grid]}


def D_theoretical(optics, shape, sa):
    return theoretical_psf(optics, shape, sa_waves=sa).astype(np.float64)


def estimate_psf_from_stack(stack: np.ndarray, optics: Optics, refine: bool = False,
                            progress=None) -> dict:
    """The blind PSF estimate: average the stack's small isolated puncta, fit the
    optical model to them (spherical aberration plus the puncta size), and optionally
    refine the PSF itself with a few constrained blind iterations.

    Returns {'psf', 'sa_waves', 'puncta_radius_um', 'n_puncta', 'misfit', 'notes'}."""
    shape = _psf_shape(optics, nz_max=max(np.asarray(stack).shape[0] - 2, 7))
    # the puncta are compared over +-1.75 um axially, so their windows need be no
    # deeper than that; a deeper window would leave only the middle slices of a thin
    # stack (20-30 slices is typical) to find puncta in
    nz_stack = np.asarray(stack).shape[0]
    hz_fit = int(np.ceil(1.75 / optics.z_step_um)) + 1
    hz_fit = max(min(hz_fit, shape[0] // 2, (nz_stack - 1) // 2 - 2), 2)
    fit_shape = (2 * hz_fit + 1, shape[1], shape[2])
    avg, n = average_puncta(stack, optics, fit_shape)
    fit = fit_psf_to_windows(average_puncta.last_windows, optics)
    fit["radius_um"] = float(np.median(fit["radii_um"]))
    notes = []
    reliable = n >= 10 and fit["misfit"] <= 0.4
    if not reliable:
        # too few puncta, or puncta the model cannot describe (often granules or large
        # compartments rather than point-like puncta): an aberration fitted to them is
        # not trustworthy, so fall back to the aberration-free theoretical PSF
        notes.append(f"blind estimate unreliable ({n} puncta, misfit {fit['misfit']:.2f}; "
                     f"fitted aberration {fit['sa_waves']:+.2f} waves not used): the "
                     f"theoretical PSF was used; bead images would give a better PSF")
        fit["sa_waves"] = 0.0
    elif fit["misfit"] > 0.3:
        notes.append(f"the optical model fits the averaged puncta only moderately (misfit "
                     f"{fit['misfit']:.2f}); check the optics settings, or use beads")
    psf = theoretical_psf(optics, shape, sa_waves=fit["sa_waves"])
    if refine:
        _, psf = blind_deconvolution(stack, optics, n_iter=6, psf0=psf, progress=progress)
    return {"psf": psf, "sa_waves": fit["sa_waves"], "puncta_radius_um": fit["radius_um"],
            "n_puncta": n, "misfit": fit["misfit"], "notes": notes, "curve": fit["curve"],
            "reliable": reliable}
