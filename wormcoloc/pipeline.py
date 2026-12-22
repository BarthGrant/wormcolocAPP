"""Per-image analysis: read both channels of a MetaMorph z-stack, deconvolve each with
its own PSF, and measure colocalization inside a hand-drawn outline.

``prepare_unit`` does everything up to segmentation (reading, deconvolution,
projection or slice); ``finish_image`` measures with the outline and each channel's
puncta segmentation chosen in the review window (or re-used from an earlier run).
"""

from __future__ import annotations

import datetime as _dt
import os
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import tifffile
from scipy import ndimage as ndi

from . import __version__, APP_NAME
from . import deconv as D
from .core import remove_small, roi_robust_stats, segment_puncta, subtract_background
from .metamorph import Unit, pick_channel


from .params import Params  # noqa: E402  (re-exported)


def safe_name(name: str) -> str:
    return "".join(c if (c.isalnum() or c in "-_.") else "_" for c in name).strip("_")


# --------------------------------------------------------------------------- #
# PSFs for a run

class PSFProvider:
    """Hands out the PSF for each stack, according to ``params.psf_mode``, and keeps
    a record of what was used."""

    def __init__(self, params: Params, on_warning=None):
        self.p = params
        self.warn = on_warning or (lambda m: None)
        self.session = None
        self._cache = {}
        if params.deconvolve and params.psf_mode == "session":
            if not params.psf_file:
                raise ValueError("a session PSF was chosen but no PSF file was given; make "
                                 "one with 'Make session PSF...' or choose another PSF")
            self.session = D.load_psf(params.psf_file)
            o = self.session.optics
            diffs = [f"{k} {getattr(o, k)} vs settings {getattr(params, k)}"
                     for k in ("na", "em_nm", "n_immersion", "crosstalk")
                     if abs(float(getattr(o, k)) - float(getattr(params, k))) > 1e-6]
            if diffs:
                self.warn(f"session PSF {os.path.basename(params.psf_file)} was made with "
                          f"other optics settings ({'; '.join(diffs)}); the PSF file is used")

    def describe(self) -> str:
        if not self.p.deconvolve:
            return "no deconvolution"
        if self.p.psf_mode == "session":
            return f"session PSF {os.path.basename(self.p.psf_file)} ({self.session.describe()})"
        if self.p.psf_mode == "theoretical":
            return "theoretical PSF from the optics settings"
        return "blind: PSF estimated from each stack's own puncta"

    def get(self, data: np.ndarray, pixel_um: float, z_step_um: float, label: str) -> dict:
        optics = self.p.optics(pixel_um, z_step_um)
        nz = data.shape[0]
        nz_max = max(2 * nz - 1, 7) if nz > 1 else 1
        if self.p.psf_mode == "session":
            psf = D.resample_psf(self.session.psf, self.session.optics, pixel_um, z_step_um)
            if nz == 1:
                psf = psf[[psf.shape[0] // 2]]
            elif psf.shape[0] > nz_max:
                c = psf.shape[0] // 2
                h = nz_max // 2
                psf = psf[c - h:c + h + 1]
            return {"psf": psf / psf.sum(), "source": f"session PSF {os.path.basename(self.p.psf_file)}",
                    "sa_waves": float("nan"), "optics": self.session.optics}
        if self.p.psf_mode == "blind" and nz >= 7:
            try:
                r = D.estimate_psf_from_stack(data, optics)
                for n in r["notes"]:
                    self.warn(f"{label}: {n}")
                src = (f"blind ({r['n_puncta']} puncta)" if r.get("reliable", True)
                       else "theoretical (blind estimate unreliable)")
                return {"psf": r["psf"], "source": src,
                        "sa_waves": r["sa_waves"], "optics": optics}
            except ValueError as exc:
                self.warn(f"{label}: blind PSF estimate failed ({exc}); the theoretical PSF "
                          f"was used")
        elif self.p.psf_mode == "blind":
            self.warn(f"{label}: a blind PSF estimate needs a z-stack of at least 7 slices; "
                      f"the theoretical PSF was used")
        key = (round(pixel_um, 5), round(z_step_um, 5), nz_max)
        if key not in self._cache:
            shape = D._psf_shape(optics, nz_max=nz_max) if nz > 1 else (1,) + D._psf_shape(optics)[1:]
            if nz > 1:
                self._cache[key] = D.theoretical_psf(optics, shape)
            else:
                full = D.theoretical_psf(optics, D._psf_shape(optics))
                self._cache[key] = (full[[full.shape[0] // 2]] / full[full.shape[0] // 2].sum())
        return {"psf": self._cache[key], "source": "theoretical", "sa_waves": 0.0,
                "optics": optics}


def psf_description(params: Params, psfs) -> str:
    """One line saying how each channel was deconvolved."""
    if not params.deconvolve:
        return "no deconvolution"
    n1, n2 = params.channel1 or "channel 1", params.channel2 or "channel 2"
    d1, d2 = psfs[0].describe(), psfs[1].describe()
    if d1 == d2 and params.psf_mode != "session":
        return f"{d1}, each channel with its own optics ({n1}: em {params.em_nm:g} nm; {n2}: em {params.em2_nm:g} nm)"
    return f"{n1}: {d1}; {n2}: {d2}"


# --------------------------------------------------------------------------- #

def _choose_channels(unit: Unit, params: Params) -> "tuple[str, str, str | None]":
    """(channel 1, channel 2, DAPI channel or None) of a unit."""
    names = unit.channel_names()
    dapi = pick_channel(names, params.dapi_channel) if params.dapi_channel else None
    if params.dapi_channel and dapi is None:
        raise ValueError(f"no channel named like '{params.dapi_channel}' (channels: "
                         f"{', '.join(names)}); clear the DAPI channel setting, or pair the "
                         f"DAPI stack as name_w3DAPI")
    rest = [n for n in names if n != dapi]
    picked = []
    for k, want in ((1, params.channel1), (2, params.channel2)):
        if want:
            c = pick_channel(names, want)
            if c is None:
                raise ValueError(f"no channel named like '{want}' (channels: {', '.join(names)})")
        else:
            free = [n for n in rest if n not in picked]
            if len(rest) != 2:
                raise ValueError(
                    f"{len(rest)} channel(s) ({', '.join(rest) or 'none'}); colocalization "
                    f"needs two - say which under 'Channel 1' and 'Channel 2'" if len(rest) < 2
                    else f"{len(rest)} channels ({', '.join(rest)}); say which two to compare "
                         f"under 'Channel 1' and 'Channel 2'")
            c = free[0]
        picked.append(c)
    if picked[0] == picked[1]:
        raise ValueError(f"channel 1 and channel 2 are both '{picked[0]}'; choose two "
                         f"different channels")
    if dapi in picked:
        raise ValueError(f"'{dapi}' is chosen both as a colocalization channel and as the "
                         f"DAPI channel")
    return picked[0], picked[1], dapi


def _calibration(stack, params: Params, label: str, warn) -> "tuple[float, float]":
    px, dz = stack.pixel_size_um, stack.z_step_um
    if px is None:
        if not params.pixel_size_um:
            raise ValueError("the pixel size is not recorded in the file; enter it under "
                             "Calibration (µm per pixel in the sample)")
        px = params.pixel_size_um
    elif params.pixel_size_um and abs(px - params.pixel_size_um) > 0.01 * px:
        warn(f"{label}: the file records {px:.4g} µm pixels; the calibration setting "
             f"({params.pixel_size_um:g}) is only used for files that do not record it")
    if stack.n_z > 1 and dz is None and params.deconvolve:   # only 3-D deconvolution needs it
        if not params.z_step_um:
            raise ValueError("the z step is not recorded in the file; enter it under "
                             "Calibration")
        dz = params.z_step_um
    return float(px), float(dz or params.z_step_um or 0.2)


# --------------------------------------------------------------------------- #
# saved deconvolutions

DECON_CACHE_VERSION = 1      # raise when the deconvolution itself changes
DECON_DIR = "deconvolved"            # in the results folder
EARLIER_DIR = "earlier_settings"     # inside DECON_DIR


def _file_fingerprint(path: str) -> str:
    """Name, size and a hash of the first and last MB: the same stack is recognised
    after it is moved or copied, and a changed one is not."""
    import hashlib
    size = os.path.getsize(path)
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        h.update(fh.read(1 << 20))
        if size > (2 << 20):
            fh.seek(-(1 << 20), os.SEEK_END)
            h.update(fh.read(1 << 20))
    return f"{os.path.basename(path)}|{size}|{h.hexdigest()}"


def decon_cache_key(stack_path: str, params: Params, px: float, dz: float,
                    member: str = "") -> str:
    """Everything the deconvolution depends on.  The GPU / CPU choice is left out:
    both give the same result (they are checked to agree before a GPU is used)."""
    import hashlib
    import json
    psf_id = ""
    if params.psf_mode == "session" and params.psf_file:
        psf_id = _file_fingerprint(params.psf_file)
    k = dict(v=DECON_CACHE_VERSION, stack=_file_fingerprint(stack_path) + (f"|{member}" if member else ""),
             px=round(float(px), 6), dz=round(float(dz or 0), 6),
             psf_mode=params.psf_mode, psf=psf_id, na=params.na,
             n_immersion=params.n_immersion, em_nm=params.em_nm, ex_nm=params.ex_nm,
             modality=params.modality, pinhole_um=params.pinhole_um,
             magnification=params.magnification, crosstalk=params.crosstalk,
             iterations=int(params.decon_iterations), noise=params.noise)
    return hashlib.sha1(json.dumps(k, sort_keys=True).encode()).hexdigest()[:20]


def decon_settings_text(params: Params, info: dict) -> dict:
    """Human-readable record of how a deconvolved stack was made (written next to it)."""
    return {"PSF": info.get("source", ""),
            "PSF file": os.path.basename(params.psf_file) if params.psf_mode == "session" else "",
            "iterations": int(params.decon_iterations), "noise": params.noise,
            "optics": (f"NA {params.na}, n {params.n_immersion}, ex {params.ex_nm:g} nm, "
                       f"em {params.em_nm:g} nm, {params.modality}, pinholes "
                       f"{params.pinhole_um:g} um at {params.magnification:g}x, pinhole "
                       f"leak {params.crosstalk:g}")}


def _stack_paths(folder: str, stem: str, key: "str | None" = None):
    base = os.path.join(folder, f"{stem}_deconvolved" + (f"_{key[:10]}" if key else ""))
    return base + ".tif", base + ".json"


def _read_json(path):
    import json
    try:
        with open(path) as fh:
            return json.load(fh)
    except Exception:
        return None


def _move_pair(src: tuple, dst: tuple):
    os.makedirs(os.path.dirname(dst[0]), exist_ok=True)
    for a, b in zip(src, dst):
        if os.path.exists(a):
            os.replace(a, b)


def load_saved_deconvolution(folder: str, stem: str, key: str, shape):
    """The saved deconvolution of this stack with these settings, or None.  The one
    made with the latest settings is in ``folder``; ones made with other settings are
    in ``folder/earlier_settings``.  A match found there is moved back to ``folder``
    (and the one it replaces moved out), so ``folder`` always holds the stacks used by
    the latest run."""
    import tifffile as _tf
    main = _stack_paths(folder, stem)
    meta = _read_json(main[1])
    if not (meta and meta.get("key") == key and os.path.exists(main[0])):
        old = _stack_paths(os.path.join(folder, EARLIER_DIR), stem, key)
        old_meta = _read_json(old[1])
        if not (old_meta and old_meta.get("key") == key and os.path.exists(old[0])):
            return None
        if meta and meta.get("key"):
            _move_pair(main, _stack_paths(os.path.join(folder, EARLIER_DIR), stem, meta["key"]))
        _move_pair(old, main)
        meta = old_meta
    try:
        arr = _tf.imread(main[0])
    except Exception:
        return None
    arr = np.asarray(arr, np.float32).reshape(arr.shape[-3:] if arr.ndim >= 3 else arr.shape)
    if arr.shape != tuple(shape):
        return None
    return arr, meta, main[0]


def save_deconvolution(folder: str, stem: str, key: str, decon: np.ndarray, info: dict,
                       params: Params, px_um: float, dz_um: float, source_file: str) -> str:
    """Write a deconvolved stack as a calibrated 32-bit TIFF (opens in FIJI with its
    pixel size and z step), with a .json saying how it was made."""
    import json
    os.makedirs(folder, exist_ok=True)
    main = _stack_paths(folder, stem)
    meta = _read_json(main[1])
    if meta and meta.get("key") and meta.get("key") != key:     # keep the earlier one
        _move_pair(main, _stack_paths(os.path.join(folder, EARLIER_DIR), stem, meta["key"]))
    tmp = main[0][:-4] + ".part.tif"            # written whole, then renamed, so a
    _imwrite(tmp, decon, px_um, dz_um)          # stopped run leaves no half file
    os.replace(tmp, main[0])
    rec = {"key": key, "made": time.strftime("%Y-%m-%d %H:%M"),
           "from": source_file, "pixel_um": px_um, "z_step_um": dz_um,
           "computed on": info.get("device") or "CPU",
           **decon_settings_text(params, info),
           "sa_waves": info.get("sa_waves"), "fwhm": info.get("fwhm", {}),
           "source": info.get("source", ""), "app": f"{APP_NAME} {__version__}"}
    with open(main[1] + ".part", "w") as fh:
        json.dump(rec, fh, indent=1, default=float)
    os.replace(main[1] + ".part", main[1])
    return main[0]


def unit_stem(unit: Unit, with_folder: bool = False) -> str:
    """File-name stem for a unit's outputs; ``with_folder`` prefixes the folder name,
    used when two units in a run share a name."""
    lab = unit.label.replace(".nd", "")
    if with_folder:
        lab = os.path.basename(os.path.dirname(os.path.abspath(unit.source))) + "_" + lab
    return safe_name(lab)


def _deconvolve_channel(unit, name, pk: Params, psfs: "PSFProvider", label, warn, progress,
                        decon_dir, stem):
    """Read, check and deconvolve one channel.  Returns a dict with the stack (or None
    when it was saved to disk and need not stay in memory), its file, the stack before
    deconvolution, calibration and quality notes."""
    st = unit.channels[name]
    for n in st.notes:
        warn(f"{label} ({name}): {n}")
    px, dz = _calibration(st, pk, label, warn)
    data = st.load().astype(np.float32)
    bits = st.bit_depth or (16 if data.dtype == np.uint16 else None)
    raw = np.asarray(st.data)
    top = (2 ** int(bits) - 1) if (bits and np.issubdtype(raw.dtype, np.integer)) else None
    sat = int((raw >= top).any(axis=0).sum()) if top else -1
    bg = D.estimate_background(data)
    info = {"source": "none", "sa_waves": float("nan"), "fwhm": {}}
    saved, key, stack_file = None, None, ""
    cstem = safe_name(f"{stem}_{name}")
    if pk.deconvolve and decon_dir:
        try:
            key = decon_cache_key(st.path, pk, px, dz, getattr(st, "member", ""))
            if pk.reuse_deconvolutions:
                saved = load_saved_deconvolution(decon_dir, cstem, key, data.shape)
        except OSError:
            key = None
    if saved is not None:
        decon, inf, stack_file = saved
        info = {"source": inf.get("source", ""), "sa_waves": float(inf.get("sa_waves") or float("nan")),
                "fwhm": inf.get("fwhm", {}) or {}, "cached": True,
                "device": f"saved {inf.get('made', '')} ({inf.get('computed on') or 'CPU'})"}
    elif pk.deconvolve:
        pr = psfs.get(data, px, dz, f"{label} ({name})")
        psf = pr["psf"]
        D.GPU_MODE = pk.gpu
        decon = D.richardson_lucy_tiled(data, psf, n_iter=pk.decon_iterations,
                                        background=bg, noise=pk.noise, progress=progress)
        f = D.psf_fwhm(psf if psf.shape[0] > 1 else np.repeat(psf, 3, axis=0), px, dz or 1.0)
        info = {"source": pr["source"], "sa_waves": pr["sa_waves"], "fwhm": f, "psf": psf,
                "device": D.LAST_DEVICE}
        if decon_dir and key:
            try:
                stack_file = save_deconvolution(decon_dir, cstem, key, decon, info, pk,
                                                px, dz, st.path)
            except OSError as exc:
                warn(f"{label}: could not save the deconvolved {name} stack ({exc})")
    else:
        decon = np.maximum(data - bg, 0)
    try:
        from .checks import stack_qc
        qc = stack_qc(data, raw, top, px, decon if pk.deconvolve else None)
    except Exception as exc:                  # a check must never stop the analysis
        qc = [(f"quality check failed ({exc})", "warn")]
    qc = [(f"{name}: {t}", sev) for t, sev in qc]
    for t, sev in qc:
        if sev == "bad":
            warn(f"{label}: {t}")
    if not info.get("fwhm"):
        info["fwhm"] = _theoretical_fwhm(pk, px)
    return dict(name=name, data=data, decon=decon, stack_file=stack_file, bg=bg, info=info,
                px=px, dz=dz, bits=bits, sat=sat, raw_max=float(data.max()), qc=qc,
                path=st.path)


def _theoretical_fwhm(p: Params, px_um: float) -> dict:
    """Approximate PSF widths when nothing was deconvolved (used for the block size of
    Costes' randomization): lateral 0.51 λ / NA, axial 0.88 λ / (n - √(n² - NA²))."""
    lam = p.em_nm / 1000.0
    na, n = float(p.na), float(p.n_immersion)
    ax = 0.88 * lam / max(n - (max(n * n - na * na, 1e-6)) ** 0.5, 1e-3)
    return {"lateral_um": 0.51 * lam / na, "axial_um": ax}


def prepare_unit(unit: Unit, params: Params, psfs, on_warning=None,
                 progress=None, decon_dir: "str | None" = None, stem: "str | None" = None) -> list:
    """Read and deconvolve both channels of one unit.  Returns a one-item list with the
    'prep' dict the review window and ``finish_image`` use.  ``psfs`` is a pair of
    PSFProviders (channel 1, channel 2)."""
    label = unit.label
    warn = on_warning or (lambda m: None)
    n1, n2, dapi_name = _choose_channels(unit, params)
    stem = stem or unit_stem(unit)
    if not isinstance(psfs, (tuple, list)):
        psfs = (psfs, psfs)
    # single-plane images (one optical section per file) are measured as they are:
    # deconvolution needs a z-stack
    nz_file = [int(getattr(unit.channels[n], "n_z", 0) or 0) for n in (n1, n2)]
    single = all(z == 1 for z in nz_file)
    if params.z_projection == "plane" and not single:
        raise ValueError(f"{label} is a stack of {max(nz_file)} slices; 'single-plane images' "
                         f"needs one slice per file (or choose 'one slice of each stack')")
    if single and params.deconvolve and params.z_projection != "plane":
        warn(f"{label}: single-plane image, measured without deconvolution")
    chans = []
    for k, (name, pp) in enumerate(((n1, psfs[0]), (n2, psfs[1]))):
        pk = params.for_channel(k + 1)
        if single:
            pk = replace(pk, deconvolve=False)
        chans.append(_deconvolve_channel(unit, name, pk, pp, label,
                                         warn, progress, decon_dir, stem))
    c1, c2 = chans
    if c1["data"].shape != c2["data"].shape:
        raise ValueError(f"the {n1} stack is {c1['data'].shape} and the {n2} stack "
                         f"{c2['data'].shape}; both channels must have the same size")
    px, dz = c1["px"], c1["dz"]
    nz = c1["data"].shape[0]

    dapi_proj = None
    if dapi_name:
        ds = unit.channels[dapi_name]
        dd = ds.load().astype(np.float32)
        if dd.shape[-2:] != c1["data"].shape[-2:]:
            raise ValueError(f"the DAPI stack is {dd.shape[-2:]} pixels, the {n1} stack "
                             f"{c1['data'].shape[-2:]}")
        dapi_proj = ndi.gaussian_filter(np.maximum(dd.max(axis=0) - D.estimate_background(dd), 0), 1.0)

    acq = SimpleNamespace(pixel_size_nm=px * 1000.0, z_step_um=dz, n_z=nz, bands=[],
                          bit_depth=[c["bits"] for c in chans if c["bits"]])
    mode = params.z_projection if params.z_projection in ("stack", "slice", "max") else "stack"
    if nz == 1:
        mode = "plane"
    z0 = None
    if mode == "slice" and nz > 1:
        from .checks import sharpest_slice
        z0 = sharpest_slice(c1["data"] + c2["data"])
    for c in chans:
        if z0 is not None:
            img, raw = c["decon"][z0], np.maximum(c["data"][z0] - c["bg"], 0)
        else:
            img, raw = c["decon"].max(axis=0), np.maximum(c["data"].max(axis=0) - c["bg"], 0)
        c["img"] = np.asarray(img, np.float32)
        c["raw"] = np.asarray(raw, np.float32)
        c["seg"] = subtract_background(c["img"], params.background_radius_um, acq.pixel_size_nm)
        med, sig = roi_robust_stats(c["seg"], np.ones(c["seg"].shape, bool))
        c["auto_thr"] = float(med + params.puncta_k_sigma * sig)
    # keep a deconvolved stack in memory only when it is not on disk (or nothing was
    # deconvolved and the stack before deconvolution is needed)
    for c in chans:
        if c["stack_file"]:
            c["decon"] = None
            if mode != "slice":           # the stack before deconvolution is shown only
                c["data"] = None          # when choosing a slice
        elif not params.deconvolve:
            c["decon"] = None             # recomputed from the raw stack when needed
    qc = c1["qc"] + c2["qc"]
    prep = {"path": unit.source, "label": label, "acq": acq,
            "check": {"warnings": [], "refuse": False},
            "chans": [{k: c[k] for k in ("name", "img", "raw", "seg", "auto_thr", "info",
                                         "stack_file", "bg", "sat", "raw_max", "path")}
                      for c in chans],
            "gfp": c1["img"], "gfp_seg": c1["seg"], "raw_proj": c1["raw"],
            "roi_auto": np.ones(c1["img"].shape, bool),
            "puncta_threshold_auto": c1["auto_thr"],
            "dapi": dapi_proj, "dapi_channel": dapi_name or "",
            "decon": c1["info"], "z": z0, "n_z": nz, "mode": mode,
            "stem": stem, "channel": f"{n1} / {n2}", "signal_name": n1, "qc": qc,
            "saturated_px": max(c1["sat"], c2["sat"]), "raw_max": max(c1["raw_max"], c2["raw_max"]),
            "background": c1["bg"], "draw_only": True}
    prep["stack_fn"] = _stack_reader(chans, params)
    if mode == "slice" and nz > 1:
        prep["sharpest_z"] = z0
        prep["slice_fn"] = (lambda z, _r=prep["stack_fn"]: [_r(k, z) for k in (0, 1)])
    if dapi_proj is not None:
        prep["exclude_fn"] = (lambda roi, _d=dapi_proj: granule_mask(_d, roi, params, acq.pixel_size_nm))
    return [prep]


def _stack_reader(chans, params):
    """A function (channel index, z=None) -> the measured stack of that channel
    (deconvolved, or background-subtracted when not deconvolved), or one slice of it as
    (slice, slice before deconvolution).  Stacks saved to disk are read from there."""
    keep = [(c["decon"], c["stack_file"], c["data"], c["bg"]) for c in chans]

    def read(k, z=None):
        decon, f, data, bg = keep[k]
        if decon is None and not f:
            decon = np.maximum(data - bg, 0) if z is None else None
            if z is not None:
                arr = np.maximum(data[int(z)] - bg, 0).astype(np.float32)
                return arr, arr
        if decon is None and f:
            import tifffile as _tf
            if z is None:
                arr = _tf.imread(f)
                arr = np.asarray(arr, np.float32).reshape(arr.shape[-3:] if arr.ndim >= 3 else (1,) + arr.shape)
            else:
                try:
                    arr = np.asarray(_tf.imread(f, key=int(z)), np.float32)
                except Exception:
                    arr = np.asarray(_tf.imread(f)[int(z)], np.float32)
        else:
            arr = decon if z is None else decon[int(z)]
            arr = np.asarray(arr, np.float32)
        if z is None:
            return arr
        raw = np.maximum(data[int(z)] - bg, 0) if data is not None else arr
        return arr, np.asarray(raw, np.float32)
    return read


def set_slice(prep: dict, z: int, params: Params) -> None:
    """Make a prepared image (measured on one slice) use slice ``z`` in both channels."""
    fn = prep.get("slice_fn")
    if fn is None:
        raise ValueError("this image is not measured on a single slice")
    z = int(min(max(z, 0), prep["n_z"] - 1))
    for c, (img, raw) in zip(prep["chans"], fn(z)):
        c["img"], c["raw"] = img, raw
        c["seg"] = subtract_background(img, params.background_radius_um, prep["acq"].pixel_size_nm)
        med, sig = roi_robust_stats(c["seg"], np.ones(img.shape, bool))
        c["auto_thr"] = float(med + params.puncta_k_sigma * sig)
    c1 = prep["chans"][0]
    prep.update(gfp=c1["img"], gfp_seg=c1["seg"], raw_proj=c1["raw"], z=z,
                puncta_threshold_auto=c1["auto_thr"])


def granule_mask(dapi: np.ndarray, roi: np.ndarray, params: Params, pixel_size_nm: float) -> np.ndarray:
    """Autofluorescent gut granules in the DAPI channel: Otsu's threshold of the DAPI
    signal inside the outline (granules against tissue), never below median + k·SD
    (so tissue without granules loses nothing), cleaned of specks and dilated a
    little."""
    if dapi is None or not roi.any():
        return np.zeros(roi.shape, bool)
    from skimage.filters import threshold_otsu
    med, sig = roi_robust_stats(dapi, roi)
    v = dapi[roi]
    try:
        t_otsu = float(threshold_otsu(v)) if np.ptp(v) > 0 else float("inf")
    except ValueError:
        t_otsu = float("inf")
    thr = max(t_otsu, med + params.granule_k_sigma * sig)
    m = (dapi > thr) & roi
    px_um2 = (pixel_size_nm / 1000.0) ** 2
    m = remove_small(m, max(int(params.granule_min_area_um2 / px_um2), 1))
    r = params.granule_dilate_um / (pixel_size_nm / 1000.0)
    if r >= 0.5:
        m = ndi.binary_dilation(m, structure=_disk(int(round(r))))
    return m & roi


def _disk(r):
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y) <= r * r


def _block_size(prep: dict, params: Params, three_d: bool) -> tuple:
    """Block size for Costes' randomization: the PSF's FWHM in pixels (per axis), or the
    size set under Advanced settings."""
    acq = prep["acq"]
    px_um = acq.pixel_size_nm / 1000.0
    if params.costes_block_px and params.costes_block_px > 0:
        b = float(params.costes_block_px)
        return (b, b, b) if three_d else (b, b)
    fw = (prep["chans"][0].get("info") or {}).get("fwhm") or {}
    lat = float(fw.get("lateral_um", float("nan")))
    ax = float(fw.get("axial_um", float("nan")))
    bxy = max(int(round(lat / px_um)), 1) if np.isfinite(lat) else 3
    if not three_d:
        return (bxy, bxy)
    dz = float(acq.z_step_um or 0) or 1.0
    bz = max(int(round(ax / dz)), 1) if np.isfinite(ax) else 1
    return (bz, bxy, bxy)


def _segment(prep, k, seg, region2d, gran2d, params, dec, three_d):
    """Puncta of channel ``k``: labels (same shape as ``seg``), the threshold used and a
    description.  ``seg`` is 2-D, or 3-D (z, y, x) when measuring the whole stack."""
    acq = prep["acq"]
    px_um2 = (acq.pixel_size_nm / 1000.0) ** 2
    min_px = max(int(params.puncta_min_area_um2 / px_um2), 1)
    c = prep["chans"][k]
    proj_seg = c["seg"]
    med, sig = roi_robust_stats(proj_seg, region2d)
    auto = float(med + params.puncta_k_sigma * sig) if region2d.any() else float("nan")
    clf = dec.get("classifier")
    lower = dec.get("puncta")
    upper = dec.get("upper")
    info = dict(method="classifier" if clf is not None else "threshold",
                threshold=float("nan"), threshold_upper=float(upper) if upper is not None else float("nan"),
                threshold_auto=auto, cutoff=float("nan"),
                mode=("manual" if (lower is not None or upper is not None or clf is not None)
                      else "auto"),
                k_eff=float("nan"))
    if not three_d:
        if clf is not None:
            cut = clf.cutoff if dec.get("prob_cut") is None else float(dec["prob_cut"])
            lbl = clf.segment(seg, region2d, acq.pixel_size_nm, cut,
                              min_area_um2=params.puncta_min_area_um2,
                              smooth_px=params.puncta_smooth_px)
            info["cutoff"] = cut
        else:
            thr = auto if lower is None else float(lower)
            lbl, used = segment_puncta(seg, (region2d | gran2d) if gran2d.any() else region2d,
                                       acq.pixel_size_nm, k_sigma=params.puncta_k_sigma,
                                       min_area_um2=params.puncta_min_area_um2,
                                       smooth_px=params.puncta_smooth_px,
                                       threshold=thr, upper=upper)
            info["threshold"] = float(used)
    else:
        region3 = np.broadcast_to(region2d, seg.shape)
        if clf is not None:
            cut = clf.cutoff if dec.get("prob_cut") is None else float(dec["prob_cut"])
            fg = np.zeros(seg.shape, bool)
            for z in range(seg.shape[0]):
                fg[z] = clf.segment(seg[z], region2d, acq.pixel_size_nm, cut,
                                    min_area_um2=params.puncta_min_area_um2,
                                    smooth_px=params.puncta_smooth_px) > 0
            info["cutoff"] = cut
        else:
            thr = auto if lower is None else float(lower)
            s = params.puncta_smooth_px
            sm = ndi.gaussian_filter(seg, (0, s, s)) if s else seg
            fg = (sm > thr) & region3
            if upper is not None:
                fg &= sm <= float(upper)
            info["threshold"] = float(thr)
        fg = remove_small(fg, min_px)
        lbl, _ = ndi.label(fg, structure=np.ones((3, 3, 3), int))   # 26-connected, as 8 in 2-D
        lbl = lbl.astype(np.int32)
    if np.isfinite(info["threshold"]) and sig and sig > 0:
        info["k_eff"] = float((info["threshold"] - med) / sig)
    n_gran = 0
    if gran2d.any() and lbl.max():
        g = ndi.binary_dilation(gran2d)
        g = np.broadcast_to(g, lbl.shape) if lbl.ndim == 3 else g
        touching = np.unique(lbl[g & (lbl > 0)])
        n_gran = int(touching.size)
        if touching.size:
            lbl = lbl.copy()
            lbl[np.isin(lbl, touching)] = 0
            from skimage.segmentation import relabel_sequential
            lbl = relabel_sequential(lbl)[0].astype(np.int32)
    info["granule_objects_dropped"] = n_gran
    return lbl, info


def finish_image(prep: dict, params: Params, roi_mask: "np.ndarray | None" = None,
                 decisions: "list | None" = None, source: str = "manual") -> dict:
    """Measure colocalization in a prepared image inside its hand-drawn outline.
    ``decisions`` holds, for each channel, the puncta segmentation chosen in the review
    window: {'puncta': lower threshold or None (automatic), 'upper', 'classifier',
    'prob_cut'}."""
    from . import coloc as CL
    if roi_mask is None:
        raise ValueError("no outline was drawn for this image")
    decisions = list(decisions or [{}, {}])
    while len(decisions) < 2:
        decisions.append({})
    acq = prep["acq"]
    px_um = acq.pixel_size_nm / 1000.0
    px_um2 = px_um ** 2
    ch = prep["chans"]
    outline = np.asarray(roi_mask, bool)
    if outline.shape != ch[0]["img"].shape:
        raise ValueError(f"the drawn outline is {outline.shape}, the image {ch[0]['img'].shape}")
    gran = (granule_mask(prep["dapi"], outline, params, acq.pixel_size_nm)
            if prep.get("dapi") is not None else np.zeros(outline.shape, bool))
    region2d = outline & ~gran
    if not region2d.any():
        raise ValueError("the outline is empty (or wholly gut granules)")
    three_d = prep.get("mode") == "stack" and prep.get("n_z", 1) > 1
    # work inside the outline's bounding box (plus a margin)
    ys, xs = np.nonzero(outline)
    m = 8
    y0, y1 = max(ys.min() - m, 0), min(ys.max() + m + 1, outline.shape[0])
    x0, x1 = max(xs.min() - m, 0), min(xs.max() + m + 1, outline.shape[1])
    box = (slice(y0, y1), slice(x0, x1))
    r2, g2 = region2d[box], gran[box]
    imgs, segs = [], []
    for k in (0, 1):
        if three_d:
            st = prep["stack_fn"](k)[(slice(None),) + box]
            seg = st
            if params.background_radius_um > 0:
                seg = np.stack([subtract_background(st[z], params.background_radius_um,
                                                    acq.pixel_size_nm) for z in range(st.shape[0])])
            imgs.append(np.asarray(st, np.float32))
            segs.append(np.asarray(seg, np.float32))
        else:
            imgs.append(ch[k]["img"][box])
            segs.append(ch[k]["seg"][box])
    lbls, infos = [], []
    for k in (0, 1):
        lbl, info = _segment(_cropped(prep, box), k, segs[k], r2, g2, params, decisions[k], three_d)
        lbls.append(lbl)
        infos.append(info)
    region = np.broadcast_to(r2, imgs[0].shape) if three_d else r2
    block = _block_size(prep, params, three_d)
    res, (o1, o2) = CL.measure(imgs[0], imgs[1], region, lbls[0] > 0, lbls[1] > 0, lbls[0], lbls[1],
                               block, n_random=int(params.costes_randomizations),
                               min_overlap=float(params.object_min_overlap))
    a = imgs[0][region]
    b = imgs[1][region]
    n1, n2 = ch[0]["name"], ch[1]["name"]
    vox = "voxels" if three_d else "pixels"
    vol = px_um2 * (float(acq.z_step_um or 0) if three_d else 1.0)
    row = {"file": prep["label"], "path": prep["path"], "channel1": n1, "channel2": n2,
           "measured_on": ("every slice (3-D)" if three_d else
                           "single-plane image" if prep.get("mode") == "plane" else
                           f"slice {prep['z'] + 1}" if prep.get("z") is not None else
                           "maximum projection"),
           "roi_area_um2": float(outline.sum() * px_um2),
           "granule_area_fraction": (float(gran.sum() / outline.sum()) if prep.get("dapi") is not None
                                     else float("nan")),
           **res,
           "ch1_mean_in": float(a.mean()) if a.size else float("nan"),
           "ch2_mean_in": float(b.mean()) if b.size else float("nan"),
           "costes_block": "x".join(str(int(v)) for v in block)}
    row["coloc_unit"] = vox
    for k, (info, lbl) in enumerate(zip(infos, lbls), start=1):
        row.update({f"ch{k}_puncta_method": info["method"],
                    f"ch{k}_puncta_threshold": info["threshold"],
                    f"ch{k}_puncta_threshold_upper": info["threshold_upper"],
                    f"ch{k}_puncta_threshold_auto": info["threshold_auto"],
                    f"ch{k}_puncta_k_sigma_effective": info["k_eff"],
                    f"ch{k}_classifier_cutoff": info["cutoff"],
                    f"ch{k}_threshold_mode": ("recorded" if source == "earlier run" and info["mode"] == "manual"
                                              else info["mode"]),
                    f"ch{k}_granule_objects_dropped": (info["granule_objects_dropped"]
                                                       if prep.get("dapi") is not None else float("nan"))})
    for k, c in enumerate(ch, start=1):
        dec = c.get("info") or {}
        fw = dec.get("fwhm", {}) or {}
        row.update({f"ch{k}_deconvolution": dec.get("source", "none") if params.deconvolve else "none",
                    f"ch{k}_decon_device": dec.get("device", "") if params.deconvolve else "",
                    f"ch{k}_psf_fwhm_lateral_nm": float(fw.get("lateral_um", float("nan"))) * 1000.0,
                    f"ch{k}_psf_fwhm_axial_nm": float(fw.get("axial_um", float("nan"))) * 1000.0,
                    f"ch{k}_raw_saturated_px": c.get("sat", -1),
                    f"ch{k}_camera_background": float(c.get("bg", float("nan")))})
    row.update({"pixel_size_nm": acq.pixel_size_nm, "z_step_um": float(acq.z_step_um),
                "n_z": int(prep.get("n_z", 1)),
                "decon_iterations": int(params.decon_iterations) if params.deconvolve else 0,
                "decon_noise": params.noise if params.deconvolve else "",
                "background_radius_um": float(params.background_radius_um),
                "dapi_channel": prep.get("dapi_channel", ""), "outline_mode": "drawn",
                "qc_flags": "; ".join(t for t, _ in prep.get("qc", [])),
                "qc_bad": "; ".join(t for t, v in prep.get("qc", []) if v == "bad"),
                "qc_n_bad": sum(1 for _, v in prep.get("qc", []) if v == "bad"),
                "qc_n_warn": sum(1 for _, v in prep.get("qc", []) if v == "warn")})
    # per-object table
    per_obj = []
    for k, (lbl, o, img) in enumerate(((lbls[0], o1, imgs[0]), (lbls[1], o2, imgs[1])), start=1):
        n = int(lbl.max())
        if not n:
            continue
        idx = np.arange(1, n + 1)
        mean_i = ndi.mean(img, lbl, idx)
        sum_i = ndi.sum(img, lbl, idx)
        com = ndi.center_of_mass(np.ones(lbl.shape), lbl, idx)
        for j in range(n):
            cz = com[j]
            per_obj.append({"channel": ch[k - 1]["name"], "channel_index": k, "object_id": j + 1,
                            ("volume_um3" if three_d else "area_um2"): float(o["sizes"][j] * vol),
                            "size_" + vox: int(o["sizes"][j]),
                            "mean_intensity": float(mean_i[j]), "integrated_intensity": float(sum_i[j]),
                            "x_um": float((cz[-1] + x0) * px_um), "y_um": float((cz[-2] + y0) * px_um),
                            **({"z_um": float(cz[0] * float(acq.z_step_um or 0))} if three_d else {}),
                            "overlap_" + vox: int(o["overlap_px"][j]),
                            "overlaps_other_channel": bool(o["overlapping"][j])})
    # 2-D pictures for the QC panel and the report (projections when measured in 3-D)
    full = lambda arr: _uncrop(arr, outline.shape, box)
    if three_d:
        shown = [ch[0]["img"], ch[1]["img"]]
        masks2d = [full(l.max(axis=0) > 0) for l in lbls]
    else:
        shown = [ch[0]["img"], ch[1]["img"]]
        masks2d = [full(l > 0) for l in lbls]
    rs = np.random.default_rng(0)
    take = rs.choice(a.size, size=min(a.size, 200000), replace=False) if a.size > 200000 else slice(None)
    return {"row": row, "roi": outline, "granules": gran, "masks2d": masks2d, "shown": shown,
            "acq": acq, "per_object": per_obj, "prep": prep,
            "scatter": (np.asarray(a[take], np.float32), np.asarray(b[take], np.float32)),
            "labels": masks2d[0] | masks2d[1], "gfp": shown[0]}


def _cropped(prep, box):
    """A view of ``prep`` whose per-channel 2-D images are cropped to ``box`` (so the
    automatic threshold is computed on the same pixels as in the review window)."""
    q = dict(prep)
    q["chans"] = [dict(c, seg=c["seg"][box], img=c["img"][box]) for c in prep["chans"]]
    return q


def _uncrop(arr, shape, box):
    out = np.zeros(shape, arr.dtype)
    out[box] = arr
    return out


def _imwrite(path, arr, px_um, z_um=None):
    px_per_cm = 1e4 / px_um
    md = {"unit": "um", "axes": "ZYX" if arr.ndim == 3 else "YX"}
    if z_um and arr.ndim == 3:
        md["spacing"] = z_um
    tifffile.imwrite(path, arr.astype(np.float32), imagej=True,
                     resolution=(px_per_cm / 1e4, px_per_cm / 1e4), metadata=md)


GREEN, RED = (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)


def merge_colours(name1: str, name2: str) -> tuple:
    """Red/green merge colours for the two channels (yellow where both are bright): the
    red channel red and the green one green, judged from the channel names; channel 1
    green and channel 2 red when the names do not tell."""
    from .checks import channel_colour
    c1, c2 = channel_colour(name1), channel_colour(name2)
    if c1 == "red" or c2 in ("green", "blue"):
        return RED, GREEN
    return GREEN, RED


def _merge(img1, img2, region=None, lo_hi=None, colours=(GREEN, RED)):
    """An RGB merge of the two channels in the given colours (red/green by default)."""
    out = np.zeros(img1.shape + (3,), np.float32)
    for k, (im, col) in enumerate(zip((img1, img2), colours)):
        ref = im[region] if region is not None and region.any() else im
        lo = float(np.percentile(ref, 1))
        hi = float(np.percentile(ref, 99.7))
        if lo_hi:
            lo, hi = lo_hi[k]
        v = np.clip((im - lo) / max(hi - lo, 1e-6), 0, 1)
        for i in range(3):
            out[..., i] += v * col[i]
    return np.clip(out, 0, 1)


def save_outputs(result: dict, outdir: str, stem: str, params: Params) -> list:
    os.makedirs(outdir, exist_ok=True)
    written = []
    prep = result["prep"]
    px_um = result["acq"].pixel_size_nm / 1000.0
    if params.save_tifs:
        what = ("deconvolved" if params.deconvolve else "background_subtracted")
        how = ("projection" if prep.get("z") is None else f"slice{prep['z'] + 1}")
        for c, img in zip(prep["chans"], result["shown"]):
            p = os.path.join(outdir, f"{stem}_{safe_name(c['name'])}_{what}_{how}.tif")
            _imwrite(p, img, px_um)
            written.append(p)
    for c in prep["chans"]:
        if c.get("stack_file"):
            written.append(c["stack_file"])
    if params.save_qc:
        written.append(_qc_panel(result, outdir, stem, params))
        try:
            written.append(_outline_thumb(result, outdir, stem))
        except Exception:
            pass
    return written


def _outline_thumb(result: dict, outdir: str, stem: str, margin_um: float = 3.0) -> str:
    """A close-up of the outlined cell (merge, outline white) for the report."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    i1, i2 = result["shown"]
    roi = result["roi"]
    px_um = result["acq"].pixel_size_nm / 1000.0
    ys, xs = np.nonzero(roi)
    m = int(margin_um / px_um)
    y0, y1 = max(ys.min() - m, 0), min(ys.max() + m + 1, roi.shape[0])
    x0, x1 = max(xs.min() - m, 0), min(xs.max() + m + 1, roi.shape[1])
    side = max(y1 - y0, x1 - x0)
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    y0, y1 = max(cy - side // 2, 0), min(cy - side // 2 + side, roi.shape[0])
    x0, x1 = max(cx - side // 2, 0), min(cx - side // 2 + side, roi.shape[1])
    sl = (slice(y0, y1), slice(x0, x1))
    r = result["row"]
    rgb = _merge(i1[sl], i2[sl], roi[sl], colours=merge_colours(r["channel1"], r["channel2"]))
    fig = Figure(figsize=(3.2, 3.2 * (y1 - y0) / max(x1 - x0, 1)), dpi=110)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(rgb, interpolation="nearest")
    ax.contour(roi[sl], [0.5], colors=["white"], linewidths=1.0)
    bar = 5.0 if (x1 - x0) * px_um > 12 else 2.0
    bx = (x1 - x0) * 0.06
    ax.plot([bx, bx + bar / px_um], [(y1 - y0) * 0.93] * 2, color="white", lw=2.5)
    ax.text(bx, (y1 - y0) * 0.89, f"{bar:g} µm", color="white", fontsize=8)
    ax.set_axis_off()
    p = os.path.join(outdir, f"{stem}_outline.png")
    fig.savefig(p)
    return p


def _qc_panel(result: dict, outdir: str, stem: str, params: Params) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    r = result["row"]
    roi = result["roi"]
    i1, i2 = result["shown"]
    m1, m2 = result["masks2d"]
    n1, n2 = r["channel1"], r["channel2"]
    ys, xs = np.nonzero(roi)
    mg = int(4 / (result["acq"].pixel_size_nm / 1000.0))
    y0, y1 = max(ys.min() - mg, 0), min(ys.max() + mg + 1, roi.shape[0])
    x0, x1 = max(xs.min() - mg, 0), min(xs.max() + mg + 1, roi.shape[1])
    sl = (slice(y0, y1), slice(x0, x1))
    fig, axs = plt.subplots(1, 4, figsize=(19, 5.4), gridspec_kw={"width_ratios": [1, 1, 1, 1.05]})
    hi = lambda im: max(float(np.percentile(im[sl][roi[sl]] if roi.any() else im, 99.7)), 1e-6)
    gran = result["granules"]
    cols = merge_colours(n1, n2)
    for ax, im, mk, nm in ((axs[0], i1, m1, n1), (axs[1], i2, m2, n2)):
        ax.imshow(im[sl], cmap="gray", vmin=0, vmax=hi(im))
        ax.contour(roi[sl], levels=[0.5], colors="#ffd43b", linewidths=1.2, linestyles="dashed")
        if mk[sl].any():
            ax.contour(mk[sl], levels=[0.5], colors="#ff4fd8", linewidths=0.7)
        if gran.any():
            ax.contour(gran[sl], levels=[0.5], colors="#f59f00", linewidths=0.6)
        k = 1 if ax is axs[0] else 2
        fr = r[f'frac_ch{k}_puncta_overlapping_ch{3 - k}']
        ax.set_title(f"{nm}: {r[f'n_puncta_ch{k}']} puncta (magenta)\n"
                     + (f"{fr * 100:.0f}% overlap {n2 if k == 1 else n1} puncta" if fr == fr
                        else "no puncta"), fontsize=9, loc="left")
    axs[2].imshow(_merge(i1[sl], i2[sl], roi[sl], colours=cols), interpolation="nearest")
    axs[2].contour(roi[sl], levels=[0.5], colors="white", linewidths=0.9, linestyles="dashed")
    cname = lambda c: "green" if c == GREEN else "red"
    axs[2].set_title(f"merge: {n1} {cname(cols[0])}, {n2} {cname(cols[1])}\n"
                     f"measured on {r['measured_on']}", fontsize=9, loc="left")
    a, b = result["scatter"]
    ax = axs[3]
    if a.size > 10:
        ax.hist2d(a, b, bins=160, norm=LogNorm(), cmap="viridis", rasterized=True)
        xs_ = np.array([0, float(a.max())])
        if np.isfinite(r.get("costes_slope", float("nan"))):
            ax.plot(xs_, r["costes_slope"] * xs_ + r["costes_intercept"], color="w", lw=1, ls="--")
        if r.get("costes_ok"):
            ax.axvline(r["costes_t1"], color="#ff8787", lw=1)
            ax.axhline(r["costes_t2"], color="#ff8787", lw=1)
        ax.set_xlim(0, float(np.percentile(a, 99.9)) * 1.05 or 1)
        ax.set_ylim(0, float(np.percentile(b, 99.9)) * 1.05 or 1)
    ax.set_xlabel(n1, fontsize=9)
    ax.set_ylabel(n2, fontsize=9)
    tm = (f"tM1 {r['tM1']:.2f}, tM2 {r['tM2']:.2f}" if r.get("costes_ok") else "Costes thresholds undefined")
    ax.set_title(f"Pearson r {r['pearson_r']:.2f}, Spearman {r['spearman_r']:.2f}; {tm}\n"
                 f"Costes P {r['costes_P']:.2f}; lines: Costes thresholds", fontsize=8.5, loc="left")
    for x in axs[:3]:
        x.set_xticks([]); x.set_yticks([])
    px_um = result["acq"].pixel_size_nm / 1000.0
    w = x1 - x0
    bar = 5.0 if w * px_um > 15 else 2.0
    hh = y1 - y0
    axs[0].plot([0.04 * w, 0.04 * w + bar / px_um], [0.95 * hh, 0.95 * hh], lw=3, color="w")
    axs[0].text(0.04 * w, 0.91 * hh, f"{bar:g} µm", color="w", fontsize=8)
    fig.suptitle(stem, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p = os.path.join(outdir, f"{stem}_QC.png")
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return p


def write_run_settings(path: str, params: Params, psf_desc: str, units: list,
                       conditions: dict, warnings_seen: list, thresholds_used: list):
    with open(path, "w") as fh:
        fh.write(f"{APP_NAME} version {__version__}\n")
        fh.write(f"run finished     {_dt.datetime.now().isoformat(timespec='seconds')}\n\n")
        fh.write("CHANNELS\n")
        fh.write(f"  channel 1: {params.channel1 or '(first)'}  (excitation {params.ex_nm:g} nm, "
                 f"emission {params.em_nm:g} nm)\n")
        fh.write(f"  channel 2: {params.channel2 or '(second)'}  (excitation {params.ex2_nm:g} nm, "
                 f"emission {params.em2_nm:g} nm)\n")
        fh.write("\nDECONVOLUTION\n")
        fh.write(f"  {psf_desc}\n")
        if params.deconvolve:
            fh.write(f"  Richardson-Lucy (accelerated), {params.decon_iterations} iterations, "
                     f"noise regularisation '{params.noise}'; camera background removed; each "
                     f"channel with its own PSF\n")
            fh.write(f"  computed on: {D.LAST_DEVICE or 'CPU'}\n")
        fh.write("\nCOLOCALIZATION\n")
        fh.write(f"  measured on: {dict(stack='every slice of the stack (3-D)', slice='one slice per image', max='the maximum projection').get(params.z_projection, params.z_projection)}\n")
        fh.write("  Pearson's r and Spearman's rank correlation over every pixel in the outline;\n"
                 "  Costes' automatic thresholds (r below the thresholds falls to 0, on Coloc 2's\n"
                 "  regression line); Manders' tM1/tM2\n"
                 "  above those thresholds; Pearson's r above the thresholds (ch1 > T1 or ch2 > T2);\n"
                 f"  Costes' significance test ({params.costes_randomizations} randomizations, "
                 f"blocks {'of ' + format(params.costes_block_px, 'g') + ' px' if params.costes_block_px else 'of the PSF FWHM'});\n"
                 "  Manders' M1/M2 with each channel's puncta (hand-set thresholds or classifier);\n"
                 f"  share of each channel's puncta overlapping the other's (overlap of "
                 f"{'any pixel' if not params.object_min_overlap else format(params.object_min_overlap * 100, 'g') + '% of the punctum'})\n")
        fh.write("\nPARAMETERS\n")
        for k, v in params.to_dict().items():
            if k == "signal_channel":
                continue
            fh.write(f"  {k:28s} {v}\n")
        fh.write("\nIMAGES\n")
        for u in units:
            fh.write(f"  {u.label}  [{conditions.get(u.source, '')}]  channels: "
                     + ", ".join(f"{n} ({os.path.basename(s.path)})" for n, s in u.channels.items())
                     + "\n")
        fh.write("\nOUTLINES AND PUNCTA (see thresholds.csv)\n")
        for t in thresholds_used:
            fh.write(f"  {t['file']}: outline {t.get('outline_mask', '')}; channel 1 "
                     f"{t.get('ch1_puncta_method')} {t.get('ch1_puncta_threshold')}; channel 2 "
                     f"{t.get('ch2_puncta_method')} {t.get('ch2_puncta_threshold')}\n")
        if warnings_seen:
            fh.write("\nWARNINGS\n")
            for w in warnings_seen:
                fh.write(f"  {w}\n")
