"""Reading MetaMorph image stacks (MetaMorph 7.x).

Three layouts are understood:

* ``.nd`` files: the MetaMorph multi-dimensional acquisition index.  Each wavelength,
  stage position and time point is a separate stack file next to it, named
  ``<base>_w<i><WaveName>_s<j>_t<k>.STK`` (or ``.TIF``); parts are left out when that
  dimension was not used.  One analysis unit per stage position and time point, with
  one stack per wavelength.
* ``.stk`` files: one z-stack (one wavelength) with MetaMorph's UIC tags.
* ``.tif`` / ``.tiff`` files: multi-page MetaSeries TIFFs (one z-stack per file), or
  plain multi-page TIFFs.

Other microscope files are read by ``formats``: multi-channel TIFFs (FIJI/ImageJ
hyperstacks, OME-TIFF; each channel becomes a stack), Nikon ``.nd2``, Zeiss ``.czi`` and
Leica ``.lif`` (each position / scene / series becomes a unit).

Loose stack files (not through an .nd) that belong together are paired by their names:
``Worm1_w1GFP.stk`` and ``Worm1_w2DAPI.stk`` are the GFP and DAPI channels of
``Worm1``.

Calibration (pixel size, z step) is read from the file when MetaMorph recorded it;
when it did not, it is left as ``None`` and the caller must supply it.  Nothing is
assumed.
"""

from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass, field

import numpy as np

STACK_EXTS = (".stk", ".tif", ".tiff")
_WAVE_RE = re.compile(r"_w(\d+)([^_]*)", re.IGNORECASE)


@dataclass
class Stack:
    """One channel's z-stack and what is known about it."""
    path: str
    channel: str                       # wavelength / channel name
    data: "np.ndarray | None" = None   # (Z, Y, X), read lazily
    pixel_size_um: "float | None" = None
    z_step_um: "float | None" = None
    n_z: int = 0
    shape_yx: tuple = ()
    dtype: str = ""
    bit_depth: "int | None" = None
    wavelength_nm: "float | None" = None
    notes: list = field(default_factory=list)
    member: str = ""                   # which part of a multi-image file, e.g. "scene 2, channel 1"
    reader: object = field(default=None, repr=False, compare=False)   # () -> (Z, Y, X)

    def load(self) -> np.ndarray:
        if self.data is None:
            self.data = self.reader() if self.reader is not None else _read_pixels(self.path)
        return self.data


@dataclass
class Unit:
    """One analysis unit: one animal / field, with one stack per channel."""
    label: str
    channels: dict                     # name -> Stack
    source: str                        # the .nd or stack file it came from

    def channel_names(self) -> list:
        return list(self.channels)


# --------------------------------------------------------------------------- #
# low-level reading

def _read_pixels(path: str) -> np.ndarray:
    import tifffile
    axes = ""
    with tifffile.TiffFile(path) as tf:
        if len(tf.series) and tf.series[0].ndim >= 2:
            arr = tf.series[0].asarray()
            axes = tf.series[0].axes
        else:
            arr = tf.asarray()
    arr = np.asarray(arr)
    if axes and len(axes) == arr.ndim and arr.ndim > 3 and "S" not in axes:
        # e.g. an ImageJ stack with time points: first time point, every z
        from .formats import _zyx
        ax = axes
        if "Z" not in ax:
            for a in "QI":
                if a in ax:
                    ax = ax.replace(a, "Z", 1)
                    break
        if "Z" in ax:
            return _zyx(arr, ax, {"T": 0, "C": 0})
    if arr.ndim == 2:
        arr = arr[None]
    if arr.ndim > 3:                    # e.g. (T, Z, Y, X) or RGB: take a plain z-stack
        if arr.shape[-1] in (3, 4) and arr.ndim == 4:
            raise ValueError(f"{os.path.basename(path)} is an RGB image, not a raw stack")
        arr = arr.reshape((-1,) + arr.shape[-2:])
    return arr


def _metaseries_props(description: str) -> dict:
    """Properties of one MetaSeries page description ({} if not MetaSeries)."""
    if not description or not description.startswith("<MetaData>"):
        return {}
    try:
        from tifffile import metaseries_description_metadata
        return metaseries_description_metadata(description)
    except Exception:
        out = {}
        for m in re.finditer(r'<prop id="([^"]+)" type="[^"]*" value="([^"]*)"', description):
            out[m.group(1)] = m.group(2)
        return out


def _flatten(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flatten(v))
        else:
            out[k] = v
    return out


def _as_float(v) -> "float | None":
    try:
        f = float(v)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _z_step_from_positions(z) -> "float | None":
    z = np.asarray([v for v in z if v is not None], float)
    if z.size < 2:
        return None
    d = np.abs(np.diff(z))
    d = d[d > 1e-6]
    return float(np.median(d)) if d.size else None


def read_stack_info(path: str, channel: str = "") -> Stack:
    """Calibration and size of one stack file, without reading all the pixels."""
    import tifffile
    st = Stack(path=path, channel=channel)
    with tifffile.TiffFile(path) as tf:
        page = tf.pages.first
        st.shape_yx = tuple(page.shape[-2:]) if page.shape else ()
        st.dtype = str(page.dtype)
        st.bit_depth = int(page.bitspersample) if getattr(page, "bitspersample", None) else None
        if tf.is_stk:
            md = tf.stk_metadata or {}
            st.n_z = int(md.get("NumberPlanes", len(tf.pages)))
            units = str(md.get("CalibrationUnits", "")).strip().lower()
            xcal = _as_float(md.get("XCalibration"))
            if xcal and units in ("um", "µm", "micron", "microns", "µm") and xcal != 1.0:
                st.pixel_size_um = xcal
            elif xcal and units and units not in ("pixel", "pixels", "px"):
                st.notes.append(f"pixel calibration in '{units}' not understood")
            absz = md.get("AbsoluteZ")
            valid = md.get("AbsoluteZValid")
            if absz is not None and (valid is None or np.all(np.asarray(valid) != 0)):
                st.z_step_um = _z_step_from_positions(np.asarray(absz, float).ravel())
            if st.z_step_um is None and md.get("ZDistance") is not None:
                zd = np.asarray(md["ZDistance"], float)
                zd = zd[np.isfinite(zd) & (zd > 0)]
                st.z_step_um = float(np.median(zd)) if zd.size else None
            wl = md.get("Wavelengths")
            if wl is not None and np.size(wl):
                st.wavelength_nm = _as_float(np.asarray(wl).ravel()[0]) or None
            if not channel:
                st.channel = str(md.get("Name", "") or "")
        else:
            st.n_z = len(tf.pages)
            if tf.series and tf.series[0].ndim >= 3:
                ser = tf.series[0]
                sz = dict(zip(ser.axes, ser.shape))
                if "Z" in sz:
                    st.n_z = int(sz["Z"])
                    if sz.get("T", 1) > 1:
                        st.notes.append(f"time series of {sz['T']} time points: only the "
                                        f"first is used")
                else:
                    st.n_z = int(np.prod(ser.shape[:-2]))
            elif tf.series and tf.series[0].ndim == 2:
                st.n_z = 1          # one plane (MetaMorph may add a second, non-image page)
            props = _flatten(_metaseries_props(page.description or ""))
            if props:
                cal = _as_float(props.get("spatial-calibration-x"))
                units = str(props.get("spatial-calibration-units", "")).lower()
                if cal and cal != 1.0 and units in ("um", "µm", "µm", "micron", "microns", ""):
                    st.pixel_size_um = cal
                zs = []
                for p in tf.pages:
                    pr = _flatten(_metaseries_props(getattr(p, "description", "") or ""))
                    zs.append(_as_float(pr.get("z-position")))
                st.z_step_um = _z_step_from_positions(zs)
                st.wavelength_nm = _as_float(props.get("wavelength")) or None
                if not channel:
                    st.channel = str(props.get("_IllumSetting_") or props.get("image-name") or "")
            else:
                # plain TIFF: ImageJ calibration if present
                ij = tf.imagej_metadata or {}
                try:
                    xres = page.tags["XResolution"].value
                    unit = str(ij.get("unit", "")).lower()
                    if xres and xres[0] and unit in ("micron", "um", "µm", "µm"):
                        st.pixel_size_um = xres[1] / xres[0]
                except Exception:
                    pass
                if ij.get("spacing"):
                    st.z_step_um = _as_float(ij["spacing"])
    if st.n_z <= 0:
        st.n_z = 1
    return st


# --------------------------------------------------------------------------- #
# .nd files

def read_nd(path: str) -> dict:
    """Key/value pairs of a MetaMorph .nd file."""
    out = {}
    with open(path, "r", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith('"EndFile"'):
                continue
            m = re.match(r'"([^"]+)"\s*,\s*(.*)$', line)
            if m:
                v = m.group(2).strip()
                out[m.group(1)] = v.strip('"')
    return out


def _nd_true(v) -> bool:
    return str(v).strip().upper() == "TRUE"


def _norm_name(stem: str) -> str:
    return re.sub(r"[^a-z0-9]", "", stem.lower())


class MissingStacks(ValueError):
    """An .nd file whose stack files were not found; ``expected`` lists their names."""

    def __init__(self, msg, expected=()):
        super().__init__(msg)
        self.expected = list(expected)


def units_from_nd(path: str, search_dirs=()) -> list:
    """Units of one .nd file.  Its stacks are looked for next to it, then in
    ``search_dirs`` (folders the user pointed to), then in the folder above it."""
    nd = read_nd(path)
    folder = os.path.dirname(path)
    base = os.path.splitext(os.path.basename(path))[0]
    do_wave = _nd_true(nd.get("DoWave", "FALSE"))
    n_w = int(nd.get("NWavelengths", 1)) if do_wave else 1
    do_stage = _nd_true(nd.get("DoStage", "FALSE"))
    n_s = int(nd.get("NStagePositions", 1)) if do_stage else 1
    do_t = _nd_true(nd.get("DoTimelapse", "FALSE"))
    n_t = int(nd.get("NTimePoints", 1)) if do_t else 1
    z_step = _as_float(nd.get("ZStepSize")) if _nd_true(nd.get("DoZSeries", "FALSE")) else None
    waves = [nd.get(f"WaveName{i}", f"w{i}") for i in range(1, n_w + 1)]
    # MetaMorph writes some characters of a wave name differently in file
    # names (L_Confoc_Red -> _w1L-Confoc-Red), so match on letters and digits only
    def index(d):
        out = {}
        for f in glob.glob(os.path.join(glob.escape(d), "*")):
            stem, ext = os.path.splitext(os.path.basename(f))
            if ext.lower() in (".stk", ".tif", ".tiff") and "_thumb" not in stem.lower():
                out.setdefault(_norm_name(stem), f)
        return out
    places = [folder] + [d for d in search_dirs if d and os.path.isdir(d)]
    parent = os.path.dirname(os.path.abspath(folder))
    if parent and parent != os.path.abspath(folder):
        places.append(parent)
    files = {}
    for d in places:
        for k, f in index(d).items():
            files.setdefault(k, f)
    units = []
    for s in range(1, n_s + 1):
        stage = nd.get(f"Stage{s}", "")
        stage_name = stage.split(":", 1)[-1].strip() if stage else ""
        for t in range(1, n_t + 1):
            chans = {}
            for i, w in enumerate(waves, start=1):
                stem = base
                if do_wave:
                    stem += f"_w{i}{w}"
                if do_stage:
                    stem += f"_s{s}"
                if do_t:
                    stem += f"_t{t}"
                hit = files.get(_norm_name(stem))
                if hit is None and do_wave:     # older MetaMorph: _w1 without the name
                    hit = files.get(_norm_name(stem.replace(f"_w{i}{w}", f"_w{i}")))
                if hit is None:
                    continue
                st = read_stack_info(hit, channel=w)
                if st.z_step_um is None and z_step:
                    st.z_step_um = z_step
                chans[w] = st
            if not chans:
                continue
            tags = ([f"s{s}" + (f" {stage_name}" if stage_name else "")] if do_stage else []) + \
                   ([f"t{t}"] if do_t else [])
            label = f"{base}.nd" + (f" [{', '.join(tags)}]" if tags else "")
            units.append(Unit(label=label, channels=chans, source=path))
    if not units:
        exp = []
        for i, w in enumerate(waves, start=1):
            stem = base + (f"_w{i}{w}".replace("_", "-").replace("-w", "_w", 1) if do_wave else "")
            exp.append(stem + (" (+ _s/_t parts)" if (do_stage or do_t) else "") + ".TIF")
        raise MissingStacks(f"{os.path.basename(path)}: its stack files ({', '.join(exp)}) "
                            f"are not in its folder, the folder above it, or a folder chosen "
                            f"with 'Find missing stacks...'", exp)
    return units


# --------------------------------------------------------------------------- #
# loose stacks

def _split_wave(stem: str) -> "tuple[str, str]":
    """('Worm1', 'GFP') from 'Worm1_w1GFP'; (stem, '') when there is no _w token."""
    m = None
    for m in _WAVE_RE.finditer(stem):
        pass
    if m is None:
        return stem, ""
    name = m.group(2) or f"w{m.group(1)}"
    return (stem[:m.start()] + stem[m.end():]), name


def units_from_stacks(paths: list) -> list:
    from .formats import units_from_tiff
    groups = {}
    order = []
    whole = []                          # files that are units by themselves (with channels)
    for p in paths:
        if p.lower().endswith((".tif", ".tiff")):
            try:
                us = units_from_tiff(p)
            except ValueError:
                raise
            except Exception:
                us = None
            if us:
                whole += us
                continue
        stem = os.path.splitext(os.path.basename(p))[0]
        key, wave = _split_wave(stem)
        key = os.path.join(os.path.dirname(p), key)
        if key not in groups:
            groups[key] = {}
            order.append(key)
        st = read_stack_info(p, channel=wave)
        name = wave or st.channel or "signal"
        while name in groups[key]:
            name += "'"
        st.channel = name
        groups[key][name] = st
    return whole + [Unit(label=os.path.basename(k), channels=groups[k], source=k) for k in order]


def find_units(paths: list, search_dirs=(), errors: "list | None" = None) -> list:
    """Analysis units for the chosen files (.nd files and/or stacks).  With ``errors``
    (a list), an .nd that cannot be read is recorded there as (path, exception) and the
    others are still returned; without it the first such error is raised."""
    nds = [p for p in paths if p.lower().endswith(".nd")]
    covered = set()
    units = []
    for nd in nds:
        try:
            found = units_from_nd(nd, search_dirs)
        except Exception as exc:
            if errors is None:
                raise
            errors.append((nd, exc))
            continue
        for u in found:
            units.append(u)
            covered.update(os.path.abspath(s.path) for s in u.channels.values())
    from .formats import MULTI_EXTS, units_from_multi
    for p in paths:
        if p.lower().endswith(MULTI_EXTS) and not _is_derived(p):
            try:
                units += units_from_multi(p)
            except Exception as exc:
                if errors is None:
                    raise
                errors.append((p, exc))
    loose = [p for p in paths if p.lower().endswith(STACK_EXTS)
             and os.path.abspath(p) not in covered and not _is_derived(p)]
    units += units_from_stacks(loose)
    # the same name in two folders (wt/Worm1, mut/Worm1): prefix the folder
    counts = {}
    for u in units:
        counts[u.label] = counts.get(u.label, 0) + 1
    for u in units:
        if counts[u.label] > 1:
            u.label = f"{os.path.basename(os.path.dirname(os.path.abspath(u.source)))}/{u.label}"
    return units


def _is_derived(path: str) -> bool:
    """Files written by other programs, not raw MetaMorph data (e.g. AutoQuant
    output, our own results)."""
    n = os.path.basename(path).lower()
    return any(t in n for t in ("_deconvolved", "_decon", "_unmixed_", "_qc.", "_outline"))


def collect_inputs(paths: list) -> list:
    """Expand folders into .nd and stack files (an .nd claims the stacks it lists)."""
    out = []
    for p in paths:
        if os.path.isdir(p):
            for root, _, fs in os.walk(p):
                for f in sorted(fs):
                    if f.lower().endswith((".nd", ".nd2", ".czi", ".lif") + STACK_EXTS) \
                            and not f.startswith("."):
                        out.append(os.path.join(root, f))
        else:
            out.append(p)
    return out


def pick_channel(names: list, wanted: str) -> "str | None":
    """Channel whose name contains ``wanted`` (case-insensitive); None if none or
    if ``wanted`` is empty."""
    if not wanted:
        return None
    w = wanted.lower()
    hits = [n for n in names if w in n.lower()]
    if not hits:            # 'L_Confoc_GFP' (from an .nd) and 'GFP' (a loose stack) match
        wn = _norm_name(wanted)
        hits = [n for n in names if _norm_name(n) and (_norm_name(n) in wn or wn in _norm_name(n))]
    return hits[0] if hits else None
