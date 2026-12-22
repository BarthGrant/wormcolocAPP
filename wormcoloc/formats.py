"""Image files other than MetaMorph's own: multi-channel TIFFs (FIJI/ImageJ hyperstacks,
OME-TIFF), Nikon .nd2, Zeiss .czi and Leica .lif.

Each file (or each position / scene / series in it) becomes one analysis unit with one
stack per channel, exactly like an .nd file.  Only the first time point is used, and
the user is told when a file has more.  Pixel size and z step come from the file's own
metadata; when they are missing, the stack table asks for them, as for MetaMorph files.

The readers for .nd2 (``nd2``), .czi (``czifile``) and .lif (``readlif``) are imported
only when such a file is added.
"""

from __future__ import annotations

import os

import numpy as np

MULTI_EXTS = (".nd2", ".czi", ".lif")


def _stack_cls():
    from .metamorph import Stack, Unit
    return Stack, Unit


def _zyx(arr, axes: str, pick: dict) -> np.ndarray:
    """(Z, Y, X) from an array with the given axis letters; every other axis is fixed at
    ``pick.get(letter, 0)``.  A missing Z gives one plane."""
    arr = np.asarray(arr)
    idx, keep = [], []
    for i, a in enumerate(axes):
        if a in "ZYX":
            idx.append(slice(None))
            keep.append(a)
        else:
            idx.append(int(pick.get(a, 0)))
    out = arr[tuple(idx)]
    order = [keep.index(a) for a in "ZYX" if a in keep]
    out = np.transpose(out, order)
    if "Z" not in keep:
        out = out[None]
    return out


def _notes(sizes: dict) -> list:
    n = []
    if sizes.get("T", 1) > 1:
        n.append(f"time series of {sizes['T']} time points: only the first is used")
    return n


def _make_stack(path, channel, member, reader, n_z, shape_yx, dtype, bits=None,
                px=None, dz=None, wl=None, notes=()):
    Stack, _ = _stack_cls()
    st = Stack(path=path, channel=channel, pixel_size_um=px, z_step_um=dz if n_z > 1 else dz,
               n_z=max(int(n_z), 1), shape_yx=tuple(shape_yx), dtype=str(dtype),
               bit_depth=bits, wavelength_nm=wl)
    st.member = member
    st.reader = reader
    st.notes = list(notes)
    return st


def _unique_names(names: list) -> list:
    out = []
    for i, n in enumerate(names):
        n = (str(n).strip() or f"C{i + 1}")
        while n in out:
            n += "'"
        out.append(n)
    return out


# --------------------------------------------------------------------------- #
# TIFF with channels (ImageJ hyperstack, OME-TIFF)

def _ome_info(tf, series_index: int) -> dict:
    """Pixel size, z step, channel names and emission from OME-XML (µm)."""
    out = {}
    try:
        import tifffile
        d = tifffile.xml2dict(tf.ome_metadata)
        imgs = d.get("OME", {}).get("Image", [])
        imgs = imgs if isinstance(imgs, list) else [imgs]
        px = imgs[min(series_index, len(imgs) - 1)].get("Pixels", {})
        scale = {"nm": 1e-3, "µm": 1.0, "um": 1.0, "mm": 1e3, "m": 1e6}

        def size(k):
            v = px.get(f"PhysicalSize{k}")
            if v is None:
                return None
            return float(v) * scale.get(str(px.get(f"PhysicalSize{k}Unit", "µm")), 1.0)
        out["px"], out["dz"] = size("X"), size("Z")
        ch = px.get("Channel", [])
        ch = ch if isinstance(ch, list) else [ch]
        out["names"] = [c.get("Name") or c.get("Fluor") or "" for c in ch]
        out["em"] = [c.get("EmissionWavelength") for c in ch]
    except Exception:
        pass
    return out


def units_from_tiff(path: str) -> "list | None":
    """Units for a TIFF that holds several channels or several series; None for a
    plain single-channel z-stack (read the usual way)."""
    import tifffile
    _, Unit = _stack_cls()
    with tifffile.TiffFile(path) as tf:
        if tf.is_stk or tf.is_metaseries:
            return None
        series = [s for s in tf.series if s.ndim >= 2]
        if not series:
            return None
        multi_series = tf.is_ome and len(series) > 1
        if not multi_series and "C" not in series[0].axes:
            return None
        if not multi_series and series[0].shape[series[0].axes.index("C")] < 2:
            return None
        ij = tf.imagej_metadata or {}
        page = tf.pages.first
        bits = int(page.bitspersample) if getattr(page, "bitspersample", None) else None
        units = []
        stem = os.path.splitext(os.path.basename(path))[0]
        if stem.lower().endswith(".ome"):
            stem = stem[:-4]
        for si, s in enumerate(series):
            axes, shape = s.axes, s.shape
            if "S" in axes and shape[axes.index("S")] in (3, 4):
                raise ValueError(f"{os.path.basename(path)} is an RGB image, not a raw stack")
            sizes = dict(zip(axes, shape))
            if "Z" not in axes:                    # e.g. plain 'Q' or 'I' planes as z
                for a in "QI":
                    if a in axes:
                        axes = axes.replace(a, "Z")
                        sizes["Z"] = sizes.pop(a)
                        break
            n_c = sizes.get("C", 1)
            px = dz = None
            names, ems = [], []
            if tf.is_ome:
                o = _ome_info(tf, si)
                px, dz = o.get("px"), o.get("dz")
                names, ems = o.get("names", []), o.get("em", [])
            elif tf.is_imagej:
                try:
                    xr = page.tags["XResolution"].value
                    if xr and xr[0] and str(ij.get("unit", "")).lower() in ("micron", "um", "µm", "\\u00b5m"):
                        px = xr[1] / xr[0]
                except Exception:
                    pass
                dz = float(ij["spacing"]) if ij.get("spacing") else None
            names = _unique_names([names[i] if i < len(names) else "" for i in range(n_c)])
            chans = {}
            for c in range(n_c):
                def reader(path=path, si=si, axes=axes, c=c):
                    import tifffile as _t
                    with _t.TiffFile(path) as f:
                        arr = f.series[si].asarray()
                    return _zyx(arr, axes, {"C": c, "T": 0})
                wl = None
                try:
                    wl = float(ems[c]) if c < len(ems) and ems[c] else None
                except (TypeError, ValueError):
                    pass
                chans[names[c]] = _make_stack(path, names[c], f"series {si}, channel {c + 1}",
                                              reader, sizes.get("Z", 1), shape[-2:], s.dtype,
                                              bits, px, dz, wl, _notes(sizes))
            label = stem + (f" [series {si + 1}]" if len(series) > 1 and multi_series else "")
            units.append(Unit(label=label, channels=chans,
                              source=path if len(units) == 0 and not multi_series
                              else f"{path}#{si}"))
            if not multi_series:
                break
        return units


# --------------------------------------------------------------------------- #
# Nikon .nd2

def units_from_nd2(path: str) -> list:
    try:
        import nd2
    except ImportError:
        raise ValueError("reading .nd2 files needs the 'nd2' package")
    _, Unit = _stack_cls()
    stem = os.path.splitext(os.path.basename(path))[0]
    with nd2.ND2File(path) as f:
        sizes = dict(f.sizes)
        if f.is_rgb:
            raise ValueError(f"{os.path.basename(path)} is an RGB image, not a raw stack")
        vs = f.voxel_size()
        px = float(vs.x) if vs and vs.x else None
        dz = float(vs.z) if vs and vs.z and sizes.get("Z", 1) > 1 else None
        try:
            chmeta = [c.channel for c in f.metadata.channels]
        except Exception:
            chmeta = []
        n_c = sizes.get("C", 1)
        names = _unique_names([chmeta[i].name if i < len(chmeta) else "" for i in range(n_c)])
        ems = [getattr(chmeta[i], "emissionLambdaNm", None) if i < len(chmeta) else None
               for i in range(n_c)]
        try:
            bits = int(f.attributes.bitsPerComponentSignificant)
        except Exception:
            bits = None
        n_p = sizes.get("P", 1)
        shape_yx = (sizes.get("Y", 0), sizes.get("X", 0))
        dtype = f.dtype
    notes = _notes(sizes)
    units = []
    for p in range(n_p):
        chans = {}
        for c in range(n_c):
            def reader(path=path, p=p, c=c):
                import nd2 as _n
                with _n.ND2File(path) as g:
                    loop = list(g.loop_indices)
                    frames = [(d.get("Z", 0), i) for i, d in enumerate(loop)
                              if d.get("P", 0) == p and d.get("T", 0) == 0]
                    frames.sort()
                    planes = []
                    for _, i in frames:
                        fr = np.asarray(g.read_frame(i))
                        if fr.ndim == 3:            # (C, Y, X)
                            fr = fr[c]
                        planes.append(np.array(fr, copy=True))   # a view into the file: copy
                    return np.stack(planes)         # before the file is closed
            chans[names[c]] = _make_stack(path, names[c], f"position {p + 1}, channel {c + 1}",
                                          reader, sizes.get("Z", 1), shape_yx, dtype, bits,
                                          px, dz, float(ems[c]) if ems[c] else None, notes)
        units.append(Unit(label=stem + (f" [pos {p + 1}]" if n_p > 1 else ""), channels=chans,
                          source=path if n_p == 1 else f"{path}#{p}"))
    return units


# --------------------------------------------------------------------------- #
# Zeiss .czi

def units_from_czi(path: str) -> list:
    try:
        import czifile
    except ImportError:
        raise ValueError("reading .czi files needs the 'czifile' package")
    _, Unit = _stack_cls()
    stem = os.path.splitext(os.path.basename(path))[0]
    units = []
    with czifile.CziFile(path) as f:
        scenes = f.scenes
        keys = list(scenes)
        for k_i, k in enumerate(keys):
            im = scenes[k]
            dims = "".join(im.dims)
            sizes = dict(zip(dims, im.shape))
            if "S" in dims and sizes["S"] in (3, 4) or str(getattr(im, "pixeltype", "")).lower().startswith("bgr"):
                raise ValueError(f"{os.path.basename(path)} is an RGB image, not a raw stack")
            sc = dict(getattr(im, "coord_scales", {}) or {})
            un = dict(getattr(im, "coord_units", {}) or {})
            to_um = {"meter": 1e6, "m": 1e6, "micrometer": 1.0, "µm": 1.0, "um": 1.0}

            def um(a):
                v = sc.get(a)
                return float(v) * to_um.get(str(un.get(a, "meter")), 1e6) if v else None
            px, dz = um("X"), (um("Z") if sizes.get("Z", 1) > 1 else None)
            chinfo = dict(getattr(im, "channels", {}) or {})
            n_c = sizes.get("C", 1)
            cnames = list(chinfo)[:n_c]
            names = _unique_names([cnames[i] if i < len(cnames) else "" for i in range(n_c)])
            ems = []
            for i in range(n_c):
                v = chinfo.get(cnames[i], {}) if i < len(cnames) else {}
                ems.append(v.get("EmissionWavelength") if isinstance(v, dict) else None)
            notes = _notes(sizes)
            chans = {}
            for c in range(n_c):
                def reader(path=path, k=k, dims=dims, c=c):
                    import czifile as _c
                    with _c.CziFile(path) as g:
                        arr = g.scenes[k].asarray()
                    return _zyx(arr, dims, {"C": c, "T": 0})
                try:
                    wl = float(ems[c]) if ems[c] else None
                except (TypeError, ValueError):
                    wl = None
                chans[names[c]] = _make_stack(path, names[c], f"scene {k_i + 1}, channel {c + 1}",
                                              reader, sizes.get("Z", 1), im.shape[-2:], im.dtype,
                                              None, px, dz, wl, notes)
            units.append(Unit(label=stem + (f" [scene {k_i + 1}]" if len(keys) > 1 else ""),
                              channels=chans,
                              source=path if len(keys) == 1 else f"{path}#{k_i}"))
    return units


# --------------------------------------------------------------------------- #
# Leica .lif

def units_from_lif(path: str) -> list:
    try:
        from readlif.reader import LifFile
    except ImportError:
        raise ValueError("reading .lif files needs the 'readlif' package")
    _, Unit = _stack_cls()
    stem = os.path.splitext(os.path.basename(path))[0]
    lif = LifFile(path)
    units = []
    for si, im in enumerate(lif.get_iter_image()):
        d = im.dims
        if getattr(d, "y", 1) <= 1:                 # an x-z or line scan: not an image stack
            continue
        dn = dict(getattr(im, "dims_n", {}) or {})
        if any(dn.get(k, 1) > 1 for k in (5, 6, 7, 8, 9)):   # lambda scans etc.
            continue
        try:
            im.get_frame(z=0, t=0, c=0, m=0)
        except Exception:                          # not an x-y-z stack
            continue
        n_c = int(im.channels)
        sc = im.scale                              # pixels per µm (x, y, z, t)
        px = 1.0 / sc[0] if sc and sc[0] else None
        dz = 1.0 / sc[2] if sc and len(sc) > 2 and sc[2] and d.z > 1 else None
        bits = list(im.bit_depth)
        notes = _notes({"T": d.t})
        if getattr(d, "m", 1) > 1:
            notes.append(f"mosaic of {d.m} tiles: only the first tile is used")
        names = _unique_names([""] * n_c)
        chans = {}
        for c in range(n_c):
            def reader(path=path, si=si, c=c, nz=d.z):
                from readlif.reader import LifFile as _L
                img = _L(path).get_image(si)
                return np.stack([np.asarray(img.get_frame(z=z, t=0, c=c, m=0)) for z in range(nz)])
            chans[names[c]] = _make_stack(path, names[c], f"series {si + 1}, channel {c + 1}",
                                          reader, d.z, (d.y, d.x),
                                          "uint16" if bits[c] > 8 else "uint8",
                                          bits[c] if c < len(bits) else None, px, dz, None, notes)
        units.append(Unit(label=f"{stem} [{im.name}]", channels=chans, source=f"{path}#{si}"))
    if not units:
        raise ValueError(f"{os.path.basename(path)} holds no x-y image stacks")
    return units


def units_from_multi(path: str) -> list:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".nd2":
        return units_from_nd2(path)
    if ext == ".czi":
        return units_from_czi(path)
    if ext == ".lif":
        return units_from_lif(path)
    raise ValueError(f"unknown file type {ext}")
