"""Figure panels from the deconvolved stacks a run saved in ``deconvolved/`` (one stack
per image and channel, <image>_<channel>_deconvolved.tif).

Panels show channel 1, channel 2, or the red/green merge of both.  Every panel of one
batch is shown with the same display range (one per channel), so images of different
conditions can be compared by eye; the ranges, colours, projection and scale bar are
written to ``panels_settings.txt`` next to the panels for the figure legend.
"""

from __future__ import annotations

import csv
import json
import os
import time

import numpy as np

from .params import Params  # noqa: F401  (keeps the package import order simple)

COLOURS = {                       # name -> RGB multiplier (or 'inverted')
    "gray": (1, 1, 1), "green": (0, 1, 0), "magenta": (1, 0, 1), "red": (1, 0, 0),
    "cyan": (0, 1, 1), "yellow": (1, 1, 0), "inverted gray": "inverted",
}
PROJECTIONS = ("max", "sum", "slice")


def find_stacks(results_dir: str) -> list:
    """[(stem, tif path, json record)] for the deconvolved stacks of a results folder
    (the ones behind its latest run, not those in earlier_settings/)."""
    d = os.path.join(results_dir, "deconvolved")
    out = []
    if not os.path.isdir(d):
        return out
    for f in sorted(os.listdir(d)):
        if f.endswith("_deconvolved.tif") and not f.startswith("."):
            stem = f[: -len("_deconvolved.tif")]
            js = os.path.join(d, stem + "_deconvolved.json")
            rec = {}
            try:
                with open(js) as fh:
                    rec = json.load(fh)
            except Exception:
                pass
            out.append((stem, os.path.join(d, f), rec))
    return out


def conditions_for(results_dir: str, stacks: list) -> dict:
    """stem -> condition, from the run's per_animal.csv; images not analysed yet get
    the name of the folder their raw stack is in."""
    cond = {}
    pa = os.path.join(results_dir, "per_animal.csv")
    if os.path.exists(pa):
        with open(pa, newline="", encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                if r.get("image_stem"):
                    cond[r["image_stem"]] = (r.get("condition") or "").strip()
    for stem, _, rec in stacks:
        if not cond.get(stem):
            src = rec.get("from", "")
            cond[stem] = os.path.basename(os.path.dirname(src)) if src else "(no condition)"
    return cond


def measured_slices(results_dir: str) -> dict:
    """stem -> slice number (1-based) that was measured, for images measured on one
    slice, from the run's per_animal.csv."""
    out = {}
    pa = os.path.join(results_dir, "per_animal.csv")
    if os.path.exists(pa):
        with open(pa, newline="", encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                zp = (r.get("measured_on") or r.get("z_projection") or "").strip()
                if r.get("image_stem") and zp.startswith("slice "):
                    try:
                        out[r["image_stem"]] = int(zp.split()[1])
                    except (IndexError, ValueError):
                        pass
    return out


def project(stack: np.ndarray, how: str, z: "int | None" = None) -> np.ndarray:
    stack = np.asarray(stack, np.float32)
    if stack.ndim == 2:
        return stack
    if how == "sum":
        return stack.sum(axis=0)
    if how == "slice":
        k = (stack.shape[0] // 2) if z is None else int(np.clip(z - 1, 0, stack.shape[0] - 1))
        return stack[k]
    return stack.max(axis=0)


def _outline(results_dir: str, stem: str):
    import tifffile
    p = os.path.join(results_dir, "rois", f"{stem}_outline.tif")
    return (tifffile.imread(p) > 0) if os.path.exists(p) else None


def to_rgb(img: np.ndarray, lo: float, hi: float, colour: str) -> np.ndarray:
    x = np.clip((img - lo) / max(hi - lo, 1e-12), 0, 1)
    c = COLOURS.get(colour, (1, 1, 1))
    if c == "inverted":
        g = (1 - x) * 255
        return np.repeat(g[..., None], 3, axis=2).astype(np.uint8)
    return (np.stack([x * c[0], x * c[1], x * c[2]], axis=-1) * 255).round().astype(np.uint8)


def add_scale_bar(rgb: np.ndarray, px_um: float, length_um: float, colour: str) -> np.ndarray:
    if not length_um or not px_um:
        return rgb
    h, w = rgb.shape[:2]
    n = int(round(length_um / px_um))
    if n < 2 or n > w * 0.8:
        return rgb
    t = max(3, int(round(h * 0.012)))
    m = max(6, int(round(min(h, w) * 0.04)))
    val = 0 if COLOURS.get(colour) == "inverted" else 255
    out = rgb.copy()
    out[h - m - t:h - m, w - m - n:w - m] = val
    return out


def image_channels(results_dir: str, stacks: list) -> dict:
    """{image stem: {1: (path, record), 2: (path, record)}}, matching each deconvolved
    stack to its image and channel through the run's per_animal.csv (channel1,
    channel2, image_stem).  Stacks of images not in the table are left out."""
    from .pipeline import safe_name
    pa = os.path.join(results_dir, "per_animal.csv")
    names = {}
    if os.path.exists(pa):
        with open(pa, newline="", encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                if r.get("image_stem"):
                    names[r["image_stem"]] = (r.get("channel1", ""), r.get("channel2", ""))
    by_file = {stem: (path, rec) for stem, path, rec in stacks}
    out = {}
    for img, (c1, c2) in names.items():
        for k, c in ((1, c1), (2, c2)):
            key = safe_name(f"{img}_{c}")
            if key in by_file:
                out.setdefault(img, {})[k] = by_file[key]
    return out


def make_panels(results_dir: str, how: str = "max", z: "int | None" = None,
                colour: str = "gray", display: "tuple | None" = None,
                percentiles: tuple = (0.05, 99.95), scale_bar_um: float = 5.0,
                crop_to_outline: bool = False, margin_um: float = 2.0,
                out_name: str = "figure_panels", progress=None, channel: str = "merge") -> dict:
    """Write one RGB TIFF panel per image, a contact sheet (PDF and PNG) grouped by
    condition, and panels_settings.txt.  ``channel``: '1', '2' or 'merge' (red/green,
    yellow where both are bright; ``colour`` is then not used).  ``display`` = (min, max)
    for every panel of a single channel; None = one range per channel for all panels,
    from the pooled ``percentiles`` of all images."""
    import tifffile
    from .pipeline import merge_colours
    stacks = find_stacks(results_dir)
    if not stacks:
        raise ValueError(f"no deconvolved stacks in {os.path.join(results_dir, 'deconvolved')}; "
                         f"run an analysis with deconvolution into this folder first")
    groups = image_channels(results_dir, stacks)
    if not groups:
        raise ValueError("no analysed images in this results folder (per_animal.csv lists "
                         "which stacks belong to which image and channel)")
    want = (1, 2) if channel == "merge" else (int(channel),)
    cond = {}
    pa = os.path.join(results_dir, "per_animal.csv")
    chan_names = ("channel 1", "channel 2")
    with open(pa, newline="", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            if r.get("image_stem"):
                cond[r["image_stem"]] = (r.get("condition") or "").strip()
                chan_names = (r.get("channel1") or chan_names[0], r.get("channel2") or chan_names[1])
    measured = measured_slices(results_dir) if (how == "slice" and z is None) else {}
    items = []
    names = sorted(groups)
    for k, stem in enumerate(names):
        if progress:
            progress(k, len(names), stem)
        ch = groups[stem]
        if not all(w in ch for w in want):
            continue
        imgs = {w: project(tifffile.imread(ch[w][0]), how, z if z is not None else measured.get(stem))
                for w in want}
        rec = ch[want[0]][1]
        px = float(rec.get("pixel_um") or 0) or None
        box = None
        if crop_to_outline:
            m = _outline(results_dir, stem)
            ref = imgs[want[0]]
            if m is not None and m.shape == ref.shape and m.any():
                ys, xs = np.nonzero(m)
                g = int(round(margin_um / px)) if px else 20
                box = (max(ys.min() - g, 0), min(ys.max() + g + 1, ref.shape[0]),
                       max(xs.min() - g, 0), min(xs.max() + g + 1, ref.shape[1]))
                imgs = {w: im[box[0]:box[1], box[2]:box[3]] for w, im in imgs.items()}
        items.append((stem, imgs, px, box))
    if not items:
        raise ValueError("none of the analysed images has its deconvolved stacks here")
    ranges = {}
    for w in want:
        if display is not None and channel != "merge":
            ranges[w] = (float(display[0]), float(display[1]))
        else:
            pool = np.concatenate([im[w][::4, ::4].ravel() for _, im, _, _ in items])
            ranges[w] = tuple(float(v) for v in np.percentile(pool, percentiles))
    how_range = ("set by hand" if (display is not None and channel != "merge") else
                 f"{percentiles[0]:g}th to {percentiles[1]:g}th percentile of all {len(items)} "
                 f"images pooled")
    cols = merge_colours(*chan_names)
    outdir = os.path.join(results_dir, out_name)
    os.makedirs(outdir, exist_ok=True)
    written, shown = [], []
    tag = "merge" if channel == "merge" else f"{chan_names[int(channel) - 1]}_{colour.replace(' ', '-')}"
    for stem, imgs, px, box in items:
        if channel == "merge":
            acc = np.zeros(imgs[1].shape + (3,), np.float32)
            for w, col in zip((1, 2), cols):
                lo, hi = ranges[w]
                x = np.clip((imgs[w] - lo) / max(hi - lo, 1e-12), 0, 1)
                for i in range(3):
                    acc[..., i] += x * col[i]
            rgb = (np.clip(acc, 0, 1) * 255).round().astype(np.uint8)
            rgb = add_scale_bar(rgb, px, scale_bar_um, "gray")
        else:
            w = int(channel)
            rgb = add_scale_bar(to_rgb(imgs[w], *ranges[w], colour), px, scale_bar_um, colour)
        from .pipeline import safe_name
        p = os.path.join(outdir, safe_name(f"{stem}_{how}{'' if how != 'slice' else (z or 'measured')}_{tag}") + ".tif")
        kw = {}
        if px:
            kw = dict(resolution=(1e4 / px, 1e4 / px), resolutionunit="CENTIMETER")
        tifffile.imwrite(p, rgb, photometric="rgb", **kw)
        written.append(p)
        shown.append((cond.get(stem, ""), stem, rgb))
    sheet = _contact_sheet(shown, outdir, scale_bar_um, order=list(dict.fromkeys(cond.values())))
    written += sheet
    proj = {"max": "maximum projection", "sum": "sum projection",
            "slice": (f"slice {z}" if z else "the slice measured for each image (the middle "
                      "slice where none was)" if measured else "the middle slice")}[how]
    cname = lambda c: "green" if c == (0.0, 1.0, 0.0) else "red"
    with open(os.path.join(outdir, "panels_settings.txt"), "w") as fh:
        fh.write(f"Figure panels made {time.strftime('%Y-%m-%d %H:%M')} from the deconvolved "
                 f"stacks in {os.path.join(results_dir, 'deconvolved')}\n\n")
        fh.write(f"projection:     {proj} of the deconvolved z-stack\n")
        for w in want:
            fh.write(f"display range:  {chan_names[w - 1]} {ranges[w][0]:.6g} to {ranges[w][1]:.6g} "
                     f"(deconvolved intensity), the same for every panel ({how_range}); linear, "
                     f"no gamma\n")
        fh.write("colour:         " + (f"merge - {chan_names[0]} {cname(cols[0])}, {chan_names[1]} "
                                       f"{cname(cols[1])} (yellow where both are bright)"
                                       if channel == "merge" else colour) + "\n")
        fh.write(f"scale bar:      {scale_bar_um:g} µm\n" if scale_bar_um else "scale bar:      none\n")
        fh.write(f"cropped:        {'to each drawn outline, ' + format(margin_um, 'g') + ' µm margin' if crop_to_outline else 'no (full frame)'}\n")
        fh.write("\npanels (condition, image):\n")
        for c, stem, _ in sorted(shown, key=lambda t: (t[0], t[1])):
            fh.write(f"  {c}\t{stem}\n")
    if progress:
        progress(len(names), len(names), "done")
    rng = ranges[want[0]]
    return {"folder": outdir, "files": written, "range": rng, "ranges": ranges, "n": len(items)}


def _contact_sheet(shown: list, outdir: str, scale_bar_um: float, order=None) -> list:
    """One page per batch: conditions in rows (in run order, each labelled in its own
    colour, as in Stats and the report), images across."""
    from .colours import colour_map
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = {}
    for c, stem, rgb in shown:
        groups.setdefault(c or "(no condition)", []).append((stem, rgb))
    ncol = min(6, max(len(v) for v in groups.values()))
    names = [c for c in (order or []) if c in groups] + sorted(c for c in groups
                                                              if c not in (order or []))
    cmap = colour_map(names)
    rows = []
    for c in names:
        items = sorted(groups[c])
        for k in range(0, len(items), ncol):
            rows.append((c if k == 0 else "", items[k:k + ncol]))
    fig, axes = plt.subplots(len(rows), ncol, figsize=(2.2 * ncol, 2.45 * len(rows)),
                             squeeze=False)
    for r, (c, items) in enumerate(rows):
        for j in range(ncol):
            ax = axes[r][j]
            ax.axis("off")
            if j < len(items):
                stem, rgb = items[j]
                ax.imshow(rgb, interpolation="nearest")
                ax.set_title(stem, fontsize=6)
        if c:
            axes[r][0].text(-0.06, 0.5, c, transform=axes[r][0].transAxes, rotation=90,
                            ha="right", va="center", fontsize=9, fontweight="bold",
                            color=cmap.get(c, "#333"))
    note = f"same display range for every panel; scale bar {scale_bar_um:g} µm" if scale_bar_um \
        else "same display range for every panel"
    fig.suptitle(note, fontsize=8)
    fig.tight_layout(rect=(0.03, 0, 1, 0.97))
    out = []
    for ext in ("pdf", "png"):
        p = os.path.join(outdir, f"contact_sheet.{ext}")
        fig.savefig(p, dpi=200)
        out.append(p)
    plt.close(fig)
    return out
