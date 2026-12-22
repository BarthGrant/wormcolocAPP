"""One-page HTML report of a run: settings, warnings, a summary per condition and every
image's QC picture with its colocalization numbers and flags (wormcolocAPP).  It links to the QC PNGs in
images/, so keep it in the results folder."""

from __future__ import annotations

import datetime as _dt
import html
import os

import numpy as np

from . import __version__, APP_NAME

CSS = """
body{font:14px/1.45 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:24px;color:#1d1d1f;
     background:#fafafa}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:28px 0 8px;border-bottom:1px solid #ddd;
   padding-bottom:4px}
.meta{color:#555}.flag{display:inline-block;padding:1px 7px;border-radius:9px;font-size:12px;
      margin:2px 4px 2px 0;background:#eee}.warn{background:#fde8c8;color:#7a4300}
.bad{background:#f9d6d5;color:#8a1c17}.ok{background:#dcefe2;color:#1c5a33}
table{border-collapse:collapse;background:#fff}td,th{border:1px solid #ddd;padding:4px 9px;
      text-align:right}th{background:#f0f0f0}td:first-child,th:first-child{text-align:left}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(520px,1fr));gap:14px}
.card{background:#fff;border:1px solid #ddd;border-radius:8px;padding:10px}
.card img{width:100%;border-radius:4px}.card h3{font-size:14px;margin:0 0 6px}
.kv{font-size:12.5px;color:#333}.kv span{display:inline-block;margin-right:12px}
details{margin:6px 0}code{font-size:12px}
.methods{background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px 14px;max-width:980px}
.methods p{margin:0 0 8px}button{font:13px -apple-system,Segoe UI,sans-serif;padding:4px 12px;
  border-radius:6px;border:1px solid #bbb;background:#f4f4f4;cursor:pointer}
.card.flagged{border-color:#e7a19d}
.sw{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px;
  vertical-align:middle}
.pair{display:grid;grid-template-columns:minmax(150px,34%) 1fr;gap:8px;align-items:center}
.pair img.thumb{border:1px solid #ccc}
"""

KEY = [("pearson_r", "Pearson r", "{:.2f}"),
       ("spearman_r", "Spearman", "{:.2f}"),
       ("tM1", "tM1", "{:.2f}"),
       ("tM2", "tM2", "{:.2f}"),
       ("M1_segmented", "M1 (puncta)", "{:.2f}"),
       ("M2_segmented", "M2 (puncta)", "{:.2f}"),
       ("frac_ch1_puncta_overlapping_ch2", "ch1 puncta overlapping", "{:.2f}"),
       ("frac_ch2_puncta_overlapping_ch1", "ch2 puncta overlapping", "{:.2f}"),
       ("costes_P", "Costes P", "{:.2f}"),
       ("n_puncta_ch1", "ch1 puncta", "{:d}"),
       ("n_puncta_ch2", "ch2 puncta", "{:d}")]


def _key_labels(rows):
    """KEY with the channel names in place of 'ch1' / 'ch2'."""
    n1 = next((r.get("channel1") for r in rows if r.get("channel1")), "ch1")
    n2 = next((r.get("channel2") for r in rows if r.get("channel2")), "ch2")
    out = []
    for k, lab, f in KEY:
        lab = (lab.replace("ch1 puncta overlapping", f"{n1} puncta on {n2}")
                  .replace("ch2 puncta overlapping", f"{n2} puncta on {n1}")
                  .replace("ch1 puncta", f"{n1} puncta").replace("ch2 puncta", f"{n2} puncta"))
        out.append((k, lab, f))
    return out


def _fmt(v, f):
    try:
        if isinstance(v, float) and not np.isfinite(v):
            return "–"
        return f.format(int(v) if f.endswith("d}") else v)
    except Exception:
        return html.escape(str(v))


def _flags(r) -> list:
    out = []
    for t in [x.strip() for x in str(r.get("qc_flags") or "").split(";") if x.strip()]:
        bad = {x.strip() for x in str(r.get("qc_bad") or "").split(";")}
        out.append((t, "bad" if t in bad else "warn"))
    if r.get("outline_how") and str(r.get("outline_how")).startswith("automatic"):
        out.append((f"outline {r['outline_how']}", ""))
    for k in (1, 2):
        n = r.get(f"channel{k}", f"channel {k}")
        sat = r.get(f"ch{k}_raw_saturated_px", 0)
        if sat and sat > 0:
            out.append((f"{n}: {sat} saturated px", "bad"))
        d = str(r.get(f"ch{k}_deconvolution", ""))
        if d.startswith("blind"):
            out.append((f"{n}: blind PSF", "warn"))
        if r.get(f"ch{k}_threshold_mode") not in (None, "auto"):
            out.append((f"{n} puncta: set {r.get(f'ch{k}_threshold_mode')}", ""))
        if r.get(f"ch{k}_puncta_method") == "classifier":
            out.append((f"{n} puncta: classifier (cutoff {r.get(f'ch{k}_classifier_cutoff', 0):.2f})", ""))
    if str(r.get("ch1_deconvolution", "")) == "none":
        out.append(("not deconvolved", "warn"))
    if r.get("costes_note"):
        out.append((str(r["costes_note"]), "warn"))
    elif r.get("costes_ok") and isinstance(r.get("costes_P"), float) and np.isfinite(r["costes_P"]) \
            and r["costes_P"] < 0.95:
        out.append((f"Costes P {r['costes_P']:.2f}: correlation not above chance", "warn"))
    g = r.get("granule_area_fraction")
    if isinstance(g, float) and np.isfinite(g):
        out.append((f"granules excluded: {g * 100:.0f}% of outline", ""))
    return out


def write_report(outdir: str, rows: list, qc_paths: list, psf_desc: str, params, skipped: list,
                 warnings: list, excluded: "list | None" = None, methods: str = "") -> str:
    """Write ``report.html`` in ``outdir`` and return its path."""
    e = html.escape
    parts = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{APP_NAME} report"
             f"</title><style>{CSS}</style></head><body>",
             f"<h1>{APP_NAME} report</h1><div class='meta'>version {__version__} · "
             f"{_dt.datetime.now().strftime('%Y-%m-%d %H:%M')} · {e(outdir)}</div>"]

    n_bad = sum(1 for r in rows if (r.get("qc_n_bad") or 0) > 0)
    if n_bad:
        parts.append(f"<p><span class='flag bad'>{n_bad} image(s) with quality problems</span> "
                     f"- see the red flags below; Stats can leave flagged images out.</p>")

    # methods
    if methods:
        parts.append("<h2>Methods (draft)</h2><div class='methods'><p id='methods'>"
                     f"{e(methods)}</p><button onclick=\"navigator.clipboard.writeText("
                     "document.getElementById('methods').innerText);this.textContent='Copied'\">"
                     "Copy</button> <span class='meta'>Check it and fill in the parts in "
                     "[brackets]. Also in methods.txt.</span></div>")

    KEYS = _key_labels(rows)
    # settings
    parts.append("<h2>Settings</h2><table>")
    for k, v in [("channels", f"1: {rows[0].get('channel1', '')}   2: {rows[0].get('channel2', '')}"),
                 ("measured on", rows[0].get("measured_on", "")
                  if len({r.get("measured_on") for r in rows}) == 1 else "see each image"),
                 ("deconvolution", psf_desc),
                 ("iterations / noise", f"{params.decon_iterations} / {params.noise}"
                  if params.deconvolve else "-"),
                 ("computed on", next((r.get("ch1_decon_device") for r in rows if r.get("ch1_decon_device")), "")
                  if params.deconvolve else "-"),
                 ("optics", f"NA {params.na}, n {params.n_immersion}, emission {params.em_nm:g} / "
                            f"{params.em2_nm:g} nm, {params.modality.replace('_', ' ')}"
                            + (f", {params.pinhole_um:g} µm pinholes, pinhole leak {params.crosstalk:g}"
                               if params.modality == "spinning_disk" else "")),
                 ("Costes", f"thresholds by Costes' criterion (r below the thresholds falls to 0) on "
                            f"Coloc 2's regression line; significance test with "
                            f"{params.costes_randomizations} randomizations"),
                 ("gut granules", f"excluded using '{params.dapi_channel}' channel"
                  if params.dapi_channel else "no DAPI channel"),
                 ("puncta", f"each channel at median + {params.puncta_k_sigma} × robust SD unless set "
                            f"by hand or by a classifier; overlap counted from "
                            + ("any pixel" if not params.object_min_overlap else
                               f"{params.object_min_overlap * 100:g}% of a punctum")),
                 ("background subtraction", f"{params.background_radius_um:g} µm"
                  if params.background_radius_um else "off")]:
        parts.append(f"<tr><td>{e(k)}</td><td style='text-align:left'>{e(str(v))}</td></tr>")
    parts.append("</table><p class='meta'>Every setting is in run_settings.txt.</p>")

    # summary per condition
    conds = []
    for r in rows:
        c = r.get("condition") or "(ungrouped)"
        if c not in conds:
            conds.append(c)
    from .colours import colour_map
    cmap = colour_map(r.get("condition") or "" for r in rows)

    def swatch(c):
        col = cmap.get("" if c == "(ungrouped)" else c, "#9aa0a6")
        return f"<span class='sw' style='background:{col}'></span>"
    parts.append("<h2>Summary</h2><table><tr><th>condition</th><th>n</th>"
                 + "".join(f"<th>{e(lab)}<br><span class='meta'>median</span></th>"
                           for _, lab, _ in KEYS) + "</tr>")
    for c in conds:
        rs = [r for r in rows if (r.get("condition") or "(ungrouped)") == c]
        cells = []
        for key, _, f in KEYS:
            v = [float(r[key]) for r in rs if key in r and np.isfinite(float(r[key]))]
            cells.append(_fmt(float(np.median(v)) if v else float("nan"),
                              f.replace(":d}", ":.1f}")))
        parts.append(f"<tr><td style='text-align:left'>{swatch(c)}{e(c)}</td><td>{len(rs)}</td>"
                     + "".join(f"<td>{x}</td>" for x in cells) + "</tr>")
    parts.append("</table><p class='meta'>tM1: share of channel 1's signal in pixels where "
                 "channel 2 is above its Costes threshold (tM2 the reverse). M1/M2 (puncta): the "
                 "same with each channel's puncta in place of the thresholds. Puncta overlapping: "
                 "share of one channel's puncta touching a punctum of the other. Costes P ≥ 0.95: "
                 "the correlation is above chance (Coloc 2's convention). Statistics: open the "
                 "results in the Stats window.</p>")

    # excluded during the review, with reasons
    excluded = excluded or []
    if excluded:
        parts.append(f"<h2>Excluded ({len(excluded)})</h2><table><tr><th>image</th>"
                     "<th>condition</th><th>reason</th><th>quality flags</th></tr>")
        for x in excluded:
            parts.append("<tr>" + "".join(f"<td style='text-align:left'>{e(str(x.get(k, '')))}</td>"
                                          for k in ("file", "condition", "reason", "quality_flags"))
                         + "</tr>")
        parts.append("</table><p class='meta'>Also in excluded.csv.</p>")
        ex_names = {x.get("file") for x in excluded}
        skipped = [(f, why) for f, why in skipped if f not in ex_names]

    # warnings and skipped
    if skipped:
        parts.append(f"<h2>Skipped ({len(skipped)})</h2><ul>")
        for f, why in skipped:
            parts.append(f"<li><b>{e(os.path.basename(str(f)))}</b>: {e(str(why))}</li>")
        parts.append("</ul>")
    if warnings:
        uniq = []
        for w in warnings:
            if w not in uniq:
                uniq.append(w)
        parts.append(f"<details><summary><b>Warnings ({len(uniq)})</b></summary><ul>"
                     + "".join(f"<li>{e(w)}</li>" for w in uniq[:400]) + "</ul></details>")

    # images
    parts.append(f"<h2>Images ({len(rows)})</h2><div class='grid'>")
    for r, qc in zip(rows, qc_paths):
        fl = "".join(f"<span class='flag {cls}'>{e(t)}</span>" for t, cls in _flags(r)) or \
            "<span class='flag ok'>no flags</span>"
        kv = "".join(f"<span>{e(lab)}: <b>{_fmt(r.get(key, float('nan')), f)}</b></span>"
                     for key, lab, f in KEYS)
        qc, thumb = qc if isinstance(qc, (tuple, list)) else (qc, "")
        rel = (lambda q: e(os.path.relpath(q, outdir)))
        if thumb and os.path.exists(thumb):
            img = (f"<div class='pair'><a href='{rel(thumb)}'><img class='thumb' loading='lazy' "
                   f"src='{rel(thumb)}' title='merge with the outline'></a>"
                   + (f"<a href='{rel(qc)}'><img loading='lazy' src='{rel(qc)}' "
                      f"title='whole field: click to enlarge'></a>" if qc and os.path.exists(qc) else "")
                   + "</div>")
        elif qc and os.path.exists(qc):
            img = f"<a href='{rel(qc)}'><img loading='lazy' src='{rel(qc)}'></a>"
        else:
            img = "<p class='meta'>(no QC picture: switch on QC images to include one)</p>"
        cls = " flagged" if (r.get("qc_n_bad") or 0) > 0 else ""
        parts.append(f"<div class='card{cls}'><h3>{e(str(r.get('file')))} "
                     f"<span class='meta'>{swatch(r.get('condition') or '(ungrouped)')}"
                     f"{e(str(r.get('condition') or ''))}</span></h3>"
                     f"{img}<div>{fl}</div><div class='kv'>{kv}</div></div>")
    parts.append("</div></body></html>")
    p = os.path.join(outdir, "report.html")
    with open(p, "w", encoding="utf-8") as fh:
        fh.write("\n".join(parts))
    return p
