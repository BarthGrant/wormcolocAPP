"""A draft Methods paragraph for a run, written from the settings and results actually
used (methods.txt and the top of report.html).  It is a draft to check and edit: the
microscope, strains and statistics chosen later in the Stats window are not known here."""

from __future__ import annotations

from collections import Counter

import numpy as np

from . import __version__, APP_NAME

REPO = "https://github.com/BarthGrant/wormcolocAPP"


def _range(vals, fmt="{:g}") -> str:
    v = sorted({round(float(x), 4) for x in vals if x is not None and np.isfinite(float(x))})
    if not v:
        return "?"
    return fmt.format(v[0]) if len(v) == 1 else f"{fmt.format(v[0])}-{fmt.format(v[-1])}"


def methods_text(params, rows: list, psf_desc: str, excluded: "list | None" = None) -> str:
    excluded = excluded or []
    n = len(rows)
    n1 = next((r.get("channel1") for r in rows if r.get("channel1")), "channel 1")
    n2 = next((r.get("channel2") for r in rows if r.get("channel2")), "channel 2")
    px = _range([r.get("pixel_size_nm", float("nan")) / 1000.0 for r in rows], "{:.3g}")
    nz = _range([r.get("n_z", float("nan")) for r in rows], "{:.0f}")
    dz = _range([r.get("z_step_um", float("nan")) for r in rows if (r.get("n_z") or 1) > 1], "{:.2g}")
    s = []
    stacks = (f"z-stacks ({nz} slices, {dz} µm apart)" if nz not in ("1", "?") else "single optical sections")
    s.append(f"Two-channel images ({n1} and {n2}) were acquired as {stacks} with {px} µm pixels "
             f"[microscope, objective, camera and exposures to be added].")
    n_dec = sum(1 for r in rows if str(r.get("ch1_deconvolution", "none")) not in ("none", ""))
    if params.deconvolve and n_dec:
        dev = Counter(str(r.get("ch1_decon_device", "")).split(" (")[0] for r in rows if r.get("ch1_decon_device"))
        optics = (f"NA {params.na:g} objective, immersion refractive index {params.n_immersion:g}"
                  + (f", spinning-disk pinholes of {params.pinhole_um:g} µm at "
                     f"{params.magnification:g}×" if params.modality == "spinning_disk" else
                     ", widefield"))
        waves = (f"{params.ex_nm:g}/{params.em_nm:g} nm excitation/emission for {n1} and "
                 f"{params.ex2_nm:g}/{params.em2_nm:g} nm for {n2}")
        if params.psf_mode == "theoretical":
            psf = f"theoretical point-spread functions (PSFs) computed for each channel ({optics}; {waves})"
        elif params.psf_mode == "blind":
            psf = (f"PSFs estimated separately for each stack and channel from its own "
                   f"sub-resolution puncta, starting from the theoretical PSF ({optics}; {waves})")
        else:
            psf = f"one measured session PSF per channel ({psf_desc})"
        s.append(f"Each channel was deconvolved with {params.decon_iterations} iterations of "
                 f"Richardson-Lucy maximum-likelihood deconvolution with a camera-offset term"
                 + ("" if params.noise == "none" else
                    f" and total-variation regularisation ('{params.noise}' noise setting)")
                 + f", using {psf}"
                 + (f" (computed on {', '.join(k for k in dev if k)})" if any(dev) else "") + "."
                 + (f" {n - n_dec} single-plane images were not deconvolved." if n_dec < n else ""))
    elif rows:
        s.append("The images were not deconvolved (camera background subtracted).")
    where = {"stack": "every voxel of the " + ("deconvolved " if params.deconvolve else "") + "z-stacks",
             "slice": "a single optical section chosen for each image (by default the sharpest)",
             "max": "maximum-intensity projections",
             "plane": "the single optical sections as acquired"}.get(params.z_projection, params.z_projection)
    s.append(f"Colocalization was measured on {where}, within a region outlined by hand in "
             f"each image" + (" and applied to every slice" if params.z_projection == "stack" else "")
             + ".")
    how = Counter(str(r.get("outline_how") or "drawn by hand") for r in rows)
    auto = how.get("automatic, accepted unchanged", 0) + how.get("automatic, corrected by hand", 0)
    o = ""
    if auto:
        o += (f"{auto} of {n} outlines were proposed automatically and checked by eye "
              f"({how.get('automatic, corrected by hand', 0)} corrected by hand). ")
    if params.dapi_channel:
        o += (f"Autofluorescent gut granules, detected in the {params.dapi_channel} channel "
              f"(median + {params.granule_k_sigma:g} robust SD, dilated by "
              f"{params.granule_dilate_um:g} µm), were excluded from the outlined area. ")
    if getattr(params, "blind_review", False):
        o += ("Outlines, puncta segmentation and exclusions were decided blind to condition: "
              "the images were presented in random order without their names or conditions. ")
    if o:
        s.append(o.strip())
    unit = "voxels" if params.z_projection == "stack" else "pixels"
    n_low = sum(1 for r in rows if "never fell" in str(r.get("costes_note", "")))
    s.append(f"Within the outline, Pearson's correlation coefficient and Spearman's rank "
             f"correlation were computed over all {unit}. Thresholds were set automatically "
             f"by the method of Costes et al. (2004): an orthogonal regression line was "
             f"fitted to the two channels (as in Fiji's Coloc 2) and the threshold lowered "
             f"along it until the Pearson's coefficient of the {unit} below the thresholds "
             f"was no longer positive"
             + (f" (in {n_low} of {len(rows)} images it stayed positive, and the "
                f"thresholds were placed where it was lowest)" if n_low else "")
             + f". Manders' coefficients tM1 (the fraction of "
             f"{n1} intensity in {unit} where {n2} was above its threshold) and tM2 (the "
             f"converse) were computed with these thresholds.")
    if params.costes_randomizations:
        s.append(f"Significance was assessed by Costes' randomization test: {n1} was "
                 f"divided into blocks the size of the PSF "
                 + (f"({params.costes_block_px:g} pixels)" if params.costes_block_px else
                    "(its full width at half maximum)")
                 + f", shuffled and smoothed {params.costes_randomizations} times, and the "
                 f"observed Pearson's coefficient was compared with the shuffled ones "
                 f"(Costes P-value ≥ 0.95 taken as significant).")
    clf = sum(1 for r in rows for k in (1, 2) if r.get(f"ch{k}_puncta_method") == "classifier")
    manual = sum(1 for r in rows for k in (1, 2) if r.get(f"ch{k}_threshold_mode") not in (None, "auto")
                 and r.get(f"ch{k}_puncta_method") != "classifier")
    p = ""
    if params.background_radius_um:
        p += f"For segmentation, local background was subtracted (radius {params.background_radius_um:g} µm). "
    p += (f"Puncta were segmented in each channel inside the outline at the median + "
          f"{params.puncta_k_sigma:g} × robust SD (1.4826 × median absolute deviation) of the "
          f"outlined {unit} after Gaussian smoothing ({params.puncta_smooth_px:g} pixel), and kept if "
          f"at least {params.puncta_min_area_um2:g} µm² in area")
    if manual:
        p += f"; for {manual} of {2 * n} channel images the threshold was adjusted by eye"
    if clf:
        p += (f"; for {clf} of {2 * n} channel images puncta were instead classified with a "
              f"random-forest pixel classifier trained on hand-painted examples")
    s.append(p + ".")
    s.append(f"As a cross-check of the automatic thresholds, Manders' M1 and M2 were also "
             f"computed with the segmented puncta (the fraction of {n1} intensity inside {n2} "
             f"puncta, and the converse), and the fraction of {n1} puncta overlapping a {n2} "
             f"punctum (and the converse) was recorded, an overlap being "
             + ("any shared " + unit[:-1] if not params.object_min_overlap else
                f"at least {params.object_min_overlap * 100:g}% of a punctum's {unit}")
             + ".")
    if excluded:
        why = Counter(e.get("reason", "") for e in excluded)
        k = len(excluded)
        s.append(f"{k} image{' was' if k == 1 else 's were'} excluded before measurement ("
                 + "; ".join(f"{k}: {v}" for k, v in why.items()) + ").")
    conds = Counter(str(r.get("condition") or "ungrouped") for r in rows)
    s.append("Images per condition: " + ", ".join(f"{c} n = {k}" for c, k in conds.items())
             + " [state whether each image is a different animal].")
    if len(conds) == 2:
        s.append("The two conditions were compared with a two-sided Mann-Whitney U test "
                 "[edit if a different test was chosen in the Stats window].")
    elif len(conds) > 2:
        s.append("Conditions were compared with a Kruskal-Wallis test followed by Dunn's "
                 "tests with Holm correction [edit if a different test was chosen in the Stats "
                 "window].")
    s.append(f"Analysis used {APP_NAME} version {__version__} ({REPO}).")
    return " ".join(s)
