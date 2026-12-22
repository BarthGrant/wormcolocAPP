"""Puncta and region analysis shared with IntestinalGFP (no spectral or CZI code)."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.morphology import disk, closing, dilation, h_maxima
from skimage.segmentation import watershed
from skimage.measure import regionprops_table


def remove_small(mask: np.ndarray, min_px: int) -> np.ndarray:
    """Drop connected components smaller than ``min_px`` pixels.

    Implemented directly rather than via ``skimage.morphology.remove_small_objects``,
    whose parameter name and boundary semantics have changed across versions; this
    keeps behaviour identical wherever the app is installed.
    """
    if min_px <= 1 or not mask.any():
        return mask
    lbl, n = ndi.label(mask, structure=np.ones((3,) * mask.ndim, int))
    if n == 0:
        return mask
    counts = np.bincount(lbl.ravel())
    keep = counts >= min_px
    keep[0] = False
    return keep[lbl]


def intestine_mask_at(smoothed: np.ndarray, threshold: float, pixel_size_nm: float,
                      close_um: float = 1.0, dilate_um: float = 1.2,
                      min_area_um2: float = 40.0, keep_largest: bool = False) -> np.ndarray:
    """Intestine mask from a smoothed autofluorescence image and a given threshold."""
    px_um = pixel_size_nm / 1000.0
    m = smoothed > threshold
    m = closing(m, disk(max(int(round(close_um / px_um)), 1)))
    m = ndi.binary_fill_holes(m)
    m = remove_small(m, int(min_area_um2 / (px_um ** 2)))
    if keep_largest:
        lbl, n = ndi.label(m)
        if n > 1:
            sizes = ndi.sum(m, lbl, range(1, n + 1))
            m = lbl == (int(np.argmax(sizes)) + 1)
    m = dilation(m, disk(max(int(round(dilate_um / px_um)), 1)))
    return m.astype(bool)


def roi_robust_stats(gfp: np.ndarray, mask: np.ndarray):
    """Median and robust SD (1.4826 x MAD) of GFP inside the ROI."""
    vals = gfp[mask]
    if vals.size == 0:
        return float("nan"), float("nan")
    med = float(np.median(vals))
    return med, float(np.median(np.abs(vals - med)) * 1.4826)


def segment_puncta(gfp: np.ndarray, mask: np.ndarray, pixel_size_nm: float,
                   k_sigma: float = 2.5, min_area_um2: float = 0.078,
                   smooth_px: float = 1.0, threshold: "float | None" = None,
                   upper: "float | None" = None):
    """Detect puncta inside the ROI at median + k * robust sigma of ROI pixels,
    or at a given threshold (set by hand).  ``upper`` is an optional upper limit, as
    in MetaMorph's inclusive threshold: only pixels between the two limits count, and
    pixels brighter than ``upper`` are left out.  With an upper limit the objects are
    the connected patches of selected pixels, as MetaMorph counts them: removing bright
    pixels hollows bright puncta into rings, which watershed splitting would shatter."""
    px_um = pixel_size_nm / 1000.0
    vals = gfp[mask]
    if vals.size == 0:
        return np.zeros(gfp.shape, np.int32), 0.0
    med, sig = roi_robust_stats(gfp, mask)
    thr = med + k_sigma * sig if threshold is None else float(threshold)
    sm = ndi.gaussian_filter(gfp, smooth_px) if smooth_px else gfp
    fg = (sm > thr) & mask
    if upper is not None:
        fg &= sm <= float(upper)
    min_px = max(int(min_area_um2 / (px_um ** 2)), 1)
    fg = remove_small(fg, min_px)
    if upper is not None:
        lbl, _ = ndi.label(fg)
        return lbl.astype(np.int32), thr
    seeds = h_maxima(np.where(fg, sm, 0), max(sig, 1e-6))
    markers, _ = ndi.label(seeds)
    lbl = watershed(-sm, markers, mask=fg)
    # drop undersized objects, then relabel consecutively
    if lbl.max():
        counts = np.bincount(lbl.ravel())
        small = np.flatnonzero(counts < min_px)
        if small.size:
            lbl[np.isin(lbl, small)] = 0
        uniq = np.unique(lbl)
        remap = np.zeros(lbl.max() + 1, np.int32)
        remap[uniq[uniq > 0]] = np.arange(1, (uniq > 0).sum() + 1)
        lbl = remap[lbl]
    return lbl.astype(np.int32), thr


def measure_puncta(label_img: np.ndarray, intensity: np.ndarray,
                   pixel_size_nm: float) -> dict:
    """Per-object measurements; returns a dict of equal-length arrays."""
    keys = ("area_um2", "mean_intensity", "integrated_intensity", "max_intensity",
            "x_um", "y_um")
    if label_img.max() == 0:
        return {k: np.array([]) for k in keys}
    px_um = pixel_size_nm / 1000.0
    t = regionprops_table(label_img, intensity_image=intensity,
                          properties=("area", "intensity_mean", "intensity_max", "centroid"))
    return dict(area_um2=t["area"] * px_um ** 2,
                mean_intensity=t["intensity_mean"],
                integrated_intensity=t["intensity_mean"] * t["area"],
                max_intensity=t["intensity_max"],
                x_um=t["centroid-1"] * px_um, y_um=t["centroid-0"] * px_um)


def subtract_background(img: np.ndarray, radius_um: float, pixel_size_nm: float) -> np.ndarray:
    """Remove slowly varying background, like a rolling-ball / top-hat filter.

    The background is a grey-level opening with a square of side 2r+1 (r = radius in
    pixels), smoothed with a Gaussian of r/2 so it carries no blocky edges, and is
    subtracted; negative values are set to 0.  Structures narrower than about 2r are
    kept; broad, uneven intestinal background is removed.  ``radius_um <= 0`` returns
    the image unchanged.
    """
    if not radius_um or radius_um <= 0:
        return img
    r = max(int(round(radius_um * 1000.0 / pixel_size_nm)), 1)
    bg = ndi.grey_opening(img, size=(2 * r + 1, 2 * r + 1))
    bg = ndi.gaussian_filter(bg, r / 2.0)
    return np.clip(img - bg, 0, None).astype(img.dtype, copy=False)

