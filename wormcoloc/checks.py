"""Checks that catch a wrong analysis before or while it runs.

* ``channel_colour`` / ``optics_mismatch``: a channel whose name says red analysed with the
  green (GFP) optics, or the other way round, gives a wrong PSF and so a wrong
  deconvolution.  Kept free of numpy so the window can use it at once.
* ``stack_qc``: per-stack quality flags (saturation, dim signal, focus at the edge of the
  stack, drift between the top and bottom of the stack, failed deconvolution), each as
  ``(text, severity)`` with severity 'bad' or 'warn'.
"""

from __future__ import annotations

RED_WORDS = ("red", "rfp", "mcherry", "cherry", "scarlet", "tdtomato", "tomato", "mkate",
             "561", "555", "568", "594", "txred", "texas")
GREEN_WORDS = ("gfp", "green", "488", "470", "fitc", "neongreen", "mng", "venus", "yfp")
BLUE_WORDS = ("cfp", "dapi", "405", "445", "bfp", "turquoise", "blue")


def channel_colour(name: str) -> "str | None":
    """'red', 'green', 'blue' or None, from the words in a channel name."""
    n = (name or "").lower().replace("-", "").replace("_", "").replace(" ", "")
    for colour, words in (("red", RED_WORDS), ("blue", BLUE_WORDS), ("green", GREEN_WORDS)):
        if any(w in n for w in words):
            return colour
    return None


def emission_colour(em_nm: float) -> "str | None":
    try:
        em = float(em_nm)
    except (TypeError, ValueError):
        return None
    if em <= 0:
        return None
    if em < 490:
        return "blue"
    if em < 565:
        return "green"
    return "red"


def optics_mismatch(channel: str, em_nm) -> str:
    """A message when the channel name and the emission wavelength disagree, else ''."""
    c, e = channel_colour(channel), emission_colour(em_nm)
    if c and e and c != e:
        return (f"the '{channel}' channel looks {c}, but the optics are set for {e} "
                f"emission ({float(em_nm):g} nm): the PSF, and so the deconvolution, "
                f"would be wrong")
    return ""


def stack_qc(data, raw, top_value, pixel_um: float, decon=None) -> list:
    """Quality flags for one stack.

    ``data``: the stack as float (z, y, x); ``raw``: as read (for saturation);
    ``top_value``: the camera's top value (None if unknown); ``decon``: the
    deconvolved stack, if any.
    """
    import numpy as np
    from scipy import ndimage as ndi
    flags = []
    data = np.asarray(data, np.float32)
    nz = data.shape[0] if data.ndim == 3 else 1
    if data.ndim == 2:
        data = data[None]

    # saturation
    if top_value:
        sat = int((np.asarray(raw) >= top_value).any(axis=0).sum())
        if sat:
            frac = sat / data[0].size
            flags.append((f"{sat} saturated pixel(s)" + (f" ({frac * 100:.2f}% of the field)"
                                                         if frac >= 0.0001 else ""),
                          "bad" if sat >= 20 else "warn"))

    # signal over noise, from the maximum projection
    proj = data.max(axis=0)
    bg = float(np.median(proj))
    noise = float(np.median(np.abs(data[nz // 2] - np.median(data[nz // 2]))) * 1.4826) or 1.0
    # the brightest point, after a 3x3 median (removes single hot pixels) and slight
    # smoothing; a percentile of the whole field would depend on how much of the
    # field the cell fills
    peak = float(ndi.gaussian_filter(ndi.median_filter(proj, size=3), 1.0).max()) - bg
    snr = peak / noise
    if snr < 4:
        flags.append((f"dim: the brightest signal is only {snr:.1f}× the noise", "bad"))
    elif snr < 8:
        flags.append((f"weak signal ({snr:.0f}× the noise)", "warn"))

    # focus: which slice is sharpest, in the brightest part of the field
    if nz >= 5:
        best = sharpest_slice(data)
        if best in (0, nz - 1):
            flags.append((f"sharpest slice is the {'first' if best == 0 else 'last'} of {nz}: "
                          f"the stack may not cover the whole cell", "warn"))

    # drift: the top and bottom halves of the stack should line up
    if nz >= 6:
        try:
            from skimage.registration import phase_cross_correlation
            a = data[: nz // 2].max(axis=0)
            b = data[nz // 2:].max(axis=0)
            shift = phase_cross_correlation(a, b, upsample_factor=2, normalization=None)[0]
            d_um = float(np.hypot(*shift)) * float(pixel_um or 0)
            if pixel_um and d_um > 1.0:
                flags.append((f"possible drift or movement: top and bottom of the stack are "
                              f"{d_um:.1f} µm apart", "warn"))
        except Exception:
            pass

    if decon is not None:
        d = np.asarray(decon)
        if not np.isfinite(d).all():
            flags.append(("deconvolution failed (values that are not numbers)", "bad"))
        elif float(d.max()) <= 0:
            flags.append(("deconvolution gave an empty image", "bad"))
    return flags


def flags_text(flags: list) -> str:
    return "; ".join(t for t, _ in flags)


def sharpest_slice(data) -> int:
    """Index of the sharpest slice of a z-stack (largest variance of the Laplacian),
    judged in the brightest 1% of the field, where the cell is."""
    import numpy as np
    from scipy import ndimage as ndi
    data = np.asarray(data, np.float32)
    if data.ndim < 3 or data.shape[0] < 2:
        return 0
    sm = ndi.gaussian_filter(data.max(axis=0), 2.0)
    sel = sm >= np.percentile(sm, 99.0)
    sharp = [float(np.var(ndi.laplace(ndi.gaussian_filter(data[z], 1.0))[sel]))
             for z in range(data.shape[0])]
    return int(np.argmax(sharp))
