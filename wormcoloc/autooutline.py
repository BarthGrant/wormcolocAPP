"""Automatic outline of one cell body (e.g. an ALM touch neuron), as a starting point that
the user checks and corrects in the review window.

The image is flattened (a broad Gaussian removes uneven background), structures thinner
than ``width_um`` (neurites, single puncta) are removed with a grey-scale opening, and the
region connected to a seed is kept above a local threshold (triangle method in a window
around the seed).  The seed is the brightest remaining point, or the brightest point near
a place the user clicked.

On 9 ALM FIRE-pHLy images (Grant lab, Dec 2026) it agreed with hand-drawn outlines with a
median Dice score of 0.87 (0.74-0.91); the hand outlines tended to include a little more of
the proximal neurite.  It has not been tested on intestine or other tissues.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def _disk(r: int) -> np.ndarray:
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y) <= r * r


def prepare(img: np.ndarray, pixel_um: float, width_um: float = 1.6, bg_um: float = 8.0):
    """(flattened image, image with thin structures removed)."""
    img = np.asarray(img, np.float32)
    flat = img - ndi.gaussian_filter(img, bg_um / pixel_um)
    flat = ndi.gaussian_filter(flat, max(0.15 / pixel_um, 0.5))
    r = max(1, int(round(width_um / 2 / pixel_um)))
    body = ndi.grey_opening(flat, footprint=_disk(r))
    body = ndi.gaussian_filter(body, 0.4 / pixel_um)
    return flat, body


def auto_outline(img: np.ndarray, pixel_um: float, near=None, near_um: float = 6.0,
                 width_um: float = 1.6, window_um: float = 12.0, grow_um: float = 0.3):
    """Boolean mask of the cell body, and the seed (row, col).

    ``near``: (row, col) to look near (e.g. where the user clicked); otherwise the
    brightest cell body in the image is taken.
    """
    from skimage.filters import threshold_triangle
    flat, body = prepare(img, pixel_um, width_um)
    if near is not None:
        r = max(2, int(near_um / pixel_um))
        y0, x0 = int(round(near[0])), int(round(near[1]))
        ys = slice(max(0, y0 - r), min(body.shape[0], y0 + r + 1))
        xs = slice(max(0, x0 - r), min(body.shape[1], x0 + r + 1))
        sub = body[ys, xs]
        k = np.unravel_index(int(np.argmax(sub)), sub.shape)
        seed = (ys.start + k[0], xs.start + k[1])
    else:
        seed = np.unravel_index(int(np.argmax(body)), body.shape)
    h = max(4, int(window_um / pixel_um))
    win = body[max(0, seed[0] - h):seed[0] + h, max(0, seed[1] - h):seed[1] + h]
    noise = float(np.median(np.abs(flat - np.median(flat))) * 1.4826)
    try:
        thr = float(threshold_triangle(win))
    except Exception:
        thr = float(np.percentile(win, 90))
    thr = max(thr, 3 * noise)
    if body[seed] <= thr:
        return np.zeros(body.shape, bool), seed
    lab, _ = ndi.label(body > thr)
    m = ndi.binary_fill_holes(lab == lab[seed])
    if grow_um > 0:
        m = ndi.binary_dilation(m, _disk(max(1, int(round(grow_um / pixel_um)))))
    return m, seed
