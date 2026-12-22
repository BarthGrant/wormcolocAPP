"""Colocalization measures between two channels inside an outline.

Intensity-based measures follow Fiji's Coloc 2 (sc.fiji.coloc), so the numbers can be
compared with the lab's Coloc 2 macros:

* Pearson's r over every pixel (voxel) in the outline, and over the pixels "above"
  the Costes thresholds - as in Coloc 2, a pixel is above when ch1 > T1 *or* ch2 > T2.
* Spearman's rank correlation over every pixel in the outline.
* Costes' automatic thresholds (Costes et al. 2004, Coloc 2's "Costes" regression): an
  orthogonal regression line ch2 = m * ch1 + b is fitted, and a threshold walks down
  it (on the channel the line leans towards) until Pearson's r of the pixels below
  the thresholds (ch1 < T1 or ch2 < T2) is no longer positive.
* Manders' tM1 = sum of ch1 where ch2 >= T2, over the sum of ch1 in the outline; tM2
  likewise (Coloc 2's "tM1 (above autothreshold of Ch2)").
* Costes' significance test: blocks of channel 1 the size of the PSF are shuffled
  inside the outline's bounding box and smoothed, and Pearson's r with channel 2 is
  recomputed; Coloc 2's "Costes P-value" is the normal-distribution probability of the
  observed r against the shuffled ones (>= 0.95: colocalization not explained by
  chance).  The share of shuffles reaching the observed r is also given.

Segmentation-based measures use the puncta found in each channel (thresholds set in
the review window, or a trained classifier):

* M1 (segmented) = sum of ch1 inside channel-2 puncta / sum of ch1 in the outline, and
  M2 the reverse - Manders' coefficients with the hand-set segmentation in place of
  the Costes thresholds, as a cross-check.
* Object-based: the share of channel-1 puncta that overlap a channel-2 punctum (by at
  least ``min_overlap`` of their pixels, or any pixel), and the reverse.

Everything works on 2-D images or 3-D stacks alike.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage as ndi


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    n = a.size
    if n < 3:
        return float("nan")
    sa, sb = a.sum(), b.sum()
    num = (a * b).sum() - sa * sb / n
    da = (a * a).sum() - sa * sa / n
    db = (b * b).sum() - sb * sb / n
    if da <= 0 or db <= 0:
        return float("nan")
    return float(num / math.sqrt(da * db))


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import rankdata
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    if a.size < 3:
        return float("nan")
    return pearson(rankdata(a), rankdata(b))


def regression(a: np.ndarray, b: np.ndarray) -> "tuple[float, float]":
    """Orthogonal (total least squares) regression b = m * a + c, as in Coloc 2."""
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    va, vb = a.var(ddof=1), b.var(ddof=1)
    cov = 0.5 * ((a + b).var(ddof=1) - (va + vb))
    if cov == 0:
        return float("nan"), float("nan")
    m = (vb - va + math.sqrt((vb - va) ** 2 + 4 * cov * cov)) / (2 * cov)
    return float(m), float(b.mean() - m * a.mean())


class _Moments:
    """Sums of x, y, x², y², xy and counts on a 2-D grid of (x, y) bins, so the
    Pearson's r of every 'below threshold' region can be read in constant time.
    Bin sums are exact; only where a threshold falls inside a bin is approximated
    (to 1/nbins of the range)."""

    def __init__(self, a, b, nbins=1024):
        a = np.asarray(a, np.float64).ravel()
        b = np.asarray(b, np.float64).ravel()
        self.alo, self.ahi = float(a.min()), float(a.max())
        self.blo, self.bhi = float(b.min()), float(b.max())
        self.nb = nbins
        ia = self._bin(a, self.alo, self.ahi)
        ib = self._bin(b, self.blo, self.bhi)
        idx = ia * nbins + ib
        grids = []
        for w in (None, a, b, a * a, b * b, a * b):
            g = np.bincount(idx, weights=w, minlength=nbins * nbins).reshape(nbins, nbins)
            # suffix sums: S[i, j] = sum over bins >= i (in a) and >= j (in b)
            g = g[::-1, ::-1].cumsum(0).cumsum(1)[::-1, ::-1]
            g = np.pad(g, ((0, 1), (0, 1)))
            grids.append(g)
        self.g = grids
        self.total = [g[0, 0] for g in grids]

    def _bin(self, v, lo, hi):
        if hi <= lo:
            return np.zeros(v.shape, np.int64)
        return np.clip(((v - lo) / (hi - lo) * self.nb).astype(np.int64), 0, self.nb - 1)

    def _edge(self, t, lo, hi):
        """First bin whose values are all >= t (bins are [lo + k*w, lo + (k+1)*w))."""
        if hi <= lo:
            return 0 if t <= lo else self.nb
        k = math.ceil((t - lo) / (hi - lo) * self.nb)
        return int(min(max(k, 0), self.nb))

    def r_below(self, t1, t2) -> "tuple[float, int]":
        """Pearson's r of the pixels with a < t1 or b < t2 (Coloc 2's 'below')."""
        i = self._edge(t1, self.alo, self.ahi)
        j = self._edge(t2, self.blo, self.bhi)
        n, sx, sy, sxx, syy, sxy = (tot - g[i, j] for tot, g in zip(self.total, self.g))
        if n < 3:
            return float("nan"), int(n)
        num = sxy - sx * sy / n
        dx = sxx - sx * sx / n
        dy = syy - sy * sy / n
        if dx <= 0 or dy <= 0:
            return float("nan"), int(n)
        return float(num / math.sqrt(dx * dy)), int(n)


def costes_thresholds(a, b, nbins: int = 1024) -> dict:
    """Costes' automatic thresholds for channels ``a`` and ``b`` (pixel values inside
    the outline).  Returns {'t1', 't2', 'slope', 'intercept', 'r_below', 'ok', 'note'}.

    Costes' criterion (Costes et al. 2004): the working threshold walks down the
    regression line from the top of the channel the line leans towards (Coloc 2's
    choice of channel and line) until Pearson's r of the pixels below the thresholds
    (ch1 < T1 or ch2 < T2) falls to zero (below 0.0001, as Coloc 2).  The walk is over
    ``nbins`` steps, then refined in the last one.  Coloc 2's 'Costes' stepper also
    stops the first time r rises from one step to the next; on deconvolved data r
    often rises near the top (the brightest voxels lie off the line), which stops it
    with r still near the overall r and thresholds near the maximum, so rises are
    ignored here - the result is the one Coloc 2's 'Bisection' option finds when r
    falls steadily.  If r never reaches zero, the step with the lowest r is used and
    ``note`` says so.
    """
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    out = dict(t1=float("nan"), t2=float("nan"), slope=float("nan"), intercept=float("nan"),
               r_below=float("nan"), ok=False, note="")
    if a.size < 10 or np.ptp(a) == 0 or np.ptp(b) == 0:
        out["note"] = "too few pixels or a flat channel"
        return out
    m, c = regression(a, b)
    out.update(slope=m, intercept=c)
    if not np.isfinite(m) or m <= 0:
        out["note"] = ("the two channels are not positively correlated, so Costes' "
                       "thresholds are undefined")
        return out
    mom = _Moments(a, b, nbins)
    on_a = -1 < m < 1
    if on_a:
        to = lambda t: (t, m * t + c)
        hi, lo = float(a.max()), float(a.min())
    else:
        to = lambda t: ((t - c) / m, t)
        hi, lo = float(b.max()), float(b.min())

    def scan(start, stop, steps):
        ts = np.linspace(start, stop, steps)
        rs = np.array([mom.r_below(*to(t))[0] for t in ts])
        bad = ~np.isfinite(rs) | (rs < 1e-4)
        return ts, rs, (int(np.argmax(bad)) if bad.any() else -1)

    ts, rs, i = scan(hi, lo, nbins)
    never = i < 0
    if never:                                     # r never reached zero: lowest r
        fin = np.where(np.isfinite(rs), rs, np.inf)
        i = int(np.argmin(fin))
        t_hit, r_hit = ts[i], rs[i]
    elif i == 0:
        t_hit, r_hit = ts[0], rs[0]
    else:                                         # refine between the last step above
        ts2, rs2, j = scan(ts[i - 1], ts[i], 64)  # zero and the first at/below it
        j = j if j >= 0 else len(ts2) - 1
        t_hit, r_hit = ts2[j], rs2[j]
    t1, t2 = to(t_hit)
    if np.all(a == np.round(a)) and np.all(b == np.round(b)):
        t1, t2 = float(round(t1)), float(round(t2))     # integer images: as Coloc 2
        r_hit, _ = mom.r_below(t1, t2)
    out.update(t1=float(t1), t2=float(t2), r_below=float(r_hit) if np.isfinite(r_hit) else float("nan"))
    if never:
        out["note"] = (f"Pearson's r below the thresholds never fell to zero (lowest "
                       f"{r_hit:.2f}); thresholds where it was lowest")
    if t1 <= 0 or t2 <= 0:
        out["note"] = ("Costes' method found no positive threshold for "
                       + ("channel 1" if t1 <= 0 else "channel 2")
                       + "; thresholded results are not meaningful")
    else:
        out["ok"] = True
    return out


def manders_above(a, b, t1, t2) -> "tuple[float, float]":
    """Coloc 2's tM1, tM2: share of ch1 intensity where ch2 >= t2 (and > 0), and of ch2
    where ch1 >= t1 (and > 0), over each channel's total in the outline."""
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    sa, sb = a.sum(), b.sum()
    m1 = float(a[(b > 0) & (b >= t2)].sum() / sa) if sa > 0 else float("nan")
    m2 = float(b[(a > 0) & (a >= t1)].sum() / sb) if sb > 0 else float("nan")
    return m1, m2


def pearson_above(a, b, t1, t2) -> float:
    """Pearson's r over the pixels with ch1 > t1 or ch2 > t2 (Coloc 2's 'above')."""
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    sel = (a > t1) | (b > t2)
    return pearson(a[sel], b[sel])


def manders_masks(a, b, mask_a, mask_b) -> "tuple[float, float]":
    """M1 = sum of ch1 inside channel-2 puncta / sum of ch1; M2 the reverse.  All
    arrays are the pixels inside the outline."""
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    ma = np.asarray(mask_a, bool).ravel()
    mb = np.asarray(mask_b, bool).ravel()
    sa, sb = a.sum(), b.sum()
    return (float(a[mb].sum() / sa) if sa > 0 else float("nan"),
            float(b[ma].sum() / sb) if sb > 0 else float("nan"))


def costes_significance(img1: np.ndarray, img2: np.ndarray, mask: np.ndarray,
                        block: "tuple[int, ...]", n: int = 100, seed: int = 0) -> dict:
    """Costes' randomization test, as in Coloc 2: channel 1 inside the mask's bounding
    box is cut into blocks of ``block`` pixels (per axis), the blocks are shuffled,
    the shuffled image is smoothed with a Gaussian of sigma = block, and Pearson's r
    with channel 2 inside the mask is recomputed ``n`` times."""
    out = dict(p_coloc2=float("nan"), p_random=float("nan"), shuffled_mean=float("nan"),
               shuffled_sd=float("nan"), n=0)
    mask = np.asarray(mask, bool)
    if n <= 0 or mask.sum() < 10:
        return out
    idx = np.nonzero(mask)
    sl = tuple(slice(int(i.min()), int(i.max()) + 1) for i in idx)
    a = np.asarray(img1[sl], np.float32)
    b = np.asarray(img2[sl], np.float64)
    mk = mask[sl]
    block = tuple(max(int(round(k)), 1) for k in block)[-a.ndim:]
    if len(block) < a.ndim:
        block = (1,) * (a.ndim - len(block)) + block
    obs = pearson(a[mk], b[mk])
    # pad to whole blocks, cut into blocks
    shp = tuple(int(math.ceil(s / k) * k) for s, k in zip(a.shape, block))
    pad = np.zeros(shp, np.float32)
    pad[tuple(slice(0, s) for s in a.shape)] = a
    nb = tuple(s // k for s, k in zip(shp, block))
    if a.ndim == 2:
        blocks = pad.reshape(nb[0], block[0], nb[1], block[1]).transpose(0, 2, 1, 3).reshape(-1, block[0], block[1])
    else:
        blocks = (pad.reshape(nb[0], block[0], nb[1], block[1], nb[2], block[2])
                  .transpose(0, 2, 4, 1, 3, 5).reshape(-1, block[0], block[1], block[2]))
    rng = np.random.default_rng(seed)
    bm = b[mk]
    rs = []
    for _ in range(int(n)):
        perm = rng.permutation(blocks.shape[0])
        sh = blocks[perm]
        if a.ndim == 2:
            full = sh.reshape(nb[0], nb[1], block[0], block[1]).transpose(0, 2, 1, 3).reshape(shp)
        else:
            full = (sh.reshape(nb[0], nb[1], nb[2], block[0], block[1], block[2])
                    .transpose(0, 3, 1, 4, 2, 5).reshape(shp))
        full = full[tuple(slice(0, s) for s in a.shape)]
        full = ndi.gaussian_filter(full, sigma=[float(k) for k in block])
        r = pearson(full[mk], bm)
        if np.isfinite(r):
            rs.append(r)
    if len(rs) < 2:
        return out
    rs = np.asarray(rs)
    mu, sd = float(rs.mean()), float(rs.std(ddof=1))
    from scipy.stats import norm
    p = float(norm.cdf(obs, mu, sd)) if sd > 0 else (1.0 if obs > mu else 0.0)
    out.update(p_coloc2=min(max(p, 0.0), 1.0),
               p_random=float((np.sum(rs >= obs - 1e-5) + 1) / (rs.size + 1)),
               shuffled_mean=mu, shuffled_sd=sd, n=int(rs.size))
    return out


def object_overlap(lbl_a: np.ndarray, mask_b: np.ndarray, min_overlap: float = 0.0) -> dict:
    """For each labelled object in ``lbl_a``: how many of its pixels lie in
    ``mask_b``.  An object counts as overlapping when that is at least ``min_overlap``
    of its size (or at least one pixel when min_overlap is 0)."""
    lbl_a = np.asarray(lbl_a)
    n = int(lbl_a.max())
    if n == 0:
        return dict(n=0, n_overlapping=0, fraction=float("nan"),
                    sizes=np.zeros(0, int), overlap_px=np.zeros(0, int))
    sizes = np.bincount(lbl_a.ravel(), minlength=n + 1)[1:]
    inside = np.bincount(lbl_a[np.asarray(mask_b, bool)].ravel(), minlength=n + 1)[1:]
    need = np.maximum(np.ceil(min_overlap * sizes), 1)
    ov = inside >= need
    return dict(n=n, n_overlapping=int(ov.sum()), fraction=float(ov.mean()),
                sizes=sizes, overlap_px=inside, overlapping=ov)


def measure(img1, img2, region, mask1, mask2, lbl1, lbl2, block, n_random=100,
            min_overlap=0.0, seed=0) -> dict:
    """Every colocalization measure for one image.  ``img1``/``img2``: intensities
    (2-D or 3-D); ``region``: the outline (same shape, granules already removed);
    ``mask1``/``mask2``: each channel's puncta; ``lbl1``/``lbl2``: the puncta labelled
    as objects."""
    region = np.asarray(region, bool)
    a = np.asarray(img1, np.float64)[region]
    b = np.asarray(img2, np.float64)[region]
    res = {"coloc_pixels": int(region.sum())}
    res["pearson_r"] = pearson(a, b)
    res["spearman_r"] = spearman(a, b)
    ct = costes_thresholds(a, b)
    res.update(costes_t1=ct["t1"], costes_t2=ct["t2"], costes_slope=ct["slope"],
               costes_intercept=ct["intercept"], costes_r_below=ct["r_below"],
               costes_ok=bool(ct["ok"]), costes_note=ct["note"])
    if ct["ok"]:
        res["tM1"], res["tM2"] = manders_above(a, b, ct["t1"], ct["t2"])
        res["pearson_r_above_thr"] = pearson_above(a, b, ct["t1"], ct["t2"])
    else:
        res["tM1"] = res["tM2"] = res["pearson_r_above_thr"] = float("nan")
    m1 = np.asarray(mask1, bool)[region]
    m2 = np.asarray(mask2, bool)[region]
    res["M1_segmented"], res["M2_segmented"] = manders_masks(a, b, m1, m2)
    sig = costes_significance(img1, img2, region, block, n=n_random, seed=seed)
    res.update(costes_P=sig["p_coloc2"], costes_p_random=sig["p_random"],
               costes_shuffled_r_mean=sig["shuffled_mean"], costes_shuffled_r_sd=sig["shuffled_sd"],
               costes_randomizations=sig["n"])
    o1 = object_overlap(lbl1, mask2, min_overlap)
    o2 = object_overlap(lbl2, mask1, min_overlap)
    res.update(n_puncta_ch1=o1["n"], n_puncta_ch2=o2["n"],
               n_ch1_puncta_overlapping_ch2=o1["n_overlapping"],
               n_ch2_puncta_overlapping_ch1=o2["n_overlapping"],
               frac_ch1_puncta_overlapping_ch2=o1["fraction"],
               frac_ch2_puncta_overlapping_ch1=o2["fraction"])
    return res, (o1, o2)
