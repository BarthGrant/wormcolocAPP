"""Trainable puncta classifier: the Trainable Weka Segmentation / ilastik method.

The user paints a few strokes on GFP structures ("puncta") and on everything else in
the region ("background").  Every pixel is described by a stack of filtered versions
of the GFP image at several scales (smoothed intensity, edges, texture: scikit-image's
``multiscale_basic_features``), and a random-forest classifier (scikit-learn) learns
from the painted pixels.  It then gives every pixel in the region a probability of
being a punctum; pixels at or above a cutoff are the puncta, and touching puncta are
split exactly as in the threshold analysis.

The same classifier, with the same intensity scale, is applied to every image, so a
trained classifier treats wild-type and mutant images identically.  It is saved with
the results (classifier.joblib) and can be loaded to analyse further images the same
way.  Only load classifier files you or a colleague made: like any Python "pickle"
file, a classifier file can run code when it is opened.

The file also keeps the painted training pixels as plain arrays.  A trained random
forest can only be read back by the scikit-learn version that wrote it, so if the
saved forest cannot be loaded (for example a classifier made on a Mac opened in a
Windows build with a different scikit-learn), it is retrained from those pixels with
the same settings and seed, and ``retrained_on_load`` is set so that the run records it.
"""

from __future__ import annotations

import datetime as _dt

import numpy as np
from scipy import ndimage as ndi

from . import __version__
from .core import remove_small, roi_robust_stats

FORMAT = "intestinal_gfp_puncta_classifier"
SIGMA_MIN, SIGMA_MAX = 0.5, 8.0
MAX_SAMPLES_PER_CLASS = 60000      # painted pixels kept per class (random subsample)
PUNCTA, BACKGROUND = 2, 1          # label values in a painted-stroke image


def _features(img: np.ndarray, scale: float, sigma_min=SIGMA_MIN, sigma_max=SIGMA_MAX):
    from skimage.feature import multiscale_basic_features
    x = np.asarray(img, np.float32) / np.float32(scale if scale > 0 else 1.0)
    f = multiscale_basic_features(x, intensity=True, edges=True, texture=True,
                                  sigma_min=sigma_min, sigma_max=sigma_max)
    return f.astype(np.float32, copy=False)


def _bbox(mask: np.ndarray, margin: int):
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    h, w = mask.shape
    return (max(ys.min() - margin, 0), min(ys.max() + margin + 1, h),
            max(xs.min() - margin, 0), min(xs.max() + margin + 1, w))


class PunctaClassifier:
    """A random forest over multiscale pixel features, with its training data."""

    def __init__(self, scale: float, cutoff: float = 0.5):
        self.scale = float(scale)            # GFP intensity scale, fixed at first training
        self.cutoff = float(cutoff)          # probability at or above which a pixel counts
        self.sigma_min, self.sigma_max = SIGMA_MIN, SIGMA_MAX
        self.clf = None
        self._X = {PUNCTA: [], BACKGROUND: []}
        self._G = {PUNCTA: [], BACKGROUND: []}       # stroke group of each sample
        self._next_group = 0
        self.validation = None                       # result of validate(), if run
        self.trained_on: list = []           # image names that contributed strokes
        self.revision = 0                    # +1 each time it is (re)trained
        self.retrained_on_load = ""          # why the saved forest had to be retrained
        self.created = _dt.datetime.now().isoformat(timespec="seconds")
        self.app_version = __version__

    # ---------------- training ---------------- #
    @staticmethod
    def scale_for(gfp_seg: np.ndarray, roi: np.ndarray) -> float:
        """Intensity scale from the first training image: the 99.5th percentile of GFP
        in its region.  Fixed afterwards, so raw brightness keeps its meaning."""
        v = gfp_seg[roi] if roi is not None and roi.any() else gfp_seg.ravel()
        s = float(np.percentile(v, 99.5)) if v.size else 1.0
        return s if s > 0 else 1.0

    def add_strokes(self, gfp_seg: np.ndarray, strokes: np.ndarray, name: str = ""):
        """Add painted pixels (strokes: 0 none, 1 background, 2 puncta) as training data."""
        painted = strokes > 0
        if not painted.any():
            return 0
        bb = _bbox(painted, int(4 * self.sigma_max))
        y0, y1, x0, x1 = bb
        f = _features(gfp_seg[y0:y1, x0:x1], self.scale, self.sigma_min, self.sigma_max)
        lab = strokes[y0:y1, x0:x1]
        n = 0
        for c in (PUNCTA, BACKGROUND):
            sel = lab == c
            if sel.any():
                self._X[c].append(f[sel])
                # each connected stroke is one group, so a check can hold strokes out whole
                comp, nc = ndi.label(sel, structure=np.ones((3, 3)))
                self._G[c].append(comp[sel].astype(np.int64) - 1 + self._next_group)
                self._next_group += nc
                n += int(sel.sum())
        if name and name not in self.trained_on:
            self.trained_on.append(name)
        return n

    def n_samples(self):
        return {c: int(sum(len(a) for a in self._X[c])) for c in (PUNCTA, BACKGROUND)}

    def can_train(self):
        n = self.n_samples()
        return n[PUNCTA] >= 5 and n[BACKGROUND] >= 5

    def validate(self, n_folds: int = 5, cutoff: "float | None" = None) -> dict:
        """How well the classifier agrees with painted pixels it was not trained on.

        Strokes are held out whole (pixels inside one stroke are near-copies of each
        other, so leaving out single pixels would flatter it): the strokes are split
        into up to ``n_folds`` groups, a forest is trained on the others, and the held-
        out strokes' pixels are predicted at the cutoff.  Returns the percentage of
        held-out puncta pixels called puncta, of background pixels called background,
        and their mean (balanced agreement)."""
        from sklearn.ensemble import RandomForestClassifier
        cut = self.cutoff if cutoff is None else float(cutoff)
        X, y, g = [], [], []
        for c in (PUNCTA, BACKGROUND):
            for xs, gs in zip(self._X[c], self._G.get(c, [])):
                X.append(xs); y.append(np.full(len(xs), c, np.uint8)); g.append(gs)
        if not X:
            raise ValueError("no painted pixels")
        X, y, g = np.concatenate(X), np.concatenate(y), np.concatenate(g)
        groups = np.unique(g)
        n_p = len(np.unique(g[y == PUNCTA])); n_b = len(np.unique(g[y == BACKGROUND]))
        if n_p < 2 or n_b < 2:
            raise ValueError("paint at least two separate puncta strokes and two separate "
                             "background strokes to check the classifier")
        rng = np.random.default_rng(0)
        order = rng.permutation(groups)
        k = int(min(n_folds, max(2, min(n_p, n_b))))
        fold_of = {gr: i % k for i, gr in enumerate(order)}
        fold = np.array([fold_of[v] for v in g])
        hit_p = tot_p = hit_b = tot_b = 0
        for f in range(k):
            test = fold == f
            train = ~test
            if not test.any() or len(np.unique(y[train])) < 2:
                continue
            Xt, yt = X[train], y[train]
            if len(Xt) > 2 * MAX_SAMPLES_PER_CLASS:
                pick = rng.choice(len(Xt), 2 * MAX_SAMPLES_PER_CLASS, replace=False)
                Xt, yt = Xt[pick], yt[pick]
            clf = RandomForestClassifier(n_estimators=60, max_depth=16, min_samples_leaf=2,
                                         class_weight="balanced", n_jobs=-1, random_state=0)
            clf.fit(Xt, yt)
            col = list(clf.classes_).index(PUNCTA)
            pp = clf.predict_proba(X[test])[:, col] >= cut
            yy = y[test]
            hit_p += int((pp & (yy == PUNCTA)).sum()); tot_p += int((yy == PUNCTA).sum())
            hit_b += int((~pp & (yy == BACKGROUND)).sum()); tot_b += int((yy == BACKGROUND).sum())
        sens = 100.0 * hit_p / tot_p if tot_p else float("nan")
        spec = 100.0 * hit_b / tot_b if tot_b else float("nan")
        self.validation = {"puncta_agreement_pct": sens, "background_agreement_pct": spec,
                           "balanced_pct": (sens + spec) / 2, "folds": k,
                           "puncta_strokes": n_p, "background_strokes": n_b,
                           "cutoff": cut, "revision": self.revision}
        return self.validation

    def train(self):
        from sklearn.ensemble import RandomForestClassifier
        if not self.can_train():
            raise ValueError("paint some puncta and some background first")
        rng = np.random.default_rng(0)
        Xs, ys = [], []
        for c in (PUNCTA, BACKGROUND):
            X = np.concatenate(self._X[c])
            if len(X) > MAX_SAMPLES_PER_CLASS:
                X = X[rng.choice(len(X), MAX_SAMPLES_PER_CLASS, replace=False)]
            Xs.append(X)
            ys.append(np.full(len(X), c, np.uint8))
        clf = RandomForestClassifier(n_estimators=100, max_depth=16, min_samples_leaf=2,
                                     class_weight="balanced", n_jobs=-1, random_state=0)
        clf.fit(np.concatenate(Xs), np.concatenate(ys))
        self.clf = clf
        self.revision += 1
        return self

    @property
    def trained(self):
        return self.clf is not None

    # ---------------- prediction ---------------- #
    def probability(self, gfp_seg: np.ndarray, roi: np.ndarray) -> np.ndarray:
        """Probability that each pixel of the region is a punctum (0 outside it)."""
        if not self.trained:
            raise ValueError("the classifier has not been trained")
        prob = np.zeros(gfp_seg.shape, np.float32)
        if roi is None or not roi.any():
            return prob
        y0, y1, x0, x1 = _bbox(roi, int(4 * self.sigma_max))
        f = _features(gfp_seg[y0:y1, x0:x1], self.scale, self.sigma_min, self.sigma_max)
        r = roi[y0:y1, x0:x1]
        col = list(self.clf.classes_).index(PUNCTA)
        p = np.zeros(r.shape, np.float32)
        p[r] = self.clf.predict_proba(f[r])[:, col]
        prob[y0:y1, x0:x1] = p
        return prob

    def segment(self, gfp_seg, roi, pixel_size_nm, cutoff=None, min_area_um2=0.078,
                smooth_px=1.0, prob=None):
        """Label the puncta: probability >= cutoff inside the region, small objects
        removed, touching puncta split by watershed on the smoothed GFP (as in the
        threshold analysis).  A connected patch with no GFP peak stays one object."""
        from skimage.morphology import h_maxima
        from skimage.segmentation import watershed
        cut = self.cutoff if cutoff is None else float(cutoff)
        if prob is None:
            prob = self.probability(gfp_seg, roi)
        fg = (prob >= cut) & roi
        px_um = pixel_size_nm / 1000.0
        min_px = max(int(min_area_um2 / (px_um ** 2)), 1)
        fg = remove_small(fg, min_px)
        if not fg.any():
            return np.zeros(fg.shape, np.int32)
        sm = ndi.gaussian_filter(gfp_seg, smooth_px) if smooth_px else gfp_seg
        _, sig = roi_robust_stats(gfp_seg, roi)
        seeds = h_maxima(np.where(fg, sm, 0), max(sig, 1e-6))
        markers, nm = ndi.label(seeds)
        lbl = watershed(-sm, markers, mask=fg)
        comp, nc = ndi.label(fg)                      # patches the watershed missed
        unl = fg & (lbl == 0)
        if unl.any():
            ids = np.unique(comp[unl])
            missing = [i for i in ids if not (lbl[comp == i] > 0).any()]
            nxt = lbl.max() + 1
            for i in missing:
                lbl[comp == i] = nxt
                nxt += 1
        counts = np.bincount(lbl.ravel())
        small = np.flatnonzero(counts < min_px)
        small = small[small > 0]
        if small.size:
            lbl[np.isin(lbl, small)] = 0
        uniq = np.unique(lbl)
        remap = np.zeros(lbl.max() + 1, np.int32)
        remap[uniq[uniq > 0]] = np.arange(1, (uniq > 0).sum() + 1)
        return remap[lbl].astype(np.int32)

    # ---------------- saving ---------------- #
    def summary(self) -> str:
        n = self.n_samples()
        s = (f"random forest, 100 trees, multiscale features (sigma {self.sigma_min}-"
             f"{self.sigma_max} px); version {self.revision}, trained on {n[PUNCTA]} puncta "
             f"and {n[BACKGROUND]} background pixels from {len(self.trained_on)} image(s); "
             f"intensity scale {self.scale:.4g}; cutoff {self.cutoff:.2f}")
        if self.retrained_on_load:
            s += f"; RETRAINED when loaded ({self.retrained_on_load})"
        v = self.validation
        if v and v.get("revision") == self.revision:
            s += (f"; check on held-out strokes (cutoff {v['cutoff']:.2f}): puncta "
                  f"{v['puncta_agreement_pct']:.0f}%, background "
                  f"{v['background_agreement_pct']:.0f}%")
        return s

    def save(self, path: str):
        import joblib
        import pickle
        import sklearn
        X = {str(c): (np.concatenate(self._X[c]) if self._X[c] else
                      np.zeros((0, 0), np.float32)) for c in (PUNCTA, BACKGROUND)}
        G = {str(c): (np.concatenate(self._G[c]) if self._G.get(c) else
                      np.zeros(0, np.int64)) for c in (PUNCTA, BACKGROUND)}
        joblib.dump({"format": FORMAT, "version": 2, "app_version": self.app_version,
                     "created": self.created, "scale": self.scale, "cutoff": self.cutoff,
                     "sigma_min": self.sigma_min, "sigma_max": self.sigma_max,
                     "sklearn_version": sklearn.__version__,
                     # the forest is pickled separately so the rest always loads
                     "clf_pickle": pickle.dumps(self.clf, protocol=4) if self.clf else b"",
                     "X": X, "G": G, "trained_on": self.trained_on,
                     "revision": self.revision, "validation": self.validation},
                    path, compress=3)
        return path

    @classmethod
    def load(cls, path: str) -> "PunctaClassifier":
        import joblib
        d = joblib.load(path)
        if not isinstance(d, dict) or d.get("format") != FORMAT:
            raise ValueError(f"{path} is not an IntestinalGFP puncta classifier")
        c = cls(d["scale"], d.get("cutoff", 0.5))
        c.sigma_min, c.sigma_max = d.get("sigma_min", SIGMA_MIN), d.get("sigma_max", SIGMA_MAX)
        X = d.get("X", {})
        c._X = {}
        for cl in (PUNCTA, BACKGROUND):
            a = X.get(str(cl), X.get(cl))
            if isinstance(a, list):
                c._X[cl] = list(a)
            else:
                c._X[cl] = [a] if a is not None and getattr(a, "size", 0) else []
        G = d.get("G", {})
        c._G = {}
        for cl in (PUNCTA, BACKGROUND):
            a = G.get(str(cl))
            n = sum(len(x) for x in c._X[cl])
            c._G[cl] = [a] if a is not None and len(a) == n and n else (
                [np.arange(n) // 50] if n else [])     # older files: blocks of 50 pixels
        c._next_group = int(max([int(x.max()) + 1 for v in c._G.values() for x in v
                                 if len(x)] or [0]))
        c.validation = d.get("validation")
        c.trained_on = list(d.get("trained_on", []))
        c.created = d.get("created", "")
        c.app_version = d.get("app_version", "")
        c.revision = int(d.get("revision", 1))
        try:
            import pickle
            c.clf = pickle.loads(d["clf_pickle"]) if d.get("clf_pickle") else d.get("clf")
            if c.clf is None:
                raise ValueError("no forest saved")
            c.clf.predict_proba(np.zeros((1, c.clf.n_features_in_), np.float32))
        except Exception as exc:
            import sklearn
            rev = c.revision
            c.train()                                  # same pixels, settings and seed
            c.revision = rev
            c.retrained_on_load = (f"saved with scikit-learn {d.get('sklearn_version', '?')}, "
                                   f"this app has {sklearn.__version__}: "
                                   f"{type(exc).__name__}")
        return c
