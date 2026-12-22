"""Group comparisons for per-animal measurements.

Every test treats one animal (one image) as one observation.  Puncta within an animal
are not independent, so per-object rows are never used as replicates here.

Two groups
    nonparametric  Mann-Whitney U (two-sided); effect size Cliff's delta
    parametric     Welch's t-test (unequal variances); effect size Hedges' g

Three or more groups
    nonparametric  Kruskal-Wallis, then Dunn's test (tie-corrected) with Holm
                   adjustment over the comparisons made
    parametric     one-way ANOVA, then Tukey HSD (all pairs) or Dunnett
                   (each group against the control)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import stats as st


@dataclass
class Pair:
    a: str
    b: str
    test: str
    statistic: float
    p: float
    p_adj: float
    effect_name: str
    effect: float
    fold: float          # mean(b) / mean(a)


@dataclass
class Result:
    family: str                      # "nonparametric" or "parametric"
    comparisons: str                 # "all" or "control"
    omnibus_name: str = ""
    omnibus_stat: float = float("nan")
    omnibus_df: str = ""
    omnibus_p: float = float("nan")
    pairs: list = field(default_factory=list)
    descriptives: list = field(default_factory=list)
    normality: list = field(default_factory=list)   # (name, n, W, p) or (name, n, None, None)
    notes: list = field(default_factory=list)


# --------------------------------------------------------------------------- #
# descriptives and effect sizes
# --------------------------------------------------------------------------- #

def describe(name: str, values) -> dict:
    v = np.asarray(values, float)
    n = int(v.size)
    if n == 0:
        nan = float("nan")
        return dict(condition=name, n=0, mean=nan, sd=nan, sem=nan, median=nan,
                    q1=nan, q3=nan, min=nan, max=nan)
    sd = float(v.std(ddof=1)) if n > 1 else float("nan")
    return dict(condition=name, n=n, mean=float(v.mean()), sd=sd,
                sem=sd / math.sqrt(n) if n > 1 else float("nan"),
                median=float(np.median(v)), q1=float(np.percentile(v, 25)),
                q3=float(np.percentile(v, 75)), min=float(v.min()), max=float(v.max()))


def cliffs_delta(a, b) -> float:
    """P(b > a) - P(b < a): +1 means every b exceeds every a."""
    a = np.asarray(a, float)[:, None]
    b = np.asarray(b, float)[None, :]
    return float(((b > a).sum() - (b < a).sum()) / (a.size * b.size))


def hedges_g(a, b) -> float:
    """Standardised mean difference (b - a) with small-sample correction."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    na, nb = a.size, b.size
    if na < 2 or nb < 2:
        return float("nan")
    sp = math.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    if sp == 0:
        return float("nan")
    d = (b.mean() - a.mean()) / sp
    return float(d * (1 - 3 / (4 * (na + nb) - 9)))


def holm(pvals) -> list:
    """Holm step-down adjusted p-values, in the original order."""
    p = np.asarray(pvals, float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


def stars(p: float) -> str:
    if not (p == p):
        return ""
    return ("****" if p < 1e-4 else "***" if p < 1e-3 else "**" if p < 0.01
            else "*" if p < 0.05 else "ns")


def format_p(p: float) -> str:
    if not (p == p):
        return "n/a"
    if p < 1e-4:
        return f"{p:.1e}"
    if p < 0.1:
        return f"{p:.2g}"
    return f"{p:.2f}"


# --------------------------------------------------------------------------- #
# Dunn's test
# --------------------------------------------------------------------------- #

def dunn(groups, pairs_idx) -> list:
    """Two-sided Dunn z-test p-values (tie-corrected) for the given index pairs."""
    data = np.concatenate([np.asarray(g, float) for g in groups])
    n_tot = data.size
    ranks = st.rankdata(data)
    sizes = [len(g) for g in groups]
    bounds = np.cumsum([0] + sizes)
    mean_rank = [ranks[bounds[i]:bounds[i + 1]].mean() for i in range(len(groups))]
    _, counts = np.unique(data, return_counts=True)
    tie = (counts ** 3 - counts).sum() / (12.0 * (n_tot - 1)) if n_tot > 1 else 0.0
    var0 = n_tot * (n_tot + 1) / 12.0 - tie
    out = []
    for i, j in pairs_idx:
        se = math.sqrt(var0 * (1.0 / sizes[i] + 1.0 / sizes[j]))
        z = (mean_rank[j] - mean_rank[i]) / se if se > 0 else 0.0
        out.append((z, float(2 * st.norm.sf(abs(z)))))
    return out


# --------------------------------------------------------------------------- #
# main entry point
# --------------------------------------------------------------------------- #

def compare(groups, family: str = "nonparametric", comparisons: str = "all") -> Result:
    """Compare groups given as ``[(name, values), ...]``; the first is the control."""
    res = Result(family=family, comparisons=comparisons)
    names = [g[0] for g in groups]
    vals = [np.asarray(g[1], float) for g in groups]
    res.descriptives = [describe(n, v) for n, v in zip(names, vals)]
    for n, v in zip(names, vals):
        if v.size >= 3 and np.ptp(v) > 0:
            w, p = st.shapiro(v)
            res.normality.append((n, int(v.size), float(w), float(p)))
        else:
            res.normality.append((n, int(v.size), None, None))

    usable = [i for i, v in enumerate(vals) if v.size >= 2]
    dropped = [names[i] for i in range(len(vals)) if i not in usable]
    if dropped:
        res.notes.append("not tested (fewer than 2 animals): " + ", ".join(dropped))
    if len(usable) < 2:
        res.notes.append("need at least two conditions with 2 or more animals to test")
        return res
    names = [names[i] for i in usable]
    vals = [vals[i] for i in usable]
    k = len(vals)

    if comparisons == "control":
        idx = [(0, j) for j in range(1, k)]
    else:
        idx = [(i, j) for i in range(k) for j in range(i + 1, k)]

    def fold(i, j):
        mi = vals[i].mean()
        return float(vals[j].mean() / mi) if mi != 0 else float("nan")

    if k == 2:
        a, b = vals
        if family == "parametric":
            t = st.ttest_ind(a, b, equal_var=False)
            res.pairs.append(Pair(names[0], names[1], "Welch's t-test", float(t.statistic),
                                  float(t.pvalue), float(t.pvalue), "Hedges' g",
                                  hedges_g(a, b), fold(0, 1)))
        else:
            u = st.mannwhitneyu(a, b, alternative="two-sided")
            res.pairs.append(Pair(names[0], names[1], "Mann-Whitney U", float(u.statistic),
                                  float(u.pvalue), float(u.pvalue), "Cliff's delta",
                                  cliffs_delta(a, b), fold(0, 1)))
        return res

    if family == "parametric":
        f = st.f_oneway(*vals)
        n_tot = sum(v.size for v in vals)
        res.omnibus_name, res.omnibus_stat = "one-way ANOVA", float(f.statistic)
        res.omnibus_df, res.omnibus_p = f"F({k - 1}, {n_tot - k})", float(f.pvalue)
        if comparisons == "control":
            d = st.dunnett(*vals[1:], control=vals[0])
            for m, (i, j) in enumerate(idx):
                res.pairs.append(Pair(names[i], names[j], "Dunnett", float(d.statistic[m]),
                                      float("nan"), float(d.pvalue[m]), "Hedges' g",
                                      hedges_g(vals[i], vals[j]), fold(i, j)))
        else:
            tk = st.tukey_hsd(*vals)
            for i, j in idx:
                res.pairs.append(Pair(names[i], names[j], "Tukey HSD",
                                      float(tk.statistic[j, i]), float("nan"),
                                      float(tk.pvalue[i, j]), "Hedges' g",
                                      hedges_g(vals[i], vals[j]), fold(i, j)))
    else:
        h = st.kruskal(*vals)
        res.omnibus_name, res.omnibus_stat = "Kruskal-Wallis", float(h.statistic)
        res.omnibus_df, res.omnibus_p = f"H, df = {k - 1}", float(h.pvalue)
        dz = dunn(vals, idx)
        adj = holm([p for _, p in dz])
        for (i, j), (z, p), pa in zip(idx, dz, adj):
            res.pairs.append(Pair(names[i], names[j], "Dunn (Holm)", z, p, pa,
                                  "Cliff's delta", cliffs_delta(vals[i], vals[j]),
                                  fold(i, j)))
    return res


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #

def report_text(res: Result, metric_label: str, excluded_flagged: bool,
                n_excluded: int = 0) -> str:
    L = [f"Measure: {metric_label}",
         "Unit of replication: one animal (image) per data point."]
    if excluded_flagged:
        L.append(f"Flagged images excluded: {n_excluded} (high unmixing residual or "
                 f"acquisition-setting mismatch).")
    L.append("")
    L.append(f"{'condition':<24}{'n':>4}{'mean':>12}{'SD':>11}{'SEM':>11}{'median':>12}"
             f"{'IQR':>22}")
    for d in res.descriptives:
        iqr = f"{d['q1']:.4g} - {d['q3']:.4g}" if d["n"] else ""
        L.append(f"{d['condition'][:23]:<24}{d['n']:>4}{d['mean']:>12.4g}{d['sd']:>11.4g}"
                 f"{d['sem']:>11.4g}{d['median']:>12.4g}{iqr:>22}")
    L.append("")
    if res.omnibus_name:
        L.append(f"{res.omnibus_name}: {res.omnibus_df}, statistic = {res.omnibus_stat:.4g}, "
                 f"p = {format_p(res.omnibus_p)}")
    for p in res.pairs:
        raw = "" if p.p != p.p or p.p == p.p_adj else f"p(raw) = {format_p(p.p)}, "
        L.append(f"{p.b} vs {p.a}: {p.test}, statistic = {p.statistic:.4g}, {raw}"
                 f"p = {format_p(p.p_adj)} {stars(p.p_adj)}; {p.effect_name} = "
                 f"{p.effect:.3g}; fold (mean {p.b} / mean {p.a}) = {p.fold:.3g}")
    if res.normality:
        L.append("")
        L.append("Shapiro-Wilk normality (for choosing a test, not a requirement here):")
        for n, cnt, w, pv in res.normality:
            L.append(f"  {n}: " + (f"W = {w:.3f}, p = {format_p(pv)}" if w is not None
                                   else "not computed (n < 3 or no spread)"))
    for note in res.notes:
        L.append("Note: " + note)
    return "\n".join(L)


def results_rows(res: Result, metric: str) -> list:
    """Flat rows for a CSV export: descriptives, then the omnibus test, then pairs."""
    rows = []
    for d in res.descriptives:
        rows.append(dict(metric=metric, kind="group", **d))
    if res.omnibus_name:
        rows.append(dict(metric=metric, kind="omnibus", test=res.omnibus_name,
                         df=res.omnibus_df, statistic=res.omnibus_stat, p=res.omnibus_p))
    for p in res.pairs:
        rows.append(dict(metric=metric, kind="pair", condition=f"{p.b} vs {p.a}",
                         test=p.test, statistic=p.statistic, p_raw=p.p, p=p.p_adj,
                         significance=stars(p.p_adj), effect_size_name=p.effect_name,
                         effect_size=p.effect, fold_vs_reference=p.fold))
    return rows
