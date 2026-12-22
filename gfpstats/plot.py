"""Per-animal dot plots with summary bars and significance brackets."""

from __future__ import annotations

import textwrap

import numpy as np
import matplotlib

matplotlib.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,      # editable text in Illustrator
    "svg.fonttype": "none",
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#444", "axes.linewidth": 0.8,
    "xtick.color": "#333", "ytick.color": "#333",
})

from matplotlib.figure import Figure  # noqa: E402

from . import stats as S  # noqa: E402
from .data import label_for  # noqa: E402

# Fixed categorical order (colour-vision-deficiency checked); condition i always gets
# colour i, so a colour means the same genotype in every panel.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300",
           "#8f5bd6", "#5e6670"]

STYLES = {
    "mean_sem": "Mean ± SEM",
    "mean_sd": "Mean ± SD",
    "median_iqr": "Median and IQR",
    "box": "Box plot (median, IQR, 1.5×IQR whiskers)",
}
BRACKETS = {"significant": "Significant only", "all": "All comparisons", "none": "None"}


def colour(i: int) -> str:
    return PALETTE[i % len(PALETTE)]


def _summary(v, style):
    v = np.asarray(v, float)
    if style == "mean_sd":
        m = v.mean()
        s = v.std(ddof=1) if v.size > 1 else 0.0
        return m, m - s, m + s
    if style == "median_iqr":
        return np.median(v), np.percentile(v, 25), np.percentile(v, 75)
    m = v.mean()
    s = v.std(ddof=1) / np.sqrt(v.size) if v.size > 1 else 0.0
    return m, m - s, m + s


def draw(ax, groups, result=None, metric="", style="mean_sem", brackets="significant",
         mark_flagged=True, show_p=True, seed=1, zero_baseline=True, title=True):
    """Draw one panel.

    ``groups`` is ``[(name, values, flags, files)]``; ``result`` is a ``stats.Result``
    for the same groups (or None for no brackets).
    """
    rng = np.random.default_rng(seed)
    names = [g[0] for g in groups]
    top = -np.inf
    low = np.inf
    for i, (name, vals, flags, _files) in enumerate(groups):
        v = np.asarray(vals, float)
        if v.size == 0:
            continue
        c = colour(i)
        f = np.asarray(flags, bool) if mark_flagged else np.zeros(v.size, bool)
        x = i + rng.uniform(-0.14, 0.14, v.size)
        if style == "box":
            ax.boxplot([v], positions=[i], widths=0.5, showfliers=False,
                       medianprops=dict(color="#222", lw=1.4),
                       boxprops=dict(color="#444"), whiskerprops=dict(color="#444"),
                       capprops=dict(color="#444"), zorder=2)
        ax.scatter(x[~f], v[~f], s=24, color=c, alpha=0.88, edgecolor="white",
                   linewidth=0.6, zorder=3)
        if f.any():
            ax.scatter(x[f], v[f], s=24, facecolor="white", edgecolor=c, linewidth=1.2,
                       zorder=3)
        if style != "box":
            m, lo, hi = _summary(v, style)
            ax.hlines(m, i - 0.28, i + 0.28, color="#222", lw=1.6, zorder=4)
            ax.vlines(i, lo, hi, color="#222", lw=1.1, zorder=4)
            ax.hlines([lo, hi], i - 0.08, i + 0.08, color="#222", lw=1.1, zorder=4)
        top = max(top, v.max())
        low = min(low, v.min())

    if not np.isfinite(top):
        ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
        return
    span = top - min(low, 0) if zero_baseline else top - low
    span = span if span > 0 else abs(top) or 1.0
    level = top + 0.06 * span
    step = (0.17 if show_p else 0.10) * span
    if result is not None and brackets != "none":
        shown = [p for p in result.pairs
                 if brackets == "all" or p.p_adj < 0.05]
        # short brackets first so long ones sit above them
        shown.sort(key=lambda p: (abs(names.index(p.a) - names.index(p.b)),
                                  min(names.index(p.a), names.index(p.b))))
        for p in shown:
            i, j = names.index(p.a), names.index(p.b)
            lo_i, hi_i = sorted((i, j))
            ax.plot([lo_i, lo_i, hi_i, hi_i], [level, level + 0.02 * span,
                    level + 0.02 * span, level], color="#333", lw=0.8)
            txt = S.stars(p.p_adj)
            if show_p:
                txt += f"\np = {S.format_p(p.p_adj)}"
            ax.text((lo_i + hi_i) / 2, level + 0.03 * span, txt, ha="center",
                    va="bottom", fontsize=7.5, linespacing=1.0)
            level += step
    bottom = min(0, low) if zero_baseline else low - 0.05 * span
    ax.set_ylim(bottom, level + 0.08 * span)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([textwrap.fill(n, 14) for n in names],
                       rotation=0 if len(groups) <= 4 else 30,
                       ha="center" if len(groups) <= 4 else "right")
    if title:
        ax.set_title(textwrap.fill(label_for(metric), 30), fontsize=9)


def footnote(result, style, n_by_group, excluded_flagged, marked_flagged) -> str:
    parts = ["n = " + ", ".join(f"{n} {name}" for name, n in n_by_group) + " animals."]
    parts.append(f"Summary: {STYLES[style]}.")
    if result is not None:
        tests = sorted({p.test for p in result.pairs})
        t = result.omnibus_name + (" then " if result.omnibus_name and tests else "")
        parts.append(f"Test: {t}{', '.join(tests)} (two-sided).")
    if excluded_flagged:
        parts.append("Flagged images excluded.")
    elif marked_flagged:
        parts.append("Open circles: flagged images (included).")
    return " ".join(parts)


def single_figure(groups, result, metric, style, brackets, mark_flagged, show_p,
                  excluded_flagged=False, width_in=None):
    k = max(len(groups), 2)
    fig = Figure(figsize=(width_in or (1.6 + 1.05 * k), 4.0), dpi=100)
    ax = fig.add_subplot(111)
    draw(ax, groups, result, metric, style, brackets, mark_flagged, show_p)
    ax.set_title("")
    ax.set_ylabel(textwrap.fill(label_for(metric), 34))
    note = footnote(result, style, [(g[0], len(g[1])) for g in groups],
                    excluded_flagged, mark_flagged and any(any(g[2]) for g in groups))
    fig.text(0.01, 0.01, textwrap.fill(note, 70 + 8 * k), fontsize=6.5, color="#555")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    return fig


def summary_figure(dataset, metrics, family, comparisons, style, brackets,
                   mark_flagged, show_p, exclude_flagged, cols=None, width_in=None,
                   row_in=3.3):
    """One panel per measure.  ``cols`` and ``width_in`` fit it to a window (the
    'All measures' view); without them the size suits a saved figure."""
    metrics = [m for m in metrics if m in dataset.metrics()]
    n = len(metrics)
    if cols is None:
        cols = min(n, 3) if n > 4 else n
    cols = max(min(cols, n), 1)
    rows = int(np.ceil(n / cols)) if n else 1
    k = max(len(dataset.conditions()), 2)
    fig = Figure(figsize=(width_in or cols * (1.3 + 0.75 * k), rows * row_in + 0.5), dpi=100)
    last = None
    for idx, m in enumerate(metrics):
        ax = fig.add_subplot(rows, cols, idx + 1)
        groups = dataset.groups(m, exclude_flagged)
        res = S.compare([(g[0], g[1]) for g in groups], family, comparisons)
        draw(ax, groups, res, m, style, brackets, mark_flagged, show_p)
        last = (groups, res)
    if last:
        groups, res = last
        note = footnote(res, style, [(g[0], len(g[1])) for g in groups], exclude_flagged,
                        mark_flagged and bool(dataset.flagged_animals()))
        fig.text(0.01, 0.005, textwrap.fill(note, 40 * cols), fontsize=6.5, color="#555")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig
