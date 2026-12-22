"""One colour per condition, the same everywhere: the stack table, the report, figure
panels and Stats.

Conditions are coloured in the order they first appear (the order of the images in
the run, which is also the order Stats lists them in), from a fixed categorical
palette that was checked for colour-vision deficiency.  The list must stay identical to
``gfpstats.plot.PALETTE`` (the self-test checks this).
"""

from __future__ import annotations

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300",
           "#8f5bd6", "#5e6670"]
NO_CONDITION = "#9aa0a6"


def colour(i: int) -> str:
    return PALETTE[i % len(PALETTE)]


def condition_order(conditions) -> list:
    """Distinct conditions in the order they first appear (blank last)."""
    out = []
    for c in conditions:
        c = (c or "").strip()
        if c not in out:
            out.append(c)
    if "" in out:
        out.remove("")
        out.append("")
    return out


def colour_map(conditions) -> dict:
    """condition -> colour, by first appearance; a blank condition is grey."""
    m, k = {}, 0
    for c in condition_order(conditions):
        if c:
            m[c] = colour(k)
            k += 1
        else:
            m[c] = NO_CONDITION
    return m
