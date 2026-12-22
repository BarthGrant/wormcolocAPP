"""Load ``per_animal.csv`` result tables into one table.

Each row is one animal (one image).  The condition comes from the file's own
``condition`` column; where that is blank it falls back to the name of the folder the
CSV sits in, so two separate runs (e.g. ``wild_type/`` and ``mutant/``) combine
without editing.
"""

from __future__ import annotations

import csv
import math
import os
from dataclasses import dataclass, field

# Friendly names for the columns people usually plot, in menu order.  "channel 1" and
# "channel 2" are replaced by the channel names of the results loaded.
KEY_METRICS = [
    ("pearson_r", "Pearson's r"),
    ("spearman_r", "Spearman's rank correlation"),
    ("tM1", "Manders tM1 (channel 1 over channel 2, Costes thresholds)"),
    ("tM2", "Manders tM2 (channel 2 over channel 1, Costes thresholds)"),
    ("pearson_r_above_thr", "Pearson's r above the Costes thresholds"),
    ("M1_segmented", "Manders M1 with puncta (channel 1 in channel 2 puncta)"),
    ("M2_segmented", "Manders M2 with puncta (channel 2 in channel 1 puncta)"),
    ("frac_ch1_puncta_overlapping_ch2", "Share of channel 1 puncta overlapping channel 2 puncta"),
    ("frac_ch2_puncta_overlapping_ch1", "Share of channel 2 puncta overlapping channel 1 puncta"),
    ("costes_P", "Costes P (≥ 0.95: above chance)"),
    ("costes_p_random", "Share of randomizations reaching the observed r"),
    ("costes_shuffled_r_mean", "Pearson's r of randomized images (mean)"),
    ("n_puncta_ch1", "channel 1 puncta (count)"),
    ("n_puncta_ch2", "channel 2 puncta (count)"),
    ("n_ch1_puncta_overlapping_ch2", "channel 1 puncta overlapping channel 2 (count)"),
    ("n_ch2_puncta_overlapping_ch1", "channel 2 puncta overlapping channel 1 (count)"),
    ("ch1_mean_in", "channel 1 mean in outline (a.u.)"),
    ("ch2_mean_in", "channel 2 mean in outline (a.u.)"),
    ("roi_area_um2", "Outline area (µm²)"),
    ("granule_area_fraction", "Gut granule fraction of outline"),
]
LABELS = dict(KEY_METRICS)
CHANNEL_NAMES = ["channel 1", "channel 2"]

# The panel set used for the one-click summary figure.
SUMMARY_METRICS = ["pearson_r", "tM1", "tM2", "frac_ch1_puncta_overlapping_ch2",
                   "frac_ch2_puncta_overlapping_ch1", "M1_segmented", "M2_segmented",
                   "spearman_r"]

# Columns that are identifiers or settings, never offered as measurements.
NOT_METRICS = {"file", "path", "condition", "pixel_size_nm", "qc_flags", "qc_bad", "qc_n_bad",
               "qc_n_warn", "outline_how", "outline_mode", "background_radius_um",
               "channel1", "channel2", "measured_on", "coloc_unit", "coloc_pixels",
               "costes_t1", "costes_t2", "costes_slope", "costes_intercept", "costes_r_below",
               "costes_ok", "costes_note", "costes_block", "costes_randomizations",
               "costes_shuffled_r_sd", "dapi_channel", "z_step_um", "n_z", "decon_iterations",
               "decon_noise", "image_stem"} | {
    f"ch{k}_{s}" for k in (1, 2) for s in (
        "puncta_method", "puncta_threshold", "puncta_threshold_upper", "puncta_threshold_auto",
        "puncta_k_sigma_effective", "classifier_cutoff", "threshold_mode",
        "granule_objects_dropped", "deconvolution", "decon_device", "psf_fwhm_lateral_nm",
        "psf_fwhm_axial_nm", "raw_saturated_px", "camera_background")}


def label_for(metric: str) -> str:
    lab = LABELS.get(metric, metric.replace("_", " "))
    return lab.replace("channel 1", CHANNEL_NAMES[0]).replace("channel 2", CHANNEL_NAMES[1])


def _num(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


@dataclass
class Animal:
    file: str
    condition: str
    source: str                      # the CSV it came from
    values: dict = field(default_factory=dict)
    residual_high: bool = False
    settings_mismatch: str = ""
    qc_bad: str = ""                 # wormcolocAPP quality flags marked 'bad'

    @property
    def flagged(self) -> bool:
        return self.residual_high or bool(self.settings_mismatch) or bool(self.qc_bad)


def _from_other_app(path: str) -> bool:
    """True for a per_animal.csv written by another app (wormendosomeAPP or
    IntestinalGFP, whose tables have no colocalization columns): mixing them would
    compare unlike measurements."""
    try:
        with open(path, newline="", encoding="utf-8-sig") as fh:
            head = next(csv.reader(fh), [])
    except OSError:
        return False
    return "pearson_r" not in head


@dataclass
class Dataset:
    animals: list = field(default_factory=list)
    sources: list = field(default_factory=list)
    order: list = field(default_factory=list)        # condition display order
    renames: dict = field(default_factory=dict)      # original -> shown name
    hidden: set = field(default_factory=set)         # original names left out
    other_app: list = field(default_factory=list)    # tables of another app, not read

    # ---- loading ---------------------------------------------------------
    def add_path(self, path: str) -> list:
        """Add a per_animal.csv, or every per_animal.csv under a folder.

        Returns the CSV paths actually read.
        """
        found = []
        if os.path.isdir(path):
            for root, _dirs, files in os.walk(path):
                for fn in files:
                    if fn.lower() == "per_animal.csv":
                        fp = os.path.join(root, fn)
                        if _from_other_app(fp):     # e.g. an IntestinalGFP run lying in
                            self.other_app.append(fp)   # a subfolder
                        else:
                            found.append(fp)
            found.sort()
        elif os.path.isfile(path):
            found = [path]
        read = []
        for f in found:
            if os.path.abspath(f) in (os.path.abspath(s) for s in self.sources):
                continue
            self._read_csv(f)
            read.append(f)
        return read

    def _read_csv(self, path: str):
        folder = os.path.basename(os.path.dirname(os.path.abspath(path))) or "condition"
        with open(path, newline="", encoding="utf-8-sig") as fh:
            rdr = csv.DictReader(fh)
            if not rdr.fieldnames or "file" not in rdr.fieldnames:
                raise ValueError(f"{path} does not look like a results "
                                 f"per_animal.csv (no 'file' column)")
            for row in rdr:
                if row.get("channel1") and CHANNEL_NAMES[0] == "channel 1":
                    CHANNEL_NAMES[:] = [row["channel1"], row.get("channel2") or "channel 2"]
                cond = (row.get("condition") or "").strip() or folder
                vals = {k: _num(v) for k, v in row.items()
                        if k not in NOT_METRICS and k is not None}
                self.animals.append(Animal(
                    file=row.get("file", ""), condition=cond, source=path, values=vals,
                    residual_high=(row.get("residual_flag", "").strip().upper() == "HIGH"),
                    settings_mismatch=(row.get("acquisition_mismatch") or "").strip(),
                    qc_bad=((row.get("qc_bad") or row.get("qc_flags") or "").strip()
                            if (_num(row.get("qc_n_bad")) or 0) > 0 else "")))
                if cond not in self.order:
                    self.order.append(cond)
        self.sources.append(path)

    def clear(self):
        CHANNEL_NAMES[:] = ["channel 1", "channel 2"]
        self.__init__()

    # ---- views -----------------------------------------------------------
    def metrics(self) -> list:
        """Numeric columns with at least one finite value, key ones first."""
        have = set()
        for a in self.animals:
            for k, v in a.values.items():
                if v == v:
                    have.add(k)
        keys = [k for k, _ in KEY_METRICS if k in have]
        rest = sorted(have - set(keys))
        return keys + rest

    def shown_name(self, cond: str) -> str:
        return self.renames.get(cond, cond)

    def conditions(self) -> list:
        """Original condition names, in display order, excluding hidden ones."""
        return [c for c in self.order if c not in self.hidden]

    def groups(self, metric: str, exclude_flagged: bool = False):
        """``[(shown_name, values, flags, files)]`` for each visible condition."""
        out = []
        for c in self.conditions():
            vals, flags, files = [], [], []
            for a in self.animals:
                if a.condition != c:
                    continue
                v = a.values.get(metric, float("nan"))
                if v != v:
                    continue
                if exclude_flagged and a.flagged:
                    continue
                vals.append(v)
                flags.append(a.flagged)
                files.append(a.file)
            out.append((self.shown_name(c), vals, flags, files))
        return out

    def flagged_animals(self) -> list:
        return [a for a in self.animals if a.flagged and a.condition not in self.hidden]
