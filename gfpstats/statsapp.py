"""IntestinalGFP Stats - compare conditions or genotypes from IntestinalGFP results.

This copy is opened from inside IntestinalGFP (Results > Open in Stats); the same code
also builds the separate IntestinalGFP Stats app.

GUI:   python app.py
CLI:   python app.py --cli --input RESULTS_FOLDER [RESULTS_FOLDER ...] --output OUT
Test:  python app.py --selftest
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import matplotlib  # noqa: E402

from gfpstats import __version__  # noqa: E402
from gfpstats.data import Dataset, KEY_METRICS, SUMMARY_METRICS, label_for  # noqa: E402
from gfpstats import stats as S  # noqa: E402

APP_NAME = "wormcolocAPP Stats"
TITLE = f"{APP_NAME} v{__version__}"
SETTINGS_FILE = os.path.join(os.path.expanduser("~"), ".wormcoloc_stats.json")
ALL = "__all__"                     # the Measure menu entry that shows every measure
ALL_LABEL = "All measures (one panel each)"


def load_settings() -> dict:
    try:
        with open(SETTINGS_FILE) as fh:
            return json.load(fh)
    except Exception:
        return {}


def save_settings(d: dict):
    try:
        with open(SETTINGS_FILE, "w") as fh:
            json.dump(d, fh, indent=2)
    except Exception:
        pass


def write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def export_all(ds: Dataset, outdir: str, metrics, family, comparisons, style, brackets,
               flag_mode, show_p=True, fmt=("pdf", "png")) -> list:
    """Summary figure, a stats table for every measure and a text report."""
    from gfpstats import plot as P
    os.makedirs(outdir, exist_ok=True)
    excl = flag_mode == "exclude"
    mark = flag_mode == "mark"
    written = []
    fig = P.summary_figure(ds, metrics, family, comparisons, style, brackets, mark,
                           show_p, excl)
    for ext in fmt:
        p = os.path.join(outdir, f"summary_figure.{ext}")
        fig.savefig(p, dpi=300)
        written.append(p)
    rows, report = [], [f"{TITLE}", "Sources:"] + [f"  {s}" for s in ds.sources]
    report.append("Conditions (first = reference): " +
                  ", ".join(ds.shown_name(c) for c in ds.conditions()))
    report.append("")
    n_excl = len(ds.flagged_animals()) if excl else 0
    for m in ds.metrics():
        groups = ds.groups(m, excl)
        if sum(len(g[1]) for g in groups) == 0:
            continue
        res = S.compare([(g[0], g[1]) for g in groups], family, comparisons)
        rows += S.results_rows(res, m)
        if m in metrics:
            report.append(S.report_text(res, label_for(m), excl, n_excl))
            report.append("-" * 72)
    p = os.path.join(outdir, "statistics_all_measures.csv")
    write_csv(p, rows)
    written.append(p)
    p = os.path.join(outdir, "statistics_report.txt")
    with open(p, "w") as fh:
        fh.write("\n".join(report) + "\n")
    written.append(p)
    return written


# --------------------------------------------------------------------------- #
# self-test
# --------------------------------------------------------------------------- #

def run_selftest() -> int:
    import tempfile
    import numpy as np
    from scipy import stats as st
    print(f"{TITLE} - self-test")
    fails = []
    for m in ["numpy", "scipy.stats", "matplotlib", "matplotlib.backends.backend_agg",
              "gfpstats.data", "gfpstats.stats", "gfpstats.plot"]:
        try:
            __import__(m)
        except Exception as exc:
            fails.append(f"import {m}: {exc}")
    try:
        __import__("tkinter")
        __import__("matplotlib.backends.backend_tkagg")
        print("  tkinter + Tk canvas   available")
    except Exception as exc:
        print(f"  tkinter               NOT available ({exc}) - GUI will not start")

    if not fails:
        rng = np.random.default_rng(0)
        tmp = tempfile.mkdtemp()
        truth = {"wild type": rng.normal(10, 3, 12), "mutant": rng.normal(20, 4, 11),
                 "rescue": rng.normal(12, 3, 10)}
        for name, vals in truth.items():
            d = os.path.join(tmp, name)
            os.makedirs(d)
            with open(os.path.join(d, "per_animal.csv"), "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["file", "pearson_r", "tM1", "condition",
                            "residual_flag", "acquisition_mismatch"])
                for i, v in enumerate(vals):
                    w.writerow([f"{name}_{i}.czi", v, v / 2, "", "", ""])
        ds = Dataset()
        ds.add_path(tmp)
        conds = sorted(ds.conditions())
        print(f"  loading               {len(ds.animals)} animals in {len(conds)} conditions")
        if len(ds.animals) != 33 or len(conds) != 3:
            fails.append("folder loading did not find the 3 synthetic conditions")
        ds.order = ["wild type", "mutant", "rescue"]
        g = [(n, v) for n, v, _, _ in ds.groups("pearson_r")]
        r2 = S.compare(g[:2])
        ref = st.mannwhitneyu(g[0][1], g[1][1], alternative="two-sided").pvalue
        print(f"  Mann-Whitney          p = {r2.pairs[0].p_adj:.3g} (scipy {ref:.3g})")
        if abs(r2.pairs[0].p_adj - ref) > 1e-12:
            fails.append("Mann-Whitney p differs from scipy")
        r3 = S.compare(g)
        print(f"  Kruskal + Dunn        p = {r3.omnibus_p:.3g}, {len(r3.pairs)} pairs")
        if not (r3.omnibus_p < 0.05 and len(r3.pairs) == 3):
            fails.append("Kruskal-Wallis/Dunn did not detect the planted difference")
        rp = S.compare(g, "parametric", "control")
        print(f"  ANOVA + Dunnett       p = {rp.omnibus_p:.3g}, {len(rp.pairs)} pairs")
        if len(rp.pairs) != 2:
            fails.append("Dunnett comparisons against the control are missing")
        out = os.path.join(tmp, "out")
        files = export_all(ds, out, ["pearson_r", "tM1"], "nonparametric",
                           "all", "mean_sem", "significant", "mark", fmt=("png",))
        ok = all(os.path.getsize(f) > 0 for f in files)
        print(f"  figure + tables       {len(files)} files written")
        if not ok:
            fails.append("export wrote an empty file")

    if fails:
        print("\nFAILED:")
        for f in fails:
            print("  - " + f)
        return 1
    print("\nself-test passed")
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main_cli(argv=None) -> int:
    matplotlib.use("Agg")
    ap = argparse.ArgumentParser(description=TITLE)
    ap.add_argument("--cli", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--input", nargs="+", help="per_animal.csv files or results folders")
    ap.add_argument("--output", help="folder for the figure and tables")
    ap.add_argument("--order", help="comma-separated condition order; first = reference")
    ap.add_argument("--metrics", help="comma-separated measures for the figure "
                    f"(default: {','.join(SUMMARY_METRICS)})")
    ap.add_argument("--parametric", action="store_true",
                    help="Welch t / ANOVA + Tukey or Dunnett instead of rank tests")
    ap.add_argument("--vs-reference", action="store_true",
                    help="compare each condition with the first only")
    ap.add_argument("--flagged", choices=["mark", "exclude", "plain"], default="mark")
    ap.add_argument("--style", choices=["mean_sem", "mean_sd", "median_iqr", "box"],
                    default="mean_sem")
    a = ap.parse_args(argv)
    if a.selftest:
        return run_selftest()
    if not a.input or not a.output:
        ap.error("--input and --output are required")
    ds = Dataset()
    for p in a.input:
        ds.add_path(p)
    if not ds.animals:
        print("no per_animal.csv rows found")
        return 1
    if a.order:
        want = [x.strip() for x in a.order.split(",")]
        ds.order = [c for c in want if c in ds.order] + [c for c in ds.order if c not in want]
    metrics = (a.metrics.split(",") if a.metrics else
               [m for m in SUMMARY_METRICS if m in ds.metrics()])
    files = export_all(ds, a.output, metrics,
                       "parametric" if a.parametric else "nonparametric",
                       "control" if a.vs_reference else "all", a.style, "significant",
                       a.flagged)
    for f in files:
        print(f)
    return 0


# --------------------------------------------------------------------------- #
# GUI
# --------------------------------------------------------------------------- #

class App:
    def __init__(self, root):
        import tkinter as tk
        from tkinter import ttk
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from gfpstats import plot as P
        self.tk, self.ttk, self.P = tk, ttk, P
        self.Canvas = FigureCanvasTkAgg
        self.root = root
        root.title(TITLE)
        self.settings = load_settings()
        self.ds = Dataset()
        self.result = None
        self.fig = None

        root.columnconfigure(1, weight=1)
        root.rowconfigure(0, weight=1)
        left = ttk.Frame(root, padding=8)
        left.grid(row=0, column=0, sticky="ns")
        right = ttk.Frame(root, padding=(0, 8, 8, 8))
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=3)
        right.rowconfigure(1, weight=1)
        pad = dict(padx=2, pady=3)
        bold = ("", 11, "bold")

        r = 0
        ttk.Label(left, text="1. Results", font=bold).grid(row=r, column=0, columnspan=3,
                                                           sticky="w", **pad)
        r += 1
        ttk.Button(left, text="Add results folder...", command=self.add_folder).grid(
            row=r, column=0, sticky="ew", **pad)
        ttk.Button(left, text="Add CSV...", command=self.add_csv).grid(
            row=r, column=1, sticky="ew", **pad)
        ttk.Button(left, text="Clear", command=self.clear).grid(row=r, column=2,
                                                                sticky="ew", **pad)
        r += 1
        self.src_list = tk.Listbox(left, height=4, width=46)
        self.src_list.grid(row=r, column=0, columnspan=3, sticky="ew", **pad)

        r += 1
        ttk.Label(left, text="2. Conditions (first = reference)", font=bold).grid(
            row=r, column=0, columnspan=3, sticky="w", pady=(10, 3))
        r += 1
        self.cond = ttk.Treeview(left, columns=("n", "use"), height=6, selectmode="browse")
        self.cond.heading("#0", text="condition")
        self.cond.heading("n", text="animals")
        self.cond.heading("use", text="included")
        self.cond.column("#0", width=200)
        self.cond.column("n", width=60, anchor="center")
        self.cond.column("use", width=70, anchor="center")
        self.cond.grid(row=r, column=0, columnspan=3, sticky="ew", **pad)
        r += 1
        cb = ttk.Frame(left)
        cb.grid(row=r, column=0, columnspan=3, sticky="w")
        for txt, cmd in [("Up", lambda: self.move(-1)), ("Down", lambda: self.move(1)),
                         ("Rename...", self.rename), ("Include / leave out", self.toggle)]:
            ttk.Button(cb, text=txt, command=cmd).pack(side="left", padx=2)

        r += 1
        ttk.Label(left, text="3. Analysis", font=bold).grid(row=r, column=0, columnspan=3,
                                                            sticky="w", pady=(10, 3))
        r += 1
        ttk.Label(left, text="Measure").grid(row=r, column=0, sticky="w", **pad)
        self.metric_var = tk.StringVar()
        self.metric_box = ttk.Combobox(left, textvariable=self.metric_var, state="readonly",
                                       width=44)
        self.metric_box.grid(row=r, column=1, columnspan=2, sticky="ew", **pad)
        self.metric_box.bind("<<ComboboxSelected>>", lambda e: self.update())
        self._metric_keys = []

        r += 1
        ttk.Label(left, text="Test").grid(row=r, column=0, sticky="w", **pad)
        self.family = tk.StringVar(value=self.settings.get("family", "nonparametric"))
        fb = ttk.Frame(left)
        fb.grid(row=r, column=1, columnspan=2, sticky="w")
        ttk.Radiobutton(fb, text="Rank-based (Mann-Whitney / Kruskal-Wallis + Dunn)",
                        variable=self.family, value="nonparametric",
                        command=self.update).pack(anchor="w")
        ttk.Radiobutton(fb, text="Parametric (Welch t / ANOVA + Tukey or Dunnett)",
                        variable=self.family, value="parametric",
                        command=self.update).pack(anchor="w")
        r += 1
        ttk.Label(left, text="Compare").grid(row=r, column=0, sticky="w", **pad)
        self.comp = tk.StringVar(value=self.settings.get("comparisons", "all"))
        cbf = ttk.Frame(left)
        cbf.grid(row=r, column=1, columnspan=2, sticky="w")
        ttk.Radiobutton(cbf, text="All pairs", variable=self.comp, value="all",
                        command=self.update).pack(side="left")
        ttk.Radiobutton(cbf, text="Each vs reference", variable=self.comp,
                        value="control", command=self.update).pack(side="left", padx=8)
        r += 1
        ttk.Label(left, text="Flagged images").grid(row=r, column=0, sticky="w", **pad)
        self.flag = tk.StringVar(value=self.settings.get("flagged", "mark"))
        ff = ttk.Frame(left)
        ff.grid(row=r, column=1, columnspan=2, sticky="w")
        for txt, val in [("Mark (open circles)", "mark"), ("Exclude", "exclude"),
                         ("Plain", "plain")]:
            ttk.Radiobutton(ff, text=txt, variable=self.flag, value=val,
                            command=self.update).pack(side="left", padx=(0, 6))
        r += 1
        ttk.Label(left, text="Graph").grid(row=r, column=0, sticky="w", **pad)
        self.style_var = tk.StringVar()
        self.style_box = ttk.Combobox(left, textvariable=self.style_var, state="readonly",
                                      values=list(P.STYLES.values()), width=30)
        self.style_box.grid(row=r, column=1, columnspan=2, sticky="w", **pad)
        keys = list(P.STYLES)
        self.style_box.current(keys.index(self.settings.get("style", "mean_sem")))
        self.style_box.bind("<<ComboboxSelected>>", lambda e: self.update())
        r += 1
        ttk.Label(left, text="Brackets").grid(row=r, column=0, sticky="w", **pad)
        self.br_var = tk.StringVar()
        self.br_box = ttk.Combobox(left, textvariable=self.br_var, state="readonly",
                                   values=list(P.BRACKETS.values()), width=30)
        self.br_box.grid(row=r, column=1, columnspan=2, sticky="w", **pad)
        bkeys = list(P.BRACKETS)
        self.br_box.current(bkeys.index(self.settings.get("brackets", "significant")))
        self.br_box.bind("<<ComboboxSelected>>", lambda e: self.update())
        r += 1
        self.showp = tk.BooleanVar(value=self.settings.get("show_p", True))
        ttk.Checkbutton(left, text="Show p-values on brackets", variable=self.showp,
                        command=self.update).grid(row=r, column=1, columnspan=2,
                                                  sticky="w", **pad)

        r += 1
        ttk.Label(left, text="4. Export", font=bold).grid(row=r, column=0, columnspan=3,
                                                          sticky="w", pady=(10, 3))
        r += 1
        ttk.Button(left, text="Save graph...", command=self.save_graph).grid(
            row=r, column=0, sticky="ew", **pad)
        ttk.Button(left, text="Save statistics...", command=self.save_stats).grid(
            row=r, column=1, sticky="ew", **pad)
        ttk.Button(left, text="Summary figure...", command=self.summary).grid(
            row=r, column=2, sticky="ew", **pad)

        self.plot_frame = ttk.Frame(right)
        self.plot_frame.grid(row=0, column=0, sticky="nsew")
        tf = ttk.Frame(right)
        tf.grid(row=1, column=0, sticky="nsew", pady=(6, 0))
        tf.columnconfigure(0, weight=1)
        tf.rowconfigure(0, weight=1)
        self.text = tk.Text(tf, height=12, width=100, wrap="none",
                            font=("Menlo", 10) if sys.platform == "darwin"
                            else ("Consolas", 9))
        ys = ttk.Scrollbar(tf, orient="vertical", command=self.text.yview)
        xs = ttk.Scrollbar(tf, orient="horizontal", command=self.text.xview)
        self.text.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        self.text.grid(row=0, column=0, sticky="nsew")
        ys.grid(row=0, column=1, sticky="ns")
        xs.grid(row=1, column=0, sticky="ew")
        self.canvas = None
        self.say("Add one or more results folders (or per_animal.csv files) "
                 "to begin.\nEach folder's 'condition' column is used; if it is blank, the "
                 "folder name becomes the condition.")
        root.minsize(1100, 680)

    # ---------------- helpers ---------------- #
    def say(self, msg):
        self.text.delete("1.0", "end")
        self.text.insert("end", msg)

    def _keys(self, mapping, var):
        return list(mapping)[list(mapping.values()).index(var.get())]

    def options(self):
        return dict(family=self.family.get(), comparisons=self.comp.get(),
                    flagged=self.flag.get(), style=self._keys(self.P.STYLES, self.style_var),
                    brackets=self._keys(self.P.BRACKETS, self.br_var),
                    show_p=bool(self.showp.get()))

    def current_metric(self):
        i = self.metric_box.current()
        return self._metric_keys[i] if 0 <= i < len(self._metric_keys) else None

    # ---------------- data ---------------- #
    def _add(self, paths):
        from tkinter import messagebox
        added = []
        n_other = len(self.ds.other_app)
        for p in paths:
            try:
                added += self.ds.add_path(p)
            except Exception as exc:
                messagebox.showerror(TITLE, str(exc), parent=self.root)
        left_out = self.ds.other_app[n_other:]
        if left_out:
            messagebox.showinfo(TITLE, "Left out (written by IntestinalGFP, whose measurements "
                                "differ from this app's):\n\n" + "\n".join(left_out),
                                parent=self.root)
        if paths and not added:
            messagebox.showinfo(TITLE, "No new per_animal.csv files found there.",
                                parent=self.root)
        self.refresh()

    def add_folder(self):
        from tkinter import filedialog
        d = filedialog.askdirectory(title="Choose a results folder",
                                    initialdir=self.settings.get("last_dir",
                                                                 os.path.expanduser("~")),
                                    parent=self.root)
        if d:
            self.settings["last_dir"] = os.path.dirname(d)
            self._add([d])

    def add_csv(self):
        from tkinter import filedialog
        fs = filedialog.askopenfilenames(title="Choose per_animal.csv files",
                                         filetypes=[("CSV", "*.csv")], parent=self.root,
                                         initialdir=self.settings.get(
                                             "last_dir", os.path.expanduser("~")))
        if fs:
            self.settings["last_dir"] = os.path.dirname(os.path.dirname(fs[0]))
            self._add(list(fs))

    def clear(self):
        self.ds = Dataset()
        self.refresh()

    def refresh(self):
        self.src_list.delete(0, "end")
        for s in self.ds.sources:
            self.src_list.insert("end", s)
        sel = self.cond.selection()
        sel = sel[0] if sel else None
        self.cond.delete(*self.cond.get_children())
        for c in self.ds.order:
            n = sum(1 for a in self.ds.animals if a.condition == c)
            self.cond.insert("", "end", iid=c, text=self.ds.shown_name(c),
                             values=(n, "no" if c in self.ds.hidden else "yes"))
        if sel and self.cond.exists(sel):
            self.cond.selection_set(sel)
        keep = self.current_metric()
        self._metric_keys = self.ds.metrics()
        if self._metric_keys:
            self._metric_keys = [ALL] + [k for k in self._metric_keys if k != ALL]
        self.metric_box.config(values=[ALL_LABEL if m == ALL else label_for(m)
                                       for m in self._metric_keys])
        if self._metric_keys:
            want = keep or self.settings.get("metric", ALL)
            self.metric_box.current(self._metric_keys.index(want)
                                    if want in self._metric_keys else 0)
        else:
            self.metric_var.set("")
        self.update()

    def _selected(self):
        s = self.cond.selection()
        return s[0] if s else None

    def move(self, d):
        c = self._selected()
        if not c:
            return
        i = self.ds.order.index(c)
        j = i + d
        if 0 <= j < len(self.ds.order):
            self.ds.order[i], self.ds.order[j] = self.ds.order[j], self.ds.order[i]
            self.refresh()

    def rename(self):
        from tkinter import simpledialog
        c = self._selected()
        if not c:
            return
        new = simpledialog.askstring(TITLE, f"Name to show for '{c}':",
                                     initialvalue=self.ds.shown_name(c), parent=self.root)
        if new and new.strip():
            self.ds.renames[c] = new.strip()
            self.refresh()

    def toggle(self):
        c = self._selected()
        if not c:
            return
        if c in self.ds.hidden:
            self.ds.hidden.discard(c)
        else:
            self.ds.hidden.add(c)
        self.refresh()

    # ---------------- analysis ---------------- #
    def update(self):
        m = self.current_metric()
        for w in self.plot_frame.winfo_children():
            w.destroy()
        self.canvas = None
        self.all_results = None
        if not m or not self.ds.animals:
            self.result = None
            return
        if m == ALL:
            return self._update_all()
        o = self.options()
        self.settings.update(metric=m, family=o["family"], comparisons=o["comparisons"],
                             flagged=o["flagged"], style=o["style"],
                             brackets=o["brackets"], show_p=o["show_p"])
        save_settings(self.settings)
        excl = o["flagged"] == "exclude"
        groups = self.ds.groups(m, excl)
        self.groups = groups
        self.result = S.compare([(g[0], g[1]) for g in groups], o["family"],
                                o["comparisons"])
        self.fig = self.P.single_figure(groups, self.result, m, o["style"], o["brackets"],
                                        o["flagged"] == "mark", o["show_p"], excl)
        self.canvas = self.Canvas(self.fig, master=self.plot_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        n_ex = len(self.ds.flagged_animals()) if excl else 0
        txt = S.report_text(self.result, label_for(m), excl, n_ex)
        flagged = self.ds.flagged_animals()
        if flagged and not excl:
            txt += ("\n\nFlagged images (high residual or settings mismatch): " +
                    ", ".join(f"{a.file} [{self.ds.shown_name(a.condition)}]"
                              for a in flagged))
        self.say(txt)

    def _update_all(self):
        """Every measure, one panel each, in a scrolling view; a one-line result per
        measure below."""
        tk, ttk = self.tk, self.ttk
        o = self.options()
        self.settings.update(metric=ALL, family=o["family"], comparisons=o["comparisons"],
                             flagged=o["flagged"], style=o["style"],
                             brackets=o["brackets"], show_p=o["show_p"])
        save_settings(self.settings)
        excl = o["flagged"] == "exclude"
        metrics = [k for k in self._metric_keys if k != ALL]
        self.root.update_idletasks()
        wpx = max(self.plot_frame.winfo_width(), 760)
        cols = 4 if wpx >= 1000 else 3
        self.fig = self.P.summary_figure(self.ds, metrics, o["family"], o["comparisons"],
                                         o["style"], o["brackets"], o["flagged"] == "mark",
                                         o["show_p"], excl, cols=cols,
                                         width_in=(wpx - 24) / 100.0, row_in=2.9)
        sc = tk.Canvas(self.plot_frame, highlightthickness=0)
        ys = ttk.Scrollbar(self.plot_frame, orient="vertical", command=sc.yview)
        sc.configure(yscrollcommand=ys.set)
        ys.pack(side="right", fill="y")
        sc.pack(side="left", fill="both", expand=True)
        self.canvas = self.Canvas(self.fig, master=sc)
        self.canvas.draw()
        w = self.canvas.get_tk_widget()
        sc.create_window(0, 0, anchor="nw", window=w)
        fw, fh = (int(v) for v in self.fig.get_size_inches() * self.fig.dpi)
        sc.configure(scrollregion=(0, 0, fw, fh))

        # scroll by pixels (not tenths of the window), in proportion to the gesture
        sc.configure(yscrollincrement=1)

        def wheel(e):
            num, d = getattr(e, "num", 0), int(getattr(e, "delta", 0) or 0)
            if num in (4, 5):
                px = -60 if num == 4 else 60
            elif abs(d) >= 120:                    # a mouse wheel notch (Windows, Tk 9)
                px = -int(d / 120 * 60)
            else:                                  # Tk 8.6 on a Mac: small trackpad deltas
                px = -d * 4
            if px:
                sc.yview_scroll(px, "units")

        def touchpad(e):                           # Tk 9 on a Mac: two-finger scroll
            dy = int(e.delta) & 0xFFFF
            dy = dy - 0x10000 if dy >= 0x8000 else dy
            if dy:
                sc.yview_scroll(-dy, "units")
        for wid in (sc, w):
            wid.bind("<MouseWheel>", wheel)
            wid.bind("<Button-4>", wheel)
            wid.bind("<Button-5>", wheel)
            try:
                wid.bind("<TouchpadScroll>", touchpad)
            except Exception:
                pass
        # text: one line per measure
        self.all_results = []
        conds = [self.ds.shown_name(c) for c in self.ds.conditions()]
        lines = [f"All measures: mean ± SEM (n) per condition, then "
                 f"{'rank-based' if o['family'] == 'nonparametric' else 'parametric'} tests "
                 f"({'all pairs' if o['comparisons'] == 'all' else 'each vs ' + (conds[0] if conds else 'reference')}).",
                 "p-values are corrected across pairs within a measure, not across the "
                 f"{len(metrics)} measures; choose one measure above for its full report.", ""]
        for mk in metrics:
            groups = self.ds.groups(mk, excl)
            res = S.compare([(g[0], g[1]) for g in groups], o["family"], o["comparisons"])
            self.all_results.append((mk, res))
            desc = "   ".join(f"{d['condition']} {d['mean']:.4g} ± {d['sem']:.2g} ({d['n']})"
                               for d in res.descriptives)
            if len(res.pairs) == 1:
                pr = res.pairs[0]
                pairs = f"p = {S.format_p(pr.p_adj)} {S.stars(pr.p_adj)}"
            else:
                pairs = "; ".join(f"{p.b} vs {p.a}: p = {S.format_p(p.p_adj)} {S.stars(p.p_adj)}"
                                  for p in res.pairs)
            lines.append(f"{label_for(mk)}:  {pairs or 'no test'}   |   {desc}")
        sig = [label_for(mk) for mk, res in self.all_results
               if any(p.p_adj < 0.05 for p in res.pairs)]
        lines.insert(3, ("p < 0.05 for: " + ", ".join(sig)) if sig else "no measure with p < 0.05")
        lines.insert(4, "")
        self.result = None
        self.say("\n".join(lines))

    # ---------------- export ---------------- #
    def save_graph(self):
        from tkinter import filedialog
        if self.fig is None:
            return
        m = self.current_metric()
        p = filedialog.asksaveasfilename(
            title="Save graph", defaultextension=".pdf",
            initialfile=f"{'all_measures' if m == ALL else m}.pdf",
            filetypes=[("PDF (editable text)", "*.pdf"), ("PNG 300 dpi", "*.png"),
                       ("SVG", "*.svg")], parent=self.root)
        if p:
            self.fig.savefig(p, dpi=300)

    def save_stats(self):
        from tkinter import filedialog
        m = self.current_metric()
        if m == ALL and self.all_results:
            p = filedialog.asksaveasfilename(
                title="Save statistics", defaultextension=".csv",
                initialfile="all_measures_statistics.csv", filetypes=[("CSV", "*.csv")],
                parent=self.root)
            if p:
                rows = []
                for mk, res in self.all_results:
                    rows += S.results_rows(res, mk)
                write_csv(p, rows)
                with open(os.path.splitext(p)[0] + ".txt", "w") as fh:
                    fh.write(self.text.get("1.0", "end"))
            return
        if self.result is None:
            return
        p = filedialog.asksaveasfilename(
            title="Save statistics", defaultextension=".csv",
            initialfile=f"{m}_statistics.csv", filetypes=[("CSV", "*.csv")],
            parent=self.root)
        if not p:
            return
        write_csv(p, S.results_rows(self.result, m))
        with open(os.path.splitext(p)[0] + ".txt", "w") as fh:
            fh.write(self.text.get("1.0", "end"))

    def summary(self):
        """Choose measures, then write a multi-panel figure and full statistics."""
        from tkinter import filedialog, messagebox
        tk, ttk = self.tk, self.ttk
        if not self.ds.animals:
            return
        win = tk.Toplevel(self.root)
        win.title("Summary figure")
        win.transient(self.root)
        ttk.Label(win, text="Measures to include (one panel each):",
                  padding=8).pack(anchor="w")
        boxf = ttk.Frame(win, padding=(12, 0))
        boxf.pack(fill="both")
        vars_ = {}
        avail = self.ds.metrics()
        chosen = self.settings.get("summary_metrics", SUMMARY_METRICS)
        for m in [k for k, _ in KEY_METRICS if k in avail]:
            v = tk.BooleanVar(value=m in chosen)
            ttk.Checkbutton(boxf, text=label_for(m), variable=v).pack(anchor="w")
            vars_[m] = v
        res = {"go": False}

        def ok():
            res["go"] = True
            win.destroy()
        bf = ttk.Frame(win, padding=8)
        bf.pack(fill="x")
        ttk.Button(bf, text="Cancel", command=win.destroy).pack(side="right")
        ttk.Button(bf, text="Choose folder and save...", command=ok).pack(side="right",
                                                                         padx=6)
        win.grab_set()
        self.root.wait_window(win)
        if not res["go"]:
            return
        metrics = [m for m, v in vars_.items() if v.get()]
        if not metrics:
            return
        self.settings["summary_metrics"] = metrics
        save_settings(self.settings)
        d = filedialog.askdirectory(title="Folder for the summary figure and statistics",
                                    parent=self.root)
        if not d:
            return
        o = self.options()
        files = export_all(self.ds, d, metrics, o["family"], o["comparisons"], o["style"],
                           o["brackets"], o["flagged"], o["show_p"],
                           fmt=("pdf", "png", "svg"))
        messagebox.showinfo(TITLE, "Saved:\n" + "\n".join(os.path.basename(f)
                                                          for f in files),
                            parent=self.root)


def main_gui() -> int:
    import tkinter as tk
    matplotlib.use("TkAgg")
    root = tk.Tk()
    App(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    if any(f in sys.argv for f in ("--cli", "--selftest")):
        sys.exit(main_cli())
    sys.exit(main_gui())


def open_window(parent, results_folders=()):
    """Open the Stats window inside another Tk app, with results folders loaded."""
    import tkinter as tk
    win = tk.Toplevel(parent)
    app = App(win)
    app.settings["metric"] = ALL               # opened from the app: show every measure
    win.geometry("1500x950")
    if results_folders:
        app._add(list(results_folders))
    return app
