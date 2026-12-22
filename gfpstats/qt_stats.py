"""The Stats window (Qt): compare conditions from wormcolocAPP results.

Same analysis as the Tk window (``statsapp``): rank-based or parametric tests, one
measure or every measure, flagged images marked or left out, export of the graph, the
statistics and a summary figure.  Each condition keeps one colour (its colour in the
stack table and the report)."""

from __future__ import annotations

import os

import matplotlib

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QDialog,
                               QDialogButtonBox, QFileDialog, QFrame, QGridLayout,
                               QHBoxLayout, QInputDialog, QLabel, QListWidget,
                               QListWidgetItem, QMainWindow, QMessageBox, QPlainTextEdit,
                               QPushButton, QRadioButton, QScrollArea, QSplitter,
                               QVBoxLayout, QWidget)

from gfpstats import stats as S
from gfpstats.data import Dataset, KEY_METRICS, SUMMARY_METRICS, label_for
from gfpstats.statsapp import (ALL, ALL_LABEL, TITLE, export_all, load_settings,
                               save_settings, write_csv)


def _section(t):
    lab = QLabel(t)
    lab.setStyleSheet("font-weight: 600; font-size: 13px; margin-top: 8px;")
    return lab


class StatsWindow(QMainWindow):
    def __init__(self, results=()):
        super().__init__()
        matplotlib.use("QtAgg")
        from gfpstats import plot as P
        try:
            from wormcoloc.qtui.common import colour_dot, style_sheet
            self.setStyleSheet(style_sheet())
            self._dot = colour_dot
        except Exception:
            self._dot = None
        self.P = P
        self.setWindowTitle(TITLE)
        self.settings = load_settings()
        self.ds = Dataset()
        self.result, self.fig, self.all_results = None, None, None
        self.settings["metric"] = ALL

        split = QSplitter(Qt.Horizontal)
        self.setCentralWidget(split)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(14, 12, 10, 12)
        lv.setSpacing(6)
        lsc = QScrollArea()
        lsc.setWidget(left)
        lsc.setWidgetResizable(True)
        lsc.setFrameShape(QFrame.NoFrame)
        lsc.setMinimumWidth(480)
        lsc.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        split.addWidget(lsc)

        lv.addWidget(_section("1  Results"))
        r = QHBoxLayout()
        for txt, fn in (("Add results folder…", self.add_folder), ("Add CSV…", self.add_csv),
                        ("Clear", self.clear)):
            b = QPushButton(txt)
            b.clicked.connect(fn)
            r.addWidget(b)
        lv.addLayout(r)
        self.src_list = QListWidget()
        self.src_list.setMaximumHeight(80)
        lv.addWidget(self.src_list)

        lv.addWidget(_section("2  Conditions (first = reference)"))
        self.cond_list = QListWidget()
        self.cond_list.setMaximumHeight(160)
        lv.addWidget(self.cond_list)
        r = QHBoxLayout()
        for txt, fn in (("Up", lambda: self.move(-1)), ("Down", lambda: self.move(1)),
                        ("Rename…", self.rename), ("Include / leave out", self.toggle)):
            b = QPushButton(txt)
            b.clicked.connect(fn)
            r.addWidget(b)
        lv.addLayout(r)

        lv.addWidget(_section("3  Analysis"))
        g = QGridLayout()
        g.setVerticalSpacing(6)
        self.metric_box = QComboBox()
        self.metric_box.activated.connect(lambda _i: self.update())
        self._metric_keys = []
        g.addWidget(QLabel("Measure"), 0, 0)
        g.addWidget(self.metric_box, 0, 1)
        self.fam_np = QRadioButton("Rank-based (Mann-Whitney / Kruskal-Wallis + Dunn)")
        self.fam_p = QRadioButton("Parametric (Welch t / ANOVA + Tukey or Dunnett)")
        (self.fam_p if self.settings.get("family") == "parametric" else self.fam_np).setChecked(True)
        fg = QButtonGroup(self)
        fg.addButton(self.fam_np)
        fg.addButton(self.fam_p)
        fv = QVBoxLayout()
        fv.addWidget(self.fam_np)
        fv.addWidget(self.fam_p)
        g.addWidget(QLabel("Test"), 1, 0, Qt.AlignTop)
        g.addLayout(fv, 1, 1)
        self.cmp_all = QRadioButton("All pairs")
        self.cmp_ref = QRadioButton("Each vs reference")
        (self.cmp_ref if self.settings.get("comparisons") == "control" else self.cmp_all).setChecked(True)
        cg = QButtonGroup(self)
        cg.addButton(self.cmp_all)
        cg.addButton(self.cmp_ref)
        ch = QHBoxLayout()
        ch.addWidget(self.cmp_all)
        ch.addWidget(self.cmp_ref)
        ch.addStretch(1)
        g.addWidget(QLabel("Compare"), 2, 0)
        g.addLayout(ch, 2, 1)
        self.flag_box = QComboBox()
        self.flag_box.addItems(["Mark (open circles)", "Leave out", "Show plainly"])
        self.flag_box.setCurrentIndex({"mark": 0, "exclude": 1, "plain": 2}.get(
            self.settings.get("flagged", "mark"), 0))
        self.flag_box.setToolTip("Flagged images: red quality flags, a high residual or a "
                                 "settings mismatch.")
        g.addWidget(QLabel("Flagged images"), 3, 0)
        g.addWidget(self.flag_box, 3, 1)
        self.style_box = QComboBox()
        self.style_box.addItems(list(P.STYLES.values()))
        self.style_box.setCurrentIndex(list(P.STYLES).index(self.settings.get("style", "mean_sem")))
        g.addWidget(QLabel("Graph"), 4, 0)
        g.addWidget(self.style_box, 4, 1)
        self.br_box = QComboBox()
        self.br_box.addItems(list(P.BRACKETS.values()))
        self.br_box.setCurrentIndex(list(P.BRACKETS).index(self.settings.get("brackets", "significant")))
        g.addWidget(QLabel("Brackets"), 5, 0)
        g.addWidget(self.br_box, 5, 1)
        self.showp = QCheckBox("Show p-values on brackets")
        self.showp.setChecked(bool(self.settings.get("show_p", True)))
        g.addWidget(self.showp, 6, 1)
        lv.addLayout(g)
        for w in (self.fam_np, self.cmp_all, self.showp):
            w.toggled.connect(lambda _=None: self.update())
        for w in (self.flag_box, self.style_box, self.br_box):
            w.currentIndexChanged.connect(lambda _=None: self.update())

        lv.addWidget(_section("4  Export"))
        r = QHBoxLayout()
        for txt, fn in (("Save graph…", self.save_graph), ("Save statistics…", self.save_stats),
                        ("Summary figure…", self.summary)):
            b = QPushButton(txt)
            b.clicked.connect(fn)
            r.addWidget(b)
        lv.addLayout(r)
        lv.addStretch(1)

        right = QSplitter(Qt.Vertical)
        self.plot_scroll = QScrollArea()
        self.plot_scroll.setWidgetResizable(False)
        self.plot_scroll.setFrameShape(QFrame.NoFrame)
        self.plot_scroll.setAlignment(Qt.AlignHCenter | Qt.AlignTop)
        right.addWidget(self.plot_scroll)
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setLineWrapMode(QPlainTextEdit.NoWrap)
        f = QFont("Menlo" if os.uname().sysname == "Darwin" else "Consolas") \
            if hasattr(os, "uname") else QFont("Consolas")
        f.setStyleHint(QFont.Monospace)
        f.setPointSize(11)
        self.text.setFont(f)
        right.addWidget(self.text)
        right.setStretchFactor(0, 3)
        right.setStretchFactor(1, 1)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        split.setSizes([480, 1020])
        right.setSizes([650, 250])
        self.say("Add one or more results folders (or per_animal.csv files) to begin.")
        self.resize(1500, 950)
        if results:
            self._add(list(results))

    # ---------------- helpers ---------------- #
    def say(self, msg):
        self.text.setPlainText(msg)

    def options(self):
        return dict(family="parametric" if self.fam_p.isChecked() else "nonparametric",
                    comparisons="control" if self.cmp_ref.isChecked() else "all",
                    flagged=["mark", "exclude", "plain"][self.flag_box.currentIndex()],
                    style=list(self.P.STYLES)[self.style_box.currentIndex()],
                    brackets=list(self.P.BRACKETS)[self.br_box.currentIndex()],
                    show_p=self.showp.isChecked())

    def current_metric(self):
        i = self.metric_box.currentIndex()
        return self._metric_keys[i] if 0 <= i < len(self._metric_keys) else None

    # ---------------- data ---------------- #
    def _add(self, paths):
        added = []
        n_other = len(self.ds.other_app)
        for p in paths:
            try:
                added += self.ds.add_path(p)
            except Exception as exc:
                QMessageBox.critical(self, TITLE, str(exc))
        left_out = self.ds.other_app[n_other:]
        if left_out:
            QMessageBox.information(self, TITLE, "Left out (written by another app, without "
                                    "colocalization measures):\n\n" + "\n".join(left_out))
        if paths and not added:
            QMessageBox.information(self, TITLE, "No new per_animal.csv files found there.")
        self.refresh()

    def add_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Choose a results folder",
                                             self.settings.get("last_dir", os.path.expanduser("~")))
        if d:
            self.settings["last_dir"] = os.path.dirname(d)
            self._add([d])

    def add_csv(self):
        fs, _ = QFileDialog.getOpenFileNames(self, "Choose per_animal.csv files",
                                             self.settings.get("last_dir", os.path.expanduser("~")),
                                             "CSV (*.csv)")
        if fs:
            self.settings["last_dir"] = os.path.dirname(os.path.dirname(fs[0]))
            self._add(list(fs))

    def clear(self):
        self.ds = Dataset()
        self.refresh()

    def refresh(self):
        self.src_list.clear()
        self.src_list.addItems(self.ds.sources)
        sel = self._selected()
        self.cond_list.clear()
        for i, c in enumerate(self.ds.order):
            n = sum(1 for a in self.ds.animals if a.condition == c)
            hidden = c in self.ds.hidden
            it = QListWidgetItem(f"{self.ds.shown_name(c)}   ({n} image{'s' if n != 1 else ''})"
                                 + ("   - left out" if hidden else ""))
            it.setData(Qt.UserRole, c)
            if self._dot is not None:
                vis = [x for x in self.ds.order if x not in self.ds.hidden]
                col = self.P.colour(vis.index(c)) if c in vis else "#9aa0a6"
                it.setIcon(self._dot(col, 6))
            if hidden:
                it.setForeground(Qt.gray)
            self.cond_list.addItem(it)
            if c == sel:
                self.cond_list.setCurrentItem(it)
        keep = self.current_metric()
        ms = self.ds.metrics()
        self._metric_keys = ([ALL] + [k for k in ms if k != ALL]) if ms else []
        self.metric_box.blockSignals(True)
        self.metric_box.clear()
        self.metric_box.addItems([ALL_LABEL if m == ALL else label_for(m) for m in self._metric_keys])
        if self._metric_keys:
            want = keep or self.settings.get("metric", ALL)
            self.metric_box.setCurrentIndex(self._metric_keys.index(want) if want in self._metric_keys else 0)
        self.metric_box.blockSignals(False)
        self.update()

    def _selected(self):
        it = self.cond_list.currentItem()
        return it.data(Qt.UserRole) if it else None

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
        c = self._selected()
        if not c:
            return
        new, ok = QInputDialog.getText(self, TITLE, f"Name to show for '{c}':",
                                       text=self.ds.shown_name(c))
        if ok and new.strip():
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
    def _show_fig(self, fig):
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

        class _Canvas(FigureCanvasQTAgg):
            # The graphs are a picture inside a scroll area: pass the scroll wheel and
            # trackpad to the scroll area instead of keeping it for matplotlib.
            def wheelEvent(self, event):
                from PySide6.QtWidgets import QApplication
                parent = self.parentWidget()
                if parent is not None:
                    QApplication.sendEvent(parent, event)
                else:
                    event.ignore()

        canvas = _Canvas(fig)
        w, h = (int(v) for v in fig.get_size_inches() * fig.dpi)
        canvas.setFixedSize(w, h)
        old = self.plot_scroll.takeWidget()
        if old is not None:
            old.deleteLater()
        self.plot_scroll.setWidget(canvas)
        canvas.draw()

    def update(self):
        m = self.current_metric()
        self.all_results = None
        if not m or not self.ds.animals:
            self.result = None
            old = self.plot_scroll.takeWidget()
            if old is not None:
                old.deleteLater()
            return
        o = self.options()
        self.settings.update(metric=m, family=o["family"], comparisons=o["comparisons"],
                             flagged=o["flagged"], style=o["style"], brackets=o["brackets"],
                             show_p=o["show_p"])
        save_settings(self.settings)
        if m == ALL:
            return self._update_all(o)
        excl = o["flagged"] == "exclude"
        groups = self.ds.groups(m, excl)
        self.result = S.compare([(g[0], g[1]) for g in groups], o["family"], o["comparisons"])
        self.fig = self.P.single_figure(groups, self.result, m, o["style"], o["brackets"],
                                        o["flagged"] == "mark", o["show_p"], excl)
        vw = self.plot_scroll.viewport().width()
        fw, fh = self.fig.get_size_inches()
        if vw > 200:
            scale = min(max((vw - 30) / self.fig.dpi / fw, 1.0), 1.8)
            self.fig.set_size_inches(fw * scale, fh * scale)
        self._show_fig(self.fig)
        n_ex = len(self.ds.flagged_animals()) if excl else 0
        txt = S.report_text(self.result, label_for(m), excl, n_ex)
        flagged = self.ds.flagged_animals()
        if flagged and not excl:
            txt += ("\n\nFlagged images: " + ", ".join(
                f"{a.file} [{self.ds.shown_name(a.condition)}]" for a in flagged))
        self.say(txt)

    def _update_all(self, o):
        excl = o["flagged"] == "exclude"
        metrics = [k for k in self._metric_keys if k != ALL]
        wpx = max(self.plot_scroll.viewport().width(), 760)
        cols = 4 if wpx >= 1000 else 3
        self.fig = self.P.summary_figure(self.ds, metrics, o["family"], o["comparisons"],
                                         o["style"], o["brackets"], o["flagged"] == "mark",
                                         o["show_p"], excl, cols=cols,
                                         width_in=(wpx - 30) / 100.0, row_in=2.9)
        self.fig.set_dpi(100)
        self._show_fig(self.fig)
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
        sig = [label_for(mk) for mk, res in self.all_results if any(p.p_adj < 0.05 for p in res.pairs)]
        lines.insert(3, ("p < 0.05 for: " + ", ".join(sig)) if sig else "no measure with p < 0.05")
        lines.insert(4, "")
        self.result = None
        self.say("\n".join(lines))

    # ---------------- export ---------------- #
    def save_graph(self):
        if self.fig is None:
            return
        m = self.current_metric()
        p, _ = QFileDialog.getSaveFileName(self, "Save graph", f"{'all_measures' if m == ALL else m}.pdf",
                                           "PDF (editable text) (*.pdf);;PNG 300 dpi (*.png);;SVG (*.svg)")
        if p:
            self.fig.savefig(p, dpi=300)

    def save_stats(self):
        m = self.current_metric()
        if m == ALL and self.all_results:
            p, _ = QFileDialog.getSaveFileName(self, "Save statistics", "all_measures_statistics.csv",
                                               "CSV (*.csv)")
            if p:
                rows = []
                for mk, res in self.all_results:
                    rows += S.results_rows(res, mk)
                write_csv(p, rows)
                with open(os.path.splitext(p)[0] + ".txt", "w") as fh:
                    fh.write(self.text.toPlainText())
            return
        if self.result is None:
            return
        p, _ = QFileDialog.getSaveFileName(self, "Save statistics", f"{m}_statistics.csv", "CSV (*.csv)")
        if p:
            write_csv(p, S.results_rows(self.result, m))
            with open(os.path.splitext(p)[0] + ".txt", "w") as fh:
                fh.write(self.text.toPlainText())

    def summary(self):
        if not self.ds.animals:
            return
        dlg = QDialog(self)
        dlg.setWindowTitle("Summary figure")
        v = QVBoxLayout(dlg)
        v.addWidget(QLabel("Measures to include (one panel each):"))
        avail = self.ds.metrics()
        chosen = self.settings.get("summary_metrics", SUMMARY_METRICS)
        boxes = {}
        for m in [k for k, _ in KEY_METRICS if k in avail]:
            cb = QCheckBox(label_for(m))
            cb.setChecked(m in chosen)
            v.addWidget(cb)
            boxes[m] = cb
        bb = QDialogButtonBox()
        bb.addButton("Choose folder and save…", QDialogButtonBox.AcceptRole)
        bb.addButton(QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        v.addWidget(bb)
        if dlg.exec() != QDialog.Accepted:
            return
        metrics = [m for m, cb in boxes.items() if cb.isChecked()]
        if not metrics:
            return
        self.settings["summary_metrics"] = metrics
        save_settings(self.settings)
        d = QFileDialog.getExistingDirectory(self, "Folder for the summary figure and statistics")
        if not d:
            return
        o = self.options()
        files = export_all(self.ds, d, metrics, o["family"], o["comparisons"], o["style"],
                           o["brackets"], o["flagged"], o["show_p"], fmt=("pdf", "png", "svg"))
        QMessageBox.information(self, TITLE, "Saved:\n" + "\n".join(os.path.basename(f) for f in files))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if getattr(self, "_resize_pending", False):
            return
        from PySide6.QtCore import QTimer
        self._resize_pending = True

        def redo():
            self._resize_pending = False
            if self.current_metric() == ALL and self.ds.animals:
                self.update()
        QTimer.singleShot(400, redo)
