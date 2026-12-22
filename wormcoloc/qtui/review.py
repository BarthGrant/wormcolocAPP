"""The review window (Qt) for colocalization: one large image, the tools in a side panel.

For each image the user sets the view, draws one outline (the cell, or the region to
measure), then checks the puncta of each channel in turn - thresholds, or a classifier
trained by painting - and Accepts, or Excludes the image with a reason.  A preview of
the colocalization in the outline is shown as the outline and the puncta change.

Views (V switches): the red/green merge, each channel alone (deconvolved), each channel
before deconvolution, and DAPI when used.  Mouse and trackpad: scroll pans, pinch (or
Ctrl/⌘ + scroll, or a mouse wheel) zooms.  Keys: C centre, D draw, A add, E erase,
H pan, 1 / 2 puncta of channel 1 / 2, P paint puncta, B paint background, + / − zoom,
0 whole image, V switch the image shown, Return accept.
"""

from __future__ import annotations

import os

import numpy as np
from scipy import ndimage as ndi

from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QDialog, QFrame,
                               QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
                               QPushButton, QRadioButton, QScrollArea, QSlider, QSpinBox,
                               QToolButton, QVBoxLayout, QWidget)

from ..core import remove_small, roi_robust_stats
from ..review import mask_from_path, stamp_line
from .common import Callout, colour_dot, style_sheet, tone

OUTLINE = "#ffd43b"        # yellow, dashed: the outline (as in the report)
PUNCTA = "#ff4fd8"         # magenta: puncta of the channel shown
PUNCTA_GREEN = "#00e5ff"   # on the merge: puncta of the green channel cyan,
PUNCTA_RED = "#ff4fd8"     #               of the red channel magenta
GRANULES = "#f59f00"       # orange: gut granules left out
LASSO = "#00e5ff"          # cyan while drawing
PAINT_PUNCTA = (1.0, 0.86, 0.10, 0.85)     # yellow strokes
PAINT_BG = (0.24, 0.55, 1.0, 0.85)         # blue strokes
SLIDER_STEPS = 1000

TOOLS = [("centre", "Centre", "C", "click the cell to centre and zoom in on it"),
         ("draw", "Draw", "D", "drag around the cell or tissue to outline it"),
         ("add", "Add", "A", "drag to add an area to the outline"),
         ("erase", "Erase", "E", "drag to cut an area out of the outline"),
         ("pan", "Pan", "H", "drag to move the image (scrolling moves it too)")]


class FloatSlider(QWidget):
    """A slider with a typed value and a reset button, over a float range."""

    def __init__(self, lo, hi, value, reset_label, on_move, on_reset, fmt="{:.4g}"):
        super().__init__()
        self.lo, self.hi, self.fmt = float(lo), float(hi), fmt
        self.on_move = on_move
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.s = QSlider(Qt.Horizontal)
        self.s.setRange(0, SLIDER_STEPS)
        self.e = QLineEdit()
        self.e.setFixedWidth(66)
        self.b = QPushButton(reset_label)
        self.b.clicked.connect(on_reset)
        lay.addWidget(self.s, 1)
        lay.addWidget(self.e)
        lay.addWidget(self.b)
        self._quiet = False
        self.set(value)
        self.s.valueChanged.connect(self._slid)
        self.e.editingFinished.connect(self._typed)

    def value(self) -> float:
        return self._v

    def set(self, v, quiet=True):
        self._v = float(v)
        if np.isfinite(self._v) and self._v > self.hi:     # keep the knob off the end stop
            self.hi = self._v * 1.05 if self._v > 0 else self._v + 1.0
        self._quiet = quiet
        span = self.hi - self.lo or 1.0
        self.s.setValue(int(round((min(max(self._v, self.lo), self.hi) - self.lo) / span * SLIDER_STEPS)))
        self.e.setText(self.fmt.format(self._v))
        self._quiet = False

    def _slid(self, k):
        if self._quiet:
            return
        self._v = self.lo + (self.hi - self.lo) * k / SLIDER_STEPS
        self.e.setText(self.fmt.format(self._v))
        self.on_move()

    def _typed(self):
        try:
            v = float(self.e.text())
        except ValueError:
            self.e.setText(self.fmt.format(self._v))
            return
        self.set(v)
        self.on_move()


def _section(title: str) -> QLabel:
    lab = QLabel(title)
    lab.setStyleSheet("font-weight: 600; font-size: 13px; margin-top: 6px;")
    return lab


def _hex(rgb):
    return "#%02x%02x%02x" % tuple(int(round(v * 255)) for v in rgb)


class ReviewDialog(QDialog):
    def __init__(self, parent, prep: dict, params, index: int, total: int, done,
                 session: "dict | None" = None, start_method: str = "threshold",
                 condition: str = "", condition_colour: str = "", blind: bool = False):
        super().__init__(parent)
        import matplotlib
        matplotlib.use("QtAgg")
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure
        from matplotlib.widgets import LassoSelector
        from ..pipeline import merge_colours, GREEN
        self.prep, self.params, self.done = prep, params, done
        self.session = session if session is not None else {}
        self.finished_ = False
        self.name = prep.get("label") or os.path.basename(prep["path"])
        self.blind = blind
        self.shown_name = (f"image {index + 1} (blind review)" if blind else self.name)
        self.chans = prep["chans"]
        self.cnames = [c["name"] for c in self.chans]
        self.sig_name = " / ".join(self.cnames)
        self.mcols = merge_colours(*self.cnames)
        self.green_k = 0 if self.mcols[0] == GREEN else 1
        self.exclude_fn = prep.get("exclude_fn")
        self._excl, self._excl_key = None, None
        acq = prep["acq"]
        self.px_nm = acq.pixel_size_nm
        self.px_um2 = (acq.pixel_size_nm / 1000.0) ** 2
        self.min_px = max(int(params.puncta_min_area_um2 / self.px_um2), 1)
        self.H, self.W = self.chans[0]["img"].shape[:2]
        self.drawn = np.zeros((self.H, self.W), bool)
        self.roi = np.zeros((self.H, self.W), bool)
        self._painting, self._last_xy, self._pan_from = False, None, None
        self._artists = []
        self._auto_mask, self._auto_used = None, False
        prev = self.session.get("view")
        self.first_view = not (prev and prev.get("set"))
        # per-channel puncta state; 'k' is the channel whose puncta are being set
        self.cs = []
        for i, c in enumerate(self.chans):
            st = {"strokes": np.zeros((self.H, self.W), np.uint8),
                  "added": np.zeros((self.H, self.W), bool),
                  "linked": True, "upper_on": False, "prob": None, "prob_key": None,
                  "fg": np.zeros((self.H, self.W), bool), "n": 0,
                  "method": self.session.get(f"method{i + 1}", start_method),
                  "cut": float(self.session.get(f"cut{i + 1}", 0.5))}
            self.cs.append(st)
            self._set_images(i)
        self.k = 0
        self.gfp = self.cs[0]["seg"]

        self.setWindowTitle(f"Image {index + 1} of {total} - {self.shown_name}" if total
                            else self.shown_name)
        self.setWindowModality(Qt.ApplicationModal)
        self.setStyleSheet(style_sheet())
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # ---------------- the image ---------------- #
        dec = "deconvolved" if params.deconvolve else "background-subtracted"
        self.views = [("merge", f"merge: {self.cnames[0]} {'green' if self.green_k == 0 else 'red'}, "
                                f"{self.cnames[1]} {'green' if self.green_k == 1 else 'red'}"),
                      ("ch0", f"{self.cnames[0]} ({dec})"), ("ch1", f"{self.cnames[1]} ({dec})")]
        if params.deconvolve:
            self.views += [("raw0", f"{self.cnames[0]} before deconvolution"),
                           ("raw1", f"{self.cnames[1]} before deconvolution")]
        if prep.get("dapi") is not None:
            self.views.append(("dapi", f"{prep.get('dapi_channel') or 'DAPI'} (gut granules)"))
        self.view_idx = 0
        self.fig = Figure(dpi=100)
        self.fig.patch.set_facecolor("#111")
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_axis_off()
        self.ax.set_facecolor("#111")
        bright0 = float(prev.get("bright", 5.0)) if prev else 5.0
        self.im = self.ax.imshow(np.zeros((self.H, self.W, 3), np.float32), interpolation="nearest")
        self.stroke_im = self.ax.imshow(np.zeros((self.H, self.W, 4), np.float32),
                                        interpolation="nearest")
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setFocusPolicy(Qt.StrongFocus)
        self.canvas.setMinimumSize(560, 520)
        self.canvas.installEventFilter(self)
        self.canvas.grabGesture(Qt.PinchGesture)
        imgbox = QVBoxLayout()
        imgbox.setContentsMargins(0, 0, 0, 0)
        imgbox.setSpacing(0)
        imgbox.addWidget(self.canvas, 1)
        legend = QHBoxLayout()
        legend.setContentsMargins(12, 6, 12, 6)
        g, r = self.cnames[self.green_k], self.cnames[1 - self.green_k]
        for col, txt in ((OUTLINE, "outline"), (PUNCTA, "puncta (channel shown)"),
                         (PUNCTA_GREEN, f"{g} puncta (merge)"), (PUNCTA_RED, f"{r} puncta (merge)"),
                         (GRANULES, "gut granules (left out)")):
            if txt.startswith("gut") and self.exclude_fn is None:
                continue
            sw = QLabel()
            sw.setPixmap(colour_dot(col, 6).pixmap(12, 12))
            legend.addWidget(sw)
            lab = QLabel(txt)
            lab.setObjectName("muted")
            legend.addWidget(lab)
            legend.addSpacing(8)
        legend.addStretch(1)
        self.view_lbl = QLabel()
        self.view_lbl.setObjectName("muted")
        legend.addWidget(self.view_lbl)
        imgbox.addLayout(legend)
        left = QWidget()
        left.setLayout(imgbox)
        outer.addWidget(left, 1)

        # ---------------- the side panel ---------------- #
        side_w = QWidget()
        side = QVBoxLayout(side_w)
        side.setContentsMargins(16, 14, 16, 14)
        side.setSpacing(8)
        scroll = QScrollArea()
        scroll.setWidget(side_w)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setFixedWidth(392)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        panel = QFrame()
        panel.setObjectName("card")
        pv = QVBoxLayout(panel)
        pv.setContentsMargins(0, 0, 0, 0)
        pv.addWidget(scroll, 1)

        head = QLabel(f"Image {index + 1} of {total}" if total else "Image")
        head.setStyleSheet("font-size: 18px; font-weight: 700;")
        side.addWidget(head)
        nm = QLabel("Blind review: name and condition hidden" if blind else self.name)
        if blind:
            nm.setObjectName("muted")
        nm.setWordWrap(True)
        nm.setTextInteractionFlags(Qt.TextSelectableByMouse)
        side.addWidget(nm)
        if condition:
            chl = QLabel(condition)
            chl.setStyleSheet(f"QLabel {{ color: white; background: {condition_colour or '#5e6670'}; "
                              f"border-radius: 9px; padding: 2px 10px; font-weight: 600; }}")
            row = QHBoxLayout()
            row.addWidget(chl)
            row.addStretch(1)
            side.addLayout(row)
        qc = prep.get("qc") or []
        if qc:
            bad = any(v == "bad" for _, v in qc)
            co = Callout()
            co.show_message("bad" if bad else "warn",
                            ("Check this image: " if bad else "Note: ") + "; ".join(t for t, _ in qc)
                            + (" - Exclude it if it cannot be used." if bad else ""))
            side.addWidget(co)

        # view
        side.addWidget(_section("View"))
        zr = QHBoxLayout()
        zm = QToolButton()
        zm.setText("−")
        zm.clicked.connect(lambda: self._zoom_by(1 / 1.5))
        self.zoom_lbl = QLabel("whole image")
        self.zoom_lbl.setMinimumWidth(84)
        self.zoom_lbl.setAlignment(Qt.AlignCenter)
        zp = QToolButton()
        zp.setText("+")
        zp.clicked.connect(lambda: self._zoom_by(1.5))
        whole = QPushButton("Whole image")
        whole.clicked.connect(lambda: self._apply_view(1.0, self.W / 2, self.H / 2))
        for w in (zm, self.zoom_lbl, zp, whole):
            zr.addWidget(w)
        zr.addStretch(1)
        side.addLayout(zr)
        br = QHBoxLayout()
        br.addWidget(QLabel("Brightness"))
        self.bright = QSlider(Qt.Horizontal)
        self.bright.setRange(0, 70)
        self.bright.setValue(int(round((7 - bright0) * 10)))
        self.bright.valueChanged.connect(self._brightness)
        br.addWidget(self.bright, 1)
        side.addLayout(br)
        sr = QHBoxLayout()
        sr.addWidget(QLabel("Show"))
        self.view_combo = QComboBox()
        self.view_combo.addItems([t for _, t in self.views])
        self.view_combo.currentIndexChanged.connect(self._view_chosen)
        sr.addWidget(self.view_combo, 1)
        side.addLayout(sr)
        self.slice_sl = None
        if prep.get("slice_fn") is not None and prep.get("n_z", 1) > 1:
            nz = int(prep["n_z"])
            zr2 = QHBoxLayout()
            zr2.addWidget(QLabel("Slice"))
            self.slice_sl = QSlider(Qt.Horizontal)
            self.slice_sl.setRange(1, nz)
            self.slice_sl.setPageStep(1)
            self.slice_sl.setValue(int(prep["z"]) + 1)
            self.slice_sl.setToolTip("The slice to outline and measure ([ and ] step through "
                                     "the slices). The outline stays where it is.")
            self.slice_spin = QSpinBox()
            self.slice_spin.setRange(1, nz)
            self.slice_spin.setValue(int(prep["z"]) + 1)
            self.slice_sl.valueChanged.connect(self._slice_moved)
            self.slice_spin.valueChanged.connect(self.slice_sl.setValue)
            zr2.addWidget(self.slice_sl, 1)
            zr2.addWidget(self.slice_spin)
            side.addLayout(zr2)
            self.slice_lbl = QLabel()
            self.slice_lbl.setObjectName("muted")
            side.addWidget(self.slice_lbl)
            self._slice_timer = QTimer(self)
            self._slice_timer.setSingleShot(True)
            self._slice_timer.timeout.connect(self._load_slice)
            self._slice_label()
        elif prep.get("mode") == "stack" and prep.get("n_z", 1) > 1:
            n3 = QLabel(f"Shown as a maximum projection; the outline is applied to all "
                        f"{prep['n_z']} slices and colocalization is measured in 3-D.")
            n3.setObjectName("muted")
            n3.setWordWrap(True)
            side.addWidget(n3)
        self.fill_cb = QCheckBox("highlight puncta")
        self.fill_cb.setChecked(True)
        self.fill_cb.toggled.connect(lambda _=None: self._schedule())
        side.addWidget(self.fill_cb)
        self.viewset_btn = QPushButton("View set - draw the outline")
        self.viewset_btn.clicked.connect(self._view_set)
        side.addWidget(self.viewset_btn)

        # outline
        side.addWidget(_section("1  Outline"))
        tr = QHBoxLayout()
        tr.setSpacing(4)
        self.tool_group = QButtonGroup(self)
        self.tool_group.setExclusive(True)
        self.tool_btns = {}
        for key, label, sc, tip in TOOLS:
            b = QToolButton()
            b.setText(label)
            b.setCheckable(True)
            b.setToolTip(f"{tip}  ({sc})")
            b.clicked.connect(lambda _=None, k=key: self._set_tool(k))
            self.tool_group.addButton(b)
            self.tool_btns[key] = b
            tr.addWidget(b)
        tr.addStretch(1)
        side.addLayout(tr)
        orow = QHBoxLayout()
        auto = QPushButton("Auto outline")
        auto.setToolTip("Find the cell body near the centre of the view (or the brightest one) "
                        "and outline it; then check and correct it.")
        auto.clicked.connect(lambda: self._auto_outline(True))
        clr = QPushButton("Clear outline")
        clr.clicked.connect(self._clear)
        orow.addWidget(auto)
        orow.addWidget(clr)
        orow.addStretch(1)
        side.addLayout(orow)
        self.pen_note = QLabel()
        self.pen_note.setWordWrap(True)
        self.pen_note.setObjectName("muted")
        side.addWidget(self.pen_note)
        self.roi_info = QLabel()
        self.roi_info.setWordWrap(True)
        side.addWidget(self.roi_info)

        # puncta, one channel at a time
        side.addWidget(_section("2  Puncta of each channel"))
        chr_ = QHBoxLayout()
        self.ch_group = QButtonGroup(self)
        self.ch_btns = []
        for i, n in enumerate(self.cnames):
            b = QRadioButton(n)
            b.setIcon(colour_dot(_hex(self.mcols[i]), 10))
            b.setToolTip(f"Set the puncta of {n} ({i + 1})")
            self.ch_group.addButton(b, i)
            self.ch_btns.append(b)
            chr_.addWidget(b)
        chr_.addStretch(1)
        self.ch_btns[0].setChecked(True)
        self.ch_group.idClicked.connect(self._channel_chosen)
        side.addLayout(chr_)
        mr = QHBoxLayout()
        self.m_thr = QRadioButton("Threshold")
        self.m_clf = QRadioButton("Classifier")
        self.m_clf.setToolTip("Paint a few puncta and some background, press Train; a "
                              "random-forest pixel classifier finds the rest (one classifier "
                              "per channel).")
        mg = QButtonGroup(self)
        mg.addButton(self.m_thr)
        mg.addButton(self.m_clf)
        (self.m_clf if self.cs[0]["method"] == "classifier" else self.m_thr).setChecked(True)
        self.m_thr.toggled.connect(lambda _=None: self._method_changed())
        mr.addWidget(self.m_thr)
        mr.addWidget(self.m_clf)
        mr.addStretch(1)
        side.addLayout(mr)
        self.thr_box = QWidget()
        tg = QGridLayout(self.thr_box)
        tg.setContentsMargins(0, 0, 0, 0)
        self.p_sl = FloatSlider(0.0, 1.0, 0.5, "Auto", self._p_moved, self._p_auto)
        self.p_sl.setToolTip("Lower threshold; Auto = the outline's median + k × robust SD.")
        self.u_sl = FloatSlider(0.0, 1.0, 1.0, "None", self._u_moved, self._u_off)
        self.u_sl.setToolTip("Upper threshold: pixels brighter than this are left out. Off "
                             "unless moved.")
        tg.addWidget(QLabel("lower"), 0, 0)
        tg.addWidget(self.p_sl, 0, 1)
        tg.addWidget(QLabel("upper"), 1, 0)
        tg.addWidget(self.u_sl, 1, 1)
        side.addWidget(self.thr_box)
        self.clf_box = QWidget()
        cv = QVBoxLayout(self.clf_box)
        cv.setContentsMargins(0, 0, 0, 0)
        cr = QHBoxLayout()
        for key, label, sc, tip in (("puncta", "Paint puncta", "P", "paint over a few puncta, "
                                     "including dim ones you want counted"),
                                    ("bg", "Paint background", "B", "paint over background, "
                                     "haze and spots you do NOT want counted")):
            b = QToolButton()
            b.setText(label)
            b.setCheckable(True)
            b.setToolTip(f"{tip}  ({sc})")
            b.clicked.connect(lambda _=None, k=key: self._set_tool(k))
            self.tool_group.addButton(b)
            self.tool_btns[key] = b
            cr.addWidget(b)
        cr.addWidget(QLabel("brush"))
        self.brush = QSpinBox()
        self.brush.setRange(0, 8)
        self.brush.setValue(1)
        cr.addWidget(self.brush)
        cr.addStretch(1)
        cv.addLayout(cr)
        cb = QHBoxLayout()
        for txt, fn in (("Train", self._train), ("Check", self._check),
                        ("Clear strokes", self._clear_strokes)):
            b = QPushButton(txt)
            b.clicked.connect(fn)
            cb.addWidget(b)
        cb.addStretch(1)
        cv.addLayout(cb)
        self.cut_sl = FloatSlider(0.05, 0.95, self.cs[0]["cut"], "Default", self._cut_moved,
                                  self._cut_default, fmt="{:.2f}")
        crow = QHBoxLayout()
        crow.addWidget(QLabel("cutoff"))
        crow.addWidget(self.cut_sl, 1)
        cv.addLayout(crow)
        self.showprob_cb = QCheckBox("show probability")
        self.showprob_cb.toggled.connect(lambda _=None: self._show_prob_changed())
        cv.addWidget(self.showprob_cb)
        self.clf_status = QLabel()
        self.clf_status.setWordWrap(True)
        self.clf_status.setObjectName("muted")
        cv.addWidget(self.clf_status)
        side.addWidget(self.clf_box)
        self.p_info = QLabel()
        self.p_info.setWordWrap(True)
        side.addWidget(self.p_info)
        self.other_info = QLabel()
        self.other_info.setWordWrap(True)
        self.other_info.setObjectName("muted")
        side.addWidget(self.other_info)

        # preview of the colocalization
        side.addWidget(_section("3  Colocalization (preview)"))
        self.coloc_lbl = QLabel()
        self.coloc_lbl.setWordWrap(True)
        self.coloc_lbl.setTextFormat(Qt.RichText)
        side.addWidget(self.coloc_lbl)

        side.addStretch(1)
        keys = QLabel("Return accept · C centre · D draw · A add · E erase · H pan · "
                      "1 / 2 puncta of channel 1 / 2 · + / − zoom · 0 whole · V switch image · "
                      + ("[ ] previous / next slice · " if self.slice_sl is not None else "")
                      + "scroll pans, pinch zooms")
        keys.setWordWrap(True)
        keys.setObjectName("muted")
        keys.setStyleSheet("font-size: 11px;")
        side.addWidget(keys)

        bar = QHBoxLayout()
        stop = QPushButton("Stop run")
        stop.clicked.connect(self._ask_stop)
        excl = QPushButton("Exclude…")
        excl.clicked.connect(self._exclude)
        acc = QPushButton("Accept  ⏎")
        acc.setObjectName("primary")
        acc.clicked.connect(self._accept)
        bar.addWidget(stop)
        bar.addWidget(excl)
        bar.addStretch(1)
        bar.addWidget(acc)
        bwrap = QVBoxLayout()
        bwrap.setContentsMargins(16, 8, 16, 14)
        bwrap.addLayout(bar)
        pv.addLayout(bwrap)
        outer.addWidget(panel)

        # ---------------- events and keys ---------------- #
        self.lasso = LassoSelector(self.ax, onselect=self._on_lasso,
                                   props=dict(color=LASSO, linewidth=1.5))
        self.canvas.mpl_connect("button_press_event", self._press)
        self.canvas.mpl_connect("motion_notify_event", self._move)
        self.canvas.mpl_connect("button_release_event", self._release)
        for seq, fn in (("C", lambda: self._set_tool("centre")), ("D", lambda: self._set_tool("draw")),
                        ("A", lambda: self._set_tool("add")), ("E", lambda: self._set_tool("erase")),
                        ("H", lambda: self._set_tool("pan")),
                        ("1", lambda: self._channel_chosen(0, click=True)),
                        ("2", lambda: self._channel_chosen(1, click=True)),
                        ("P", lambda: self._set_tool("puncta") if self.m_clf.isChecked() else None),
                        ("B", lambda: self._set_tool("bg") if self.m_clf.isChecked() else None),
                        ("+", lambda: self._zoom_by(1.5)), ("=", lambda: self._zoom_by(1.5)),
                        ("-", lambda: self._zoom_by(1 / 1.5)),
                        ("0", lambda: self._apply_view(1.0, self.W / 2, self.H / 2)),
                        ("V", lambda: self.view_combo.setCurrentIndex(
                            (self.view_combo.currentIndex() + 1) % self.view_combo.count())),
                        ("[", lambda: self._step_slice(-1)), ("]", lambda: self._step_slice(1)),
                        ("Return", self._return_key), ("Enter", self._return_key)):
            QShortcut(QKeySequence(seq), self, activated=fn)
        for b in self.findChildren(QPushButton):
            b.setAutoDefault(False)
            b.setDefault(False)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._redraw)

        self._load_channel_widgets(0)
        self._method_changed(redraw=False)
        self._set_tool("centre")
        self._render()
        self._redraw()
        if prev:
            c = prev.get("centre", (0.5, 0.5))
            self._apply_view(float(prev.get("zoom", 1.0)), c[0] * self.W, c[1] * self.H)
        else:
            self._apply_view(1.0, self.W / 2, self.H / 2)
        if getattr(params, "auto_outline", False):
            self._auto_outline(False)
        scr = self.screen().availableGeometry() if self.screen() else None
        if scr is not None:
            self.resize(min(1440, scr.width() - 60), min(980, scr.height() - 60))
        else:
            self.resize(1320, 900)

    # =================================================================== #
    # channel images and per-channel state

    def _set_images(self, i):
        """(Re)derive channel i's display and segmentation images from the prep."""
        c, st = self.chans[i], self.cs[i]
        seg = np.asarray(c["seg"], np.float32)
        sp = self.params.puncta_smooth_px
        st["seg"] = seg
        st["img"] = np.asarray(c["img"], np.float32)
        st["raw"] = np.asarray(c["raw"], np.float32)
        st["sm"] = ndi.gaussian_filter(seg, sp) if sp else seg
        st["g_max"] = float(st["sm"].max())
        st["lo"] = float(np.percentile(st["img"], 1))
        st["pcts"] = np.percentile(st["img"], [90, 95, 98, 99, 99.5, 99.8, 99.95, 100])
        st["prob"], st["prob_key"] = None, None
        auto = float(c["auto_thr"])
        p_lo = float(np.median(seg))
        p_hi = float(np.percentile(seg, 99.95))
        if np.isfinite(auto):
            p_lo, p_hi = min(p_lo, auto), max(p_hi, auto * 1.05)
        st["p_range"] = (p_lo, max(p_hi, p_lo + 1e-6))
        st.setdefault("p_val", auto if np.isfinite(auto) else p_lo)
        st.setdefault("u_val", st["g_max"])

    def _save_channel_widgets(self):
        st = self.cs[self.k]
        st["p_val"] = float(self.p_sl.value())
        st["u_val"] = float(self.u_sl.value())
        st["cut"] = float(self.cut_sl.value())
        st["method"] = "classifier" if self.m_clf.isChecked() else "threshold"
        self.session[f"method{self.k + 1}"] = st["method"]
        self.session[f"cut{self.k + 1}"] = st["cut"]

    def _load_channel_widgets(self, i):
        self.k = i
        st = self.cs[i]
        self.gfp = st["seg"]
        self.strokes, self.strokes_added = st["strokes"], st["added"]
        self.p_sl.lo, self.p_sl.hi = st["p_range"]
        self.p_sl.set(st["p_val"])
        self.u_sl.lo, self.u_sl.hi = st["p_range"][0], st["g_max"]
        self.u_sl.set(st["u_val"] if st["upper_on"] else st["g_max"])
        self.cut_sl.set(st["cut"])
        for b in (self.m_thr, self.m_clf):
            b.blockSignals(True)
        (self.m_clf if st["method"] == "classifier" else self.m_thr).setChecked(True)
        for b in (self.m_thr, self.m_clf):
            b.blockSignals(False)
        self.ch_btns[i].setChecked(True)
        self._draw_strokes()

    def _channel_chosen(self, i, click=False):
        if i == self.k:
            return
        self._save_channel_widgets()
        if self.showprob_cb.isChecked():
            self.showprob_cb.blockSignals(True)
            self.showprob_cb.setChecked(False)
            self.showprob_cb.blockSignals(False)
        self._load_channel_widgets(i)
        self._method_changed(redraw=False)
        # show that channel alone (unless the merge is wanted)
        key = self.views[self.view_idx][0]
        if key in ("ch0", "ch1", "raw0", "raw1"):
            want = key[:-1] + str(i)
            self.view_combo.setCurrentIndex([k for k, _ in self.views].index(want))
        else:
            self._render()
        self._schedule()

    def _clf(self, i=None):
        return self.session.get(f"clf{(self.k if i is None else i) + 1}")

    # =================================================================== #
    # the picture

    def _hi(self, st):
        b = 7 - self.bright.value() / 10.0
        i0, f = int(np.floor(b)), b - np.floor(b)
        p = st["pcts"]
        return float(p[min(max(i0, 0), 7)] * (1 - f) + p[min(max(i0 + 1, 0), 7)] * f)

    def _render(self):
        """Draw the image chosen under 'Show' (or the classifier's probability)."""
        key, title = self.views[self.view_idx]
        if self.showprob_cb.isChecked() and self.cs[self.k]["prob"] is not None:
            self.im.set_data(self.cs[self.k]["prob"])
            self.im.set_cmap("magma")
            self.im.set_clim(0, 1)
            self.view_lbl.setText(f"showing: puncta probability ({self.cnames[self.k]})")
            self.canvas.draw_idle()
            return
        if key == "merge":
            rgb = np.zeros((self.H, self.W, 3), np.float32)
            for i, col in enumerate(self.mcols):
                st = self.cs[i]
                hi = self._hi(st)
                v = np.clip((st["img"] - st["lo"]) / max(hi - st["lo"], 1e-6), 0, 1)
                for j in range(3):
                    rgb[..., j] += v * col[j]
            self.im.set_data(np.clip(rgb, 0, 1))
        else:
            if key.startswith("ch"):
                st = self.cs[int(key[-1])]
                img, lo, hi = st["img"], st["lo"], self._hi(st)
            elif key.startswith("raw"):
                img = self.cs[int(key[-1])]["raw"]
                lo, hi = np.percentile(img, [1, 99.7])
                b = 7 - self.bright.value() / 10.0
                hi = lo + (hi - lo) * (0.4 + 0.6 * min(max(b / 7, 0), 1))
            else:
                img = np.asarray(self.prep["dapi"], np.float32)
                lo, hi = np.percentile(img, [1, 99.7])
            self.im.set_data(img)
            self.im.set_cmap("gray")
            self.im.set_clim(float(lo), float(hi) if hi > lo else float(lo) + 1)
        self.view_lbl.setText(f"showing: {title}")
        self.canvas.draw_idle()

    def _brightness(self):
        self.session.setdefault("view", {})["bright"] = 7 - self.bright.value() / 10.0
        self._render()

    def _view_chosen(self, i):
        self.view_idx = i
        key = self.views[i][0]
        if key[-1:] in ("0", "1") and key[:-1] in ("ch", "raw") and int(key[-1]) != self.k:
            self._channel_chosen(int(key[-1]))
        self._render()
        self._schedule()

    # =================================================================== #
    # slice (when measuring one slice of each stack)

    def _slice_label(self):
        z = int(self.prep["z"]) + 1
        best = int(self.prep.get("sharpest_z", 0)) + 1
        self.slice_lbl.setText(f"slice {z} of {self.prep['n_z']}"
                               + ("  (the sharpest)" if z == best else f"  ·  sharpest is {best}"))

    def _step_slice(self, d):
        if self.slice_sl is not None:
            self.slice_sl.setValue(self.slice_sl.value() + d)

    def _slice_moved(self, v):
        if self.slice_spin.value() != v:
            self.slice_spin.blockSignals(True)
            self.slice_spin.setValue(v)
            self.slice_spin.blockSignals(False)
        self._slice_timer.start(120)

    def _load_slice(self):
        from ..pipeline import set_slice
        z = self.slice_sl.value() - 1
        if z == int(self.prep["z"]):
            return
        self._save_channel_widgets()
        self._busy(True)
        try:
            set_slice(self.prep, z, self.params)
        except Exception as exc:
            self._busy(False)
            QMessageBox.warning(self, "Slice", f"Could not read slice {z + 1}: {exc}")
            return
        self._busy(False)
        for i in (0, 1):
            st = self.cs[i]
            for k in ("p_val", "u_val"):
                if k == "p_val" and st["linked"]:
                    st.pop(k, None)
                elif k == "u_val" and not st["upper_on"]:
                    st.pop(k, None)
            self._set_images(i)
        self._load_channel_widgets(self.k)
        self._slice_label()
        self._render()
        self._schedule()


    # =================================================================== #
    # view

    def _apply_view(self, zoom, cx, cy):
        zoom = float(min(max(zoom, 1.0), 40.0))
        w, h = self.W / zoom, self.H / zoom
        # keep the image's aspect inside the canvas
        cw, ch = max(self.canvas.width(), 1), max(self.canvas.height(), 1)
        if w / h > cw / ch:
            h = w * ch / cw
        else:
            w = h * cw / ch
        cx = min(max(cx, min(w / 2, self.W / 2) - 0.5), self.W - 0.5 - min(w / 2, self.W / 2))
        cy = min(max(cy, min(h / 2, self.H / 2) - 0.5), self.H - 0.5 - min(h / 2, self.H / 2))
        self.ax.set_xlim(cx - w / 2, cx + w / 2)
        self.ax.set_ylim(cy + h / 2, cy - h / 2)
        self._zoom = zoom
        self._store_view()
        self.canvas.draw_idle()

    def _store_view(self):
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()
        v = self.session.setdefault("view", {})
        v.update(zoom=getattr(self, "_zoom", 1.0),
                 centre=(((x0 + x1) / 2 + 0.5) / self.W, ((y0 + y1) / 2 + 0.5) / self.H),
                 bright=7 - self.bright.value() / 10.0)
        z = getattr(self, "_zoom", 1.0)
        self.zoom_lbl.setText("whole image" if z < 1.05 else f"zoom ×{z:.1f}")

    def _centre(self):
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()
        return (x0 + x1) / 2, (y0 + y1) / 2

    def _zoom_by(self, f, about=None):
        z = getattr(self, "_zoom", 1.0)
        nz = min(max(z * f, 1.0), 40.0)
        cx, cy = self._centre()
        if about is not None:
            k = z / nz
            cx, cy = about[0] + (cx - about[0]) * k, about[1] + (cy - about[1]) * k
        self._apply_view(nz, cx, cy)

    def _pan_px(self, dx_px, dy_px):
        """Move the view by screen pixels."""
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()
        sx = (x1 - x0) / max(self.canvas.width(), 1)
        sy = (y0 - y1) / max(self.canvas.height(), 1)
        cx, cy = self._centre()
        self._apply_view(getattr(self, "_zoom", 1.0), cx - dx_px * sx, cy - dy_px * sy)

    def _data_at(self, pos):
        """Image coordinates under a widget position (logical pixels)."""
        x = pos.x()
        y = self.canvas.height() - pos.y()
        r = self.canvas.devicePixelRatioF()
        xd, yd = self.ax.transData.inverted().transform((x * r, y * r))
        return xd, yd

    def eventFilter(self, obj, ev):
        if obj is self.canvas:
            t = ev.type()
            if t == QEvent.Wheel:
                pd, ad = ev.pixelDelta(), ev.angleDelta()
                mods = ev.modifiers()
                zoom_mod = bool(mods & (Qt.ControlModifier | Qt.MetaModifier))
                if not pd.isNull() and not zoom_mod:          # trackpad: scroll pans
                    self._pan_px(pd.x(), pd.y())
                else:                                         # mouse wheel or ⌘/Ctrl: zoom
                    steps = (ad.y() or ad.x()) / 120.0 if not ad.isNull() else pd.y() / 50.0
                    self._zoom_by(1.25 ** max(-2.0, min(2.0, steps)), about=self._data_at(ev.position()))
                return True
            if t == QEvent.NativeGesture:
                try:
                    if ev.gestureType() == Qt.ZoomNativeGesture:
                        self._zoom_by(1.0 + float(ev.value()), about=self._data_at(ev.position()))
                        return True
                except Exception:
                    pass
            if t == QEvent.Resize:
                QTimer.singleShot(0, lambda: self._apply_view(getattr(self, "_zoom", 1.0), *self._centre()))
        return super().eventFilter(obj, ev)

    def _view_set(self):
        self.session.setdefault("view", {})["set"] = True
        self._store_view()
        self.first_view = False
        if self.m_clf.isChecked() and self.drawn.any():
            self._set_tool("puncta")
        else:
            self._set_tool("add" if self.drawn.any() else "draw")

    # =================================================================== #
    # tools

    def _set_tool(self, key):
        self.tool = key
        b = self.tool_btns.get(key)
        if b is not None:
            b.setChecked(True)
        self.lasso.set_active(key in ("draw", "add", "erase"))
        z = getattr(self, "_zoom", 1.0)
        notes = {"centre": ("Click the cell of interest to centre it and zoom in; adjust the zoom "
                            "and brightness, then 'View set'. Kept for the next images."
                            if self.first_view else
                            f"Click the cell to centre it (zoom ×{z:.1f} and brightness kept from "
                            f"the last image) - or 'View set' if it is already centred."),
                 "draw": f"Drag around the cell or tissue on the {self.sig_name} image to outline it.",
                 "add": "Drag to add an area to the outline.",
                 "erase": "Drag to cut an area out of the outline.",
                 "pan": "Drag to move the image.",
                 "puncta": "Paint over a few puncta (yellow), including dim ones you want counted.",
                 "bg": "Paint over background (blue): haze and spots you do NOT want counted."}
        self.pen_note.setText(notes.get(key, ""))
        cursors = {"pan": Qt.OpenHandCursor, "centre": Qt.PointingHandCursor}
        self.canvas.setCursor(cursors.get(key, Qt.CrossCursor))

    def _press(self, ev):
        if ev.inaxes is not self.ax or ev.xdata is None or ev.button != 1:
            return
        if self.tool == "pan":
            self._pan_from = (ev.x, ev.y)
            self.canvas.setCursor(Qt.ClosedHandCursor)
            return
        if self.tool == "centre":
            z = getattr(self, "_zoom", 1.0)
            self._apply_view(3.0 if z < 1.05 else z, ev.xdata, ev.ydata)
            if getattr(self.params, "auto_outline", False) and (not self.drawn.any() or self._drawn_is_auto()):
                self._auto_outline(False, near=(ev.ydata, ev.xdata))
            if not self.first_view:
                self._view_set()
            return
        if self.tool in ("puncta", "bg"):
            self._painting = True
            self._last_xy = (ev.xdata, ev.ydata)
            self._stamp(self._last_xy, self._last_xy)

    def _move(self, ev):
        if self._pan_from is not None:
            dx, dy = ev.x - self._pan_from[0], ev.y - self._pan_from[1]
            self._pan_from = (ev.x, ev.y)
            r = self.canvas.devicePixelRatioF()
            self._pan_px(dx / r, -dy / r)
            return
        if self._painting and ev.inaxes is self.ax and ev.xdata is not None:
            xy = (ev.xdata, ev.ydata)
            self._stamp(self._last_xy, xy)
            self._last_xy = xy

    def _release(self, ev):
        if self._pan_from is not None:
            self._pan_from = None
            self.canvas.setCursor(Qt.OpenHandCursor)
        if self._painting:
            self._painting = False
            self._last_xy = None
            self._update_clf_widgets()

    def _on_lasso(self, verts):
        if self.tool not in ("draw", "add", "erase"):
            return
        m = mask_from_path(verts, self.gfp.shape)
        if m.sum() < 20:
            return
        if self.tool == "draw":
            self.drawn = m
            self._set_tool("add")
        elif self.tool == "add":
            self.drawn = self.drawn | m
        else:
            self.drawn = self.drawn & ~m
        self._schedule()

    def _clear(self):
        self.drawn = np.zeros(self.gfp.shape, bool)
        self._set_tool("draw")
        self._schedule()

    def _drawn_is_auto(self) -> bool:
        return self._auto_mask is not None and np.array_equal(self.drawn, self._auto_mask)

    def _auto_outline(self, by_button: bool, near=None):
        from ..autooutline import auto_outline
        if near is None and getattr(self, "_zoom", 1.0) > 1.05:
            cx, cy = self._centre()
            near = (cy, cx)
        if self.drawn.any() and not self._drawn_is_auto() and by_button:
            if QMessageBox.question(self, "Auto outline", "Replace the outline drawn so far with "
                                    "an automatic one?") != QMessageBox.Yes:
                return
        try:
            m, seed = auto_outline(self.prep["gfp"], self.px_nm / 1000.0, near=near,
                                   width_um=float(getattr(self.params, "auto_outline_width_um", 1.6)))
        except Exception as exc:
            self.pen_note.setText(f"automatic outline failed: {exc}")
            return
        if not m.any():
            self.pen_note.setText("No cell body found here: click the cell (Centre) and try "
                                  "again, or draw the outline.")
            return
        self.drawn, self._auto_mask, self._auto_used = m, m.copy(), True
        if getattr(self, "_zoom", 1.0) < 1.05:
            self._apply_view(3.0, float(seed[1]), float(seed[0]))
        self._schedule()
        if by_button or not self.first_view:
            self._set_tool("add")
        self.pen_note.setText("Automatic outline: check it against the cell - Add / Erase to "
                              "correct it, or Clear and draw your own - then Accept.")

    # =================================================================== #
    # puncta: thresholds and classifier (for the channel being set)

    def _method_changed(self, redraw=True):
        clf = self.m_clf.isChecked()
        self.cs[self.k]["method"] = "classifier" if clf else "threshold"
        self.session[f"method{self.k + 1}"] = self.cs[self.k]["method"]
        self.thr_box.setVisible(not clf)
        self.clf_box.setVisible(clf)
        if not clf:
            if getattr(self, "tool", "") in ("puncta", "bg"):
                self._set_tool("add" if self.drawn.any() else "draw")
            if self.showprob_cb.isChecked():
                self.showprob_cb.setChecked(False)
        self._update_clf_widgets()
        if redraw:
            self._schedule()

    def _p_moved(self):
        self.cs[self.k]["linked"] = False
        self.cs[self.k]["p_val"] = float(self.p_sl.value())
        self._schedule()

    def _p_auto(self):
        self.cs[self.k]["linked"] = True
        self._schedule()

    def _u_moved(self):
        st = self.cs[self.k]
        st["upper_on"] = self.u_sl.value() < st["g_max"] * (1 - 1e-6)
        st["u_val"] = float(self.u_sl.value())
        self._schedule()

    def _u_off(self):
        self.u_sl.set(self.cs[self.k]["g_max"])
        self._u_moved()

    def _cut_moved(self):
        self.cs[self.k]["cut"] = float(self.cut_sl.value())
        self.session[f"cut{self.k + 1}"] = self.cs[self.k]["cut"]
        self._schedule()

    def _cut_default(self):
        self.cut_sl.set(0.5)
        self._cut_moved()

    def _paint_value(self):
        return {"puncta": 2, "bg": 1}.get(getattr(self, "tool", ""), 0)

    def _stamp(self, p0, p1):
        before = self.strokes.copy()
        stamp_line(self.strokes, p0, p1, int(self.brush.value()), self._paint_value())
        self.strokes_added &= before == self.strokes
        self._draw_strokes()

    def paint(self, points, value, radius=1):
        """Paint a stroke through (x, y) points (used by tests)."""
        pts = list(points)
        before = self.strokes.copy()
        for a, b in zip(pts[:1] + pts[:-1], pts):
            stamp_line(self.strokes, a, b, radius, value)
        self.strokes_added &= before == self.strokes
        self._draw_strokes()
        self._update_clf_widgets()

    def _draw_strokes(self):
        rgba = np.zeros(self.strokes.shape + (4,), np.float32)
        rgba[self.strokes == 2] = PAINT_PUNCTA
        rgba[self.strokes == 1] = PAINT_BG
        self.stroke_im.set_data(rgba)
        self.canvas.draw_idle()

    def _clear_strokes(self):
        self.strokes[:] = 0
        self.strokes_added[:] = False
        self._draw_strokes()
        self._update_clf_widgets()

    def _pending(self):
        return (self.strokes > 0) & ~self.strokes_added

    def _busy(self, on):
        from PySide6.QtWidgets import QApplication
        if on:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            QApplication.processEvents()
        else:
            QApplication.restoreOverrideCursor()

    def _train(self):
        from ..classifier import PunctaClassifier
        roi = self._current_roi()
        new = self._pending()
        c = self._clf()
        if c is None:
            if not roi.any():
                QMessageBox.warning(self, "Classifier", "Draw the outline first.")
                return
            c = PunctaClassifier(PunctaClassifier.scale_for(self.gfp, roi), cutoff=float(self.cut_sl.value()))
        if new.any():
            c.add_strokes(self.gfp, np.where(new, self.strokes, 0).astype(np.uint8),
                          f"{self.name} [{self.cnames[self.k]}]")
            self.strokes_added |= new
        self.session[f"clf{self.k + 1}"] = c
        if not c.can_train():
            QMessageBox.warning(self, "Classifier", "Paint some puncta (yellow) and some "
                                "background (blue) first.")
            self._update_clf_widgets()
            return
        self._busy(True)
        try:
            c.train()
        finally:
            self._busy(False)
        self.cs[self.k]["prob_key"] = None
        self._update_clf_widgets()
        self._schedule()

    def _check(self):
        c = self._clf()
        if c is None or not c.trained:
            QMessageBox.information(self, "Check classifier", "Train the classifier first.")
            return
        if self._pending().any():
            QMessageBox.information(self, "Check classifier", "Press Train first so the newest "
                                    "strokes are included.")
            return
        self._busy(True)
        try:
            v = c.validate(cutoff=float(self.cut_sl.value()))
        except Exception as exc:
            self._busy(False)
            QMessageBox.warning(self, "Check classifier", str(exc))
            return
        self._busy(False)
        QMessageBox.information(
            self, "Check classifier",
            f"{self.cnames[self.k]} classifier. Strokes were held out whole, {v['folds']} times in "
            f"turn, and predicted by a classifier trained on the rest (cutoff {v['cutoff']:.2f}):\n\n"
            f"puncta pixels called puncta: {v['puncta_agreement_pct']:.0f}%\n"
            f"background pixels called background: {v['background_agreement_pct']:.0f}%\n"
            f"balanced agreement: {v['balanced_pct']:.0f}%\n\n"
            f"({v['puncta_strokes']} puncta and {v['background_strokes']} background strokes.) "
            f"Low puncta agreement: paint more puncta, especially dim ones, or lower the cutoff. "
            f"Low background agreement: paint more of what it wrongly calls puncta.")
        self._update_clf_widgets()

    def _update_clf_widgets(self):
        c = self._clf()
        trained = c is not None and c.trained
        pend = int(self._pending().sum())
        nm = self.cnames[self.k]
        if c is not None:
            n = c.n_samples()
            v = c.validation if trained else None
            chk = (f"; check: puncta {v['puncta_agreement_pct']:.0f}%, background "
                   f"{v['background_agreement_pct']:.0f}%" if v and v.get("revision") == c.revision else "")
            txt = (f"{nm} classifier trained (version {c.revision}) on {n[2]} puncta / {n[1]} "
                   f"background pixels from {len(c.trained_on)} image(s){chk}." if trained else
                   f"{n[2]} puncta / {n[1]} background pixels painted on {nm}, not trained yet.")
        else:
            txt = f"Not trained: paint {nm} puncta and background, then press Train."
        if pend:
            txt += f" {pend} new pixels painted: press Train to add them."
        self.clf_status.setText(txt)
        self.showprob_cb.setEnabled(self.m_clf.isChecked() and trained)

    def _show_prob_changed(self, redraw=True):
        self._render()
        if redraw:
            self._schedule()

    def _schedule(self):
        self._timer.start(110)

    # =================================================================== #
    # overlays and numbers

    def _current_roi(self):
        if self.exclude_fn is not None and self.drawn.any():
            key = (int(self.drawn.sum()), hash(np.packbits(self.drawn).tobytes()))
            if key != self._excl_key:
                self._excl = self.exclude_fn(self.drawn)
                self._excl_key = key
            return self.drawn & ~self._excl
        self._excl = None
        return self.drawn

    def _probability(self, i, roi):
        c, st = self._clf(i), self.cs[i]
        if c is None or not c.trained or not roi.any():
            return None
        ys, xs = np.nonzero(roi)
        key = (c.revision, id(c), int(roi.sum()), ys.min(), ys.max(), xs.min(), xs.max(),
               id(st["seg"]))
        if key != st["prob_key"]:
            self._busy(True)
            try:
                st["prob"] = c.probability(st["seg"], roi)
            finally:
                self._busy(False)
            st["prob_key"] = key
        return st["prob"]

    def _puncta(self, i, roi):
        """Channel i's puncta in the outline (a mask) and their number, as they will be
        measured (on the image shown: the projection or the slice)."""
        st = self.cs[i]
        fg = np.zeros(roi.shape, bool)
        if not roi.any():
            return fg, 0, None
        med, sig = roi_robust_stats(st["seg"], roi)
        info = {"med": med, "sig": sig}
        if st["method"] == "classifier":
            prob = self._probability(i, roi)
            if prob is None:
                return fg, 0, info
            c = self._clf(i)
            lbl = c.segment(st["seg"], roi, self.px_nm, float(st["cut"]),
                            min_area_um2=self.params.puncta_min_area_um2,
                            smooth_px=self.params.puncta_smooth_px, prob=prob)
        else:
            if st["linked"]:
                st["p_val"] = med + self.params.puncta_k_sigma * sig
            thr = float(st["p_val"])
            fg = (st["sm"] > thr) & roi
            if st["upper_on"]:
                fg &= st["sm"] <= float(st["u_val"])
            fg = remove_small(fg, self.min_px)
            lbl, _ = ndi.label(fg)
        if self._excl is not None and self._excl.any() and lbl.max():
            touch = np.unique(lbl[ndi.binary_dilation(self._excl) & (lbl > 0)])
            lbl = np.where(np.isin(lbl, touch), 0, lbl)
        fg = lbl > 0
        return fg, int(np.unique(lbl[fg]).size), info

    def _redraw(self):
        from .. import coloc as CL
        roi = self._current_roi()
        self.roi = roi
        for i in (0, 1):
            fg, n, info = self._puncta(i, roi)
            self.cs[i].update(fg=fg, n=n, info=info)
        st = self.cs[self.k]
        if st["linked"] and st["method"] == "threshold" and roi.any():
            self.p_sl.set(st["p_val"])
        if self.showprob_cb.isChecked():
            self._render()
        for a in self._artists:
            try:
                a.remove()
            except Exception:
                pass
        self._artists = []
        key = self.views[self.view_idx][0]
        if self.drawn.any():
            self._artists.append(self.ax.contour(self.drawn, levels=[0.5], colors=OUTLINE,
                                                 linewidths=1.6, linestyles="dashed"))
        if self._excl is not None and self._excl.any():
            self._artists.append(self.ax.contour(self._excl, levels=[0.5], colors=GRANULES, linewidths=0.8))
        if key == "merge" and not self.showprob_cb.isChecked():
            for i in (0, 1):
                fg = self.cs[i]["fg"]
                if fg.any():
                    col = PUNCTA_GREEN if i == self.green_k else PUNCTA_RED
                    self._artists.append(self.ax.contour(fg, levels=[0.5], colors=col,
                                                         linewidths=0.9 if i == self.k else 0.6))
        else:
            i = int(key[-1]) if key[-1:] in ("0", "1") else self.k
            fg = self.cs[i]["fg"]
            if fg.any():
                if self.fill_cb.isChecked() and not self.showprob_cb.isChecked():
                    rgba = np.zeros(fg.shape + (4,), np.float32)
                    rgba[fg] = (1.0, 0.31, 0.85, 0.42)
                    self._artists.append(self.ax.imshow(rgba, interpolation="nearest"))
                self._artists.append(self.ax.contour(fg, levels=[0.5], colors=PUNCTA, linewidths=0.8))
        self.canvas.draw_idle()

        area = self.drawn.sum() * self.px_um2
        if self.drawn.any():
            how = ("automatic outline" if self._drawn_is_auto() else
                   "automatic outline, corrected" if self._auto_used else "drawn by hand")
            txt = f"Outline: {area:,.0f} µm² ({how})"
            if self._excl is not None:
                txt += (f"; gut granules left out: "
                        f"{self._excl.sum() / max(self.drawn.sum(), 1) * 100:.0f}% of it")
            self.roi_info.setText(txt)
            self.roi_info.setStyleSheet("")
        else:
            self.roi_info.setText("No outline yet.")
            self.roi_info.setStyleSheet(f"color: {tone('warn')};")
        # this channel's puncta, and a line about the other one
        nm = self.cnames[self.k]
        if not roi.any():
            self.p_info.setText("")
            self.other_info.setText("")
            self.coloc_lbl.setText("Draw the outline to see the colocalization.")
            return
        inf = st.get("info") or {}
        n = st["n"]
        if st["method"] == "classifier":
            c = self._clf()
            self.p_info.setText(f"<b>{nm}: {n}</b> punct{'um' if n == 1 else 'a'} (classifier, "
                                f"probability ≥ {st['cut']:.2f})" if c is not None and c.trained
                                else f"{nm}: classifier not trained yet.")
        elif inf.get("sig", 0) and inf["sig"] > 0:
            thr = float(st["p_val"])
            k = (thr - inf["med"]) / inf["sig"]
            tag = "automatic" if st["linked"] else (
                f"automatic would be {inf['med'] + self.params.puncta_k_sigma * inf['sig']:.4g}")
            ut = (f"; upper {st['u_val']:.4g}" if st["upper_on"] else "")
            self.p_info.setText(f"<b>{nm}: {n}</b> punct{'um' if n == 1 else 'a'} - lower "
                                f"threshold {k:.2f} SD above the outline's median ({tag}){ut}")
        o = 1 - self.k
        so = self.cs[o]
        how = ("classifier" if so["method"] == "classifier" else
               "automatic threshold" if so["linked"] else "threshold set by hand")
        self.other_info.setText(f"{self.cnames[o]}: {so['n']} puncta ({how}) - press "
                                f"{o + 1} or click {self.cnames[o]} above to set them.")
        # preview of the colocalization (on the image shown)
        a = self.cs[0]["img"][roi]
        b = self.cs[1]["img"][roi]
        r = CL.pearson(a, b)
        ct = CL.costes_thresholds(a, b, nbins=512)
        if ct["ok"]:
            t1, t2 = CL.manders_above(a, b, ct["t1"], ct["t2"])
            tm = f"tM1 {t1:.2f} · tM2 {t2:.2f}"
        else:
            tm = "Costes thresholds undefined"
        lbl0 = ndi.label(self.cs[0]["fg"])[0]
        lbl1 = ndi.label(self.cs[1]["fg"])[0]
        f0 = CL.object_overlap(lbl0, self.cs[1]["fg"], self.params.object_min_overlap)["fraction"]
        f1 = CL.object_overlap(lbl1, self.cs[0]["fg"], self.params.object_min_overlap)["fraction"]
        pct = lambda f: "-" if f != f else f"{f * 100:.0f}%"
        n0, n1 = self.cnames
        where = ("the projection shown; the results use every slice"
                 if self.prep.get("mode") == "stack" and self.prep.get("n_z", 1) > 1 else "this image")
        self.coloc_lbl.setText(
            f"Pearson r <b>{r:.2f}</b> · {tm}<br>"
            f"{n0} puncta touching {n1} puncta: <b>{pct(f0)}</b><br>"
            f"{n1} puncta touching {n0} puncta: <b>{pct(f1)}</b><br>"
            f"<span style='color:#8a8f98'>Preview on {where}; "
            f"Spearman and Costes' significance test are computed on Accept.</span>")

    def _return_key(self):
        """Return accepts the image - unless a number is being typed, which it enters."""
        from PySide6.QtWidgets import QAbstractSpinBox, QApplication
        w = QApplication.focusWidget()
        if isinstance(w, (QLineEdit, QAbstractSpinBox)):
            w.clearFocus()
            self.canvas.setFocus()
            return
        self._accept()

    def _region_decision(self):
        return {"mask": self.drawn.copy(), "roi": None, "mode": "drawn"}

    def _accept(self):
        if self._timer.isActive():
            self._timer.stop()
            self._redraw()
        if not self.roi.any():
            QMessageBox.warning(self, "Outline", "There is no outline yet. Draw it on the "
                                "image, or Exclude the image.")
            return
        if self.slice_sl is not None and self._slice_timer.isActive():
            self._slice_timer.stop()
            self._load_slice()
        self._save_channel_widgets()
        decision = {"action": "accept", **self._region_decision()}
        decision["outline_how"] = ("automatic, accepted unchanged" if self._drawn_is_auto() else
                                   "automatic, corrected by hand" if self._auto_used else
                                   "drawn by hand")
        chans = []
        for i, st in enumerate(self.cs):
            nm = self.cnames[i]
            if st["method"] == "classifier":
                c = self._clf(i)
                if c is None or not c.trained:
                    QMessageBox.warning(self, "Puncta", f"The {nm} classifier is not trained yet. "
                                        f"Paint {nm} puncta and background and press Train, or "
                                        f"choose Threshold for {nm}.")
                    self._channel_chosen(i)
                    return
                if (st["strokes"] > 0).any() and ((st["strokes"] > 0) & ~st["added"]).any():
                    if QMessageBox.question(
                            self, "Puncta", f"Some {nm} strokes on this image have not been used "
                            f"for training yet. Accept without them? (No: go back and press "
                            f"Train.)") != QMessageBox.Yes:
                        self._channel_chosen(i)
                        return
                chans.append(dict(method="classifier", classifier=c, prob_cut=float(st["cut"]),
                                  puncta=None, upper=None, puncta_method="classifier"))
            else:
                chans.append(dict(puncta=None if st["linked"] else float(st["p_val"]),
                                  upper=float(st["u_val"]) if st["upper_on"] else None,
                                  puncta_method="threshold"))
        decision["channels"] = chans
        self._finish(decision)

    def _exclude(self):
        dlg = QDialog(self)
        dlg.setWindowTitle("Exclude image")
        v = QVBoxLayout(dlg)
        v.addWidget(QLabel(f"Leave {'this image' if self.blind else self.name} out of the results because:"))
        grp = QButtonGroup(dlg)
        reasons = ["out of focus or blurred", "damaged, dying or abnormal cell",
                   "wrong cell or tissue / cell not in the field", "saturated", "too dim",
                   "animal moved"]
        btns = []
        for i, r in enumerate(reasons):
            b = QRadioButton(r)
            b.setChecked(i == 0)
            grp.addButton(b)
            v.addWidget(b)
            btns.append((b, r))
        orow = QHBoxLayout()
        ob = QRadioButton("other:")
        grp.addButton(ob)
        oe = QLineEdit()
        oe.textEdited.connect(lambda _=None: ob.setChecked(True))
        orow.addWidget(ob)
        orow.addWidget(oe, 1)
        v.addLayout(orow)
        from PySide6.QtWidgets import QDialogButtonBox
        bb = QDialogButtonBox()
        ex = bb.addButton("Exclude", QDialogButtonBox.AcceptRole)
        ex.setDefault(True)
        bb.addButton(QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        v.addWidget(bb)
        dlg.setMinimumWidth(420)
        if dlg.exec() != QDialog.Accepted:
            return
        r = oe.text().strip() if ob.isChecked() else next((r for b, r in btns if b.isChecked()), "")
        if not r:
            return
        self._finish({"action": "skip", "reason": r})

    def _ask_stop(self):
        if QMessageBox.question(self, "Stop run", "Stop the run here? Images already accepted "
                                "are saved; the rest are not analysed.") == QMessageBox.Yes:
            self._finish({"action": "stop"})

    def closeEvent(self, e):
        if not self.finished_:
            e.ignore()
            self._ask_stop()
            return
        e.accept()

    def reject(self):                   # Escape
        self._ask_stop()

    def _finish(self, decision):
        if self.finished_:
            return
        self.finished_ = True
        try:
            self.lasso.set_active(False)
            self.close()
            self.deleteLater()
        finally:
            self.done(decision)
