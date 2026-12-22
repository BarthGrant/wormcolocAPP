"""The main window (Qt): five numbered steps, each with a status mark.

1  Add stacks and set conditions   - a drop zone, then a table with thumbnails
2  Channels and microscope         - the two channels compared, each with its optics
3  Analysis                        - deconvolution, what to measure on, outlines
4  Run                             - one main button, a status line, details on demand
5  Results                         - report, Stats, figure panels

Every problem is explained once, in the step it belongs to; the Run step only points
to it.  The analysis itself is the shared ``wormcoloc`` code.
"""

from __future__ import annotations

import datetime
import glob
import json
import os
import sys
import threading
import traceback

from PySide6.QtCore import QByteArray, Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QButtonGroup, QCheckBox,
                               QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFrame,
                               QGridLayout, QHBoxLayout, QHeaderView, QInputDialog,
                               QLabel, QLineEdit, QMainWindow, QMessageBox,
                               QPlainTextEdit, QProgressBar, QPushButton, QRadioButton,
                               QScrollArea, QSizePolicy, QStackedWidget, QTableWidget,
                               QTableWidgetItem, QToolButton, QVBoxLayout, QWidget)

from ..params import Params
from .common import (Bridge, Callout, Collapsible, DropZone, StepCard, ThumbnailMaker,
                     app_icon, colour_dot, style_sheet, thumb_icon, tone)

STACK_EXTS = (".nd", ".stk", ".tif", ".tiff", ".nd2", ".czi", ".lif")
PSF_CHOICES = [("session", "session PSF (file)"), ("theoretical", "theoretical (from optics)"),
               ("blind", "blind, each stack")]
Z_CHOICES = [("stack", "every slice (3-D)"),
             ("slice", "one slice of each stack (chosen for each image)"),
             ("max", "maximum projection"),
             ("plane", "single-plane images (one slice per file, no deconvolution)")]
Z_OLD = {"each": "slice", "sum": "max"}
CUSTOM = "custom (see Advanced settings)"
NUMBER_FIELDS_ZERO_IS_FILE = ("pixel_size_um", "z_step_um")


def _num_ok(text: str, allow_blank=False) -> bool:
    if allow_blank and not text.strip():
        return True
    try:
        float(text)
        return True
    except ValueError:
        return False


class MainWindow(QMainWindow):
    def __init__(self, ctx):
        super().__init__()
        from ..params import MICROSCOPES, microscope_for
        self.ctx = ctx
        self.TITLE = ctx.TITLE
        self.setWindowTitle(self.TITLE)
        self.setWindowIcon(app_icon())
        self.settings = ctx.load_settings()
        self.files, self.units, self.unit_errors = [], [], []
        self.search_dirs, self.cond_override = [], {}
        self.classifiers, self.classifier_paths, self.recorded_path = [None, None], ["", ""], ""
        self._clf_session = {}
        self.psf_file, self.psf_file2 = "", ""
        self._loading = True
        self._running = False
        self._n_bad = 0
        self._rows = []
        self.bridge = Bridge(self)
        self.thumbs = ThumbnailMaker(self)
        self.thumbs.ready.connect(self._thumb_ready)
        lo = self.settings.get("last_results", "")
        self.last_out = lo if lo and os.path.exists(os.path.join(lo, "per_animal.csv")) else ""
        rp = os.path.join(self.last_out, "report.html") if self.last_out else ""
        self.last_report = rp if rp and os.path.exists(rp) else ""
        d = Params().to_dict()
        d.update({k: v for k, v in self.settings.get("params", {}).items() if k in d})
        self.fields = {}
        self.setStyleSheet(style_sheet())
        self._menus()

        root = QWidget()
        rl = QVBoxLayout(root)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)
        self.banner = QFrame()
        self.banner.setObjectName("banner")
        self.banner.hide()
        rl.addWidget(self.banner)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        rl.addWidget(scroll, 1)
        page = QWidget()
        scroll.setWidget(page)
        self.page = QVBoxLayout(page)
        self.page.setContentsMargins(16, 14, 16, 16)
        self.page.setSpacing(12)
        self.setCentralWidget(root)

        self._build_step1()
        self._build_step2(d)
        self._build_step3(d)
        self._build_step4()
        self._build_step5()
        self.page.addStretch(1)

        self._sync_micro()
        _ = (MICROSCOPES, microscope_for)
        self.setAcceptDrops(True)
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.timeout.connect(self._save_now)
        self._loading = False
        if self._z_key() == "plane":            # saved choice: grey out Deconvolve
            self._z_changed()
            self._decon_before_plane = True
        self._fill_table()
        self._validate()
        geo = self.settings.get("qt_geometry")
        if geo:
            try:
                self.restoreGeometry(QByteArray.fromBase64(geo.encode()))
            except Exception:
                pass
        else:
            self.resize(1180, 940)
        self.setMinimumSize(980, 640)
        self.say(f"{self.TITLE} started.")
        QTimer.singleShot(2500, lambda: self._check_updates(quiet=True))

    # =================================================================== #
    # building the steps

    def _field(self, key, d, width=70, blank_zero=False, tip=None):
        e = QLineEdit()
        v = d.get(key, "")
        e.setText("" if blank_zero and not float(v or 0) else (f"{v:g}" if isinstance(v, float) else str(v)))
        if blank_zero:
            e.setPlaceholderText("from file")
        e.setFixedWidth(width)
        tip = tip or self.ctx.TIPS.get(key)
        if tip:
            e.setToolTip(tip)
        e.textChanged.connect(lambda _=None, k=key: self._changed(k))
        self.fields[key] = e
        return e

    @staticmethod
    def _row(*widgets, stretch=True, spacing=8):
        h = QHBoxLayout()
        h.setSpacing(spacing)
        for w in widgets:
            if isinstance(w, str):
                lab = QLabel(w)
                h.addWidget(lab)
            elif w is None:
                h.addSpacing(14)
            else:
                h.addWidget(w)
        if stretch:
            h.addStretch(1)
        return h

    def _build_step1(self):
        c = self.card1 = StepCard(1, "Add stacks and set conditions")
        self.stack = QStackedWidget()
        self.drop = DropZone()
        self.drop.clicked.connect(self.add_folder)
        self.stack.addWidget(self.drop)
        t = self.table = QTableWidget(0, 7)
        t.setHorizontalHeaderLabels(["Condition", "Image", "Channels", "Slices", "Pixel µm",
                                     "z step µm", "Check"])
        t.verticalHeader().hide()
        t.setSelectionBehavior(QAbstractItemView.SelectRows)
        t.setSelectionMode(QAbstractItemView.ExtendedSelection)
        t.setEditTriggers(QAbstractItemView.NoEditTriggers)
        from PySide6.QtCore import QSize
        t.setIconSize(QSize(40, 40))
        t.setAlternatingRowColors(True)
        t.setShowGrid(False)
        t.setWordWrap(False)
        t.verticalHeader().setDefaultSectionSize(46)
        hh = t.horizontalHeader()
        for i, mode in enumerate([QHeaderView.ResizeToContents, QHeaderView.Interactive,
                                  QHeaderView.Interactive, QHeaderView.ResizeToContents,
                                  QHeaderView.ResizeToContents, QHeaderView.ResizeToContents,
                                  QHeaderView.Stretch]):
            hh.setSectionResizeMode(i, mode)
        t.setColumnWidth(1, 250)
        t.setColumnWidth(2, 200)
        t.setMinimumHeight(220)
        t.doubleClicked.connect(lambda _i: self.set_condition())
        self.stack.addWidget(t)
        c.body.addWidget(self.stack)
        b = []
        for txt, fn in (("Add folder…", self.add_folder), ("Add files…", self.add_files),
                        ("Remove", self.remove_files), ("Clear", self.clear_files)):
            btn = QPushButton(txt)
            btn.clicked.connect(fn)
            b.append(btn)
        self.cond_combo = QComboBox()
        self.cond_combo.addItems(["folder", "prefix", "none"])
        self.cond_combo.setCurrentText(self.settings.get("conditions", "folder"))
        self.cond_combo.setToolTip("folder: each image's condition is the name of its folder "
                                   "(e.g. WT_untreated)\nprefix: the part of the file name before "
                                   "the last - or _ (WT-3 → WT)\nnone: set conditions yourself "
                                   "with Set condition")
        self.cond_combo.currentTextChanged.connect(lambda _=None: (self._fill_table(), self._schedule_save()))
        setc = QPushButton("Set condition…")
        setc.clicked.connect(self.set_condition)
        miss = QPushButton("Find missing stacks…")
        miss.clicked.connect(self.find_missing)
        c.body.addLayout(self._row(*b, None, "conditions from", self.cond_combo, setc, miss))
        self.summary = QLabel()
        self.summary.setObjectName("muted")
        self.summary.setWordWrap(True)
        c.body.addWidget(self.summary)
        self.page.addWidget(c)

    def _build_step2(self, d):
        from ..params import MICROSCOPES
        c = self.card2 = StepCard(2, "Channels and microscope")
        self.preset_combo = QComboBox()
        self.preset_combo.setMinimumWidth(260)
        self.preset_combo.setToolTip("A named set of every setting (channel, microscope, "
                                     "deconvolution, puncta) for one kind of experiment, e.g. "
                                     "'RAB-7 intestine' or 'FIRE-pHLy ALM'. Choose one to set "
                                     "them all.")
        self.preset_combo.activated.connect(lambda _i: self._preset_chosen())
        sv = QPushButton("Save as preset…")
        sv.clicked.connect(self._preset_save)
        dl = QPushButton("Delete")
        dl.clicked.connect(self._preset_delete)
        ex = QPushButton("Export…")
        ex.clicked.connect(self.save_preset)
        im = QPushButton("Import…")
        im.clicked.connect(self.load_preset)
        c.body.addLayout(self._row("Experiment preset", self.preset_combo, sv, dl, None, ex, im))
        self._refresh_presets()

        self.sig_combo, self.sig2_combo = QComboBox(), QComboBox()
        self.micro_combo, self.micro2_combo = QComboBox(), QComboBox()
        for k, (cb, mc, key) in enumerate(((self.sig_combo, self.micro_combo, "channel1"),
                                           (self.sig2_combo, self.micro2_combo, "channel2")), start=1):
            cb.setEditable(True)
            cb.setMinimumWidth(170)
            cb.setCurrentText(d[key])
            cb.setToolTip(f"Channel {k} of the pair compared. tM1 and M1 are the share of "
                          f"channel 1's signal that overlaps channel 2, tM2 and M2 the reverse.")
            cb.currentTextChanged.connect(lambda _=None, kk=k: self._channel_changed(kk))
            mc.addItems(list(MICROSCOPES) + [CUSTOM])
            mc.setMinimumWidth(400)
            mc.setToolTip(f"The optics of channel {k}, used to model its point-spread function "
                          f"for deconvolution. It must match the channel.")
            mc.activated.connect(lambda _i, kk=k: self._microscope_chosen(kk))
            c.body.addLayout(self._row(f"Channel {k}", cb, None, "microscope", mc))
        self.dapi_combo = QComboBox()
        self.dapi_combo.setEditable(True)
        self.dapi_combo.setMinimumWidth(140)
        self.dapi_combo.setCurrentText(d["dapi_channel"] or "(none)")
        self.dapi_combo.setToolTip("Intestine only: autofluorescent gut granules seen in the "
                                   "DAPI channel are left out of the measured area.")
        self.dapi_combo.currentTextChanged.connect(lambda _=None: self._changed(""))
        px = self._field("pixel_size_um", d, 70, blank_zero=True)
        dz = self._field("z_step_um", d, 70, blank_zero=True)
        c.body.addLayout(self._row("DAPI (gut granules, optional)", self.dapi_combo, None,
                                   "pixel µm", px, "z step µm", dz))
        self.optics_callout = Callout()
        c.body.addWidget(self.optics_callout)
        self.page.addWidget(c)

    def _build_step3(self, d):
        c = self.card3 = StepCard(3, "Analysis")
        self.decon_cb = QCheckBox("Deconvolve")
        self.decon_cb.setChecked(bool(d["deconvolve"]))
        self.decon_cb.toggled.connect(lambda _=None: self._changed(""))
        self.psf_combo = QComboBox()
        self.psf_combo.addItems([l for _, l in PSF_CHOICES])
        keys = [k for k, _ in PSF_CHOICES]
        self.psf_combo.setCurrentIndex(keys.index(d["psf_mode"]) if d["psf_mode"] in keys else 0)
        self.psf_combo.setToolTip("session PSF: one PSF for the whole imaging session (from "
                                  "beads or a representative stack) - best for comparing "
                                  "conditions.\ntheoretical: computed from the microscope "
                                  "optics.\nblind: estimated from each stack's own puncta.")
        self.psf_combo.currentIndexChanged.connect(lambda _=None: self._changed(""))
        self.psf_file = d["psf_file"] if d["psf_file"] and os.path.exists(d["psf_file"]) else ""
        self.psf_file2 = d["psf_file2"] if d["psf_file2"] and os.path.exists(d["psf_file2"]) else ""
        ch = QPushButton("Choose PSF files…")
        ch.clicked.connect(self.choose_psf)
        mk = QPushButton("Make session PSF…")
        mk.clicked.connect(self.make_psf)
        self.gpu_cb = QCheckBox("use the GPU if there is one")
        self.gpu_cb.setChecked(d.get("gpu", "auto") != "cpu")
        self.gpu_cb.toggled.connect(lambda _=None: self._changed(""))
        c.body.addLayout(self._row(self.decon_cb, None, "PSF", self.psf_combo, ch, mk, None,
                                   self.gpu_cb))
        self.psf_lbl = QLabel()
        self.psf_lbl.setObjectName("muted")
        self.psf_lbl.setWordWrap(True)
        c.body.addWidget(self.psf_lbl)
        self.psf_callout = Callout()
        c.body.addWidget(self.psf_callout)
        self.z_combo = QComboBox()
        self.z_combo.addItems([l for _, l in Z_CHOICES])
        zk = [k for k, _ in Z_CHOICES]
        zp0 = Z_OLD.get(d["z_projection"], d["z_projection"])
        self.z_combo.setCurrentIndex(zk.index(zp0) if zp0 in zk else 0)
        self.z_combo.setToolTip("What colocalization is measured on. Every slice (3-D): every "
                                "voxel inside the outline, through the stack - recommended, since "
                                "a projection overlays puncta from different depths and inflates "
                                "colocalization. One slice: the review window opens on the "
                                "sharpest slice, with a slider to choose another. Maximum "
                                "projection: for comparison with earlier 2-D analyses. Single-plane images: each file "
                                "(or each channel of a file) is one optical section, measured as "
                                "it is, without deconvolution.")
        self.z_combo.currentIndexChanged.connect(lambda _=None: self._z_changed())
        self.auto_cb = QCheckBox("start each outline from an automatic outline of the cell body "
                                 "(you check and correct it)")
        self.auto_cb.setChecked(bool(d.get("auto_outline", False)))
        self.auto_cb.setToolTip("Finds the cell body (e.g. an ALM neuron) and proposes its "
                                "outline; you correct it or redraw it. Tested on ALM touch "
                                "neurons (agreement with hand outlines: Dice 0.87 median), not "
                                "yet on intestine.")
        self.auto_cb.toggled.connect(lambda _=None: self._changed(""))
        c.body.addLayout(self._row("Measure on", self.z_combo, None, self.auto_cb))
        self.blind_cb = QCheckBox("blind review: show the images in random order, without "
                                  "condition or file names")
        self.blind_cb.setChecked(bool(d.get("blind_review", False)))
        self.blind_cb.setToolTip("Guards against unconscious bias while outlining, setting "
                                 "thresholds and excluding images. The results are saved with "
                                 "the real names and conditions as usual. For full blinding, "
                                 "have someone else set up the run, since this window lists "
                                 "the files.")
        self.blind_cb.toggled.connect(lambda _=None: self._changed(""))
        c.body.addLayout(self._row(self.blind_cb))
        rec = QPushButton("Re-use outlines…")
        rec.clicked.connect(self.choose_recorded)
        self.rec_lbl = QLabel("from an earlier run's thresholds.csv")
        self.rec_lbl.setObjectName("muted")
        clf = QPushButton("Load classifiers…")
        clf.clicked.connect(self.load_classifier)
        self.clf_lbl = QLabel("or train one while outlining")
        self.clf_lbl.setObjectName("muted")
        c.body.addLayout(self._row(rec, self.rec_lbl, None, clf, self.clf_lbl))

        adv = QWidget()
        g = QGridLayout(adv)
        g.setContentsMargins(18, 0, 0, 0)
        g.setHorizontalSpacing(8)
        g.setVerticalSpacing(6)
        r = 0
        g.addWidget(QLabel("Optics"), r, 0)
        row = QHBoxLayout()
        for k, lab, w in (("na", "NA", 50), ("n_immersion", "immersion n", 60),
                          ("pinhole_um", "pinhole µm", 50), ("magnification", "magnification", 50),
                          ("crosstalk", "pinhole leak", 44)):
            row.addWidget(QLabel(lab))
            row.addWidget(self._field(k, d, w))
        self.mod_combo = QComboBox()
        self.mod_combo.addItems(["spinning_disk", "widefield"])
        self.mod_combo.setCurrentText(d["modality"])
        self.mod_combo.currentTextChanged.connect(lambda _=None: self._changed("modality"))
        row.addWidget(self.mod_combo)
        row.addStretch(1)
        g.addLayout(row, r, 1)
        r += 1
        g.addWidget(QLabel("Wavelengths"), r, 0)
        g.addLayout(self._row("channel 1 excitation nm", self._field("ex_nm", d, 56),
                              "emission nm", self._field("em_nm", d, 56), None,
                              "channel 2 excitation nm", self._field("ex2_nm", d, 56),
                              "emission nm", self._field("em2_nm", d, 56)), r, 1)
        r += 1
        g.addWidget(QLabel("Deconvolution"), r, 0)
        self.noise_combo = QComboBox()
        self.noise_combo.addItems(["none", "low", "medium", "high"])
        self.noise_combo.setCurrentText(d["noise"])
        self.noise_combo.setToolTip("Regularisation against noise during deconvolution: 'high' "
                                    "for dim, noisy stacks; 'low' or 'none' for bright ones.")
        self.noise_combo.currentTextChanged.connect(lambda _=None: self._changed(""))
        self.reuse_cb = QCheckBox("re-use saved deconvolutions when nothing changed")
        self.reuse_cb.setChecked(bool(d.get("reuse_deconvolutions", True)))
        self.reuse_cb.toggled.connect(lambda _=None: self._changed(""))
        g.addLayout(self._row("iterations", self._field("decon_iterations", d, 44), "noise",
                              self.noise_combo, None, self.reuse_cb), r, 1)
        r += 1
        g.addWidget(QLabel("Puncta"), r, 0)
        g.addLayout(self._row("threshold k·SD", self._field("puncta_k_sigma", d, 44),
                              "min area µm²", self._field("puncta_min_area_um2", d, 56),
                              "background radius µm", self._field("background_radius_um", d, 44),
                              None, "overlap counts from (share of a punctum, 0 = any pixel)",
                              self._field("object_min_overlap", d, 44)), r, 1)
        r += 1
        g.addWidget(QLabel("Costes"), r, 0)
        g.addLayout(self._row("randomizations (0 = off)", self._field("costes_randomizations", d, 50),
                              "block px (0 = the PSF's width)", self._field("costes_block_px", d, 44)), r, 1)
        r += 1
        g.addWidget(QLabel("Outline"), r, 0)
        g.addLayout(self._row("automatic outline leaves out parts thinner than",
                              self._field("auto_outline_width_um", d, 44), "µm"), r, 1)
        self.adv = Collapsible("Advanced settings", adv, opened=False)
        c.body.addWidget(self.adv)
        self.page.addWidget(c)

    def _build_step4(self):
        c = self.card4 = StepCard(4, "Run")
        self.out_edit = QLineEdit(self.settings.get("outdir", ""))
        self.out_edit.setPlaceholderText("choose a folder")
        self.out_edit.textChanged.connect(lambda _=None: self._changed(""))
        ch = QPushButton("Choose…")
        ch.clicked.connect(self.choose_out)
        h = QHBoxLayout()
        h.addWidget(QLabel("Results go in"))
        h.addWidget(self.out_edit, 1)
        h.addWidget(ch)
        c.body.addLayout(h)
        self.newdir_cb = QCheckBox(f"a new dated folder for each run, e.g. "
                                   f"wormcoloc_results_{datetime.date.today().isoformat()} (recommended)")
        self.newdir_cb.setChecked(bool(self.settings.get("new_folder", True)))
        self.newdir_cb.toggled.connect(lambda _=None: self._changed(""))
        c.body.addWidget(self.newdir_cb)
        self.run_btn = QPushButton("Run analysis")
        self.run_btn.setObjectName("primary")
        self.run_btn.setDefault(True)
        self.run_btn.clicked.connect(self.run)
        self.ready_lbl = QLabel()
        self.ready_lbl.setWordWrap(True)
        rr = QHBoxLayout()
        rr.addWidget(self.run_btn)
        rr.addSpacing(12)
        rr.addWidget(self.ready_lbl, 1)
        c.body.addLayout(rr)
        self.prog = QProgressBar()
        self.prog.setTextVisible(False)
        self.prog.setFixedHeight(8)
        self.prog.hide()
        c.body.addWidget(self.prog)
        sr = QHBoxLayout()
        self.status_lbl = QLabel()
        self.status_lbl.setObjectName("muted")
        self.status_lbl.setWordWrap(True)
        self.details_btn = QToolButton()
        self.details_btn.setStyleSheet("QToolButton { border: none; }")
        self.details_btn.setText("Show details ▸")
        self.details_btn.clicked.connect(lambda: self._show_details(not self.log.isVisible()))
        sr.addWidget(self.status_lbl, 1)
        sr.addWidget(self.details_btn)
        c.body.addLayout(sr)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMinimumHeight(160)
        self.log.hide()
        c.body.addWidget(self.log)
        self.page.addWidget(c)

    def _build_step5(self):
        c = self.card5 = StepCard(5, "Results")
        self.report_btn = QPushButton("Open report")
        self.report_btn.clicked.connect(self.open_report)
        st = QPushButton("Open in Stats")
        st.clicked.connect(self.open_stats)
        fp = QPushButton("Make figure panels…")
        fp.clicked.connect(self.figure_panels)
        fo = QPushButton("Show results folder")
        fo.clicked.connect(lambda: self.last_out and self._open_folder(self.last_out))
        self.results_lbl = QLabel()
        self.results_lbl.setObjectName("muted")
        c.body.addLayout(self._row(self.report_btn, st, fp, fo, None, self.results_lbl))
        self.page.addWidget(c)

    def _menus(self):
        mb = self.menuBar()
        fm = mb.addMenu("File")
        for txt, fn, key in (("Add folder…", self.add_folder, "Ctrl+Shift+O"),
                             ("Add files…", self.add_files, "Ctrl+O")):
            a = QAction(txt, self)
            a.setShortcut(QKeySequence(key))
            a.triggered.connect(fn)
            fm.addAction(a)
        fm.addSeparator()
        for txt, fn in (("Export settings to a file…", self.save_preset),
                        ("Import settings from a file…", self.load_preset)):
            a = QAction(txt, self)
            a.triggered.connect(fn)
            fm.addAction(a)
        hm = mb.addMenu("Help")
        a = QAction("Check for updates now", self)
        a.triggered.connect(lambda: self._check_updates(quiet=False))
        hm.addAction(a)
        self.upd_action = QAction("Check for updates at start", self)
        self.upd_action.setCheckable(True)
        self.upd_action.setChecked(self.settings.get("update_check", True))
        self.upd_action.toggled.connect(lambda on: (self.settings.update(update_check=bool(on)),
                                                    self.ctx.save_settings(self.settings)))
        hm.addAction(self.upd_action)
        hm.addSeparator()
        a = QAction("Instructions (README on GitHub)", self)
        a.triggered.connect(lambda: self._open_url(
            "https://github.com/BarthGrant/wormcolocAPP#readme"))
        hm.addAction(a)

    # =================================================================== #
    # values

    def _text(self, key) -> str:
        return self.fields[key].text().strip()

    def _psf_key(self):
        return PSF_CHOICES[max(self.psf_combo.currentIndex(), 0)][0]

    def _z_key(self):
        return Z_CHOICES[max(self.z_combo.currentIndex(), 0)][0]

    def _optics_values(self, k: int = 1) -> dict:
        """The optics of channel k, with its wavelengths in the ex_nm / em_nm keys (as the
        microscope presets name them)."""
        from ..params import OPTICS_FIELDS
        out = {f: self._text(f) for f in OPTICS_FIELDS if f in self.fields}
        if k == 2:
            out["ex_nm"], out["em_nm"] = self._text("ex2_nm"), self._text("em2_nm")
        out["modality"] = self.mod_combo.currentText()
        return out

    def _sync_micro(self):
        from ..params import microscope_for
        for k, mc in ((1, self.micro_combo), (2, self.micro2_combo)):
            mc.setCurrentText(microscope_for(self._optics_values(k)) or CUSTOM)

    def _z_changed(self):
        """Single-plane images are never deconvolved: the Deconvolve box is turned off
        (and restored when another choice is made)."""
        plane = self._z_key() == "plane"
        if plane and self.decon_cb.isEnabled():
            self._decon_before_plane = self.decon_cb.isChecked()
            self.decon_cb.setChecked(False)
            self.decon_cb.setEnabled(False)
            self.decon_cb.setToolTip("Single-plane images are measured without deconvolution "
                                     "(deconvolution needs a z-stack).")
        elif not plane and not self.decon_cb.isEnabled():
            self.decon_cb.setEnabled(True)
            self.decon_cb.setChecked(getattr(self, "_decon_before_plane", True))
            self.decon_cb.setToolTip("")
        self._changed("")

    def params(self) -> Params:
        d = Params().to_dict()
        for k, e in self.fields.items():
            t = type(d[k])
            txt = e.text().strip()
            if k in NUMBER_FIELDS_ZERO_IS_FILE and not txt:
                txt = "0"
            try:
                d[k] = t(float(txt)) if t is int else t(txt)
            except ValueError:
                raise ValueError(f"'{txt}' is not a valid value for {k}")
        dapi = self.dapi_combo.currentText().strip()
        d.update(channel1=self.sig_combo.currentText().strip(),
                 channel2=self.sig2_combo.currentText().strip(),
                 dapi_channel="" if dapi in ("(none)", "") else dapi,
                 modality=self.mod_combo.currentText(), deconvolve=self.decon_cb.isChecked(),
                 psf_mode=self._psf_key(), psf_file=self.psf_file, psf_file2=self.psf_file2,
                 noise=self.noise_combo.currentText(),
                 gpu="auto" if self.gpu_cb.isChecked() else "cpu",
                 reuse_deconvolutions=self.reuse_cb.isChecked(), z_projection=self._z_key(),
                 auto_outline=self.auto_cb.isChecked(),
                 blind_review=self.blind_cb.isChecked(),
                 thresholds_file=self.recorded_path,
                 classifier_file="; ".join(p for p in self.classifier_paths if p))
        return Params(**d)

    def _apply(self, d: dict):
        from ..params import microscope_for
        self._loading = True
        try:
            for k, e in self.fields.items():
                if k in d:
                    v = d[k]
                    if k in NUMBER_FIELDS_ZERO_IS_FILE and not float(v or 0):
                        e.setText("")
                    else:
                        e.setText(f"{v:g}" if isinstance(v, float) else str(v))
            if "channel1" in d:
                self.sig_combo.setCurrentText(d["channel1"])
            if "channel2" in d:
                self.sig2_combo.setCurrentText(d["channel2"])
            if "dapi_channel" in d:
                self.dapi_combo.setCurrentText(d["dapi_channel"] or "(none)")
            if d.get("modality"):
                self.mod_combo.setCurrentText(d["modality"])
            if "deconvolve" in d:
                self.decon_cb.setChecked(bool(d["deconvolve"]))
            keys = [k for k, _ in PSF_CHOICES]
            if d.get("psf_mode") in keys:
                self.psf_combo.setCurrentIndex(keys.index(d["psf_mode"]))
            if d.get("psf_file") and os.path.exists(d["psf_file"]):
                self.psf_file = d["psf_file"]
            if d.get("psf_file2") and os.path.exists(d["psf_file2"]):
                self.psf_file2 = d["psf_file2"]
            if d.get("noise"):
                self.noise_combo.setCurrentText(d["noise"])
            if d.get("gpu"):
                self.gpu_cb.setChecked(d["gpu"] != "cpu")
            if "reuse_deconvolutions" in d:
                self.reuse_cb.setChecked(bool(d["reuse_deconvolutions"]))
            zk = [k for k, _ in Z_CHOICES]
            zp = Z_OLD.get(d.get("z_projection"), d.get("z_projection"))
            if zp in zk:
                self.z_combo.setCurrentIndex(zk.index(zp))
            if "auto_outline" in d:
                self.auto_cb.setChecked(bool(d["auto_outline"]))
            if "blind_review" in d:
                self.blind_cb.setChecked(bool(d["blind_review"]))
        finally:
            self._loading = False
        _ = microscope_for
        self._sync_micro()
        self._fill_table()
        self._validate()
        self._schedule_save()

    # =================================================================== #
    # reacting to changes

    def _changed(self, key: str):
        if self._loading:
            return
        from ..params import OPTICS_FIELDS, microscope_for
        if (key in OPTICS_FIELDS or key in ("modality", "ex2_nm", "em2_nm")) and not getattr(self, "_micro_busy", False):
            _ = microscope_for
            self._sync_micro()
        if key in ("pixel_size_um", "z_step_um", ""):
            self._fill_table()
        self._validate()
        self._schedule_save()

    def _microscope_chosen(self, k: int = 1):
        from ..params import MICROSCOPES
        mc = self.micro_combo if k == 1 else self.micro2_combo
        name = mc.currentText()
        if name in MICROSCOPES:
            self._micro_busy = True
            try:
                for key, v in MICROSCOPES[name].items():
                    if key == "modality":
                        self.mod_combo.setCurrentText(v)
                        continue
                    if k == 2 and key in ("ex_nm", "em_nm"):
                        key = key.replace("_nm", "2_nm")
                    if key in self.fields:
                        self.fields[key].setText(f"{v:g}" if isinstance(v, float) else str(v))
            finally:
                self._micro_busy = False
            self._sync_micro()
            self.say(f"channel {k} microscope: {name}")
        else:
            self.adv.set_open(True)
        self._validate()
        self._schedule_save()

    def _channel_changed(self, k: int = 1):
        from ..params import MICROSCOPES
        if self._loading:
            return
        mc = self.micro_combo if k == 1 else self.micro2_combo
        cur = mc.currentText()
        if cur in MICROSCOPES:
            want = self._preset_for_channel(k)
            if want and want != cur:
                mc.setCurrentText(want)
                self._microscope_chosen(k)
        self._changed("")

    def _schedule_save(self):
        if not self._loading:
            self._save_timer.start(600)

    def _save_now(self):
        try:
            p = self.params().to_dict()
        except ValueError:
            p = None
        if p is not None:
            self.settings["params"] = p
        self.settings.update(outdir=self.out_edit.text().strip(),
                             conditions=self.cond_combo.currentText(),
                             new_folder=self.newdir_cb.isChecked(),
                             qt_geometry=bytes(self.saveGeometry().toBase64()).decode())
        self.ctx.save_settings(self.settings)

    def closeEvent(self, e):
        if self._running and QMessageBox.question(
                self, self.TITLE, "A run is in progress. Quit anyway? Finished images are "
                "saved; the rest are not analysed.") != QMessageBox.Yes:
            e.ignore()
            return
        self._save_now()
        e.accept()

    # =================================================================== #
    # checks and step status

    def _chan_text(self, k: int) -> str:
        return (self.sig_combo if k == 1 else self.sig2_combo).currentText().strip()

    def _channel_colour_now(self, k: int = 1):
        from ..checks import channel_colour, emission_colour
        from ..metamorph import pick_channel
        ch = self._chan_text(k)
        c = channel_colour(ch)
        if c or not self.units:
            return c
        for u in self.units:
            key = ch if ch in u.channels else pick_channel(list(u.channels), ch)
            st = u.channels.get(key) if key else None
            if st is not None and st.wavelength_nm:
                return emission_colour(st.wavelength_nm)
        return None

    def _preset_for_channel(self, k: int = 1) -> str:
        from ..params import MICROSCOPES
        key = {"red": "red", "green": "GFP", "blue": "CFP"}.get(self._channel_colour_now(k) or "")
        return next((n for n in MICROSCOPES if key and key in n), "") if key else ""

    def _optics_problem_k(self, k: int) -> str:
        from ..checks import emission_colour, optics_mismatch
        if not self.decon_cb.isChecked():
            return ""
        ch = self._chan_text(k)
        em = self._text("em_nm" if k == 1 else "em2_nm")
        m = optics_mismatch(ch, em)
        if m:
            return f"channel {k}: {m}"
        file_c, opt_c = self._channel_colour_now(k), emission_colour(em)
        if file_c and opt_c and file_c != opt_c:
            return (f"channel {k} ('{ch}') is {file_c} (from the wavelength recorded in the "
                    f"files), but its optics are set for {opt_c} emission ({em} nm): its PSF, "
                    f"and so its deconvolution, would be wrong")
        return ""

    def _optics_problem(self) -> str:
        return "; ".join(m for m in (self._optics_problem_k(1), self._optics_problem_k(2)) if m)

    def _fix_optics(self):
        for k in (1, 2):
            if self._optics_problem_k(k):
                name = self._preset_for_channel(k)
                if name:
                    (self.micro_combo if k == 1 else self.micro2_combo).setCurrentText(name)
                    self._microscope_chosen(k)
                else:
                    self.adv.set_open(True)

    def _validate(self):
        if self._loading or not hasattr(self, "ready_lbl"):
            return
        bad_fields = []
        for k, e in self.fields.items():
            ok = _num_ok(e.text(), allow_blank=k in NUMBER_FIELDS_ZERO_IS_FILE)
            e.setStyleSheet("" if ok else f"QLineEdit {{ color: {tone('bad')}; }}")
            if not ok:
                bad_fields.append(k)
        # step 1
        n = len(self.units)
        conds = {c for c in self._conditions().values()}
        if not n and not self.unit_errors:
            self.card1.set_status("idle", "add stacks")
        elif self._n_bad:
            self.card1.set_status("bad", f"{self._n_bad} with problems")
        else:
            self.card1.set_status("ok", f"{n} image{'s' if n != 1 else ''} · "
                                        f"{len(conds)} condition{'s' if len(conds) != 1 else ''}")
        # step 2
        m = self._optics_problem()
        names = {c for u in self.units for c in u.channels}
        s1, s2 = self._chan_text(1), self._chan_text(2)
        if m:
            fix = self._preset_for_channel(1 if self._optics_problem_k(1) else 2)
            self.optics_callout.show_message(
                "bad", "⚠  " + m[0].upper() + m[1:],
                ((f"Use {fix.split(' - ')[-1]} optics", self._fix_optics) if fix
                 else ("Open Advanced settings", lambda: self.adv.set_open(True))))
            self.card2.set_status("bad", "optics don't match a channel")
        else:
            self.optics_callout.hide()
            from ..metamorph import pick_channel
            missing = [s_ for s_ in (s1, s2) if names and s_ and not any(
                s_ in u.channels or pick_channel(list(u.channels), s_) for u in self.units)]
            if missing:
                self.card2.set_status("bad", f"no '{missing[0]}' channel")
            elif s1 and s2 and s1 == s2:
                self.card2.set_status("bad", "channel 1 and 2 are the same")
            elif s1 and s2:
                self.card2.set_status("ok", f"{s1} ({self._micro_short(1)}) vs {s2} ({self._micro_short(2)})")
            else:
                self.card2.set_status("idle", "choose the two channels")
        # step 3
        self._update_psf_label()
        p3 = []
        if self.decon_cb.isChecked() and self._psf_key() == "session" and not (self.psf_file and self.psf_file2):
            p3.append("A session PSF is needed for each channel: make them from beads or a "
                      "representative stack, choose the files, or pick the theoretical or blind PSF.")
        adv_bad = [k for k in bad_fields if k not in ("pixel_size_um", "z_step_um")]
        if adv_bad:
            p3.append("Not a number: " + ", ".join(adv_bad) + " (Advanced settings).")
            self.adv.set_open(True)
        if p3:
            self.psf_callout.show_message("bad", "  ".join(p3))
            self.card3.set_status("bad", "needs attention")
        else:
            self.psf_callout.hide()
            how = (dict(PSF_CHOICES)[self._psf_key()].split(" (")[0] if self.decon_cb.isChecked()
                   else "no deconvolution")
            self.card3.set_status("ok", f"{how} · {dict(Z_CHOICES)[self._z_key()]}")
        # step 2 fields (pixel / z)
        if any(k in bad_fields for k in ("pixel_size_um", "z_step_um")):
            self.card2.set_status("bad", "pixel size / z step not a number")
        # step 4
        hard = []
        if not n:
            hard.append("1")
        if self._n_bad and self._n_bad >= n:
            hard.append("1")
        if self.card2.chip.kind == "bad" and not m:
            hard.append("2")
        if self.card3.chip.kind == "bad":
            hard.append("3")
        if not self.out_edit.text().strip():
            hard.append("4")
        hard = sorted(set(hard))
        if self._running:
            self.run_btn.setEnabled(False)
        elif hard:
            self.run_btn.setEnabled(False)
            what = {"1": "add stacks (step 1)", "2": "fix step 2 (channels and microscope)",
                    "3": "fix step 3 (analysis)", "4": "choose where results go"}
            txt = "; ".join(what[h] for h in hard)
            self.ready_lbl.setText("To run: " + txt + ".")
            self.ready_lbl.setStyleSheet(f"color: {tone('bad')};")
            self.card4.set_status("idle", "not ready")
        else:
            self.run_btn.setEnabled(True)
            extra = (f"; {self._n_bad} image(s) with problems will be skipped" if self._n_bad else "")
            if m:
                self.ready_lbl.setText("Step 2 needs attention - you can still run, after a "
                                       "check." + extra)
                self.ready_lbl.setStyleSheet(f"color: {tone('warn')};")
                self.card4.set_status("warn", "ready, with a warning")
            else:
                self.ready_lbl.setText(f"Ready to analyse {n - self._n_bad} image(s){extra}. "
                                       + self._estimate())
                self.ready_lbl.setStyleSheet(f"color: {tone('ok')};")
                self.card4.set_status("ok", "ready")
        # step 5
        self.report_btn.setEnabled(bool(self.last_report))
        if self.last_out:
            self.card5.set_status("ok", os.path.basename(self.last_out.rstrip(os.sep)))
            self.results_lbl.setText(f"last results: {self.last_out}")
        else:
            self.card5.set_status("idle", "no results yet")
            self.results_lbl.setText("")

    def _micro_short(self, k: int = 1) -> str:
        t = (self.micro_combo if k == 1 else self.micro2_combo).currentText()
        t = t.split(" - ")[-1] if " - " in t else t
        return t.split(" (")[0] if t != CUSTOM else "custom optics"

    def _estimate(self) -> str:
        rate = self.settings.get("decon_s_per_mvox_iter")
        if not self.decon_cb.isChecked() or not rate:
            return ""
        try:
            rate *= max(int(float(self._text("decon_iterations"))), 1)
        except ValueError:
            return ""
        from ..metamorph import pick_channel
        sig = self.sig_combo.currentText().strip()
        mvox = 0.0
        for u in self.units:
            ch = sig if sig in u.channels else (pick_channel(list(u.channels), sig) or next(iter(u.channels)))
            st = u.channels.get(ch)
            if st is not None and st.shape_yx:
                mvox += st.n_z * st.shape_yx[0] * st.shape_yx[1] / 1e6
        if not mvox:
            return ""
        sec = rate * mvox * 2                   # two channels
        return (f"Deconvolution: about {sec / 60:.0f} min" if sec >= 90
                else f"Deconvolution: about {sec:.0f} s") + " (less where saved ones are re-used)."

    # =================================================================== #
    # the stack table

    def _refresh_units(self):
        from ..metamorph import collect_inputs, find_units, pick_channel
        self.unit_errors = []
        try:
            self.units = (find_units(collect_inputs(self.files), self.search_dirs,
                                     errors=self.unit_errors) if self.files else [])
        except Exception as exc:
            self.units = []
            self.say(f"could not read the chosen files: {exc}")
        names = []
        for u in self.units:
            for nm in u.channels:
                if nm not in names:
                    names.append(nm)
        self._loading = True
        try:
            cur = [self.sig_combo.currentText(), self.sig2_combo.currentText()]
            cur_dapi = self.dapi_combo.currentText()
            for cb in (self.sig_combo, self.sig2_combo):
                cb.clear()
                cb.addItems(names)
            self.dapi_combo.clear()
            self.dapi_combo.addItems(["(none)"] + names)
            self.sig_combo.setCurrentText(cur[0])
            self.sig2_combo.setCurrentText(cur[1])
            self.dapi_combo.setCurrentText(cur_dapi)
            ok = [bool(names) and (c in names or bool(pick_channel(names, c))) and bool(c) for c in cur]
            if names and not all(ok):
                from ..checks import channel_colour
                non_dapi = [nm for nm in names if "dapi" not in nm.lower() and "405" not in nm]
                green = [nm for nm in non_dapi if channel_colour(nm) == "green"]
                red = [nm for nm in non_dapi if channel_colour(nm) == "red"]
                order = green[:1] + red[:1]
                order += [nm for nm in non_dapi if nm not in order]
                if not ok[0]:
                    self.sig_combo.setCurrentText(order[0] if order else names[0])
                if not ok[1] or self.sig2_combo.currentText() == self.sig_combo.currentText():
                    rest = [nm for nm in order if nm != self.sig_combo.currentText()]
                    self.sig2_combo.setCurrentText(rest[0] if rest else "")
            if names and self.dapi_combo.currentText() in ("(none)", ""):
                dap = [nm for nm in names if "dapi" in nm.lower()]
                if dap:
                    self.dapi_combo.setCurrentText(dap[0])
        finally:
            self._loading = False
        self._channel_changed(1)
        self._channel_changed(2)
        self._fill_table()
        msg = f"{len(self.units)} image(s) in {len(self.files)} chosen file(s)/folder(s)"
        n_nd = sum(1 for p, _ in self.unit_errors if p.lower().endswith(".nd"))
        if n_nd:
            msg += f"; {n_nd} .nd file(s) without their stacks: Find missing stacks…"
        if len(self.unit_errors) > n_nd:
            msg += f"; {len(self.unit_errors) - n_nd} file(s) could not be read"
        self.say(msg)

    def _conditions(self) -> dict:
        from ..batch import group_by_folder, group_by_prefix
        mode = self.cond_combo.currentText()
        srcs = [u.source for u in self.units]
        base = (group_by_folder(srcs) if mode == "folder" else
                group_by_prefix(srcs) if mode == "prefix" else {})
        return {u.label: self.cond_override.get(u.label, base.get(u.source, ""))
                for u in self.units}

    def _unit_check(self, u, px_fb, dz_fb, decon, sig):
        from ..metamorph import pick_channel
        problems, notes = [], []
        names = list(u.channels)
        sigs = sig if isinstance(sig, (tuple, list)) else (sig, "")
        found = []
        for want in sigs:
            ch = (want if want in u.channels else pick_channel(names, want)) if want else None
            if want and not ch:
                problems.append(f"no '{want}' channel")
            found.append(ch)
        if not all(sigs) and len([n for n in names if "dapi" not in n.lower()]) < 2:
            problems.append("only one channel: colocalization needs two")
        ch = found[0] or names[0]
        st = u.channels.get(ch) if ch else next(iter(u.channels.values()))
        if all(found) and found[1] in u.channels and st is not None:
            st2 = u.channels[found[1]]
            if (st.n_z, st.shape_yx) != (st2.n_z, st2.shape_yx) and st.shape_yx and st2.shape_yx:
                problems.append(f"the two channels differ in size ({st.n_z} vs {st2.n_z} slices)")
        if st is not None:
            notes += list(getattr(st, "notes", []))
            if not st.pixel_size_um and not px_fb:
                problems.append("pixel size not in the file: enter it in step 2")
            if decon and st.n_z > 1 and not st.z_step_um and not dz_fb:
                problems.append("z step not in the file: enter it in step 2")
            plane = self._z_key() == "plane"
            if plane and st.n_z > 1:
                problems.append(f"a stack of {st.n_z} slices: for single-plane images give one "
                                f"slice per file, or choose 'one slice of each stack' in step 3")
            elif st.n_z == 1 and not plane:
                notes.append("single plane: measured without deconvolution")
            nd_dir = os.path.dirname(os.path.abspath(u.source))
            elsewhere = {os.path.dirname(os.path.abspath(s.path)) for s in u.channels.values()}
            if u.source.lower().endswith(".nd") and elsewhere != {nd_dir}:
                notes.append("stacks found in " + ", ".join(os.path.basename(e) or e for e in elsewhere))
        return st, problems, notes

    def _fill_table(self):
        if not hasattr(self, "table"):
            return
        from ..colours import colour_map

        def num(k):
            try:
                return float(self._text(k) or 0)
            except ValueError:
                return 0.0
        px_fb, dz_fb = num("pixel_size_um"), num("z_step_um")
        decon, sig = self.decon_cb.isChecked(), (self._chan_text(1), self._chan_text(2))
        conds = self._conditions()
        cmap = colour_map(conds.get(u.label, "") for u in self.units)
        rows = []
        for path, exc in self.unit_errors:
            rows.append((0, dict(cond="", image=os.path.basename(path), chans="", nz="", px="",
                                 dz="", status=("stacks not found: " if path.lower().endswith(".nd")
                                                else "cannot read: ") + str(exc),
                                 kind="bad"), ("error", path)))
        for u in self.units:
            st, problems, notes = self._unit_check(u, px_fb, dz_fb, decon, sig)
            px = (f"{st.pixel_size_um:.4g}" if st is not None and st.pixel_size_um else
                  (f"{px_fb:g}*" if px_fb else "?"))
            dz = (f"{st.z_step_um:.3g}" if st is not None and st.z_step_um else
                  ("-" if st is not None and st.n_z == 1 else (f"{dz_fb:g}*" if dz_fb else "?")))
            kind = "bad" if problems else ("warn" if notes else "ok")
            status = "; ".join(problems) if problems else ("ok" + ("  ·  " + "; ".join(notes) if notes else ""))
            rows.append((0 if problems else 1,
                         dict(cond=conds.get(u.label, ""), image=u.label, chans=", ".join(u.channels),
                              nz=str(st.n_z if st is not None else ""), px=px, dz=dz,
                              status=status, kind=kind, stack=st), ("unit", u)))
        rows.sort(key=lambda t: t[0])
        t = self.table
        t.setRowCount(len(rows))
        self._rows = []
        n_bad = 0
        for i, (_, r, ref) in enumerate(rows):
            self._rows.append(ref)
            cells = [r["cond"] or "-", r["image"], r["chans"], r["nz"], r["px"], r["dz"]]
            for j, v in enumerate(cells):
                it = QTableWidgetItem(v)
                if j in (3, 4, 5):
                    it.setTextAlignment(Qt.AlignCenter)
                t.setItem(i, j, it)
            if r["cond"]:
                t.item(i, 0).setIcon(colour_dot(cmap.get(r["cond"], "#9aa0a6"), 7))
            mark = {"bad": "!  ", "warn": "•  ", "ok": "✓  "}[r["kind"]]
            sit = QTableWidgetItem(mark + r["status"])
            from PySide6.QtGui import QColor
            sit.setForeground(QColor(tone({"ok": "ok", "warn": "warn", "bad": "bad"}[r["kind"]])))
            sit.setToolTip(r["status"])
            t.setItem(i, 6, sit)
            if r.get("stack") is not None:
                key = self._thumb_key(r["stack"])
                t.item(i, 1).setData(Qt.UserRole, key)
                if key in self.thumbs.cache:
                    t.item(i, 1).setIcon(thumb_icon(self.thumbs.cache[key]))
                else:
                    self.thumbs.request(key, r["stack"])
            n_bad += r["kind"] == "bad"
        self._n_bad = n_bad
        self.stack.setCurrentIndex(1 if rows else 0)
        groups = {}
        for c in conds.values():
            groups[c or "(none)"] = groups.get(c or "(none)", 0) + 1
        txt = ""
        if rows:
            txt = f"{len(self.units)} image(s)"
            if groups:
                txt += "  ·  " + ", ".join(f"{c} ({k})" for c, k in groups.items())
            if n_bad:
                txt += f"  ·  {n_bad} with problems, listed first - they would be skipped"
            if any(r["px"].endswith("*") or r["dz"].endswith("*") for _, r, _ in rows):
                txt += "  ·  * = from step 2's pixel / z step"
            txt += "  ·  double-click a row to set its condition"
        self.summary.setText(txt)
        self._validate()

    @staticmethod
    def _thumb_key(st) -> str:
        return f"{st.path}|{getattr(st, 'member', '')}|{st.channel}"

    def _thumb_ready(self, key, img):
        for i in range(self.table.rowCount()):
            it = self.table.item(i, 1)
            if it is not None and it.data(Qt.UserRole) == key:
                it.setIcon(thumb_icon(img))

    def _selected_units(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        return [self._rows[r][1] for r in rows if r < len(self._rows) and self._rows[r][0] == "unit"]

    def set_condition(self):
        sel = self._selected_units()
        if not sel:
            self.say("select one or more images in the table first, then Set condition "
                     "(or double-click a row)")
            return
        cur = self._conditions().get(sel[0].label, "")
        name, ok = QInputDialog.getText(self, "Condition", f"Condition (genotype, treatment) "
                                        f"for the {len(sel)} selected image(s):", text=cur)
        if not ok:
            return
        for u in sel:
            self.cond_override[u.label] = name.strip()
        self._fill_table()

    def find_missing(self):
        d = QFileDialog.getExistingDirectory(self, "Folder that holds the missing stack files")
        if not d:
            return
        before = len(self.unit_errors)
        if d not in self.search_dirs:
            self.search_dirs.append(d)
        self._refresh_units()
        self.say(f"looked in {d}: {before - len(self.unit_errors)} of {before} file(s) now found")

    def _add_paths(self, paths):
        new = [p for p in paths if (os.path.isdir(p) or p.lower().endswith(STACK_EXTS))
               and p not in self.files]
        if new:
            self.files += new
            self._refresh_units()
        elif paths:
            self.say("nothing to add: use folders or .nd, .stk, .tif, .nd2, .czi or .lif files")

    def add_files(self):
        fs, _ = QFileDialog.getOpenFileNames(self, "Image stacks", self.settings.get("last_in", ""),
                                             "Image stacks (*.nd *.stk *.STK *.tif *.TIF *.tiff "
                                             "*.nd2 *.czi *.lif);;All files (*)")
        if fs:
            self.settings["last_in"] = os.path.dirname(fs[0])
            self._add_paths(fs)

    def add_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Folder of image stacks (one per condition, "
                                             "or a folder holding them)",
                                             self.settings.get("last_in", ""))
        if d:
            self.settings["last_in"] = os.path.dirname(d)
            self._add_paths([d])

    def remove_files(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        sel = [self._rows[r] for r in rows if r < len(self._rows)]
        drop, drop_paths = set(), set()
        for kind, x in sel:
            if kind == "unit":
                drop.add(x.source)
                drop_paths |= {os.path.abspath(s.path) for s in x.channels.values()}
            else:
                drop.add(x)
        self.files = [f for f in self.files if f not in drop and os.path.abspath(f) not in drop_paths]
        if any(os.path.isdir(f) for f in self.files) and sel:
            self.say("images inside an added folder come back with the folder; remove the "
                     "folder, or leave them out in Stats")
        self._refresh_units()

    def clear_files(self):
        self.files, self.cond_override, self.search_dirs = [], {}, []
        self._refresh_units()

    def choose_out(self):
        d = QFileDialog.getExistingDirectory(self, "Where results go", self.out_edit.text())
        if d:
            self.out_edit.setText(d)

    # drag and drop anywhere on the window
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
            self.drop.set_hover(True)

    def dragLeaveEvent(self, e):
        self.drop.set_hover(False)

    def dropEvent(self, e):
        self.drop.set_hover(False)
        paths = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        self._add_paths(paths)

    # =================================================================== #
    # PSF, re-use, presets

    def _update_psf_label(self):
        k = self._psf_key()
        if k == "session":
            parts = []
            for n, f in ((self._chan_text(1) or "channel 1", self.psf_file),
                         (self._chan_text(2) or "channel 2", self.psf_file2)):
                if f:
                    try:
                        from ..deconv import load_psf
                        parts.append(f"{n}: {load_psf(f).describe()}")
                    except Exception as exc:
                        parts.append(f"{n}: {os.path.basename(f)} cannot be read ({exc})")
                else:
                    parts.append(f"{n}: no session PSF yet")
            txt = "  ·  ".join(parts)
        elif k == "theoretical":
            txt = ("computed from each channel's optics for each stack's pixel size and z step")
        else:
            txt = ("estimated from each stack's own puncta, each channel separately; quick, but "
                   "for comparing conditions a session PSF is safer")
        self.psf_lbl.setText(txt)

    def _ask_channel(self, what: str) -> int:
        """1 or 2 (0 = cancelled): which channel ``what`` is for."""
        items = [f"channel 1: {self._chan_text(1) or '?'}", f"channel 2: {self._chan_text(2) or '?'}"]
        v, ok = QInputDialog.getItem(self, what, f"{what} for:", items, 0, False)
        return (items.index(v) + 1) if ok else 0

    def choose_psf(self):
        k = self._ask_channel("Session PSF")
        if not k:
            return
        p, _ = QFileDialog.getOpenFileName(self, f"Session PSF for channel {k}", "", "PSF (*.tif *.tiff)")
        if not p:
            return
        try:
            from ..deconv import load_psf
            load_psf(p)
        except Exception as exc:
            QMessageBox.critical(self, self.TITLE, str(exc))
            return
        if k == 1:
            self.psf_file = p
        else:
            self.psf_file2 = p
        self.psf_combo.setCurrentIndex(0)
        self._changed("")

    def make_psf(self):
        k = self._ask_channel("Make session PSF")
        if not k:
            return
        ans = QMessageBox.question(
            self, "Make session PSF", f"Channel {k}: make the PSF from a bead stack?\n\nYes: "
            "beads (sub-resolution beads, e.g. 100 nm, imaged like your samples, in this "
            "channel's colour).\nNo: from a representative stack of your samples, using its own "
            "small puncta (blind estimate).",
            QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel)
        if ans == QMessageBox.Cancel:
            return
        kind = "beads" if ans == QMessageBox.Yes else "blind"
        src, _ = QFileDialog.getOpenFileName(
            self, "Bead stack" if kind == "beads" else "Representative stack (many small, "
            "separate puncta)", "", "Image stacks (*.nd *.stk *.STK *.tif *.TIF *.tiff *.nd2 "
            "*.czi *.lif)")
        if not src:
            return
        bead_nm = 100.0
        if kind == "beads":
            v, ok = QInputDialog.getDouble(self, "Bead size", "Bead diameter (nm):", 100, 10, 1000, 0)
            bead_nm = v if ok else 100.0
        try:
            params = self.params().for_channel(k)
        except ValueError as exc:
            QMessageBox.critical(self, self.TITLE, str(exc))
            return
        self.say(f"making a session PSF for channel {k} ({kind}) from {os.path.basename(src)}…")
        self._status("making a session PSF…", "busy")

        def work():
            try:
                r = self.ctx.make_session_psf(src, params, kind,
                                              params.signal_channel if kind == "blind" else "", bead_nm)
            except Exception as exc:
                self.say(f"could not make the PSF: {exc}")
                self.bridge.call(lambda m=str(exc): QMessageBox.critical(self, self.TITLE, m))
                self._status("", "idle")
                return
            self.bridge.call(lambda: self._save_psf(r, k))
        threading.Thread(target=work, daemon=True).start()

    def _save_psf(self, r, k=1):
        from ..deconv import save_psf
        self._status("", "idle")
        if QMessageBox.question(self, "Session PSF", r["summary"] + f"\n\nSave this PSF and use "
                                f"it for channel {k}?") != QMessageBox.Yes:
            return
        p, _ = QFileDialog.getSaveFileName(self, "Save session PSF", r["record"].name + ".tif",
                                           "PSF (*.tif)")
        if not p:
            return
        save_psf(r["record"], p)
        if k == 1:
            self.psf_file = p
        else:
            self.psf_file2 = p
        self.psf_combo.setCurrentIndex(0)
        self._changed("")
        self.say(f"session PSF for channel {k} saved: {p}\n  {r['summary']}")

    def choose_recorded(self):
        p, _ = QFileDialog.getOpenFileName(self, "thresholds.csv of an earlier run", "",
                                           "thresholds.csv (*.csv)")
        if p:
            self.recorded_path = p
            self.rec_lbl.setText(f"outlines re-used from {p} (others are drawn)")

    def load_classifier(self):
        k = self._ask_channel("Puncta classifier")
        if not k:
            return
        p, _ = QFileDialog.getOpenFileName(self, f"Saved classifier for channel {k}", "",
                                           "classifier (*.joblib)")
        if not p:
            return
        try:
            from ..classifier import PunctaClassifier
            c = PunctaClassifier.load(p)
        except Exception as exc:
            QMessageBox.critical(self, self.TITLE, str(exc))
            return
        self.classifiers[k - 1] = c
        self.classifier_paths[k - 1] = p
        self._clf_session[f"clf{k}"] = c
        self._clf_session[f"method{k}"] = "classifier"
        self.clf_lbl.setText("; ".join(f"channel {i + 1}: {os.path.basename(q)}"
                                       for i, q in enumerate(self.classifier_paths) if q))

    def _presets(self) -> dict:
        return dict(self.settings.get("presets", {}))

    def _refresh_presets(self):
        names = sorted(self._presets(), key=str.lower)
        cur = self.preset_combo.currentText()
        self.preset_combo.blockSignals(True)
        self.preset_combo.clear()
        if names:
            self.preset_combo.addItem("")
            self.preset_combo.addItems(names)
            self.preset_combo.setCurrentText(cur if cur in names else "")
        else:
            self.preset_combo.addItem("(none saved yet)")
        self.preset_combo.blockSignals(False)

    def _preset_chosen(self):
        name = self.preset_combo.currentText()
        d = self._presets().get(name)
        if d:
            self._apply(d)
            self.say(f"preset '{name}' applied")

    def _preset_save(self):
        try:
            p = self.params().to_dict()
        except ValueError as exc:
            QMessageBox.critical(self, self.TITLE, str(exc))
            return
        cur = self.preset_combo.currentText()
        name, ok = QInputDialog.getText(self, "Save preset", "Name for these settings (e.g. "
                                        "'RAB-7 intestine', 'FIRE-pHLy ALM'):",
                                        text=cur if cur in self._presets() else "")
        if not ok or not name.strip():
            return
        name = name.strip()
        for k in ("thresholds_file", "classifier_file"):
            p.pop(k, None)
        pr = self._presets()
        if name in pr and QMessageBox.question(self, self.TITLE, f"Replace the preset "
                                               f"'{name}'?") != QMessageBox.Yes:
            return
        pr[name] = p
        self.settings["presets"] = pr
        self.ctx.save_settings(self.settings)
        self._refresh_presets()
        self.preset_combo.setCurrentText(name)
        self.say(f"preset '{name}' saved (File > Export settings shares it with others)")

    def _preset_delete(self):
        name = self.preset_combo.currentText()
        pr = self._presets()
        if name in pr and QMessageBox.question(self, self.TITLE, f"Delete the preset "
                                               f"'{name}'?") == QMessageBox.Yes:
            del pr[name]
            self.settings["presets"] = pr
            self.ctx.save_settings(self.settings)
            self._refresh_presets()

    def save_preset(self):
        from ..presets import save_preset
        try:
            params = self.params()
        except ValueError as exc:
            QMessageBox.critical(self, self.TITLE, str(exc))
            return
        p, _ = QFileDialog.getSaveFileName(self, "Export settings", "wormcoloc_settings.json",
                                           "settings (*.json)")
        if p:
            save_preset(p, params)
            self.say(f"settings saved to {p}")

    def load_preset(self):
        from ..presets import load_preset
        p, _ = QFileDialog.getOpenFileName(self, "Import settings", "", "settings (*.json)")
        if not p:
            return
        try:
            d, _ = load_preset(p)
        except Exception as exc:
            QMessageBox.critical(self, self.TITLE, str(exc))
            return
        self._apply(d)
        self.say(f"settings loaded from {p}")

    # =================================================================== #
    # status, log, notifications

    def say(self, msg: str):
        def put():
            self.log.appendPlainText(msg)
        if threading.current_thread() is threading.main_thread():
            put()
        else:
            self.bridge.call(put)

    def _status(self, text: str, kind: str = "muted"):
        def put():
            self.status_lbl.setText(text)
            self.status_lbl.setStyleSheet(f"color: {tone(kind)};")
        if threading.current_thread() is threading.main_thread():
            put()
        else:
            self.bridge.call(put)

    def _show_details(self, on: bool):
        self.log.setVisible(on)
        self.details_btn.setText("Hide details ▾" if on else "Show details ▸")
        if on:
            self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())

    def _notify(self, title, msg):
        import subprocess
        try:
            if sys.platform == "darwin":
                t = msg.replace('"', "'")
                subprocess.Popen(["osascript", "-e", f'display notification "{t}" with title '
                                  f'"{self.ctx.APP_NAME}" subtitle "{title}" sound name "Glass"'])
            elif sys.platform.startswith("win"):
                import winsound
                winsound.MessageBeep(winsound.MB_ICONASTERISK)
        except Exception:
            pass

        def front():
            QApplication.alert(self)
            self.showNormal()
            self.raise_()
            self.activateWindow()
        self.bridge.call(front)

    def _open_url(self, url):
        import webbrowser
        webbrowser.open(url)

    def _open_folder(self, path):
        import subprocess
        try:
            if sys.platform == "darwin":
                subprocess.Popen(["open", path])
            elif sys.platform.startswith("win"):
                os.startfile(path)
            else:
                subprocess.Popen(["xdg-open", path])
        except Exception:
            pass

    # =================================================================== #
    # updates

    def _check_updates(self, quiet: bool):
        import time
        if quiet:
            if not self.settings.get("update_check", True):
                return
            last = float(self.settings.get("update_checked_at", 0) or 0)
            if time.time() - last < 20 * 3600:
                cached = self.settings.get("update_latest")
                if cached:
                    self._offer_update(cached, quiet=True)
                return

        def work():
            from ..update import latest_release
            try:
                info = latest_release()
            except Exception as exc:
                if not quiet:
                    self.bridge.call(lambda m=str(exc): QMessageBox.information(
                        self, self.TITLE, f"Could not check for updates ({m}). The latest "
                        f"version is always at github.com/BarthGrant/wormcolocAPP/releases"))
                return
            self.settings.update(update_checked_at=time.time(), update_latest=info)
            self.ctx.save_settings(self.settings)
            self.bridge.call(lambda: self._offer_update(info, quiet))
        threading.Thread(target=work, daemon=True).start()

    def _offer_update(self, info: dict, quiet: bool):
        from .. import __version__
        from ..update import newer_than
        v = info.get("version", "")
        if not newer_than(__version__, v):
            if not quiet:
                QMessageBox.information(self, self.TITLE, f"You have the latest version ({__version__}).")
            return
        if quiet and self.settings.get("update_skip") == v:
            return
        lay = self.banner.layout()
        if lay is None:
            lay = QHBoxLayout(self.banner)
            lay.setContentsMargins(16, 8, 16, 8)
        while lay.count():
            w = lay.takeAt(0).widget()
            if w:
                w.deleteLater()
        lab = QLabel(f"<b>Version {v} is available</b> (you have {__version__}).")
        lay.addWidget(lab)
        dl = QPushButton("Download")
        dl.setToolTip("Quit this app, then open the new one (on a Mac: unzip it; the first "
                      "time, right-click > Open).")
        dl.clicked.connect(lambda: self._open_url(info.get("download") or info.get("url")))
        wn = QPushButton("What's new")
        wn.clicked.connect(lambda: self._open_url(info.get("url")))
        later = QPushButton("Later")
        later.clicked.connect(self.banner.hide)
        skip = QPushButton("Skip this version")
        skip.clicked.connect(lambda: (self.settings.update(update_skip=v),
                                      self.ctx.save_settings(self.settings), self.banner.hide()))
        lay.addWidget(dl)
        lay.addWidget(wn)
        lay.addStretch(1)
        lay.addWidget(later)
        lay.addWidget(skip)
        self.banner.show()

    # =================================================================== #
    # running

    def _confirm_run(self, params) -> bool:
        from collections import Counter
        conds = Counter(c or "(none)" for c in self._conditions().values())
        pxs = sorted({f"{st.pixel_size_um:.4g}" for u in self.units for st in u.channels.values()
                      if st.pixel_size_um})
        zs = sorted({f"{st.z_step_um:.3g}" for u in self.units for st in u.channels.values()
                     if st.z_step_um and st.n_z > 1})
        lines = [("Images", f"{len(self.units) - self._n_bad} to analyse"
                  + (f" ({self._n_bad} with problems skipped)" if self._n_bad else "")),
                 ("Conditions", ", ".join(f"{c} ({k})" for c, k in conds.items())),
                 ("Channels", f"1: {params.channel1 or '(first)'}  ·  2: {params.channel2 or '(second)'}"),
                 ("Microscope", f"1: {self.micro_combo.currentText()}\n2: {self.micro2_combo.currentText()}"),
                 ("Pixel / z step", f"{', '.join(pxs) or '?'} µm / {', '.join(zs) or '-'} µm"),
                 ("Deconvolution", (f"{dict(PSF_CHOICES)[params.psf_mode]}, "
                                    f"{params.decon_iterations} iterations, noise {params.noise}"
                                    if params.deconvolve else "off")),
                 ("Time", self._estimate() or "estimated after the first run on this computer"),
                 ("Measure on", dict(Z_CHOICES)[params.z_projection]),
                 ("Measures", "Pearson, Spearman, Costes thresholds with tM1/tM2 and the "
                              "significance test, M1/M2 with your puncta, and puncta overlap"),
                 ("Outlines", "automatic outline proposed, you check each" if params.auto_outline
                  else "drawn by hand on each image")]
        if params.blind_review:
            lines.append(("Review", "blind: random order, condition and file names hidden"))
        if len(pxs) > 1 or len(zs) > 1:
            lines.append(("Note", "the stacks differ in pixel size or z step: compare intensities "
                                  "only between stacks taken alike"))
        m = self._optics_problem()
        dlg = QDialog(self)
        dlg.setWindowTitle("Ready to run")
        v = QVBoxLayout(dlg)
        v.setContentsMargins(20, 18, 20, 16)
        t = QLabel("Check before the run starts")
        t.setStyleSheet("font-size: 16px; font-weight: 600;")
        v.addWidget(t)
        g = QGridLayout()
        g.setHorizontalSpacing(16)
        g.setVerticalSpacing(6)
        for i, (k, val) in enumerate(lines):
            kl = QLabel(k)
            kl.setObjectName("muted")
            vl = QLabel(val)
            vl.setWordWrap(True)
            g.addWidget(kl, i, 0, Qt.AlignTop)
            g.addWidget(vl, i, 1)
        v.addLayout(g)
        if m:
            w = QLabel("⚠  " + m[0].upper() + m[1:])
            w.setWordWrap(True)
            w.setStyleSheet(f"color: {tone('bad')}; margin-top: 8px;")
            v.addWidget(w)
        bb = QDialogButtonBox()
        res = {"go": False, "fix": False}
        if m and (self._preset_for_channel(1) or self._preset_for_channel(2)):
            fixb = bb.addButton("Fix the optics and run", QDialogButtonBox.AcceptRole)
            anyb = bb.addButton("Run anyway", QDialogButtonBox.AcceptRole)
            fixb.setDefault(True)
            fixb.clicked.connect(lambda: res.update(fix=True))
            _ = anyb
        else:
            ok = bb.addButton("Run", QDialogButtonBox.AcceptRole)
            ok.setDefault(True)
        bb.addButton(QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        v.addWidget(bb)
        dlg.setMinimumWidth(560)
        if dlg.exec() != QDialog.Accepted:
            return False
        if res["fix"]:
            self._fix_optics()
        return True

    def _choose_results_folder(self, base: str, sources: list):
        base = os.path.abspath(os.path.expanduser(base))
        os.makedirs(base, exist_ok=True)

        def state(d):
            try:
                with open(os.path.join(d, "run_state.json")) as fh:
                    return json.load(fh)
            except Exception:
                return None

        def counts(d):
            n_dec = len(glob.glob(os.path.join(d, "deconvolved", "*_deconvolved.tif")))
            n_out = 0
            tp = os.path.join(d, "thresholds.csv")
            if os.path.exists(tp):
                with open(tp, encoding="utf-8-sig") as fh:
                    n_out = max(sum(1 for _ in fh) - 1, 0)
            return n_dec, n_out

        def ask_continue(d):
            n_dec, n_out = counts(d)
            if not (n_dec or n_out):
                return True
            box = QMessageBox(self)
            box.setWindowTitle(self.TITLE)
            box.setText(f"{os.path.basename(d) or d} already has results for some of these stacks: "
                        f"{n_dec} deconvolved stack(s) and {n_out} drawn outline(s).")
            box.setInformativeText("Continue there (re-use them and draw only the missing "
                                   "outlines), or start again in a new folder?")
            cont = box.addButton("Continue there", QMessageBox.AcceptRole)
            new = box.addButton("New folder", QMessageBox.DestructiveRole)
            box.addButton(QMessageBox.Cancel)
            box.setDefaultButton(cont)
            box.exec()
            if box.clickedButton() is cont:
                return True
            if box.clickedButton() is new:
                return False
            return None

        if not self.newdir_cb.isChecked():
            st = state(base)
            if st and set(st.get("sources", [])) & set(sources):
                ans = ask_continue(base)
                if ans is None:
                    return None, None
                if ans:
                    return base, True
            else:
                ours = {"deconvolved", "images", "rois", "classifiers", "per_animal.csv",
                        "per_object.csv", "thresholds.csv", "report.html", "run_settings.txt",
                        "run_state.json", "methods.txt", "excluded.csv", "figure_panels",
                        ".DS_Store"}
                other = [f for f in os.listdir(base) if f not in ours and not f.startswith(".")]
                if other and QMessageBox.question(
                        self, self.TITLE, f"{base} already holds {len(other)} other file(s) or "
                        f"folder(s) (e.g. {other[0]}). Results will be added among them, and Stats "
                        f"may pick up other result tables in its subfolders.\n\nWrite here anyway? "
                        f"(No: tick 'a new dated folder for each run' instead.)") != QMessageBox.Yes:
                    return None, None
                return base, False
        cands = []
        for d in glob.glob(os.path.join(base, "wormcoloc_results_*")):
            st = state(d)
            if st and set(st.get("sources", [])) & set(sources):
                cands.append((os.path.getmtime(os.path.join(d, "run_state.json")), d))
        if cands:
            d = max(cands)[1]
            ans = ask_continue(d)
            if ans is None:
                return None, None
            if ans:
                return d, True
        stamp = datetime.date.today().isoformat()
        d = os.path.join(base, f"wormcoloc_results_{stamp}")
        k = 2
        while os.path.exists(d):
            d = os.path.join(base, f"wormcoloc_results_{stamp}_{k}")
            k += 1
        os.makedirs(d)
        return d, False

    def run(self):
        from ..batch import RunStopped, read_thresholds, run_batch
        self._fill_table()
        if not self.run_btn.isEnabled():
            return
        try:
            params = self.params()
        except ValueError as exc:
            QMessageBox.critical(self, self.TITLE, str(exc))
            return
        if not self._confirm_run(params):
            return
        params = self.params()                       # the optics may have been fixed
        base = self.out_edit.text().strip()
        sources = sorted({os.path.abspath(u.source) for u in self.units})
        outdir, cont = self._choose_results_folder(base, sources)
        if outdir is None:
            return
        recorded = {}
        tp = os.path.join(outdir, "thresholds.csv")
        if os.path.exists(tp):
            if cont:
                recorded.update(read_thresholds(tp))
            else:
                os.replace(tp, os.path.join(outdir, f"thresholds_before_"
                                                    f"{datetime.datetime.now():%Y-%m-%d_%H%M}.csv"))
        if self.recorded_path:
            try:
                recorded.update(read_thresholds(self.recorded_path))
            except Exception as exc:
                QMessageBox.critical(self, self.TITLE, f"could not read {self.recorded_path}: {exc}")
                return
        conds = self._conditions()
        try:
            with open(os.path.join(outdir, "run_state.json"), "w") as fh:
                json.dump({"app": self.TITLE, "started": datetime.datetime.now().isoformat(timespec="seconds"),
                           "sources": sources, "inputs": self.files, "search_dirs": self.search_dirs,
                           "conditions": conds}, fh, indent=1)
        except OSError:
            pass
        self._run_params = params
        self._run_conds = conds
        self._save_now()
        self._running = True
        self.prog.setRange(0, 1000)
        self.prog.setValue(0)
        self.prog.show()
        self.card4.set_status("busy", "running")
        self.ready_lbl.setText("")
        self._validate()
        self.say(f"\nresults: {outdir}" + (f"  (continuing: {len(recorded)} outline(s) re-used)"
                                           if recorded and cont else ""))
        self._status("starting…", "busy")

        def phase(name, seconds, info=None):
            mv = (info or {}).get("mvox", 0)
            if name == "deconvolved" and mv > 1 and seconds > 5:
                self.settings["decon_s_per_mvox_iter"] = round(
                    seconds / mv / max(params.decon_iterations, 1), 5)
                self.ctx.save_settings(self.settings)
            if name == "deconvolved" and seconds > 20:
                self._notify("Deconvolution finished", "All stacks are deconvolved - time to "
                             "draw the outlines.")

        def work():
            try:
                res = run_batch(self.files, params, outdir, progress=self._progress,
                                on_warning=lambda m: self.say("WARNING: " + m),
                                review=self._review_from_worker, thresholds=recorded,
                                classifier=self.classifiers, decon_progress=self._decon_progress,
                                search_dirs=self.search_dirs, conditions_by_label=conds,
                                on_phase=phase)
                n_ok, n_sk = len(res["rows"]), len(res["skipped"])
                self.say(f"\nanalysed {n_ok}, skipped {n_sk}; results in {outdir}")
                self.last_out, self.last_report = outdir, res.get("report", "")
                self.settings["last_results"] = outdir
                self.ctx.save_settings(self.settings)
                n_bad = sum(1 for r in res["rows"] if (r.get("qc_n_bad") or 0) > 0)
                txt = f"Done: {n_ok} image(s) analysed" + (f", {n_sk} skipped" if n_sk else "")
                if n_bad:
                    txt += f"; {n_bad} with quality problems (red in the report)"
                self._status(txt, "warn" if n_bad else "ok")
                if self.last_report and self.settings.get("open_report", True):
                    self.bridge.call(self.open_report)
            except RunStopped:
                self.say("run stopped before any image was analysed; the deconvolutions are "
                         "saved, so the next run into the same folder starts with the outlines")
                self._status("Stopped. Deconvolutions are saved for the next run.", "warn")
                self.last_out = outdir
            except RuntimeError as exc:
                self.say(f"\nNOTHING ANALYSED: {exc}")
                self._status(f"Nothing analysed: {exc}", "bad")
                self.bridge.call(lambda m=str(exc): QMessageBox.critical(
                    self, self.TITLE, f"No image could be analysed.\n\n{m}"))
            except Exception:
                self.say("ERROR:\n" + traceback.format_exc())
                self._status("Error - see the details below.", "bad")
                self.bridge.call(lambda: self._show_details(True))
            finally:
                def done():
                    self._running = False
                    self.prog.hide()
                    self._validate()
                self.bridge.call(done)
        threading.Thread(target=work, daemon=True).start()

    def _progress(self, i, n, name):
        self._cur_unit, self._n_units = i, max(n, 1)
        self.bridge.call(lambda: self.prog.setValue(int(1000 * i / max(n, 1))))
        if name.startswith("deconvolved"):
            self.say(f"\n{name}. Draw the outline on each image as it opens.")
            self._status("Outlining: each image opens in turn.", "busy")
        elif name in ("done", "stopped"):
            pass
        else:
            self.say(f"[{i + 1}/{n}] {name}: reading and deconvolving…")
            left = name[name.rfind("(about"):] if "(about" in name else ""
            self._status(f"Deconvolving {i + 1} of {n} {left}".strip(), "busy")

    def _decon_progress(self, k, n):
        i = getattr(self, "_cur_unit", 0)
        tot = getattr(self, "_n_units", 1)
        frac = (i + min(k / max(n, 1), 1.0)) / max(tot, 1)
        self.bridge.call(lambda: self.prog.setValue(int(1000 * frac)))

    def _review_from_worker(self, prep, index, total):
        from .review import ReviewDialog
        ev = threading.Event()
        box = {}

        def finished(dec):
            box.update(dec)
            ev.set()

        def show():
            from ..colours import colour_map
            conds = getattr(self, "_run_conds", {})
            lab = prep.get("label", "")
            cond = conds.get(lab) or next((c for k, c in conds.items() if lab.startswith(k)), "")
            cmap = colour_map(conds.get(u.label, "") for u in self.units)
            try:
                blind = bool(getattr(self._run_params, "blind_review", False))
                dlg = ReviewDialog(self, prep, self._run_params, index, total, done=finished,
                                   condition="" if blind else cond,
                                   condition_colour=cmap.get(cond, ""), blind=blind,
                                   session=self._clf_session, start_method="threshold")
                dlg.show()
                dlg.raise_()
                dlg.activateWindow()
            except Exception:
                self.say("ERROR opening the review window:\n" + traceback.format_exc())
                box.update(action="stop")
                ev.set()
        self.bridge.call(show)
        ev.wait()
        return box

    # =================================================================== #
    # results

    def open_report(self):
        import webbrowser
        if self.last_report and os.path.exists(self.last_report):
            webbrowser.open("file://" + os.path.abspath(self.last_report))

    def open_stats(self):
        try:
            from gfpstats.qt_stats import StatsWindow
        except Exception as exc:
            QMessageBox.critical(self, self.TITLE, f"Stats window unavailable: {exc}")
            return
        csv_path = os.path.join(self.last_out, "per_animal.csv") if self.last_out else ""
        w = StatsWindow([csv_path] if csv_path and os.path.exists(csv_path) else [])
        w.setWindowIcon(self.windowIcon())
        self._stats = getattr(self, "_stats", []) + [w]
        w.show()

    def figure_panels(self):
        from ..figures import COLOURS
        dlg = QDialog(self)
        dlg.setWindowTitle("Figure panels")
        v = QVBoxLayout(dlg)
        g = QGridLayout()
        g.setVerticalSpacing(8)
        dedit = QLineEdit(self.last_out or self.settings.get("last_panels_dir", ""))
        chb = QPushButton("Choose…")
        chb.clicked.connect(lambda: dedit.setText(QFileDialog.getExistingDirectory(
            dlg, "Results folder (with a 'deconvolved' folder)", dedit.text()) or dedit.text()))
        g.addWidget(QLabel("Results folder"), 0, 0)
        g.addWidget(dedit, 0, 1)
        g.addWidget(chb, 0, 2)
        how = QComboBox()
        how.addItems(["maximum projection", "sum projection", "one slice"])
        zedit = QLineEdit()
        zedit.setPlaceholderText("measured")
        zedit.setToolTip("Blank: the slice measured for each image (the middle slice for "
                         "images measured on a projection).")
        zedit.setFixedWidth(70)
        g.addWidget(QLabel("Show"), 1, 0)
        g.addLayout(self._row(how, "slice (one slice)", zedit), 1, 1)
        chan = QComboBox()
        chan.addItems(["merge (red/green)", f"channel 1 ({self._chan_text(1) or '?'})",
                       f"channel 2 ({self._chan_text(2) or '?'})"])
        col = QComboBox()
        col.addItems(list(COLOURS))
        col.setCurrentText(self.settings.get("panel_colour", "gray"))
        col.setToolTip("Colour of single-channel panels (a merge is always red/green).")
        g.addWidget(QLabel("Channel"), 2, 0)
        g.addLayout(self._row(chan, None, "colour (one channel)", col), 2, 1)
        auto = QRadioButton("the same for every panel, from all images (0.05-99.95 percentile)")
        auto.setChecked(True)
        man = QRadioButton("the same for every panel, set (one channel):")
        grp = QButtonGroup(dlg)
        grp.addButton(auto)
        grp.addButton(man)
        lo, hi = QLineEdit(), QLineEdit()
        lo.setPlaceholderText("min")
        hi.setPlaceholderText("max")
        lo.setFixedWidth(80)
        hi.setFixedWidth(80)
        rv = QVBoxLayout()
        rv.addWidget(auto)
        rv.addLayout(self._row(man, lo, hi))
        g.addWidget(QLabel("Display range"), 3, 0, Qt.AlignTop)
        g.addLayout(rv, 3, 1)
        sb = QLineEdit(str(self.settings.get("panel_scale_um", 5)))
        sb.setFixedWidth(60)
        g.addWidget(QLabel("Scale bar µm"), 4, 0)
        g.addLayout(self._row(sb), 4, 1)
        crop = QCheckBox("crop each panel to its drawn outline (2 µm margin)")
        g.addWidget(crop, 5, 1)
        v.addLayout(g)
        msg = QLabel("Panels, a contact sheet (PDF/PNG) grouped by condition and panels_settings.txt "
                     "(display range etc. for the legend) go in figure_panels/ inside the "
                     "results folder.")
        msg.setObjectName("muted")
        msg.setWordWrap(True)
        v.addWidget(msg)
        pb = QProgressBar()
        pb.setTextVisible(False)
        pb.setFixedHeight(8)
        bb = QDialogButtonBox()
        go_b = bb.addButton("Make panels", QDialogButtonBox.ActionRole)
        bb.addButton(QDialogButtonBox.Close)
        bb.rejected.connect(dlg.reject)
        v.addWidget(pb)
        v.addWidget(bb)

        def go():
            d = dedit.text().strip()
            try:
                z = int(zedit.text()) if zedit.text().strip() else None
                disp = None if auto.isChecked() else (float(lo.text()), float(hi.text()))
                sbar = float(sb.text() or 0)
            except ValueError:
                QMessageBox.critical(dlg, self.TITLE, "slice, min, max and scale bar must be numbers")
                return
            hw = {"maximum projection": "max", "sum projection": "sum", "one slice": "slice"}[how.currentText()]
            self.settings.update(last_panels_dir=d, panel_colour=col.currentText(), panel_scale_um=sbar)
            self.ctx.save_settings(self.settings)
            go_b.setEnabled(False)

            def prog(k, n, name):
                self.bridge.call(lambda: (pb.setMaximum(max(n, 1)), pb.setValue(k)))

            def work():
                from ..figures import make_panels
                try:
                    which = ("merge", "1", "2")[max(chan.currentIndex(), 0)]
                    r = make_panels(d, hw, z, col.currentText(), disp, scale_bar_um=sbar,
                                    crop_to_outline=crop.isChecked(), progress=prog, channel=which)
                    text = (f"{r['n']} panels in {r['folder']} (display range "
                            + "; ".join(f"{a:.4g}-{b:.4g}" for a, b in r["ranges"].values())
                            + " for all)")
                    self.say(text)
                    self.bridge.call(lambda: (msg.setText(text), msg.setStyleSheet(f"color: {tone('ok')};")))
                    self._open_folder(r["folder"])
                except Exception as exc:
                    self.bridge.call(lambda m=str(exc): QMessageBox.critical(dlg, self.TITLE, m))
                finally:
                    self.bridge.call(lambda: go_b.setEnabled(True))
            threading.Thread(target=work, daemon=True).start()
        go_b.clicked.connect(go)
        dlg.setMinimumWidth(640)
        dlg.show()
        self._panels_dlg = dlg


def run_qt(ctx) -> int:
    """Start the Qt app (the main window)."""
    import matplotlib
    matplotlib.use("QtAgg")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName(ctx.APP_NAME)
    app.setWindowIcon(app_icon())
    w = MainWindow(ctx)
    w.show()
    return app.exec()


# keep flake-style linters quiet about names used only in some code paths
_ = (QSizePolicy,)
