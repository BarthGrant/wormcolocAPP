"""Shared pieces of the Qt windows: colours that follow light / dark mode, step cards
with a status mark, status chips, a drop zone, thumbnails, and a bridge that lets the
analysis thread call into the window."""

from __future__ import annotations

import os
import sys
import threading

from PySide6.QtCore import QObject, QSize, Qt, Signal, Slot
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPalette, QPixmap
from PySide6.QtWidgets import (QApplication, QFrame, QHBoxLayout, QLabel, QSizePolicy,
                               QToolButton, QVBoxLayout, QWidget)


# --------------------------------------------------------------------------- #
# colours

def is_dark() -> bool:
    app = QApplication.instance()
    if app is None:
        return False
    return app.palette().color(QPalette.Window).lightness() < 128


def tone(kind: str) -> str:
    """Text colour for a status, readable in light and dark mode."""
    dark = is_dark()
    return {
        "ok": "#5fd38d" if dark else "#1c7c45",
        "bad": "#ff7b7b" if dark else "#c62828",
        "warn": "#ffbf5e" if dark else "#a35c00",
        "busy": "#7fb2ff" if dark else "#1f5fbf",
        "idle": "#9aa0a6" if dark else "#6b7075",
        "muted": "#a8adb3" if dark else "#5f6368",
    }.get(kind, "#888")


def tint(kind: str) -> str:
    """Faint background for a status chip or call-out."""
    dark = is_dark()
    return {
        "ok": "rgba(95,211,141,0.16)" if dark else "rgba(28,124,69,0.10)",
        "bad": "rgba(255,123,123,0.16)" if dark else "rgba(198,40,40,0.09)",
        "warn": "rgba(255,191,94,0.16)" if dark else "rgba(163,92,0,0.10)",
        "busy": "rgba(127,178,255,0.16)" if dark else "rgba(31,95,191,0.10)",
        "idle": "rgba(154,160,166,0.14)" if dark else "rgba(107,112,117,0.08)",
    }.get(kind, "transparent")


ACCENT = "#2a78d6"


def style_sheet() -> str:
    """Cards and the main button; everything else keeps the system's native look."""
    dark = is_dark()
    card_bg = "rgba(255,255,255,0.04)" if dark else "rgba(255,255,255,0.75)"
    card_border = "rgba(255,255,255,0.10)" if dark else "rgba(0,0,0,0.10)"
    return f"""
    QFrame#card {{ background: {card_bg}; border: 1px solid {card_border};
                   border-radius: 10px; }}
    QLabel#stepNumber {{ background: {ACCENT}; color: white; border-radius: 11px;
                         font-weight: 600; min-width: 22px; max-width: 22px;
                         min-height: 22px; max-height: 22px; qproperty-alignment: AlignCenter; }}
    QLabel#stepTitle {{ font-size: 15px; font-weight: 600; }}
    QLabel#muted {{ color: {tone('muted')}; }}
    QPushButton#primary {{ background: {ACCENT}; color: white; border: none;
                           border-radius: 8px; padding: 9px 26px; font-size: 15px;
                           font-weight: 600; }}
    QPushButton#primary:hover {{ background: #3a88e6; }}
    QPushButton#primary:pressed {{ background: #1f63b3; }}
    QPushButton#primary:disabled {{ background: rgba(128,128,128,0.35); color: rgba(255,255,255,0.75); }}
    QFrame#dropZone {{ border: 2px dashed {card_border}; border-radius: 10px; }}
    QFrame#dropZone[hover="true"] {{ border-color: {ACCENT}; background: rgba(42,120,214,0.08); }}
    QFrame#banner {{ background: rgba(42,120,214,{0.22 if dark else 0.10});
                     border-bottom: 1px solid rgba(42,120,214,0.35); }}
    """


def app_icon() -> QIcon:
    """The app's icon, from the bundled PNG (or the source tree)."""
    here = os.path.dirname(os.path.abspath(__file__))
    cands = [os.path.join(getattr(sys, "_MEIPASS", ""), "icons", "icon_256.png"),
             os.path.join(here, "..", "..", "icons", "icon_256.png")]
    for p in cands:
        if os.path.exists(p):
            return QIcon(p)
    return QIcon()


# --------------------------------------------------------------------------- #
# widgets

class Chip(QLabel):
    """A small rounded status label: ✓ ready, ! needs attention, … busy."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        self.set("idle", "")

    def set(self, kind: str, text: str):
        mark = {"ok": "✓ ", "bad": "! ", "warn": "! ", "busy": "… ", "idle": ""}.get(kind, "")
        self.kind = kind
        self.setText(mark + text if text else "")
        self.setVisible(bool(text))
        self.setStyleSheet(f"QLabel {{ color: {tone(kind)}; background: {tint(kind)}; "
                           f"border-radius: 9px; padding: 2px 10px; font-weight: 600; }}")


class StepCard(QFrame):
    """A numbered step with a title, a status chip on the right and a body."""

    def __init__(self, number: int, title: str, parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 10, 14, 12)
        outer.setSpacing(8)
        head = QHBoxLayout()
        head.setSpacing(10)
        n = QLabel(str(number))
        n.setObjectName("stepNumber")
        t = QLabel(title)
        t.setObjectName("stepTitle")
        self.chip = Chip()
        head.addWidget(n)
        head.addWidget(t)
        head.addStretch(1)
        head.addWidget(self.chip)
        outer.addLayout(head)
        self.body = QVBoxLayout()
        self.body.setSpacing(8)
        outer.addLayout(self.body)

    def set_status(self, kind: str, text: str):
        self.chip.set(kind, text)


class Callout(QFrame):
    """A one-line problem or note inside a step, with an optional fix button."""

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 6, 6, 6)
        self.label = QLabel()
        self.label.setWordWrap(True)
        self.label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.label, 1)
        self.button = None
        self.hide()

    def show_message(self, kind: str, text: str, button=None):
        from PySide6.QtWidgets import QPushButton
        self.setStyleSheet(f"QFrame {{ background: {tint(kind)}; border-radius: 8px; }} "
                           f"QLabel {{ color: {tone(kind)}; background: transparent; }}")
        self.label.setText(text)
        if self.button is not None:
            self.button.setParent(None)
            self.button = None
        if button:
            label, fn = button
            self.button = QPushButton(label)
            self.button.clicked.connect(fn)
            self.layout().addWidget(self.button)
        self.show()


class DropZone(QFrame):
    """Shown instead of the empty stack table: where to drop files."""
    clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("dropZone")
        self.setMinimumHeight(150)
        lay = QVBoxLayout(self)
        lay.setAlignment(Qt.AlignCenter)
        big = QLabel("Drag folders or image files here")
        big.setStyleSheet("font-size: 16px; font-weight: 600;")
        big.setAlignment(Qt.AlignCenter)
        small = QLabel("one folder per genotype or condition  ·  .nd, .stk, .tif, .nd2, .czi, .lif\n"
                       "or use Add folder / Add files below")
        small.setObjectName("muted")
        small.setAlignment(Qt.AlignCenter)
        lay.addWidget(big)
        lay.addWidget(small)

    def set_hover(self, on: bool):
        self.setProperty("hover", "true" if on else "false")
        self.style().unpolish(self)
        self.style().polish(self)

    def mousePressEvent(self, e):
        self.clicked.emit()


class Collapsible(QWidget):
    """A ▸ / ▾ toggle that shows or hides a body widget."""
    toggled = Signal(bool)

    def __init__(self, title: str, body: QWidget, opened: bool = False, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.title = title
        self.btn = QToolButton()
        self.btn.setStyleSheet("QToolButton { border: none; font-weight: 600; }")
        self.btn.setToolButtonStyle(Qt.ToolButtonTextOnly)
        self.btn.clicked.connect(lambda: self.set_open(not self.body.isVisible()))
        lay.addWidget(self.btn, 0, Qt.AlignLeft)
        self.body = body
        lay.addWidget(body)
        self.set_open(opened)

    def set_open(self, on: bool):
        self.body.setVisible(on)
        self.btn.setText(("▾  " if on else "▸  ") + self.title)
        self.toggled.emit(on)


def colour_dot(colour: str, size: int = 12) -> QIcon:
    pm = QPixmap(size * 2, size * 2)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setBrush(QColor(colour))
    p.setPen(Qt.NoPen)
    p.drawEllipse(2, 2, size * 2 - 4, size * 2 - 4)
    p.end()
    pm.setDevicePixelRatio(2.0)
    return QIcon(pm)


def array_to_qimage(a, lo=None, hi=None) -> QImage:
    """A 2-D array as an 8-bit grayscale QImage (percentile-stretched)."""
    import numpy as np
    a = np.asarray(a, np.float32)
    if lo is None:
        lo, hi = (float(v) for v in np.percentile(a, [1, 99.7]))
    if not hi > lo:
        hi = lo + 1.0
    b = np.clip((a - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
    b = np.ascontiguousarray(b)
    img = QImage(b.data, b.shape[1], b.shape[0], b.strides[0], QImage.Format_Grayscale8)
    return img.copy()


# --------------------------------------------------------------------------- #
# thumbnails, made in the background

def stack_thumbnail(st, size: int = 64):
    """A small middle-slice image of a stack (numpy uint8), read without keeping the
    whole stack in memory where the file allows it."""
    import numpy as np
    plane = None
    if getattr(st, "reader", None) is None and st.path.lower().endswith((".tif", ".tiff", ".stk")):
        try:
            import tifffile
            with tifffile.TiffFile(st.path) as tf:
                pages = tf.pages
                k = len(pages) // 2 if len(pages) > 1 else 0
                plane = pages[k].asarray()
                if plane.ndim > 2:
                    plane = plane.reshape(-1, *plane.shape[-2:])[0]
        except Exception:
            plane = None
    if plane is None:
        data = st.data if st.data is not None else (st.reader() if st.reader else None)
        if data is None:
            return None
        data = np.asarray(data)
        plane = data.max(axis=0) if data.ndim == 3 else data
    plane = np.asarray(plane, np.float32)
    h, w = plane.shape
    step = max(1, int(max(h, w) / (size * 2)))
    small = plane[::step, ::step]
    lo, hi = np.percentile(small, [1, 99.8])
    if not hi > lo:
        hi = lo + 1
    return np.clip((small - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)


class ThumbnailMaker(QObject):
    """Makes stack thumbnails one by one in a background thread."""
    ready = Signal(str, QImage)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._queue = []
        self._lock = threading.Lock()
        self._thread = None
        self.cache = {}

    def request(self, key: str, stack):
        if key in self.cache:
            self.ready.emit(key, self.cache[key])
            return
        with self._lock:
            if any(k == key for k, _ in self._queue):
                return
            self._queue.append((key, stack))
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._work, daemon=True)
                self._thread.start()

    def _work(self):
        while True:
            with self._lock:
                if not self._queue:
                    return
                key, st = self._queue.pop(0)
            try:
                a = stack_thumbnail(st)
            except Exception:
                a = None
            if a is None:
                continue
            img = array_to_qimage(a, 0, 255)
            self.cache[key] = img
            self.ready.emit(key, img)


def thumb_icon(img: QImage, size: int = 40) -> QIcon:
    pm = QPixmap.fromImage(img).scaled(QSize(size * 2, size * 2), Qt.KeepAspectRatio,
                                       Qt.SmoothTransformation)
    pm.setDevicePixelRatio(2.0)
    return QIcon(pm)


# --------------------------------------------------------------------------- #
# calling the window from the analysis thread

class Bridge(QObject):
    """Runs a function on the window's (main) thread; ``call_wait`` blocks the calling
    thread until it returns."""
    _run = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._run.connect(self._do, Qt.QueuedConnection)

    @Slot(object)
    def _do(self, fn):
        fn()

    def call(self, fn):
        self._run.emit(fn)

    def call_wait(self, fn):
        if threading.current_thread() is threading.main_thread():
            return fn()
        box, ev = {}, threading.Event()

        def run():
            try:
                box["v"] = fn()
            except Exception as exc:          # handed back to the caller
                box["e"] = exc
            finally:
                ev.set()
        self._run.emit(run)
        ev.wait()
        if "e" in box:
            raise box["e"]
        return box.get("v")
