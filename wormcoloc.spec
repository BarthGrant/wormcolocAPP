# PyInstaller spec - one-folder build.
#
# Deliberately NO excludes for scipy or scikit-image submodules: both load parts of
# themselves lazily, and excluding submodules that the analysis never names directly
# produces a binary that imports fine and then fails at run time inside
# scipy.optimize / skimage.morphology.  The folder is larger; it works.

import os
import re
import sys
block_cipher = None

with open(os.path.join('wormcoloc', '__init__.py')) as _fh:
    VERSION = re.search(r'__version__\s*=\s*"([^"]+)"', _fh.read()).group(1)

# Windows GPU build: CuPy and the CUDA libraries it needs (runtime, NVRTC for its
# kernels, cuFFT), taken from the nvidia-* pip packages and placed in _internal/cuda/bin,
# where wormcoloc.accel points CuPy before loading it.  Without CuPy installed the
# build is CPU-only and nothing here is added.
extra_binaries, extra_datas, extra_hidden = [], [], []
# the window icon (the .app and .exe icons are set below)
extra_datas += [(os.path.join("icons", "icon_256.png"), "icons")]
if sys.platform == "win32":
    try:
        import glob
        import cupy  # noqa: F401
        import nvidia
        from PyInstaller.utils.hooks import collect_submodules, collect_data_files
        from importlib import metadata as _md0
        _seen = set()
        for root in list(nvidia.__path__):
            for dll in glob.glob(os.path.join(root, "*", "bin", "*.dll")):
                _b = os.path.basename(dll).lower()
                if _b.startswith("cufftw") or ".alt." in _b:          # not used by CuPy
                    continue
                _seen.add(_b)
                extra_binaries.append((dll, os.path.join("cuda", "bin")))
        # every DLL shipped by the CUDA-library packages CuPy uses (cuTENSOR included)
        for _dist in _md0.distributions():
            _n = (_dist.metadata["Name"] or "").lower()
            if _n.startswith(("nvidia-", "cutensor", "cuda-")):
                for _f in (_dist.files or []):
                    if str(_f).lower().endswith(".dll") and os.path.basename(str(_f)).lower() not in _seen \
                            and not os.path.basename(str(_f)).lower().startswith(("cufftw",)) \
                            and ".alt." not in os.path.basename(str(_f)).lower():
                        _seen.add(os.path.basename(str(_f)).lower())
                        extra_binaries.append((str(_dist.locate_file(_f)), os.path.join("cuda", "bin")))
        print("GPU build: CUDA libraries:", sorted(_seen))
        extra_hidden += collect_submodules("cupy") + collect_submodules("cupy_backends")
        extra_hidden += ["fastrlock", "fastrlock.rlock", "graphlib"]   # CuPy imports graphlib at run time
        extra_datas += collect_data_files("cupy")      # headers its kernels compile against
        from PyInstaller.utils.hooks import copy_metadata
        from importlib import metadata as _md
        for _dist in _md.distributions():          # CuPy reads its own and the CUDA packages' metadata
            _n = (_dist.metadata["Name"] or "").lower()
            if _n.startswith(("cupy", "nvidia-", "fastrlock", "cuda-")):
                try:
                    extra_datas += copy_metadata(_dist.metadata["Name"])
                except Exception:
                    pass
        for _pkg in ("cuda.pathfinder", "cuda.bindings"):
            try:
                extra_hidden += collect_submodules(_pkg)
            except Exception:
                pass
        print(f"GPU build: {len(extra_binaries)} CUDA libraries bundled")
    except ImportError as exc:
        print(f"CPU-only build ({exc})")

# Mac GPU build: MLX (or else PyTorch) for Metal, when installed.
if sys.platform == "darwin":
    from PyInstaller.utils.hooks import collect_all
    for _pkg in ("mlx", "torch"):
        try:
            __import__(_pkg)
        except ImportError:
            continue
        _d, _b, _h = collect_all(_pkg)
        extra_datas += _d
        extra_binaries += _b
        extra_hidden += _h
        print(f"Metal build: {_pkg} bundled")
        break

# drag and drop: tkinterdnd2 loads its Tcl extension (tkdnd) from its own folder
try:
    from PyInstaller.utils.hooks import collect_data_files
    import tkinterdnd2  # noqa: F401
    extra_datas += collect_data_files("tkinterdnd2", include_py_files=False)
    print("drag and drop: tkinterdnd2 bundled")
except ImportError:
    print("drag and drop: tkinterdnd2 not installed")
# other microscope formats (each optional): Nikon .nd2 loads parts of itself lazily
for _pkg in ("nd2",):
    try:
        __import__(_pkg)
        from PyInstaller.utils.hooks import collect_all
        _d, _b, _h = collect_all(_pkg)
        extra_datas += _d
        extra_binaries += _b
        extra_hidden += _h
        print(f"formats: {_pkg} bundled")
    except ImportError:
        print(f"formats: {_pkg} not installed")
try:
    from PyInstaller.utils.hooks import collect_data_files
    import certifi  # noqa: F401
    extra_datas += collect_data_files("certifi")
except ImportError:
    pass

a = Analysis(
    ["app.py"],
    pathex=[os.path.abspath(".")],
    binaries=extra_binaries,
    datas=extra_datas,
    hiddenimports=extra_hidden + [
        "wormcoloc", "wormcoloc.core", "wormcoloc.metamorph", "wormcoloc.deconv",
        "wormcoloc.pipeline", "wormcoloc.batch", "wormcoloc.coloc",
        "wormcoloc.review", "wormcoloc.classifier", "wormcoloc.report",
        "wormcoloc.presets", "wormcoloc.accel", "wormcoloc.params",
        "wormcoloc.figures", "wormcoloc.checks", "wormcoloc.autooutline",
        "wormcoloc.methods", "wormcoloc.update", "certifi", "tkinterdnd2",
        "wormcoloc.formats", "czifile", "readlif", "readlif.reader", "bs4",
        "wormcoloc.colours", "wormcoloc.qtui", "wormcoloc.qtui.common",
        "wormcoloc.qtui.main_window", "wormcoloc.qtui.review", "gfpstats.qt_stats",
        "matplotlib.backends.backend_qtagg", "PySide6.QtCore", "PySide6.QtGui",
        "PySide6.QtWidgets",
        "gfpstats", "gfpstats.data", "gfpstats.stats", "gfpstats.plot", "gfpstats.statsapp",
        "matplotlib.backends.backend_tkagg", "matplotlib.backends.backend_agg",
        "matplotlib.backends.backend_pdf", "matplotlib.backends.backend_svg",
        "tifffile", "imagecodecs",
        "scipy.fft", "scipy.optimize", "scipy.ndimage", "scipy.stats", "scipy.special",
        "scipy.spatial.transform._rotation_groups",
        "skimage.filters", "skimage.morphology", "skimage.measure",
        "skimage.segmentation", "skimage.draw", "skimage.feature",
        "sklearn", "sklearn.ensemble", "sklearn.ensemble._forest", "sklearn.tree",
        "sklearn.tree._utils", "sklearn.utils._typedefs", "sklearn.utils._heap",
        "sklearn.utils._sorting", "sklearn.utils._vector_sentinel",
        "sklearn.neighbors._partition_nodes", "joblib",
    ],
    hookspath=[],
    runtime_hooks=[],
    excludes=["PyQt5", "PyQt6", "PySide2", "IPython", "jupyter",
              "notebook", "pytest", "sphinx", "pandas.tests"],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)
# the CUDA DLLs are bundled once, in cuda/bin; drop the copies PyInstaller's hooks
# for the nvidia-* / cutensor packages would add a second time
if extra_binaries:
    a.binaries = [b for b in a.binaries
                  if not b[0].replace("\\", "/").lower().startswith(("nvidia/", "cutensor/"))]

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="wormcolocAPP",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,          # GUI app; --cli still works from a terminal
    disable_windowed_traceback=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=os.path.join("icons", "wormcoloc.ico") if sys.platform.startswith("win") else None,
)
coll = COLLECT(
    exe, a.binaries, a.zipfiles, a.datas,
    strip=False, upx=False, upx_exclude=[], name="wormcolocAPP",
)

# On macOS wrap the folder in a proper .app bundle.  Without it the build is a bare
# Unix executable, which Finder opens by launching Terminal; console=False above only
# takes effect inside a bundle.
if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="wormcolocAPP.app",
        bundle_identifier="edu.rutgers.grantlab.wormcoloc",
        icon=os.path.join("icons", "wormcoloc.icns"),
        version=VERSION,
        info_plist={
            "CFBundleName": "wormcolocAPP",
            "CFBundleDisplayName": "wormcolocAPP",
            "CFBundleShortVersionString": VERSION,
            "CFBundleVersion": VERSION,
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "11.0",
        },
    )
