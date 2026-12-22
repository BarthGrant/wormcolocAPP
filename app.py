"""wormcolocAPP - two-channel colocalization (Pearson, Spearman, Costes-thresholded
Manders tM1/tM2 with the Costes randomization test, and puncta overlap) in C. elegans
tissues from spinning-disk z-stacks (MetaMorph), with 3D deconvolution of each channel
and hand-drawn outlines.

    python app.py                 the window
    python app.py --cli ...       command line (outlines re-used from an earlier run)
    python app.py --make-psf ...  make a session PSF from a stack or from beads
    python app.py --selftest      check the installation
"""

from __future__ import annotations

import json
import os
import sys
import traceback

if getattr(sys, "frozen", False):
    sys.path.insert(0, os.path.dirname(os.path.abspath(sys.executable)))
else:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from wormcoloc import __version__, APP_NAME
from wormcoloc.params import Params

TITLE = f"{APP_NAME} {__version__}"
SETTINGS_FILE = os.path.join(os.path.expanduser("~"), ".wormcoloc_settings.json")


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


# --------------------------------------------------------------------------- #
# self-test

def run_selftest() -> int:
    import importlib
    import numpy as np
    import tempfile
    failures = []
    log_path = os.environ.get("WORMCOLOC_LOG")
    if log_path:            # a windowed build has no console: copy the report to a file
        class _Tee:
            def __init__(self, path, other):
                self.f, self.o = open(path, "w", encoding="utf-8"), other
            def write(self, t):
                self.f.write(t); self.f.flush()
                if self.o:
                    self.o.write(t)
            def flush(self):
                self.f.flush()
        sys.stdout = _Tee(log_path, sys.stdout)
        sys.stderr = sys.stdout
    print(f"{TITLE} - self-test")
    mods = ["numpy", "scipy", "scipy.fft", "scipy.ndimage", "scipy.optimize", "scipy.stats",
            "skimage", "skimage.filters", "skimage.morphology", "skimage.segmentation",
            "skimage.measure", "skimage.feature", "tifffile", "matplotlib",
            "wormcoloc.core", "wormcoloc.coloc", "wormcoloc.metamorph",
            "wormcoloc.deconv", "wormcoloc.pipeline", "wormcoloc.batch",
            "wormcoloc.review", "wormcoloc.classifier", "wormcoloc.report",
            "wormcoloc.presets", "gfpstats", "gfpstats.data", "gfpstats.stats",
            "gfpstats.plot", "gfpstats.statsapp", "sklearn", "sklearn.ensemble", "joblib",
            "wormcoloc.accel", "wormcoloc.params", "wormcoloc.figures",
            "wormcoloc.checks", "wormcoloc.autooutline", "wormcoloc.methods",
            "wormcoloc.update", "wormcoloc.formats"]
    ok = 0
    for m in mods:
        try:
            importlib.import_module(m)
            ok += 1
        except Exception as exc:
            failures.append(f"import {m}: {exc}")
    print(f"  modules               {ok}/{len(mods)} imported")
    try:
        import PySide6  # noqa: F401
        print(f"  Qt (PySide6)          {PySide6.__version__}")
    except Exception as exc:
        failures.append(f"PySide6 (the window) not available: {exc}")
    if failures:
        for f in failures:
            print("FAIL", f)
        return 1
    from wormcoloc import deconv as D
    from wormcoloc.metamorph import find_units
    from wormcoloc.pipeline import PSFProvider, prepare_unit, finish_image
    rng = np.random.default_rng(3)
    try:
        opt = D.Optics(pixel_um=0.11, z_step_um=0.25)
        shape = D._psf_shape(opt, nz_max=31)
        p_nom = D.theoretical_psf(opt, shape)
        f = D.psf_fwhm(p_nom, 0.11, 0.25)
        print(f"  theoretical PSF       FWHM {f['lateral_um'] * 1000:.0f} nm lateral, "
              f"{f['axial_um'] * 1000:.0f} nm axial (spinning disk, NA 1.4, 520 nm)")
        if not (150 < f["lateral_um"] * 1000 < 260 and 300 < f["axial_um"] * 1000 < 800):
            failures.append(f"theoretical PSF width implausible: {f}")
        # synthetic puncta, aberrated PSF; blind estimate and flux-conserving RL
        p_true = D.theoretical_psf(opt, shape, sa_waves=0.35)
        obj = np.zeros((33, 150, 150), np.float32)
        zz, yy, xx = np.indices(obj.shape)
        for _ in range(70):
            cz, cy, cx = rng.uniform(12, 21), rng.uniform(12, 138), rng.uniform(12, 138)
            r = rng.uniform(0.12, 0.3)
            obj += ((((zz - cz) * 0.25) ** 2 + ((yy - cy) * 0.11) ** 2 + ((xx - cx) * 0.11) ** 2)
                    <= r * r) * rng.uniform(300, 700)
        big = np.pad(obj, [(n // 2, n // 2) for n in p_true.shape])
        C = D._Conv(big.shape, p_true)
        hz, hy, hx = (n // 2 for n in p_true.shape)
        img = (rng.poisson(np.maximum(C.conv(big)[hz:hz + 33, hy:hy + 150, hx:hx + 150], 0))
               + 100).astype(np.float32)
        est = D.estimate_psf_from_stack(img, opt)
        print(f"  blind PSF estimate    spherical aberration {est['sa_waves']:+.2f} waves "
              f"(true +0.35) from {est['n_puncta']} puncta")
        if abs(est["sa_waves"] - 0.35) > 0.15:
            failures.append(f"blind PSF estimate off: {est['sa_waves']:+.2f} (true +0.35)")
        pz_, py_, px_ = (n // 2 for n in p_true.shape)          # light may leave the stack
        dec = D.richardson_lucy(img, est["psf"], 40, noise="medium")
        inner = (slice(6, -6), slice(15, -15), slice(15, -15))
        ratio = float(dec[inner].sum() / obj[inner].sum())
        cc = lambda a: float(np.corrcoef(a.ravel(), obj.ravel())[0, 1])
        print(f"  deconvolution         r with truth {cc(img - 100):.2f} raw -> {cc(dec):.2f}; "
              f"signal kept {ratio:.2f}")
        if not (cc(dec) > cc(img - 100) + 0.05 and 0.85 < ratio < 1.15):
            failures.append("deconvolution did not improve the image or did not keep the signal")
        # where deconvolution runs, and whether a GPU gives the CPU's answer
        from wormcoloc import accel
        import time as _time
        if sys.platform != "darwin":
            rep = accel.cuda_library_report()
            print(f"  CUDA libraries        {rep}")
            if os.environ.get("WORMCOLOC_REQUIRE_CUDA") and ("NOT" in rep or "not available" in rep):
                failures.append("the bundled CUDA libraries could not be loaded")
        B = accel.select("auto")
        test = img[:, :128, :128]
        t0 = _time.perf_counter()
        ref = D.richardson_lucy(test, est["psf"], 20, noise="high", backend=accel.cpu())
        t_cpu = _time.perf_counter() - t0
        if B.is_gpu:
            D.richardson_lucy(test, est["psf"], 2, noise="high", backend=B)    # warm-up
            t0 = _time.perf_counter()
            got = D.richardson_lucy(test, est["psf"], 20, noise="high", backend=B)
            t_gpu = _time.perf_counter() - t0
            err = float(np.abs(got - ref).max() / max(float(ref.max()), 1e-9))
            print(f"  GPU                   {B.description}: {t_gpu:.2f} s vs CPU {t_cpu:.2f} s "
                  f"on a test stack; differs from CPU by {err:.1e} of the maximum")
            if err > 0.02:
                failures.append(f"GPU deconvolution differs from the CPU result ({err:.1e})")
        else:
            why = "; ".join(accel.notes()) or "none found"
            print(f"  GPU                   not used ({why}); {accel.cpu().description}, "
                  f"test stack {t_cpu:.2f} s")
        # colocalization measures on known data (as Coloc 2 computes them)
        from wormcoloc import coloc as CL
        x = rng.gamma(2.0, 50.0, 20000)
        y = 0.6 * x + rng.normal(0, 20, x.size) + 30
        if abs(CL.pearson(x, y) - float(np.corrcoef(x, y)[0, 1])) > 1e-9:
            failures.append("Pearson's r differs from numpy")
        ct = CL.costes_thresholds(x, y)
        if not (ct["ok"] and 0.4 < ct["slope"] < 0.8 and abs(ct["r_below"]) < 0.05):
            failures.append(f"Costes thresholds implausible: {ct}")
        # MetaMorph files, DAPI pairing, two channels with known overlap, granules,
        # measurement: 20 puncta in both channels, 20 in GFP only, 20 in red only
        obj1 = np.zeros((33, 150, 150), np.float32)
        obj2 = np.zeros_like(obj1)
        for kind in [0] * 20 + [1] * 20 + [2] * 20:
            cz, cy, cx = rng.uniform(12, 21), rng.uniform(14, 136), rng.uniform(14, 136)
            ball = ((((zz - cz) * 0.25) ** 2 + ((yy - cy) * 0.11) ** 2 + ((xx - cx) * 0.11) ** 2)
                    <= 0.25 ** 2)
            if kind in (0, 1):
                obj1 += ball * rng.uniform(400, 800)
            if kind in (0, 2):
                obj2 += ball * rng.uniform(400, 800)
        from scipy import ndimage as _ndi
        for o in (obj1, obj2):          # diffuse cytoplasm, different in each channel
            f = _ndi.gaussian_filter(rng.normal(size=o.shape).astype(np.float32), (2, 8, 8))
            o += np.clip(25 + 12 * f / f.std(), 0, None)
        C2 = D._Conv(np.pad(obj1, [(n // 2, n // 2) for n in p_nom.shape]).shape, p_nom)
        hz, hy, hx = (n // 2 for n in p_nom.shape)

        def blur(o):
            bb = C2.conv(np.pad(o, [(n // 2, n // 2) for n in p_nom.shape]))
            return (rng.poisson(np.maximum(bb[hz:hz + 33, hy:hy + 150, hx:hx + 150], 0))
                    + 100).astype(np.uint16)
        td = tempfile.mkdtemp()
        import tifffile

        def desc(z):
            return ('<MetaData><PlaneInfo><prop id="spatial-calibration-x" type="float" '
                    'value="0.11"/><prop id="spatial-calibration-units" type="string" '
                    f'value="um"/><prop id="z-position" type="float" value="{z}"/>'
                    '</PlaneInfo></MetaData>')
        gfp, red = blur(obj1), blur(obj2)
        dapi = np.full_like(gfp, 100)
        dapi[14:19, 60:75, 60:75] = 900                         # one 'granule'
        for name, arr in (("W1_w1GFP.tif", gfp), ("W1_w2Red.tif", red), ("W1_w3DAPI.tif", dapi)):
            with tifffile.TiffWriter(os.path.join(td, name)) as tw:
                for i, pl in enumerate(arr):
                    tw.write(pl, description=desc(i * 0.25), metadata=None)
        units = find_units([os.path.join(td, n) for n in os.listdir(td)])
        u = units[0]
        # an .nd whose wave names MetaMorph wrote differently in the file names
        # (L_Confoc_GFP in the .nd, _w1L-Confoc-GFP in the file name)
        nd_dir = os.path.join(td, "nd")
        os.makedirs(nd_dir)
        with open(os.path.join(nd_dir, "Exp_1.nd"), "w") as fh:
            fh.write('"NDInfoFile", Version 2.0\n"DoTimelapse", FALSE\n"DoStage", FALSE\n'
                     '"DoWave", TRUE\n"NWavelengths", 1\n"WaveName1", "L_Confoc_GFP"\n'
                     '"WaveDoZ1", TRUE\n"DoZSeries", TRUE\n"NZSteps", 3\n"ZStepSize", 0\n'
                     '"WaveInFileName", TRUE\n"EndFile"\n')
        with tifffile.TiffWriter(os.path.join(nd_dir, "Exp_1_w1L-Confoc-GFP.TIF")) as tw:
            for i in range(3):
                tw.write(gfp[i], description=desc(i * 0.3), metadata=None)
        nd_units = find_units([os.path.join(nd_dir, "Exp_1.nd")])
        if not (nd_units and abs((nd_units[0].channels["L_Confoc_GFP"].z_step_um or 0) - 0.3) < 1e-6):
            failures.append(".nd with hyphenated file names not read")
        print(f"  MetaMorph reading     {u.label}: channels {', '.join(u.channels)}, "
              f"{u.channels['GFP'].pixel_size_um} µm px, {u.channels['GFP'].z_step_um:.2f} µm z")
        p = Params(channel1="GFP", channel2="Red", dapi_channel="DAPI", psf_mode="theoretical",
                   decon_iterations=10, costes_randomizations=20)
        prep = prepare_unit(u, p, (PSFProvider(p.for_channel(1)), PSFProvider(p.for_channel(2))))[0]
        outline = np.zeros(prep["gfp"].shape, bool)
        outline[10:140, 10:140] = True
        res = finish_image(prep, p, roi_mask=outline)
        r = res["row"]
        print(f"  colocalization        Pearson {r['pearson_r']:.2f}, tM1 {r['tM1']:.2f}, "
              f"tM2 {r['tM2']:.2f}, Costes P {r['costes_P']:.2f}; puncta "
              f"{r['n_puncta_ch1']} GFP / {r['n_puncta_ch2']} red, "
              f"{r['frac_ch1_puncta_overlapping_ch2'] * 100:.0f}% / "
              f"{r['frac_ch2_puncta_overlapping_ch1'] * 100:.0f}% overlapping (truth 50-55%); "
              f"granules {r['granule_area_fraction'] * 100:.1f}% of the outline")
        if not (0.2 < r["pearson_r"] < 0.9 and r["costes_P"] >= 0.95
                and 0.35 < r["frac_ch1_puncta_overlapping_ch2"] < 0.8
                and 0.35 < r["frac_ch2_puncta_overlapping_ch1"] < 0.8
                and r["n_puncta_ch1"] > 25 and r["n_puncta_ch2"] > 25
                and 0 < r["granule_area_fraction"] < 0.05):
            failures.append("colocalization measures implausible for the test image")
        # the same image measured on one slice and on the projection
        for mode in ("slice", "max"):
            pm = Params(**{**p.to_dict(), "z_projection": mode, "deconvolve": False})
            pp = prepare_unit(u, pm, (PSFProvider(pm.for_channel(1)), PSFProvider(pm.for_channel(2))))[0]
            rm = finish_image(pp, pm, roi_mask=outline)["row"]
            if not (rm["pearson_r"] == rm["pearson_r"] and rm["n_puncta_ch1"] > 0):
                failures.append(f"measuring on '{mode}' failed")
        # single-plane images (one slice per file): measured without deconvolution
        sp = os.path.join(td, "single")
        os.makedirs(sp)
        for name, arr in (("S1_w1GFP.tif", gfp[16]), ("S1_w2Red.tif", red[16])):
            with tifffile.TiffWriter(os.path.join(sp, name)) as tw:
                tw.write(arr, description=desc(0), metadata=None)
        su = find_units([os.path.join(sp, n) for n in os.listdir(sp)])[0]
        pp_ = Params(**{**p.to_dict(), "z_projection": "plane", "dapi_channel": ""})
        sprep = prepare_unit(su, pp_, (PSFProvider(pp_.for_channel(1)), PSFProvider(pp_.for_channel(2))))[0]
        rs = finish_image(sprep, pp_, roi_mask=outline)["row"]
        try:
            prepare_unit(u, pp_, (PSFProvider(pp_.for_channel(1)), PSFProvider(pp_.for_channel(2))))
            stack_refused = False
        except ValueError:
            stack_refused = True
        print(f"  single-plane images   Pearson {rs['pearson_r']:.2f}, measured on "
              f"'{rs['measured_on']}', deconvolution {rs['ch1_deconvolution']}; a stack given as "
              f"single-plane {'refused' if stack_refused else 'NOT refused'}")
        if not (rs["measured_on"] == "single-plane image" and rs["ch1_deconvolution"] == "none"
                and rs["pearson_r"] > 0.1 and stack_refused):
            failures.append("single-plane images not measured as they should be")
        from wormcoloc.report import write_report
        from wormcoloc.presets import save_preset, load_preset
        from wormcoloc.methods import methods_text
        mt = methods_text(p, [r], "theoretical")
        if "Richardson-Lucy" not in mt or "Costes" not in mt:
            failures.append("methods text incomplete")
        rp = write_report(td, [r], [""], "theoretical", p, [], [], methods=mt)
        # checks: a red channel with GFP optics is caught; quality flags are computed
        from wormcoloc.checks import optics_mismatch
        if not optics_mismatch("L_Confoc_Red", 519) or optics_mismatch("L_Confoc_GFP", 519):
            failures.append("channel / optics check wrong")
        if "qc_flags" not in r:
            failures.append("quality flags missing from the results")
        # automatic outline of a bright blob with a thin process
        from wormcoloc.autooutline import auto_outline
        yy, xx = np.mgrid[:200, :200]
        cell = 400.0 * np.exp(-(((yy - 100) / 14.0) ** 2 + ((xx - 90) / 22.0) ** 2))
        cell[98:101, 100:200] += 150.0                          # a neurite
        cell += np.random.default_rng(1).normal(100, 4, cell.shape)
        am, _seed = auto_outline(cell, 0.11)
        if not (am[100, 90] and not am[99, 190]):
            failures.append("automatic outline did not find the cell body")
        # a FIJI hyperstack (time, z, channel) is split into channels, first time point
        import tifffile
        hs = np.zeros((2, 4, 2, 24, 24), np.uint16)
        hs[:, :, 0] += 100
        hs[:, :, 1] += 200
        hs[1] += 5
        tifffile.imwrite(os.path.join(td, "hyper.tif"), hs, imagej=True, resolution=(10, 10),
                         metadata={"axes": "TZCYX", "spacing": 0.3, "unit": "um"})
        from wormcoloc.metamorph import find_units as _fu
        hu = _fu([os.path.join(td, "hyper.tif")])
        if not (len(hu) == 1 and len(hu[0].channels) == 2
                and [int(c.load().max()) for c in hu[0].channels.values()] == [100, 200]
                and hu[0].channels["C1"].n_z == 4 and hu[0].channels["C1"].z_step_um == 0.3):
            failures.append("multi-channel TIFF not split into its channels")
        readers = []
        for mod, ext in (("nd2", ".nd2"), ("czifile", ".czi"), ("readlif", ".lif")):
            try:
                importlib.import_module(mod)
                readers.append(ext)
            except Exception:
                pass
        print("  file formats          MetaMorph .nd/.stk/.tif, multi-channel and OME TIFF"
              + (", " + " ".join(readers) if readers else ""))
        # the Qt windows build and draw (offscreen, so this works without a screen)
        try:
            qt_note = _qt_selftest(td, prep, p)
            print(f"  Qt windows            {qt_note}")
        except ImportError as exc:
            print(f"  Qt windows            not available ({exc}); the Tk windows are used")
        except Exception as exc:
            failures.append(f"Qt windows: {exc}")
        from wormcoloc.colours import PALETTE as _pa
        from gfpstats.plot import PALETTE as _pb
        if list(_pa) != list(_pb):
            failures.append("condition colours differ between the app and Stats")
        from wormcoloc.update import newer_than
        if not (newer_than("1.2.2", "1.3.0") and not newer_than("1.3.0", "1.2.10")):
            failures.append("version comparison wrong")
        print(f"  checks & outline      channel/optics check, quality flags, automatic outline "
              f"({am.sum()} px), methods text ok")
        save_preset(os.path.join(td, "s.json"), Params(puncta_k_sigma=3.3))
        if load_preset(os.path.join(td, "s.json"))[0]["puncta_k_sigma"] != 3.3:
            failures.append("settings file did not round-trip")
        print(f"  report & settings     written ({os.path.getsize(rp)} byte report)")
        rec = D.PSFRecord(psf=est["psf"], optics=opt, source="self-test")
        D.save_psf(rec, os.path.join(td, "psf.tif"))
        if not np.allclose(D.load_psf(os.path.join(td, "psf.tif")).psf, est["psf"] / est["psf"].sum()):
            failures.append("PSF file did not round-trip")
        # figure panels (red/green merge) from saved deconvolved stacks
        from wormcoloc.pipeline import save_deconvolution, safe_name
        from wormcoloc.figures import make_panels
        import csv as _csv
        fd = os.path.join(td, "figs")
        for k, c in enumerate(prep["chans"]):
            save_deconvolution(os.path.join(fd, "deconvolved"), safe_name(f"W1_{c['name']}"), "k",
                               prep["stack_fn"](k), {"source": "self-test"}, p, 0.11, 0.25, "W1.tif")
        with open(os.path.join(fd, "per_animal.csv"), "w", newline="") as fh:
            wr = _csv.writer(fh)
            wr.writerow(["file", "condition", "image_stem", "channel1", "channel2", "pearson_r"])
            wr.writerow(["W1", "test", "W1", "GFP", "Red", r["pearson_r"]])
        fr = make_panels(fd, "max", scale_bar_um=5, channel="merge")
        if fr["n"] != 1 or not os.path.exists(os.path.join(fr["folder"], "contact_sheet.pdf")):
            failures.append("figure panels were not written")
        print(f"  figure panels         {fr['n']} merge panel + contact sheet")
    except Exception as exc:
        failures.append(f"{exc}\n{traceback.format_exc()}")
    if failures:
        for f in failures:
            print("FAIL", f)
        return 1
    print("\nself-test passed")
    return 0


# --------------------------------------------------------------------------- #
# making a session PSF

def _qt_selftest(td: str, prep: dict, params) -> str:
    """Build the main, review and Stats windows offscreen and draw them once."""
    import numpy as np
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    import matplotlib
    matplotlib.use("QtAgg")
    app = QApplication.instance() or QApplication([])
    from wormcoloc.qtui.main_window import MainWindow
    from wormcoloc.qtui.review import ReviewDialog
    from gfpstats.qt_stats import StatsWindow
    import types
    ctx = _qt_context()
    ctx = types.SimpleNamespace(**{**vars(ctx), "load_settings": lambda: {},
                                   "save_settings": lambda d: None})
    w = MainWindow(ctx)
    w.resize(1100, 900)
    w.show()
    app.processEvents()
    img = w.grab()
    if img.width() < 100:
        raise RuntimeError("main window did not draw")
    got = {}
    p = type(params)(**{**params.to_dict(), "auto_outline": True})
    d = ReviewDialog(w, prep, p, 0, 2, done=lambda dec: got.update(dec), session={})
    d.show()
    app.processEvents()
    d.drawn = np.zeros_like(d.drawn)
    d.drawn[10:140, 10:140] = True
    d._redraw()
    app.processEvents()
    d._accept()
    app.processEvents()
    if got.get("action") != "accept" or not got["mask"].any() or len(got.get("channels", [])) != 2:
        raise RuntimeError("review window did not return an outline and both channels")
    csvp = os.path.join(td, "figs", "per_animal.csv")
    sw = StatsWindow([csvp] if os.path.exists(csvp) else [])
    sw.show()
    app.processEvents()
    for x in (sw, w):
        x.close()
    return "main, review (outline and both channels returned) and Stats windows draw"


def make_session_psf(path: str, params: Params, kind: str = "blind", channel: str = "",
                     bead_nm: float = 100.0, on_progress=None) -> dict:
    """Estimate a PSF from one stack: 'blind' (its own puncta) or 'beads'.
    Returns {'record': PSFRecord, 'summary': str}."""
    import numpy as np
    from wormcoloc import deconv as D
    from wormcoloc.metamorph import find_units, pick_channel
    units = find_units([path])
    if not units:
        raise ValueError(f"{os.path.basename(path)} is not a MetaMorph stack")
    u = units[0]
    names = u.channel_names()
    ch = pick_channel(names, channel) if channel else names[0]
    if ch is None:
        raise ValueError(f"no channel named like '{channel}' ({', '.join(names)})")
    st = u.channels[ch]
    px = st.pixel_size_um or params.pixel_size_um
    dz = st.z_step_um or params.z_step_um
    if not px or not dz:
        raise ValueError("the stack does not record its pixel size and z step; enter them "
                         "under Calibration")
    data = st.load().astype(np.float32)
    opt = params.optics(px, dz)
    if kind == "beads":
        r = D.psf_from_beads(data, opt, bead_diameter_nm=bead_nm)
        psf, notes = r["psf"], r["notes"]
        src = f"beads: {u.label} ({r['n_beads']} beads, {bead_nm:g} nm)"
    else:
        r = D.estimate_psf_from_stack(data, opt)
        psf, notes = r["psf"], r["notes"]
        src = (f"blind estimate from {u.label} ({r['n_puncta']} puncta; spherical "
               f"aberration {r['sa_waves']:+.2f} waves; misfit {r['misfit']:.2f})")
    rec = D.PSFRecord(psf=psf, optics=opt, source=src, notes=notes,
                      name=os.path.splitext(os.path.basename(path))[0] + "_PSF")
    return {"record": rec, "summary": rec.describe() + ("\n" + "\n".join(notes) if notes else "")}


# --------------------------------------------------------------------------- #
# command line

def main_cli(argv=None) -> int:
    import argparse
    from wormcoloc.batch import run_batch, read_thresholds, group_by_folder, group_by_prefix
    from wormcoloc.metamorph import collect_inputs, find_units
    ap = argparse.ArgumentParser(prog="wormcolocAPP", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cli", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--make-psf", choices=["blind", "beads"], default=None,
                    help="make a session PSF from --input (one stack) and save it to --output")
    ap.add_argument("--bead-nm", type=float, default=100.0)
    ap.add_argument("--input", nargs="+", default=[], help=".nd files, stacks or folders")
    ap.add_argument("--output", default=None)
    ap.add_argument("--outlines", default=None, metavar="THRESHOLDS_CSV",
                    help="re-use outlines (and thresholds) from an earlier run's thresholds.csv; "
                         "images without an outline there are skipped")
    ap.add_argument("--preset", default=None, help="settings saved from the window")
    ap.add_argument("--conditions", choices=["folder", "prefix", "none"], default="folder")
    for k, v in Params().to_dict().items():
        if isinstance(v, bool):
            ap.add_argument(f"--{k.replace('_', '-')}", type=lambda s: s.lower() in ("1", "true", "yes", "on"),
                            default=None, metavar="yes/no")
        elif isinstance(v, (int, float, str)):
            ap.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=None)
    a = ap.parse_args(argv)
    if a.selftest:
        return run_selftest()
    vals = {}
    if a.preset:
        from wormcoloc.presets import load_preset
        vals.update(load_preset(a.preset)[0])
    for k in Params().to_dict():
        v = getattr(a, k, None)
        if v is not None:
            vals[k] = v
    params = Params(**vals)
    if a.make_psf:
        if len(a.input) != 1 or not a.output:
            print("--make-psf needs one --input stack and --output file.tif", file=sys.stderr)
            return 2
        from wormcoloc import deconv as D
        r = make_session_psf(a.input[0], params, a.make_psf, params.channel1, a.bead_nm)
        D.save_psf(r["record"], a.output)
        print(r["summary"])
        print(f"saved {a.output}")
        return 0
    if not a.input or not a.output:
        print("--cli needs --input and --output", file=sys.stderr)
        return 2
    if not a.outlines:
        print("outlines are drawn by hand in the window; on the command line give "
              "--outlines with an earlier run's thresholds.csv", file=sys.stderr)
        return 2
    units = find_units(collect_inputs(a.input))
    srcs = [u.source for u in units]
    conds = (group_by_folder(srcs) if a.conditions == "folder" else
             group_by_prefix(srcs) if a.conditions == "prefix" else {})
    try:
        res = run_batch(a.input, params, a.output, conditions=conds,
                        thresholds=read_thresholds(a.outlines),
                        progress=lambda i, n, nm: print(f"[{i}/{n}] {nm}", flush=True),
                        on_warning=lambda m: print(f"  WARNING: {m}", flush=True))
    except RuntimeError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1
    print(f"\nanalysed {len(res['rows'])}, skipped {len(res['skipped'])}; wrote "
          f"{a.output}/per_animal.csv and report.html")
    return 0


# --------------------------------------------------------------------------- #
# the window

def _is_number(v) -> bool:
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


TIPS = {
    "pixel_size_um": "Used only for stacks whose files do not record the pixel size "
                     "(MetaMorph files normally do). 0 = must be in the file.",
    "z_step_um": "Used only for stacks whose files do not record the z step. 0 = must be in "
                 "the file.",
    "na": "Numerical aperture of the objective (1.46 for the 100x oil objective).",
    "n_immersion": "Refractive index of the immersion medium (1.515 for oil).",
    "ex_nm": "Channel 1 excitation wavelength (nm): shapes its spinning-disk PSF.",
    "em_nm": "Channel 1 emission filter centre (nm): GFP 519, red 595.",
    "ex2_nm": "Channel 2 excitation wavelength (nm): shapes its spinning-disk PSF.",
    "em2_nm": "Channel 2 emission filter centre (nm): GFP 519, red 595.",
    "pinhole_um": "Spinning-disk pinhole diameter (60 µm on the X-Light V2).",
    "magnification": "Objective magnification: sets the pinhole size as seen in the sample.",
    "crosstalk": "Pinhole leak: share of light that reaches the camera through neighbouring "
                 "pinholes (out-of-focus haze a spinning disk does not block). 0.5 suits the "
                 "X-Light V2; lower it if deconvolved images look over-sharpened.",
    "decon_iterations": "Richardson-Lucy iterations. More sharpens further but amplifies "
                        "noise; 30-50 suits most stacks.",
    "puncta_k_sigma": "Threshold for puncta, in robust standard deviations above the median "
                      "of the outlined area (threshold k·SD = median + k × SD). Higher = only "
                      "brighter puncta. It can be adjusted on each image while outlining.",
    "puncta_min_area_um2": "Objects smaller than this area (µm²) are not counted as puncta.",
    "background_radius_um": "Subtract local background (rolling radius in µm) before finding "
                            "puncta. 0 = off. Use a radius larger than the biggest punctum.",
    "object_min_overlap": "Puncta overlap: share of a punctum's pixels (voxels in 3D) that "
                          "must lie in a punctum of the other channel for it to count as "
                          "overlapping. 0 = any overlap at all.",
    "costes_randomizations": "Costes test: how many block-scrambled images to compare the "
                             "measured Pearson's r with (Coloc 2 uses 10; 100 gives a steadier "
                             "P). 0 = skip the test.",
    "costes_block_px": "Costes test: block size in pixels for scrambling. 0 = the PSF width "
                       "(what Costes et al. recommend).",
    "auto_outline_width_um": "For the automatic outline: parts of the cell thinner than this "
                             "(neurites, single puncta) are left out of the cell body.",
}


def _qt_context():
    import types
    return types.SimpleNamespace(TITLE=TITLE, APP_NAME=APP_NAME, load_settings=load_settings,
                                 save_settings=save_settings, make_session_psf=make_session_psf,
                                 TIPS=TIPS)


def main_gui() -> int:
    from wormcoloc.qtui.main_window import run_qt
    return run_qt(_qt_context())


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    if any(f in sys.argv for f in ("--cli", "--selftest", "--make-psf")):
        rc = main_cli()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(int(rc or 0))
    sys.exit(main_gui())
