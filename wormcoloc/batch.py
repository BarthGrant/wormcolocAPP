"""Batch runner shared by the window and the command line."""

from __future__ import annotations

import os
import re
import csv
import time

import numpy as np

from .metamorph import collect_inputs, find_units
from .pipeline import (Params, PSFProvider, prepare_unit, finish_image, save_outputs, set_slice,
                       write_run_settings, safe_name, DECON_DIR, unit_stem, psf_description)


def group_by_prefix(files: list) -> dict:
    """Condition from the part of the filename before the last '-' or '_'."""
    out = {}
    for f in files:
        stem = os.path.splitext(os.path.basename(f))[0]
        m = re.match(r"^(.*?)[-_]\d+$", stem)
        out[f] = m.group(1) if m else stem
    return out


def group_by_folder(files: list) -> dict:
    """Condition from the name of the containing folder.

    Falls back to the grandparent when files sit in a sub-folder such as
    'not best' or 'raw' that is clearly not a condition name.
    """
    GENERIC = {"raw", "unmixed", "not best", "best", "images", "czi", "data", "stacks", "stk"}
    out = {}
    for f in files:
        parent = os.path.basename(os.path.dirname(os.path.abspath(f)))
        if parent.lower() in GENERIC:
            parent = os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(f))))
        out[f] = parent
    return out


class RunStopped(Exception):
    """The user stopped a run from the threshold review."""


def read_thresholds(path: str) -> dict:
    """``{file name: {'mask', 'outline_how', 'slice', 'channels': [ch1, ch2]}}`` from a
    thresholds.csv, each channel {'puncta', 'upper', 'method', 'prob_cut',
    'classifier'} (None = automatic).  'mask' is the path of the outline saved by that
    run."""
    def num(v):
        try:
            x = float(v)
            return x if np.isfinite(x) else None
        except (TypeError, ValueError):
            return None
    base = os.path.dirname(os.path.abspath(path))
    absp = lambda c: c if os.path.isabs(c) else os.path.join(base, c)
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            if not row.get("file"):
                continue
            m = (row.get("outline_mask") or "").strip()
            chans = []
            for k in (1, 2):
                cf = (row.get(f"ch{k}_classifier_file") or "").strip()
                manual = (row.get(f"ch{k}_threshold_mode") or "manual").strip() != "auto"
                chans.append({"puncta": num(row.get(f"ch{k}_puncta_threshold")) if manual else None,
                              "upper": num(row.get(f"ch{k}_puncta_threshold_upper")),
                              "method": (row.get(f"ch{k}_puncta_method") or "threshold").strip(),
                              "prob_cut": num(row.get(f"ch{k}_classifier_cutoff")),
                              "classifier": absp(cf) if cf else None})
            out[row["file"]] = {
                "mask": absp(m) if m else None, "channels": chans,
                "outline_how": (row.get("outline_how") or "").strip(),
                "slice": (lambda v: int(v) if v and v >= 1 else None)(num(row.get("slice")))}
    return out


def save_outline(mask: np.ndarray, outdir: str, stem: str, pixel_size_nm: float) -> str:
    """Write a drawn outline as an 8-bit TIFF (255 inside), with its pixel size."""
    import tifffile
    d = os.path.join(outdir, "rois")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f"{stem}_outline.tif")
    px_per_um = 1000.0 / pixel_size_nm
    tifffile.imwrite(p, (np.asarray(mask, bool) * 255).astype(np.uint8), imagej=True,
                     resolution=(px_per_um, px_per_um), metadata={"unit": "um", "axes": "YX"})
    return p


def write_thresholds(outdir: str, used: list):
    """Write thresholds.csv: this run's outlines, plus any earlier ones in the file for
    images this run has not reached (so stopping part-way loses nothing)."""
    path = os.path.join(outdir, "thresholds.csv")
    mine = {u["file"] for u in used}
    keep = []
    if os.path.exists(path):
        try:
            with open(path, newline="", encoding="utf-8-sig") as fh:
                keep = [r for r in csv.DictReader(fh) if r.get("file") and r["file"] not in mine]
        except Exception:
            keep = []
    rows = used + keep
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    tmp = path + ".part"
    with open(tmp, "w", newline="") as fh:
        wtr = csv.DictWriter(fh, fieldnames=keys)
        wtr.writeheader()
        wtr.writerows(rows)
    os.replace(tmp, path)


def _write_excluded(outdir: str, excluded: list):
    """excluded.csv: images left out during the review, and why."""
    with open(os.path.join(outdir, "excluded.csv"), "w", newline="") as fh:
        wtr = csv.DictWriter(fh, fieldnames=["file", "condition", "reason", "quality_flags"])
        wtr.writeheader()
        wtr.writerows(excluded)


def load_outline(path: str) -> np.ndarray:
    import tifffile
    return tifffile.imread(path) > 0


def run_batch(files: list, params: Params, outdir: str,
              conditions: "dict | None" = None, progress=None, on_warning=None,
              per_object_csv: bool = True, review=None,
              thresholds: "dict | None" = None, classifier=None,
              decon_progress=None, search_dirs=(), conditions_by_label: "dict | None" = None,
              on_phase=None) -> dict:
    """Analyse two-channel MetaMorph stacks (.nd files, .stk / .tif stacks or folders)
    and write all outputs into ``outdir``.

    Every image needs a hand-drawn outline: from ``thresholds`` (an earlier run's
    thresholds.csv, see ``read_thresholds``) or drawn in ``review(prep, index,
    total)``, which returns ``{'action': 'accept', 'mask', 'channels': [ch1, ch2]}``
    (each channel's puncta segmentation), ``{'action': 'skip'}`` or ``{'action':
    'stop'}``.  ``classifier`` is an optional pair of puncta classifiers (channel 1,
    channel 2) used where no segmentation was chosen by hand.  ``thresholds.csv`` is
    rewritten after every image, so a stopped run can be continued later.
    """
    os.makedirs(outdir, exist_ok=True)
    conditions = conditions or {}
    thresholds = thresholds or {}
    if classifier is not None and not isinstance(classifier, (list, tuple)):
        classifier = (classifier, None)
    classifier = list(classifier or (None, None))
    rows, skipped, warns, outputs, per_obj, used, qc_paths = [], [], [], [], [], [], []
    excluded = []
    stopped = False
    clf_saved, clf_loaded, clf_used = {}, {}, []
    seen = {}

    def _warn(msg):
        warns.append(msg)
        if on_warning:
            on_warning(msg)

    def _image_warn(msg):
        name_part, _, text = msg.partition(": ")
        key = text or msg
        seen[key] = seen.get(key, 0) + 1
        warns.append(msg)
        if on_warning and seen[key] == 1:
            on_warning(msg + ("  (reported once; applies to further images too)" if text else ""))

    def _clf_file(c):
        key = (id(c), c.revision)
        if key not in clf_saved:
            os.makedirs(os.path.join(outdir, "classifiers"), exist_ok=True)
            rel = os.path.join("classifiers", f"classifier_{len(clf_saved) + 1}.joblib")
            c.save(os.path.join(outdir, rel))
            clf_saved[key] = rel
            clf_used.append((rel, c.summary()))
        return clf_saved[key]

    def _load_clf(cp):
        if cp not in clf_loaded:
            from .classifier import PunctaClassifier
            clf_loaded[cp] = PunctaClassifier.load(cp)
        return clf_loaded[cp]

    psfs = (PSFProvider(params.for_channel(1), on_warning=_warn),
            PSFProvider(params.for_channel(2), on_warning=_warn))
    psf_desc = psf_description(params, psfs)
    try:
        units = find_units(collect_inputs(files), search_dirs)
    except Exception as exc:
        raise RuntimeError(f"could not read the chosen files: {exc}")
    if not units:
        raise RuntimeError("no MetaMorph stacks (.nd, .stk, .tif) among the chosen files")
    n_units = len(units)
    done_units = []
    k_img = 0

    # Phase 1: read and deconvolve both channels of every stack before any outline is
    # drawn, so the slow part runs unattended.
    prepared = []
    n_reused = 0
    mvox_new = 0.0
    decon_dir = (os.path.join(outdir, DECON_DIR) if params.deconvolve and
                 (params.save_deconvolved_stack or params.reuse_deconvolutions) else None)
    names = [u.label for u in units]
    dup = {n for n in names if names.count(n) > 1}
    t0 = time.time()
    for i, unit in enumerate(units):
        if progress:
            eta = ""
            if i:
                left = (time.time() - t0) / i * (n_units - i)
                eta = (f" (about {left / 60:.0f} min left)" if left >= 90
                       else f" (about {left:.0f} s left)")
            progress(i, n_units, unit.label + eta)
        try:
            preps = prepare_unit(unit, params, psfs, on_warning=_image_warn,
                                 progress=decon_progress, decon_dir=decon_dir,
                                 stem=unit_stem(unit, unit.label in dup))
        except Exception as exc:
            skipped.append((unit.label, str(exc)))
            _warn(f"SKIPPED {unit.label}: {exc}")
            continue
        if preps and all((c.get("info") or {}).get("cached") for c in preps[0]["chans"]):
            n_reused += 1
        elif preps and params.deconvolve:
            mvox_new += 2 * preps[0]["n_z"] * preps[0]["gfp"].size / 1e6
        done_units.append(unit)
        prepared.append((unit, preps))
    n_imgs = sum(len(p) for _, p in prepared)
    el = time.time() - t0
    took = f"{el / 60:.1f} min" if el >= 90 else f"{el:.0f} s"
    if progress:
        what = f"deconvolved {len(prepared) - n_reused}"
        if n_reused:
            what += f" and reused {n_reused} saved deconvolution(s)"
        progress(n_units, n_units, f"{what} of {n_units} stack(s) (both channels) in {took}; "
                                   f"{n_imgs} image(s) to outline")
    if on_phase:
        try:
            on_phase("deconvolved", el, {"mvox": mvox_new, "reused": n_reused})
        except TypeError:
            on_phase("deconvolved", el)

    # Phase 2: outlines and puncta, image by image (shuffled for a blind review; the
    # outputs are put back in the usual order afterwards).
    review_order = [(unit, [prep]) for unit, preps in prepared for prep in preps]
    orig_index = {id(prep): k for k, (_, (prep,)) in enumerate(review_order)}
    if getattr(params, "blind_review", False):
        import random
        random.SystemRandom().shuffle(review_order)
    row_index = []
    pos = -1
    for unit, preps in review_order:
        for prep in preps:
            pos += 1
            name = prep["label"]
            mask = None
            decs = [{}, {}]
            source = "auto"
            outline_how = ""
            rec = thresholds.get(name) or thresholds.get(os.path.basename(name))
            if rec:
                try:
                    for k, ch in enumerate(rec.get("channels") or []):
                        d = {"puncta": ch.get("puncta"), "upper": ch.get("upper")}
                        if ch.get("method") == "classifier" and ch.get("classifier"):
                            d.update(classifier=_load_clf(ch["classifier"]), prob_cut=ch.get("prob_cut"))
                        decs[k] = d
                except Exception as exc:
                    skipped.append((name, f"could not load its classifier: {exc}"))
                    _warn(f"SKIPPED {name}: could not load its classifier: {exc}")
                    continue
                if rec.get("mask"):
                    try:
                        mask = load_outline(rec["mask"])
                    except Exception as exc:
                        _warn(f"{name}: could not read its drawn outline {rec['mask']}: {exc}")
                        mask = None
                source = "earlier run"
                outline_how = rec.get("outline_how") or "re-used from an earlier run"
                if rec.get("slice") and prep.get("slice_fn") is not None:
                    try:
                        set_slice(prep, rec["slice"] - 1, params)
                    except Exception as exc:
                        _warn(f"{name}: could not use slice {rec['slice']} from the earlier run ({exc})")
            if mask is None and review is not None:
                decision = review(prep, pos, n_imgs)
                act = decision.get("action")
                if act == "stop":
                    stopped = True
                    break
                if act == "skip":
                    why = decision.get("reason") or "skipped during review"
                    skipped.append((name, f"excluded: {why}" if decision.get("reason") else why))
                    excluded.append(dict(file=name, condition=(conditions_by_label or {}).get(
                        unit.label, conditions.get(unit.source, "")), reason=why,
                        quality_flags="; ".join(t for t, _ in prep.get("qc", []))))
                    _write_excluded(outdir, excluded)
                    _warn(f"EXCLUDED {name}: {why}")
                    continue
                outline_how = decision.get("outline_how", "drawn by hand")
                mask = decision.get("mask")
                decs = list(decision.get("channels") or [{}, {}])
                source = "by hand"
            if mask is None:
                skipped.append((name, "no outline drawn"))
                _warn(f"SKIPPED {name}: no outline drawn (outlines are drawn by hand in "
                      f"the review window, or re-used from an earlier run)")
                continue
            for k in (0, 1):
                d = decs[k]
                if (classifier[k] is not None and d.get("classifier") is None
                        and d.get("puncta") is None and d.get("upper") is None):
                    decs[k] = dict(d, classifier=classifier[k], prob_cut=None)
            k_img += 1
            try:
                res = finish_image(prep, params, roi_mask=mask, decisions=decs, source=source)
            except Exception as exc:
                skipped.append((name, str(exc)))
                _warn(f"SKIPPED {name}: {exc}")
                continue
            r = res["row"]
            stem = prep.get("stem") or safe_name(name.replace(".nd", ""))
            mp = save_outline(mask, outdir, stem, prep["acq"].pixel_size_nm)
            trow = dict(file=name, set=source, outline="drawn", outline_how=outline_how,
                        outline_mask=os.path.relpath(mp, outdir),
                        slice=(prep["z"] + 1) if prep.get("slice_fn") is not None else "")
            for k in (1, 2):
                c = decs[k - 1].get("classifier")
                trow.update({f"ch{k}_channel": r[f"channel{k}"],
                             f"ch{k}_puncta_method": r[f"ch{k}_puncta_method"],
                             f"ch{k}_threshold_mode": r[f"ch{k}_threshold_mode"],
                             f"ch{k}_puncta_threshold": r[f"ch{k}_puncta_threshold"],
                             f"ch{k}_puncta_threshold_upper": r[f"ch{k}_puncta_threshold_upper"],
                             f"ch{k}_puncta_threshold_auto": r[f"ch{k}_puncta_threshold_auto"],
                             f"ch{k}_classifier_cutoff": r[f"ch{k}_classifier_cutoff"],
                             f"ch{k}_classifier_file": _clf_file(c) if c is not None else ""})
            used.append(trow)
            r["condition"] = (conditions_by_label or {}).get(unit.label,
                                                             conditions.get(unit.source, ""))
            r["image_stem"] = stem
            r["outline_how"] = outline_how
            rows.append(r)
            row_index.append(orig_index[id(prep)])
            write_thresholds(outdir, used)
            written = save_outputs(res, os.path.join(outdir, "images"), stem, params)
            outputs += written
            qc_paths.append((next((w for w in written if w.endswith("_QC.png")), ""),
                             next((w for w in written if w.endswith("_outline.png")), "")))
            if per_object_csv:
                for d in res["per_object"]:
                    per_obj.append(dict(_k=orig_index[id(prep)], file=name,
                                        condition=r["condition"], **d))
            for c in prep.get("chans", []):
                for k in ("img", "raw", "seg"):
                    c[k] = None
            for k in ("gfp", "gfp_seg", "raw_proj", "dapi", "exclude_fn", "slice_fn", "stack_fn"):
                prep[k] = None          # free memory once an image is finished
        if stopped:
            break
    if progress:
        progress(n_units, n_units, "stopped" if stopped else "done")
    if stopped:
        _warn(f"run stopped from the review after {len(rows)} image(s); outputs cover only those")
    if not rows:
        if stopped:
            raise RunStopped("run stopped before any image was analysed")
        raise RuntimeError("no images could be analysed: " + (skipped[0][1] if skipped else
                                                               "see the messages"))
    calib = {(r["pixel_size_nm"], r["z_step_um"]) for r in rows}
    if len(calib) > 1:
        _warn("the images in this run have different pixel sizes or z steps; colocalization "
              "coefficients can be compared, but compare intensities only between images "
              "taken alike")

    srt = sorted(range(len(rows)), key=lambda i: row_index[i])
    rows = [rows[i] for i in srt]
    qc_paths = [qc_paths[i] for i in srt] if len(qc_paths) == len(srt) else qc_paths
    per_obj.sort(key=lambda d: d["_k"])
    for d in per_obj:
        d.pop("_k", None)
    write_thresholds(outdir, used)
    with open(os.path.join(outdir, "per_animal.csv"), "w", newline="") as fh:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        wtr = csv.DictWriter(fh, fieldnames=keys)
        wtr.writeheader()
        wtr.writerows(rows)
    if per_obj:
        with open(os.path.join(outdir, "per_object.csv"), "w", newline="") as fh:
            keys = list(dict.fromkeys(k for r in per_obj for k in r))
            wtr = csv.DictWriter(fh, fieldnames=keys)
            wtr.writeheader()
            wtr.writerows(per_obj)
    write_run_settings(os.path.join(outdir, "run_settings.txt"), params, psf_desc,
                       done_units, conditions, warns, used)
    if decon_dir:
        with open(os.path.join(outdir, "run_settings.txt"), "a") as fh:
            fh.write(f"\nDECONVOLVED STACKS\n  {DECON_DIR}/<name>_<channel>_deconvolved.tif "
                     f"(32-bit, calibrated; a .json beside each says how it was made); {n_reused} "
                     f"of {len(done_units)} stacks re-used from an earlier run with the same "
                     f"stack and deconvolution settings. Stacks made with other settings are "
                     f"kept in {DECON_DIR}/earlier_settings/\n")
    if clf_used:
        with open(os.path.join(outdir, "run_settings.txt"), "a") as fh:
            fh.write(f"\nPUNCTA CLASSIFIERS ({len(clf_used)}; only load classifier files you trust)\n")
            for rel, summ in clf_used:
                fh.write(f"  {rel}: {summ}\n")
    if on_phase:
        on_phase("done", 0.0)
    methods = ""
    try:
        from .methods import methods_text
        methods = methods_text(params, rows, psf_desc, excluded)
        with open(os.path.join(outdir, "methods.txt"), "w", encoding="utf-8") as fh:
            fh.write(methods + "\n")
    except Exception as exc:
        warns.append(f"could not write methods.txt: {exc}")
    report = ""
    try:
        from .report import write_report
        report = write_report(outdir, rows, qc_paths, psf_desc, params, skipped, warns,
                              excluded=excluded, methods=methods)
    except Exception as exc:
        warns.append(f"could not write report.html: {exc}")
    return {"rows": rows, "skipped": skipped, "warnings": warns, "outputs": outputs,
            "stopped": stopped, "thresholds": used, "report": report}
