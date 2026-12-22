"""Saved analysis settings ("presets"): every analysis parameter (including the PSF file),
in a small JSON file that the window and the command line can both load, so that a lab
runs identical analyses."""

from __future__ import annotations

import datetime as _dt
import json
from dataclasses import fields

from . import __version__
from .params import Params

FORMAT = "wormcoloc_settings"
# run-specific choices that do not belong in a preset
NOT_SAVED = ("thresholds_file",)


def save_preset(path: str, params: Params, reference_set: str = "", note: str = "") -> str:
    d = {k: v for k, v in params.to_dict().items() if k not in NOT_SAVED}
    with open(path, "w") as fh:
        json.dump({"format": FORMAT, "version": 1, "app_version": __version__,
                   "saved": _dt.datetime.now().isoformat(timespec="seconds"),
                   "note": note, "reference_set": reference_set, "params": d},
                  fh, indent=2)
    return path


def load_preset(path: str) -> "tuple[dict, str]":
    """Returns ({parameter: value}, reference set name).  Unknown keys (from a newer
    version) are ignored; missing ones keep their defaults."""
    with open(path) as fh:
        d = json.load(fh)
    if d.get("format") != FORMAT:
        raise ValueError(f"{path} is not a wormcolocAPP settings file")
    known = {f.name for f in fields(Params)}
    params = {k: v for k, v in d.get("params", {}).items() if k in known and k not in NOT_SAVED}
    return params, d.get("reference_set", "")


def params_from_preset(path: str, **overrides) -> "tuple[Params, str]":
    p, ref = load_preset(path)
    p.update(overrides)
    return Params(**p), ref
