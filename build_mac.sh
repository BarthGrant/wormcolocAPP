#!/usr/bin/env bash
# Build the Mac one-folder app.  Run from this directory:  bash build_mac.sh
set -euo pipefail

PY="${PYTHON:-python3}"

echo "== checking interpreter =="
"$PY" - <<'EOF'
import sys, sysconfig, os
v = sys.version_info
prefix = sysconfig.get_config_var("prefix") or ""
print(f"interpreter : {sys.executable}")
print(f"version     : {v.major}.{v.minor}.{v.micro}")

fail = []
if (v.major, v.minor) < (3, 10):
    fail.append(f"Python {v.major}.{v.minor} is too old; use 3.11 or newer.")
if prefix.startswith("/System/Library") or sys.executable.startswith("/usr/bin/python"):
    fail.append(
        "This is Apple's system Python (3.9 in /System/Library). It ships a Tk that "
        "crashes under PyInstaller and cannot be used to build this app.\n"
        "        Install a python.org interpreter (https://www.python.org/downloads/macos/) "
        "or 'brew install python-tk', then re-run with:\n"
        "            PYTHON=/usr/local/bin/python3 bash build_mac.sh")
try:
    import tkinter
    tkv = float(tkinter.TkVersion)
    print(f"Tk          : {tkv}")
    if tkv < 8.6:
        fail.append(f"Tk {tkv} is too old; Tk 8.6 or newer is required.")
except Exception as exc:
    fail.append(f"tkinter is not available in this interpreter ({exc}). "
                "Install python.org Python or 'brew install python-tk'.")

if fail:
    print("\nERROR:")
    for f in fail:
        print("  - " + f)
    raise SystemExit(1)
print("interpreter OK")
EOF

echo "== installing dependencies =="
"$PY" -m pip install --upgrade pip
"$PY" -m pip install -r requirements.txt pyinstaller
# Nikon .nd2 reader, without its optional extras (dask, ome-types), which it does not need here
"$PY" -m pip install --no-deps nd2 || echo "WARNING: nd2 not installed; .nd2 files will not open"

echo "== Metal (Apple GPU) support =="
if "$PY" -m pip install mlx; then
  "$PY" -c "import mlx.core as mx; print('MLX', mx.__version__, '- Metal available:', mx.metal.is_available())" \
    || echo "WARNING: MLX installed but does not load; the app will use the CPU"
elif "$PY" -m pip install torch; then
  "$PY" -c "import torch; print('PyTorch', torch.__version__, '- Metal (MPS) available:', torch.backends.mps.is_available())" \
    || echo "WARNING: PyTorch installed but does not load; the app will use the CPU"
else
  echo "WARNING: neither MLX nor PyTorch is available for this Python; the app will use the CPU"
fi

echo "== verifying the analysis imports and the CLI responds =="
"$PY" -c "import wormcoloc, wormcoloc.pipeline, wormcoloc.deconv; print('import OK', wormcoloc.__version__)"

echo "== building =="
rm -rf build dist 2>/dev/null || { sleep 1; rm -rf build dist 2>/dev/null; } || true   # Finder may re-create .DS_Store
"$PY" -m PyInstaller --clean --noconfirm wormcoloc.spec

echo "== startup and self-test on the built app =="
APP="dist/wormcolocAPP.app"
BIN="$APP/Contents/MacOS/wormcolocAPP"
if [ ! -x "$BIN" ]; then
  echo "ERROR: $APP was not produced" >&2
  exit 1
fi
if "$BIN" --selftest; then
  echo "built app starts and passes the self-test"
else
  echo "ERROR: the built app failed its startup or self-test" >&2
  exit 1
fi
# the bare folder PyInstaller leaves beside the .app is not needed
rm -rf dist/wormcolocAPP

echo
echo "Done.  The app is dist/wormcolocAPP.app - drag it to Applications if you like."
