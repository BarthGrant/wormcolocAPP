#!/bin/bash
# Double-click in Finder to build the Mac app.
# Finds a Python 3.10+ with Tk 8.6+ (never Apple's system 3.9), builds in a private
# virtual environment, then runs build_mac.sh. Output is also saved to build_log.txt.
cd "$(dirname "$0")"
exec > >(tee build_log.txt) 2>&1
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
echo "== searching for Python =="
CANDS=()
for v in 3.15 3.14 3.13 3.12 3.11 3.10; do
  CANDS+=("/Library/Frameworks/Python.framework/Versions/$v/bin/python$v" "/opt/homebrew/bin/python$v" "/usr/local/bin/python$v")
done
for p in $(which -a python3 python3.15 python3.14 python3.13 python3.12 python3.11 python3.10 2>/dev/null); do CANDS+=("$p"); done
for g in "$HOME"/miniforge3/bin/python3 "$HOME"/miniconda3/bin/python3 "$HOME"/anaconda3/bin/python3 /opt/anaconda3/bin/python3 "$HOME"/.pyenv/versions/*/bin/python3; do
  [ -x "$g" ] && CANDS+=("$g")
done
PY=""
for c in "${CANDS[@]}"; do
  [ -x "$c" ] || continue
  info=$("$c" -c 'import sys,tkinter;print("%d.%d"%sys.version_info[:2], tkinter.TkVersion, sys.prefix)' 2>/dev/null) || { echo "  $c : no tkinter"; continue; }
  echo "  $c : $info"
  set -- $info
  case "$3" in /System/*|/Library/Developer/CommandLineTools*) continue;; esac
  ok=$("$c" -c 'import sys;print(int(sys.version_info[:2]>=(3,10)))')
  if [ "$ok" = 1 ] && awk "BEGIN{exit !($2>=8.6)}"; then PY="$c"; break; fi
done
if [ -z "$PY" ]; then
  echo "No usable Python 3.10+ with Tk 8.6+ found. Install one from https://www.python.org/downloads/macos/"
  echo "exit status: 1"; exit 1
fi
echo "using $PY"
VENV=".venv-build"
rm -rf "$VENV"
"$PY" -m venv "$VENV" || { echo "venv failed"; echo "exit status: 1"; exit 1; }
PYTHON="$PWD/$VENV/bin/python" bash build_mac.sh
st=$?
echo "exit status: $st"
[ -d dist/wormcolocAPP.app ] && open -R dist/wormcolocAPP.app
