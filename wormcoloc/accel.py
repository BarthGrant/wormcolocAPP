"""Where the deconvolution's arithmetic runs: an NVIDIA GPU (CUDA, through CuPy), an
Apple GPU (Metal, through MLX or PyTorch), or the CPU (NumPy/SciPy, all cores).

The Richardson-Lucy loop needs only a handful of operations - real FFTs, element-wise
arithmetic, a lower clamp, sums, and finite differences - so each back end supplies
those few, and ``deconv.richardson_lucy`` runs the same loop on any of them.

Choose with ``select(mode)``: 'auto' (a GPU when one works, else the CPU) or 'cpu'.
The environment variable WORMCOLOC_GPU=off forces the CPU.  A GPU back end is used
only after it has run a small test convolution and matched the CPU result.
"""

from __future__ import annotations

import os
import sys

import numpy as np


# --------------------------------------------------------------------------- #
# bundled CUDA libraries (Windows build): make them findable before CuPy loads

_PRELOAD_FAILURES = {}
_PREPARED = False


def _prepare_bundled_cuda():
    """Point CuPy at the CUDA libraries bundled with the Windows build and load them
    up front (in whatever order their own dependencies allow), so that CuPy's modules
    find them already in the process."""
    global _PREPARED
    if _PREPARED:
        return
    _PREPARED = True
    base = getattr(sys, "_MEIPASS", None)
    if not base:
        return
    cuda = os.path.join(base, "cuda")
    binp = os.path.join(cuda, "bin")
    if not os.path.isdir(binp):
        return
    os.environ["CUDA_PATH"] = cuda
    if hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(binp)
        except OSError:
            pass
    os.environ["PATH"] = binp + os.pathsep + os.environ.get("PATH", "")
    if sys.platform != "win32":
        return
    import ctypes
    pending = sorted(f for f in os.listdir(binp) if f.lower().endswith(".dll"))
    errors = {}
    for _ in range(len(pending) + 1):          # retry until no DLL loads any more
        progress = False
        for f in list(pending):
            try:
                ctypes.WinDLL(os.path.join(binp, f))
                pending.remove(f)
                progress = True
            except OSError as exc:
                errors[f] = str(exc)
        if not pending or not progress:
            break
    _PRELOAD_FAILURES.update({f: errors.get(f, "") for f in pending})


# --------------------------------------------------------------------------- #
# back ends

class _Backend:
    name = "cpu"
    is_gpu = False
    description = ""

    # every back end provides these
    def arr(self, a):            # numpy -> device float32
        raise NotImplementedError

    def np(self, x):             # device -> numpy
        raise NotImplementedError

    def rfftn(self, x):
        raise NotImplementedError

    def irfftn(self, X, shape):
        raise NotImplementedError

    def conj(self, X):
        raise NotImplementedError

    def clamp_min(self, x, v):
        raise NotImplementedError

    def sum(self, x) -> float:
        raise NotImplementedError

    def cat(self, parts, axis):
        raise NotImplementedError

    def zeros_like(self, x):
        raise NotImplementedError

    def sqrt(self, x):
        raise NotImplementedError

    def sync(self):
        pass

    def materialize(self, *arrays):
        """Compute pending work now (MLX evaluates lazily: without this, every
        iteration is appended to one growing graph, which on the GPU went wrong)."""

    def grad(self, x, axis):
        """Central differences with one-sided ends, as numpy.gradient."""
        n = x.shape[axis]
        if n < 2:
            return self.zeros_like(x)

        def sl(a, b):
            idx = [slice(None)] * 3
            idx[axis] = slice(a, b)
            return x[tuple(idx)]
        first = sl(1, 2) - sl(0, 1)
        last = sl(n - 1, n) - sl(n - 2, n - 1)
        if n == 2:
            return self.cat([first, last], axis)
        mid = (sl(2, n) - sl(0, n - 2)) * 0.5
        return self.cat([first, mid, last], axis)


class NumpyBackend(_Backend):
    name = "cpu"

    def __init__(self):
        try:
            import scipy.fft as fft
            self._fft, self._kw = fft, {"workers": -1}
        except Exception:  # pragma: no cover
            self._fft, self._kw = np.fft, {}
        self.description = f"CPU ({os.cpu_count() or 1} cores)"

    def arr(self, a):
        return np.asarray(a, np.float32)

    def np(self, x):
        return np.asarray(x)

    def rfftn(self, x):
        return self._fft.rfftn(x, **self._kw)

    def irfftn(self, X, shape):
        return self._fft.irfftn(X, s=shape, **self._kw).astype(np.float32, copy=False)

    def conj(self, X):
        return np.conj(X)

    def clamp_min(self, x, v):
        return np.maximum(x, np.float32(v))

    def sum(self, x):
        return float(np.sum(x, dtype=np.float64))

    def cat(self, parts, axis):
        return np.concatenate(parts, axis=axis)

    def zeros_like(self, x):
        return np.zeros_like(x)

    def sqrt(self, x):
        return np.sqrt(x)


class CupyBackend(_Backend):
    name = "cuda"
    is_gpu = True

    def __init__(self):
        _prepare_bundled_cuda()
        import cupy as cp
        n = cp.cuda.runtime.getDeviceCount()
        if n < 1:
            raise RuntimeError("no NVIDIA GPU found")
        self.cp = cp
        props = cp.cuda.runtime.getDeviceProperties(0)
        name = props["name"].decode() if isinstance(props["name"], bytes) else str(props["name"])
        mem = cp.cuda.Device(0).mem_info[1] / 2 ** 30
        self.description = f"NVIDIA {name} ({mem:.0f} GB, CUDA)"
        self.free_bytes = lambda: cp.cuda.Device(0).mem_info[0]

    def arr(self, a):
        return self.cp.asarray(np.asarray(a, np.float32))

    def np(self, x):
        return self.cp.asnumpy(x)

    def rfftn(self, x):
        return self.cp.fft.rfftn(x)

    def irfftn(self, X, shape):
        return self.cp.fft.irfftn(X, s=shape).astype(self.cp.float32, copy=False)

    def conj(self, X):
        return self.cp.conj(X)

    def clamp_min(self, x, v):
        return self.cp.maximum(x, self.cp.float32(v))

    def sum(self, x):
        return float(self.cp.sum(x, dtype=self.cp.float64))

    def cat(self, parts, axis):
        return self.cp.concatenate(parts, axis=axis)

    def zeros_like(self, x):
        return self.cp.zeros_like(x)

    def sqrt(self, x):
        return self.cp.sqrt(x)

    def sync(self):
        self.cp.cuda.Stream.null.synchronize()

    def release(self):
        self.cp.get_default_memory_pool().free_all_blocks()


class MLXBackend(_Backend):
    name = "metal"
    is_gpu = True

    def __init__(self):
        import mlx.core as mx
        if not mx.metal.is_available():
            raise RuntimeError("Metal is not available")
        mx.set_default_device(mx.gpu)
        self.mx = mx
        try:
            info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
            dev = info.get("device_name", "Apple GPU")
            mem = info.get("memory_size", 0) / 2 ** 30
            self.description = f"{dev} ({mem:.0f} GB unified memory, Metal via MLX)"
        except Exception:
            self.description = "Apple GPU (Metal via MLX)"

    def arr(self, a):
        return self.mx.array(np.asarray(a, np.float32))

    def np(self, x):
        self.mx.eval(x)
        return np.asarray(x)

    def rfftn(self, x):
        return self.mx.fft.rfftn(x)

    def irfftn(self, X, shape):
        return self.mx.fft.irfftn(X, s=list(shape), axes=list(range(len(shape)))).astype(self.mx.float32)

    def conj(self, X):
        return self.mx.conjugate(X)

    def clamp_min(self, x, v):
        return self.mx.maximum(x, v)

    def sum(self, x):
        s = self.mx.sum(x)
        self.mx.eval(s)
        return float(s.item())

    def cat(self, parts, axis):
        return self.mx.concatenate(parts, axis=axis)

    def zeros_like(self, x):
        return self.mx.zeros_like(x)

    def sqrt(self, x):
        return self.mx.sqrt(x)

    def sync(self):
        self.mx.synchronize() if hasattr(self.mx, "synchronize") else None

    def materialize(self, *arrays):
        self.mx.eval(*[a for a in arrays if a is not None])


class TorchBackend(_Backend):
    is_gpu = True

    def __init__(self, device: str):
        import torch
        self.torch = torch
        if device == "mps":
            if not torch.backends.mps.is_available():
                raise RuntimeError("Metal (MPS) is not available")
            self.name = "metal"
            self.description = "Apple GPU (Metal via PyTorch)"
        else:
            if not torch.cuda.is_available():
                raise RuntimeError("no CUDA GPU")
            self.name = "cuda"
            p = torch.cuda.get_device_properties(0)
            self.description = f"NVIDIA {p.name} ({p.total_memory / 2 ** 30:.0f} GB, CUDA via PyTorch)"
        self.dev = torch.device(device)

    def arr(self, a):
        return self.torch.from_numpy(np.ascontiguousarray(a, np.float32)).to(self.dev)

    def np(self, x):
        return x.detach().to("cpu").numpy()

    def rfftn(self, x):
        return self.torch.fft.rfftn(x)

    def irfftn(self, X, shape):
        return self.torch.fft.irfftn(X, s=tuple(shape)).to(self.torch.float32)

    def conj(self, X):
        return self.torch.conj(X)

    def clamp_min(self, x, v):
        return self.torch.clamp(x, min=float(v))

    def sum(self, x):
        return float(x.sum(dtype=self.torch.float32).item())

    def cat(self, parts, axis):
        return self.torch.cat(parts, dim=axis)

    def zeros_like(self, x):
        return self.torch.zeros_like(x)

    def sqrt(self, x):
        return self.torch.sqrt(x)

    def sync(self):
        if self.dev.type == "mps":
            self.torch.mps.synchronize()
        elif self.dev.type == "cuda":
            self.torch.cuda.synchronize()


# --------------------------------------------------------------------------- #
# choosing one

_CPU = None
_CHOSEN = {}
_NOTES = []


def cpu() -> _Backend:
    global _CPU
    if _CPU is None:
        _CPU = NumpyBackend()
    return _CPU


def _candidates():
    if sys.platform == "darwin":
        return [("MLX", MLXBackend, ()), ("PyTorch", TorchBackend, ("mps",))]
    return [("CuPy", CupyBackend, ()), ("PyTorch", TorchBackend, ("cuda",))]


def _check(b: _Backend) -> None:
    """A small convolution on the GPU must match the CPU before the GPU is used."""
    rng = np.random.default_rng(0)
    x = rng.random((12, 40, 36), dtype=np.float32)
    k = rng.random((12, 40, 36), dtype=np.float32)
    c = cpu()
    ref = c.irfftn(c.rfftn(x) * c.conj(c.rfftn(k)), x.shape)
    got = b.np(b.irfftn(b.rfftn(b.arr(x)) * b.conj(b.rfftn(b.arr(k))), x.shape))
    err = float(np.max(np.abs(got - ref)) / np.max(np.abs(ref)))
    if not np.isfinite(err) or err > 1e-4:
        raise RuntimeError(f"GPU result differs from the CPU result (relative error {err:.1e})")
    # and a short deconvolution, the way the analysis runs it
    from . import deconv as D
    img = (rng.poisson(50, (20, 64, 64)) + 100).astype(np.float32)
    o = D.Optics(pixel_um=0.11, z_step_um=0.3)
    psf = D.theoretical_psf(o, shape=(9, 21, 21))
    a = D.richardson_lucy(img, psf, 25, noise="high", backend=b)
    r = D.richardson_lucy(img, psf, 25, noise="high", backend=cpu())
    err = float(np.max(np.abs(a - r)) / max(float(np.max(np.abs(r))), 1e-9))
    if not np.isfinite(err) or err > 0.02:
        raise RuntimeError(f"GPU deconvolution differs from the CPU result ({err:.1e})")


def select(mode: str = "auto") -> _Backend:
    """The back end to use: 'auto' tries the GPU, 'cpu' never does."""
    mode = (mode or "auto").lower()
    if os.environ.get("WORMCOLOC_GPU", "").lower() in ("0", "off", "no", "cpu"):
        mode = "cpu"
    if mode == "cpu":
        return cpu()
    if "auto" in _CHOSEN:
        return _CHOSEN["auto"]
    chosen = None
    for label, cls, args in _candidates():
        try:
            b = cls(*args)
            _check(b)
            chosen = b
            break
        except ImportError as exc:
            msg = " ".join(l.strip() for l in str(exc).splitlines() if l.strip() and set(l.strip()) != {"="})
            _NOTES.append(f"{label} not available ({msg[:200]})" if msg else f"{label} not installed")
        except Exception as exc:  # noqa: BLE001 - any failure means: not this one
            msg = " ".join(l.strip() for l in str(exc).splitlines() if l.strip())
            _NOTES.append(f"{label}: {msg[:200]}")
    _CHOSEN["auto"] = chosen or cpu()
    return _CHOSEN["auto"]


def notes() -> list:
    """Why GPU back ends were not used (for the log and the self-test)."""
    return list(_NOTES)


def cuda_library_report() -> str:
    """For the Windows self-test: are the bundled CUDA libraries loadable (this works
    without a GPU, so a build machine can check the bundle)."""
    try:
        _prepare_bundled_cuda()
        import cupy as cp
    except Exception as exc:  # noqa: BLE001
        msg = " ".join(l.strip() for l in str(exc).splitlines() if l.strip() and set(l.strip()) != {"="})
        i = msg.find("DLL dependencies")
        if i >= 0:
            import re as _re
            deps = _re.findall(r"(\S+\.dll)\s*->\s*(\S*)", msg[i:], flags=_re.I)
            bad = [f"{d} -> {p or 'NOT FOUND'}" for d, p in deps
                   if not p or not os.path.exists(p.rstrip(")"))]
            detail = "unresolved DLLs: " + (", ".join(bad) if bad else "none listed") + \
                     " | all: " + ", ".join(d for d, _ in deps)
        else:
            detail = msg[:600]
        j = msg.find("Original error")
        if j >= 0:
            detail = msg[j:j + 300] + " | " + detail
        if _PRELOAD_FAILURES:
            detail += " | DLLs that would not load: " + "; ".join(
                f"{k}: {v[:120]}" for k, v in _PRELOAD_FAILURES.items())
        return f"CuPy not available ({type(exc).__name__}: {detail})"
    parts = [f"CuPy {cp.__version__}"]
    try:
        v = cp.cuda.runtime.runtimeGetVersion()
        parts.append(f"CUDA runtime {v // 1000}.{(v % 1000) // 10}")
    except Exception as exc:  # noqa: BLE001
        parts.append(f"CUDA runtime NOT loadable ({str(exc).splitlines()[0][:80]})")
    try:
        from cupy.cuda import nvrtc
        maj, mnr = nvrtc.getVersion()
        parts.append(f"NVRTC {maj}.{mnr}")
    except Exception as exc:  # noqa: BLE001
        parts.append(f"NVRTC NOT loadable ({str(exc).splitlines()[0][:80]})")
    return ", ".join(parts)
