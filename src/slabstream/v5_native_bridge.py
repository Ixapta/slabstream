"""Build and load the v5 native library, and gate its CUDA kernels."""

import ctypes
import os
import tempfile
import weakref
from contextlib import suppress
from ctypes import POINTER, c_int32, c_uint32, c_uint64, c_void_p
from enum import IntEnum
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import numpy as np
from numpy.ctypeslib import ndpointer

from slabstream.cuda_build_gate import (
    NVCC_OPTIONS, NVCC_PATH, BuildGateError, CudaBuildResult, ToolchainState, Verdict,
    _resolve_native_root, _run_all, parse_ptxas_report,
)
from slabstream.slab_abi_bridge import SlabAbiError

V5_ABI = 5, (64, 8656, 8, 64)  # version and struct sizes
V5_KERNELS = "ixs_v3_bf16_unpack_kernel", "ixs_poison_nan_kernel", "ixs_spin_cycles_kernel"
SUPPORTED_CUDA_ARCHS = "sm_86", "sm_89", "sm_120"
V5Status = IntEnum(
    "V5Status", "OK ARGUMENT SIZE MAGIC OFFSET STREAM CAPACITY RESOURCE CUDA", start=0)

# Arrays must have this dtype, be contiguous and, for outputs, writable.
_BITS, _BITS_OUT, _BYTES, _BYTES_OUT = (
    ndpointer(dtype, flags=flags) for dtype in (np.uint16, np.uint8) for flags in ("C", "C,W"))
_LIST, _U64S = POINTER(c_void_p), POINTER(c_uint64)
_SIGNATURES = {
    "v5_abi_version": (c_uint32,),
    "v5_struct_sizes": (None, POINTER(c_uint32)),
    "v3_encode_bf16_mt": (c_int32, _BITS, c_uint64, _BYTES_OUT, c_uint64, c_uint32, _U64S),
    "v3_decode_bf16_host": (c_int32, _BYTES, c_uint64, _BITS_OUT, c_uint64),
    "staging_worker_create": (c_void_p, c_uint32),
    "staging_worker_copy_batch_async": (c_int32, c_void_p, _LIST, _LIST, _U64S, c_uint32),
    "staging_worker_wait": (c_int32, c_void_p),
    "staging_worker_destroy": (None, c_void_p),
}
# Unbound, ctypes would cut these opaque pointers to 32 bits.
_CUDA_SIGNATURES = {
    "cuda_engine_destroy": (None, c_void_p),
    "cuda_engine_attach": (
        c_int32, c_void_p, c_uint64, c_uint32, c_void_p, c_uint64, c_uint32, _LIST),
    "cuda_engine_create_owned": (c_int32, c_uint64, c_uint32, c_uint64, c_uint32, _LIST),
    "cuda_engine_slot_ptr": (c_void_p, c_void_p, c_uint32),
    "cuda_async_h2d_raw": (c_int32, c_void_p, c_uint32, c_void_p, c_uint64),
    "cuda_async_h2d_staging": (c_int32, c_void_p, c_uint32, c_void_p, c_uint64),
    "cuda_launch_v3_decode_dev": (c_int32, c_void_p, c_uint32, c_void_p),
    "cuda_decode_from_staging_v3": (c_int32, c_void_p, c_uint32, c_uint32),
    "cuda_async_h2d_and_decode_v3": (
        c_int32, c_void_p, c_uint32, c_uint32, c_void_p, c_uint64),
    "cuda_wait_ready": (c_int32, c_void_p, c_uint32, c_void_p),
    "cuda_release_slot": (c_int32, c_void_p, c_uint32, c_void_p),
    "cuda_poison_slot_nan": (c_int32, c_void_p, c_uint32),
    "cuda_inject_spin": (c_int32, c_void_p, c_uint32, c_uint64),
    "cuda_get_stats": (c_int32, c_void_p, c_void_p),
}


def build_v5_host_library(
    build_dir: Path, opt_level: int = 3, *, native_root: Path | None = None,
) -> Path:
    """Build libixs_v5_host.so in build_dir, outside the repository."""
    root = Path(native_root or _resolve_native_root()).resolve()
    target = build_dir / "libixs_v5_host.so"
    [(status, _, errors)] = _run_all([[
        "g++", *"-std=c++20 -fPIC -shared -pthread -Wall -Wextra -Werror".split(), f"-O{opt_level}",
        f"-I{root / 'include'}", root / "kernels/ixs_slabstream_v5_host.cpp", "-o", target,
    ]], build_dir, native_root=root)
    if status != 0:
        raise BuildGateError(f"{target.name} does not build:\n{errors}")
    return target


def _check(status: int) -> None:
    if status != V5Status.OK:
        raise SlabAbiError(f"native status {V5Status(status).name}")


class IxsPinnedStagingWorker:
    """Native copy threads."""

    def __init__(self, library: ctypes.CDLL, threads: int = 2) -> None:
        self._library, self._buffers = library, []
        self._handle = library.ixs_staging_worker_create(threads)
        if not self._handle:
            raise SlabAbiError("no staging threads")
        weakref.finalize(self, library.ixs_staging_worker_destroy, self._handle)

    def copy_batch_async(self, targets: list[np.ndarray], sources: list[np.ndarray]) -> None:
        """Queue one uint8 copy per pair. Do not touch the arrays before wait."""
        sizes = [source.size for source in sources]
        if sizes != [target.size for target in targets]:
            raise SlabAbiError("batch sizes differ")
        self._buffers += *targets, *sources  # keeps the memory alive
        count = len(sizes)
        _check(self._library.ixs_staging_worker_copy_batch_async(
            self._handle, (c_void_p * count)(*(_BYTES_OUT.from_param(a).data for a in targets)),
            (c_void_p * count)(*(_BYTES.from_param(a).data for a in sources)),
            (c_uint64 * count)(*sizes), count))

    def wait(self) -> None:
        _check(self._library.ixs_staging_worker_wait(self._handle))
        self._buffers.clear()


class V5Engine:
    """Codec of BF16 bits, held as uint16, and IXV3 payloads."""

    def __init__(self, library: ctypes.CDLL) -> None:
        self.library = library

    def encode_v3(self, bits: np.ndarray, threads: int = 4) -> np.ndarray:
        payload, written = np.empty(4 * bits.size + 32768, np.uint8), c_uint64()
        _check(self.library.ixs_v3_encode_bf16_mt(
            bits, bits.size, payload, payload.size, threads, written))
        return payload[:written.value]

    def decode_v3(self, payload: np.ndarray) -> np.ndarray:
        # An element takes over a byte, so the decoder refuses a larger count.
        count = int.from_bytes(payload[8:16].tobytes(), "little")
        slab = np.zeros(min(count, payload.size), np.uint16)
        _check(self.library.ixs_v3_decode_bf16_host(
            payload.copy(), payload.size, slab, slab.size))  # a copy is always aligned
        return slab


def _bind_v5_library(library):
    """Declare every host symbol, and the CUDA symbols the library has."""
    present = {name: signature for name, signature in _CUDA_SIGNATURES.items()
               if hasattr(library, f"ixs_{name}")}
    for name, (restype, *argtypes) in (_SIGNATURES | present).items():
        function = getattr(library, f"ixs_{name}")
        function.restype, function.argtypes = restype, argtypes
    return library


def load_v5_engine(library_path: Path) -> V5Engine:
    """Bind the library and refuse one whose ABI version or struct sizes differ."""
    library = _bind_v5_library(ctypes.CDLL(str(library_path)))
    sizes = (c_uint32 * 4)()
    library.ixs_v5_struct_sizes(sizes)
    found = library.ixs_v5_abi_version(), tuple(sizes)
    if found != V5_ABI:
        raise SlabAbiError(f"expected ABI {V5_ABI}, found {found}")
    return V5Engine(library)


def compile_v5_cuda_engine(
    build_dir: Path, nvcc: Path = NVCC_PATH, opt_level: int = 3, *,
    native_root: Path | None = None,
) -> CudaBuildResult:
    """Compile the kernels for sm_89 and require zero spills. Nothing runs on a GPU."""
    if not nvcc.is_file():
        return CudaBuildResult(ToolchainState.ABSENT, Verdict.NOT_VERIFIED)
    root = Path(native_root or _resolve_native_root()).resolve()
    [(status, output, errors)] = _run_all([[
        nvcc, *NVCC_OPTIONS, f"-I{root / 'include'}", f"-O{opt_level}", "-arch=sm_89",
        "-o", build_dir / "v5.cubin", root / "kernels/ixs_slabstream_cuda.cu",
    ]], build_dir, native_root=root)
    _, records, failures = parse_ptxas_report(output + errors, "sm_89", V5_KERNELS)
    if status != 0:
        failures += (f"nvcc returned {status}: {errors}",)
    return CudaBuildResult(
        ToolchainState.PRESENT, Verdict.FAIL if failures else Verdict.PASS, records, failures)


def v5_cuda_build_argv(
    target: Path, *, arch: str = "sm_89", opt_level: int = 3, nvcc: Path = NVCC_PATH,
    native_root: Path | None = None,
) -> list[str | Path]:
    """Return the nvcc command that links the engine and the host codec into target."""
    if arch not in SUPPORTED_CUDA_ARCHS:
        raise BuildGateError(f"arch must be one of {SUPPORTED_CUDA_ARCHS}, not {arch!r}")
    if type(opt_level) is not int or not 0 <= opt_level <= 3:
        raise BuildGateError(f"opt_level must be an int in 0..3, not {opt_level!r}")
    root = Path(native_root or _resolve_native_root()).resolve()
    return [
        nvcc, "-std=c++20", "--shared", "-Xcompiler", "-fPIC,-pthread", f"-O{opt_level}",
        f"-arch={arch}", "--fmad=false",
        "--ptxas-options=-v,--warn-on-spills,--warn-on-local-memory-usage",
        f"-I{root / 'include'}", root / "kernels/ixs_slabstream_cuda.cu", "-o", target,
    ]


def build_v5_cuda_library(
    output_dir: Path | None = None, *, arch: str = "sm_89", opt_level: int = 3,
    nvcc: Path = NVCC_PATH, native_root: Path | None = None,
) -> Path:
    """Build libixs_v5_cuda.so for load_v5_engine, or return the cached build of these sources.

    Refuses a build whose kernels spill or use local memory.
    """
    root = Path(native_root or _resolve_native_root()).resolve()
    command = v5_cuda_build_argv(  # validates
        Path(), arch=arch, opt_level=opt_level, nvcc=nvcc, native_root=root)
    shared = Path(tempfile.gettempdir()) / "slabstream_v5_cache"
    base = shared if output_dir is None else Path(output_dir)
    if base.resolve().is_relative_to(root.parent):
        raise BuildGateError(f"output directory {base} is inside the repository")
    if output_dir is None:
        with suppress(FileExistsError):  # once it is ours, no other user can replace it
            base.mkdir(0o700)
        if base.is_symlink() or base.lstat().st_uid != os.getuid():
            raise BuildGateError(f"{base} is a link or belongs to another user")
    digest = sha256()
    for source in "include/ixapta_slabstream_v5.h", "kernels/ixs_slabstream_cuda.cu":
        digest.update((root / source).read_bytes())
    digest.update(f"{arch}{opt_level}".encode())
    build_dir = base / f"{arch}_{digest.hexdigest()[:16]}"
    target = build_dir / "libixs_v5_cuda.so"
    if target.is_file():
        return target
    command[-1] = built = build_dir / f"{uuid4().hex}.so"  # not shared with concurrent builds
    if not nvcc.is_file():
        raise BuildGateError(f"no nvcc at {nvcc}")
    try:
        [(status, output, errors)] = _run_all([command], build_dir)
        failures = parse_ptxas_report(output + errors, arch, V5_KERNELS).failures
        if status != 0 or failures:
            raise BuildGateError(f"nvcc returned {status}, {failures}:\n{errors}")
        built.replace(target)
    finally:
        built.unlink(missing_ok=True)
    return target
