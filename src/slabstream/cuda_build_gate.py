"""Build and sanitizer gate for the native slab engine. No CUDA kernel is executed."""

import os
import re
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import NamedTuple

_NATIVE_SENTINEL = Path("kernels/ixs_slabstream_v5_host.cpp")


def _resolve_native_root(module_file: Path | str | None = None) -> Path:
    """Return native/ of the checkout, else the _native/ that a wheel puts in the package."""
    origin = Path(__file__ if module_file is None else module_file).resolve()
    packaged = origin.parent / "_native"
    if len(origin.parents) <= 2:
        return packaged
    checkout = origin.parents[2] / "native"
    for root in checkout, packaged:
        if (root / _NATIVE_SENTINEL).is_file():
            return root
    return checkout


NATIVE_ROOT = _resolve_native_root()
NVCC_PATH = Path("/usr/local/cuda/bin/nvcc")
INCLUDE = f"-I{NATIVE_ROOT / 'include'}"
GXX = (
    "g++", "-std=c++20", "-Wall", "-Wextra", "-Wpedantic", "-Wconversion", "-Wshadow", "-Werror",
    "-ffp-contract=off",
)
NVCC_OPTIONS = (
    "-std=c++20", "--cubin", "-Werror", "all-warnings", "--fmad=false",
    "--ptxas-options=-v,--warn-on-spills,--warn-on-local-memory-usage",
)

_ENTRY = re.compile(r"Compiling entry function '(\w+)' for '(\w+)'")
_REGISTERS = re.compile(r"Used (\d+) registers")
_LOCAL = re.compile(r"(\d+) bytes (?:lmem|local|stack frame|cumulative stack size)")
_SPILL = re.compile(r"(\d+) bytes spill")
_WARNING = re.compile(r"warning.*(?:spill|local memory|lmem)", re.IGNORECASE)


class BuildGateError(RuntimeError):
    """A host build failed, or a build directory lies inside the repository."""


class ToolchainState(StrEnum):
    PRESENT = "PRESENT"
    ABSENT = "ABSENT"


class Verdict(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    NOT_VERIFIED = "NOT_VERIFIED"


class EvidenceKind(StrEnum):
    EXECUTED = "EXECUTED"
    DESIGN_CONTRACT = "DESIGN_CONTRACT"


@dataclass(frozen=True)
class KernelBuild:
    architecture: str
    variant: str

    @property
    def kernels(self) -> tuple[str, ...]:
        return f"ixs_{self.variant}_bf16_unpack", f"ixs_{self.variant}_packed4_unpack"


KERNEL_BUILDS = (
    KernelBuild("sm_86", "sm86"), KernelBuild("sm_89", "sm89_sm120"),
    KernelBuild("sm_120", "sm89_sm120"),
)


class KernelRecord(NamedTuple):
    architecture: str
    kernel: str
    registers: int
    local_bytes: int
    spill_bytes: int
    raw_line: str


class PtxasReport(NamedTuple):
    verdict: Verdict
    records: tuple[KernelRecord, ...]
    failures: tuple[str, ...]


class CudaBuildResult(NamedTuple):
    toolchain: ToolchainState
    verdict: Verdict
    records: tuple[KernelRecord, ...] = ()
    failures: tuple[str, ...] = ()
    gpu_kernel_execution: EvidenceKind = EvidenceKind.DESIGN_CONTRACT
    cuda_graph_capture: EvidenceKind = EvidenceKind.DESIGN_CONTRACT


class SanitizerResult(NamedTuple):
    verdict: Verdict
    returncode: int
    stdout: str
    stderr: str
    arena_allocations: int
    arena_releases: int
    leak_check: str = (
        "LeakSanitizer is disabled because it does not work under ptrace; the arena "
        "allocation and release counters are compared instead."
    )
    evidence: EvidenceKind = EvidenceKind.EXECUTED


def _run_all(
    commands: Sequence[Sequence[str | Path]], build_dir: Path, *,
    native_root: Path | None = None, **environment: str,
) -> list[tuple[int, str, str]]:
    """Run commands concurrently and return each exit status, stdout and stderr."""
    root = Path(native_root or _resolve_native_root()).resolve()
    if build_dir.resolve().is_relative_to(root.parent):
        raise BuildGateError(f"build directory {build_dir} is inside the repository")
    scratch = build_dir / "tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    running = [subprocess.Popen(
        ["timeout", "--signal=KILL", "120", *command], text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        env={**os.environ, "TMPDIR": str(scratch), **environment},
    ) for command in commands]
    outputs = [process.communicate() for process in running]
    return [(process.returncode, *output)
            for process, output in zip(running, outputs, strict=True)]


def _compile_host(
    target: Path, *arguments: str | Path, native_root: Path | None = None,
) -> Path:
    root = Path(native_root or _resolve_native_root()).resolve()
    command = [*GXX, f"-I{root / 'include'}", root / "kernels/slab_host_ref.cpp", *arguments,
               "-o", target]
    [(status, _, errors)] = _run_all([command], target.parent, native_root=root)
    if status != 0:
        raise BuildGateError(f"{target.name} does not build:\n{errors}")
    return target


def build_host_library(
    build_dir: Path, opt_level: int = 3, *, native_root: Path | None = None,
) -> Path:
    """Build the shared library without sanitizers, so ctypes needs no LD_PRELOAD."""
    target = build_dir / "libixs_slab_host.so"
    return _compile_host(target, f"-O{opt_level}", "-fPIC", "-shared", native_root=native_root)


def run_sanitizer_selftest(
    build_dir: Path, opt_level: int = 1, *, native_root: Path | None = None,
) -> SanitizerResult:
    """Build and run the standalone self-test under both sanitizers."""
    root = Path(native_root or _resolve_native_root()).resolve()
    binary = _compile_host(
        build_dir / "slab_host_selftest", root / "kernels/slab_host_selftest.cpp",
        f"-O{opt_level}", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
        "-fno-sanitize-recover=all", native_root=root,
    )
    [(status, output, errors)] = _run_all(
        [[binary]], build_dir, native_root=root, ASAN_OPTIONS="detect_leaks=0")
    counters = re.search(r"arena_allocations=(\d+) arena_releases=(\d+)", output)
    allocations, releases = map(int, counters.groups()) if counters else (0, 0)
    reported = re.search(r"ERROR: AddressSanitizer|runtime error:", errors)
    clean = status == 0 and reported is None and allocations == releases > 0
    verdict = Verdict.PASS if clean else Verdict.FAIL
    return SanitizerResult(verdict, status, output, errors, allocations, releases)


def parse_ptxas_report(report: str, architecture: str, kernels: Sequence[str]) -> PtxasReport:
    """Require one register record per kernel, and no spill or local memory anywhere.

    An omitted field counts as zero only for a kernel that has a register record.
    """
    records, failures = [], []
    _, *sections = re.split(r"^(?=.*Compiling entry function)", report, flags=re.MULTILINE)
    for section in sections:
        entry = _ENTRY.search(section)
        local, spill = (max(map(int, field.findall(section)), default=0)
                        for field in (_LOCAL, _SPILL))
        records += [
            KernelRecord(entry[2], entry[1], int(match[1]), local, spill, line)
            for line in section.splitlines() if entry and (match := _REGISTERS.search(line))
        ]
    for line in report.splitlines():
        used = _LOCAL.findall(line) + _SPILL.findall(line)
        if _WARNING.search(line) or any(map(int, used)):
            failures.append(f"{architecture}: spill or local memory: {line.strip()}")
    found = sorted((record.architecture, record.kernel) for record in records)
    if not kernels or found != sorted((architecture, kernel) for kernel in kernels):
        failures.append(f"{architecture}: expected one record of each {kernels}, found {found}")
    return PtxasReport(
        Verdict.FAIL if failures else Verdict.PASS, tuple(records), tuple(failures))


def compile_cuda_kernels(
    build_dir: Path, nvcc: Path = NVCC_PATH, opt_level: int = 3, *,
    native_root: Path | None = None,
) -> CudaBuildResult:
    """Compile every kernel build concurrently and gate the ptxas reports."""
    if not nvcc.is_file():
        return CudaBuildResult(ToolchainState.ABSENT, Verdict.NOT_VERIFIED)
    root = Path(native_root or _resolve_native_root()).resolve()
    cubins = {build: build_dir / f"{build.architecture}.cubin" for build in KERNEL_BUILDS}
    runs = _run_all([[
        nvcc, *NVCC_OPTIONS, f"-I{root / 'include'}", f"-O{opt_level}",
        f"-arch={build.architecture}", "-o", cubin,
        root / "kernels" / f"slab_decode_{build.variant}.cu",
    ] for build, cubin in cubins.items()], build_dir, native_root=root)
    records, failures = [], []
    for (build, cubin), (status, output, errors) in zip(cubins.items(), runs, strict=True):
        report = parse_ptxas_report(output + errors, build.architecture, build.kernels)
        records += report.records
        failures += report.failures
        if status != 0 or not cubin.is_file():
            failures.append(f"{build.architecture}: nvcc returned {status}: {errors}")
    verdict = Verdict.FAIL if failures else Verdict.PASS
    return CudaBuildResult(ToolchainState.PRESENT, verdict, tuple(records), tuple(failures))
