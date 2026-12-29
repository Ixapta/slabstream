"""Exercise the release entry points on the pytest thread."""

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import slabstream as package
import setup
from benchmarks.repro_vs_diffusers_naive import main as repro_main, run_repro_benchmark
from benchmarks.verify_package_regression import main as verify_main
from slabstream import (
    BenchmarkMode, MetricEvidence, RegressionVerdict, canonical_json,
    evaluate_regression_checks, l4_reference_metrics, verify_package_regression,
)
from slabstream.cuda_build_gate import (
    NATIVE_ROOT, NVCC_PATH, BuildGateError, Verdict, _resolve_native_root,
)

ROOT = Path(__file__).resolve().parents[1]
NAME = "slabstream"
NATIVE_FILES = [
    "include/ixapta_slabstream.h", "include/ixapta_slabstream_v5.h",
    "kernels/ixs_slabstream_cuda.cu", "kernels/ixs_slabstream_v5_host.cpp",
    "kernels/slab_decode_sm86.cu", "kernels/slab_decode_sm89_sm120.cu",
    "kernels/slab_host_ref.cpp", "kernels/slab_host_selftest.cpp",
]


class FakeBuildPy:
    """Copies the modules of the main package, like the distutils command."""

    def __init__(self, build_lib):
        self.build_lib = str(build_lib)  # setuptools has a str

    def _modules(self):
        return sorted((ROOT / "src" / NAME).glob("*.py"))

    def run(self):
        (Path(self.build_lib) / NAME).mkdir(parents=True, exist_ok=True)
        for path in self._modules():
            shutil.copy2(path, Path(self.build_lib) / NAME)
        # With --compile, distutils ends its run by compiling every output.
        missing = [name for name in self.get_outputs(include_bytecode=0)
                   if not Path(name).is_file()]
        assert missing == []

    def get_outputs(self, include_bytecode=1):
        return [str(Path(self.build_lib) / NAME / path.name) for path in self._modules()]

    def get_source_files(self):
        return [str(path.relative_to(ROOT)) for path in self._modules()]


def tree(root):
    return {path.relative_to(root).as_posix(): path.read_bytes()
            for path in sorted(root.rglob("*")) if path.is_file() and path.suffix != ".pyc"}


@pytest.fixture
def wheel(tmp_path):
    """Return the package directory of a simulated non-editable install."""
    options = setup.build_setup_kwargs(base_build_py=FakeBuildPy)
    options["cmdclass"]["build_py"](tmp_path / "site-packages").run()
    return tmp_path / "site-packages" / NAME


def test_setup_bundles_native_and_nodes(tmp_path):
    imports = [node for node in ast.parse((ROOT / "setup.py").read_text()).body
               if isinstance(node, (ast.Import, ast.ImportFrom))]
    assert {getattr(node, "module", None) or node.names[0].name for node in imports} == {
        "shutil", "pathlib"}
    options = setup.build_setup_kwargs(base_build_py=FakeBuildPy)
    assert options["packages"] == [NAME, "comfyui_nodes"]
    assert options["package_dir"] == {NAME: f"src/{NAME}", "comfyui_nodes": "comfyui_nodes"}
    assert [path.relative_to(ROOT / "native").as_posix()
            for path in setup.collect_native_files()] == NATIVE_FILES

    before = tree(ROOT / "src")
    command = options["cmdclass"]["build_py"](tmp_path / "build_lib")
    command.run()
    assert tree(ROOT / "src") == before
    built = tmp_path / "build_lib" / NAME
    native, nodes = tree(built / "_native"), tree(built / "_comfyui_nodes")
    assert [*native] == NATIVE_FILES and native == tree(ROOT / "native")
    assert [*nodes] == ["__init__.py", "slabstream_nodes.py"]
    assert nodes == tree(ROOT / "comfyui_nodes")
    outputs = command.get_outputs()
    assert len(outputs) == len({*outputs})
    assert {*outputs} == {str(path) for path in built.rglob("*") if path.is_file()}
    assert {f"native/{name}" for name in NATIVE_FILES} <= {*command.get_source_files()}


def test_native_root_prefers_the_checkout(tmp_path, wheel):
    assert _resolve_native_root() == NATIVE_ROOT == ROOT / "native"
    assert _resolve_native_root(wheel / "cuda_build_gate.py") == wheel / "_native"
    module = tmp_path / "repo" / "src" / NAME / "cuda_build_gate.py"
    checkout = tmp_path / "repo" / "native"
    assert _resolve_native_root(module) == checkout  # neither exists
    shutil.copytree(wheel / "_native", module.parent / "_native")
    assert _resolve_native_root(module) == module.parent / "_native"
    shutil.copytree(wheel / "_native", checkout)
    assert _resolve_native_root(module) == checkout


def test_bundled_native_sources_build(tmp_path, wheel):
    native, out = wheel / "_native", tmp_path / "out"
    engine = package.load_v5_engine(package.build_v5_host_library(out, native_root=native))
    bits = np.random.default_rng(7).standard_normal(50_000).astype("f4").view("u4") >> 16
    bits = bits.astype("u2")
    payload = engine.encode_v3(bits)
    assert payload[:4].tobytes() == b"IXV3"
    assert np.array_equal(engine.decode_v3(payload), bits)
    assert package.build_host_library(out, native_root=native).is_file()
    assert package.run_sanitizer_selftest(out, native_root=native).verdict is Verdict.PASS
    argv = package.v5_cuda_build_argv(out / "x.so", native_root=native)
    assert {f"-I{native / 'include'}", native / "kernels/ixs_slabstream_cuda.cu"} <= {*argv}
    assert not any(str(NATIVE_ROOT) in str(item) for item in argv)
    expected = Verdict.PASS if NVCC_PATH.is_file() else Verdict.NOT_VERIFIED
    assert package.compile_cuda_kernels(out, native_root=native).verdict is expected
    assert package.compile_v5_cuda_engine(out, native_root=native).verdict is expected
    for build in (package.build_host_library, package.build_v5_host_library,
                  package.build_v5_cuda_library):
        with pytest.raises(BuildGateError, match="inside the repository"):
            build(wheel / "build", native_root=native)


def test_release_gate_passes_from_a_wheel(tmp_path, wheel):
    """The package uses its own copy of the nodes when comfyui_nodes is not importable.

    The checkout stands in for an installed comfyui_nodes. The blocker precedes it and any
    site-packages on the path, so the result does not depend on what is installed.
    """
    blocker = tmp_path / "blocker" / "comfyui_nodes.py"
    blocker.parent.mkdir()
    blocker.write_text("raise ModuleNotFoundError('comfyui_nodes is blocked')\n")
    search_path = os.pathsep.join(map(str, (wheel.parent, blocker.parent, ROOT)))
    program = (
        "import sys, slabstream as p\n"
        "print(p.__file__)\n"
        "print(p.oss_release_gate._load_comfyui_node_mappings()['SlabStreamModelPatcher']"
        ".__module__)\n"
        "print(p.verify_package_regression(sys.argv[1]).canonical_json())\n")
    done = subprocess.run(
        [sys.executable, "-B", "-c", program, str(tmp_path / "work")], cwd=tmp_path, text=True,
        capture_output=True, env={**os.environ, "PYTHONPATH": search_path})
    assert done.returncode == 0, done.stderr
    origin, nodes, report = done.stdout.splitlines()
    assert Path(origin) == wheel / "__init__.py"
    assert nodes == f"{NAME}._comfyui_nodes.slabstream_nodes"
    assert json.loads(report)["verdict"] == "PASS"


def test_release_gate_and_cli(tmp_path, capsys):
    report = verify_package_regression(tmp_path)
    assert report.verdict is RegressionVerdict.PASS
    assert report.max_abs_err == report.differing_bits == report.frag_delta_bytes == 0
    assert report.ring_allocations == 1 and report.failing_checks == ()
    for name, value in (
        ("differing_bits", 1), ("frag_delta_bytes", 256), ("ring_allocations", 2),
        ("max_abs_err", float("nan")), ("native_ixsb_v3", False), ("compression_ratio", 0.73),
        ("comfyui_patch_unhook", False), ("mixed_dtype_forward", False),
        ("timeline_no_regression", False), ("canonical_serialization", False),
        ("invariant_slot_offsets", False),
    ):
        failed = evaluate_regression_checks(replace(report.checks, **{name: value}))
        assert failed.verdict is RegressionVerdict.FAIL
        assert failed.failing_checks == (name,)
    args = ["--work-dir", str(tmp_path / "other"), "--mode", "offline_deterministic"]
    assert verify_main(args) == 0
    output = capsys.readouterr().out
    assert output == report.canonical_json() + "\n"
    for work_dir in (tmp_path, tmp_path / "other"):
        assert (work_dir / "regression_report.json").read_bytes() == output.encode("utf-8")
    assert json.loads(output)["verdict"] == "PASS"


def test_repro_evidence_and_canonical_cli(capsys):
    reference = l4_reference_metrics()
    assert reference.evidence is MetricEvidence.MEASURED_L4_BASELINE
    assert [row.step_ms for row in reference.rows] == [1419.69, 1346.16, 2454.68, 1627.86]
    mode = BenchmarkMode.OFFLINE_DETERMINISTIC
    first = run_repro_benchmark(mode, seed=2026)
    assert first["executed"]["evidence"] is MetricEvidence.EXECUTED_OFFLINE_CPU
    assert first["executed"]["differing_bits"] == 0
    assert first["l4_reference"]["evidence"] is MetricEvidence.MEASURED_L4_BASELINE
    for _ in range(2):
        assert repro_main(["--mode", mode, "--seed", "2026"]) == 0
        assert capsys.readouterr().out == canonical_json(first) + "\n"


def test_release_docs_and_exports():
    readme = (ROOT / "README.md").read_text()
    for text in ("SlabStreamModelPatcher", "SlabStreamVRAMConfig", "apply_slabstream_offload",
                 "DFloat11", "1419.69", "1627.86", "compute-sanitizer", "CONDITIONAL-GO",
                 "build_v5_cuda_library", "pip install .`", "pip install -e .`"):
        assert text in readme
    assert not re.search(r"(?<![\w.])(/(tmp|home|root|Users)\b|~/)", readme)
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert (ROOT / "LICENSE").read_text().startswith("MIT License")
    assert project["license"] == "MIT"
    assert package.__version__ == project["version"] == "0.1.0"
    assert len(set(package.__all__)) == len(package.__all__)
    assert all(hasattr(package, name) for name in package.__all__)
    assert {"run_sota_comparison", "apply_slabstream_offload", "verify_package_regression",
            "evaluate_regression_checks", "l4_reference_metrics"} <= set(package.__all__)
