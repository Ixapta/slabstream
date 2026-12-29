"""Offline wheel, planner and CPU codec parity."""

import base64
import csv
import hashlib
import inspect
import json
import os
import shutil
import subprocess
import sys
import zipfile
from email import message_from_bytes
from pathlib import Path
from unittest.mock import patch

import numpy
import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "slabstream"
DIST = f"{PACKAGE}-0.1.0"
INFO = f"{DIST}.dist-info"


def _stage(stage):
    sources = {f"{PACKAGE}/{p.name}": p for p in (ROOT / "src" / PACKAGE).glob("*.py")}
    for namespace in ("comfyui_nodes", "_comfyui_nodes"):
        for name in ("__init__.py", "slabstream_nodes.py"):
            sources[f"{PACKAGE}/{namespace}/{name}"] = ROOT / "comfyui_nodes" / name
    for pattern in ("include/*.h", "kernels/*.cpp", "kernels/*.cu"):
        for path in (ROOT / "native").glob(pattern):
            sources[f"{PACKAGE}/_native/{path.relative_to(ROOT / 'native')}"] = path
    sources[f"{INFO}/LICENSE"] = ROOT / "LICENSE"
    inputs = {ROOT / name for name in ("pyproject.toml", "setup.py", "MANIFEST.in", "README.md")}
    for path in inputs.union(sources.values()):
        target = stage / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    return sources


def _program(entry, *helpers):
    """Send just the required functions to -c."""
    return "\n".join([
        "import json", "from pathlib import Path", *map(inspect.getsource, (*helpers, entry)),
        f"print(json.dumps({entry.__name__}(), allow_nan=False))",
    ])


def _build_wheel():
    import runpy
    import shutil
    import sys
    import tomllib
    from pip._vendor.distlib.wheel import Wheel

    stage, purelib, wheelhouse = map(Path, sys.argv[1:])
    project = tomllib.loads((stage / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    setup = runpy.run_path(str(stage / "setup.py"), run_name="wheel_layout")
    layout = setup["build_distribution_kwargs"](base_build_py=object)
    package = project["name"].replace("-", "_")
    assert layout["packages"] == [package, f"{package}.comfyui_nodes"]
    for name in layout["packages"]:
        dest = purelib.joinpath(*name.split("."))
        dest.mkdir(parents=True)
        for source in (stage / layout["package_dir"][name]).glob("*.py"):
            shutil.copyfile(source, dest / source.name)
    setup["copy_bundled_assets"](stage, purelib)

    dist = f"{package}-{project['version']}"
    info = purelib / f"{dist}.dist-info"
    info.mkdir()
    headers = [
        "Metadata-Version: 2.1", f"Name: {project['name']}", f"Version: {project['version']}",
        f"Summary: {project['description']}", f"License: {project['license']}",
        f"Author: {project['authors'][0]['name']}",
        f"Requires-Python: {project['requires-python']}",
        *(f"Requires-Dist: {req}" for req in project["dependencies"]),
    ]
    (info / "METADATA").write_text("\n".join(headers) + "\n\n", encoding="utf-8")
    shutil.copyfile(stage / "LICENSE", info / "LICENSE")
    wheel = Wheel(str(wheelhouse / f"{dist}-py3-none-any.whl"))
    return wheel.build({"purelib": str(purelib)},
                       tags={"pyver": ["py3"], "abi": ["none"], "arch": ["any"]},
                       wheel_version=(1, 0))


def _inspect_wheel(wheel, sources):
    record = f"{INFO}/RECORD"
    names = set(sources) | {record, f"{INFO}/WHEEL", f"{INFO}/METADATA"}
    with zipfile.ZipFile(wheel) as archive:
        # Reject duplicates and unexpected paths.
        assert sorted(archive.namelist()) == sorted(names)
        pkg_info = message_from_bytes(archive.read(f"{INFO}/METADATA"))
        assert pkg_info["Metadata-Version"] == "2.1" and pkg_info["License"] == "MIT"
        assert pkg_info.get_all("Name") == ["slabstream"]
        assert pkg_info.get_all("Version") == ["0.1.0"]
        assert pkg_info.get_all("Requires-Python") == [">=3.12"]
        assert pkg_info.get_all("Requires-Dist") == ["numpy>=2.0"]
        wheel_info = message_from_bytes(archive.read(f"{INFO}/WHEEL"))
        assert wheel_info["Generator"].startswith("distlib ")
        assert wheel_info["Wheel-Version"] == "1.0"
        assert wheel_info["Root-Is-Purelib"] == "true"
        assert wheel_info.get_all("Tag") == ["py3-none-any"]

        expected = [[record, "", ""]]
        for name in names - {record}:
            data = archive.read(name)
            if name in sources:
                assert data == sources[name].read_bytes(), name
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
            expected.append([name, "sha256=" + digest.decode("ascii"), str(len(data))])
        rows = csv.reader(archive.read(record).decode("utf-8").splitlines())
        assert sorted(rows) == sorted(expected)
        native_count = sum(p.startswith(f"{PACKAGE}/_native/") for p in archive.namelist())
        assert native_count == 8
        return native_count


def _origins(package, namespaces):
    from types import ModuleType

    tmp_path = Path.cwd().resolve()
    site = (tmp_path / "site").resolve(strict=True)
    assert site == tmp_path / "site"
    modules = {value for value in vars(package).values() if isinstance(value, ModuleType)}
    assert {package.dropin_adapters, package.wan_prefetcher, package.v5_native_bridge,
            package.bench_contract, package.slabstream_runtime, *namespaces} <= modules
    for module in (package, *modules, *(ns.slabstream_nodes for ns in namespaces)):
        origin = Path(module.__file__).resolve(strict=True)
        assert origin.is_relative_to(site) and origin.is_relative_to(tmp_path), origin
        path = site.joinpath(*module.__name__.split("."))
        expected = path / "__init__.py" if hasattr(module, "__path__") else path.with_suffix(".py")
        assert origin == expected
    assert package.__version__ == "0.1.0"
    native = package.cuda_build_gate.NATIVE_ROOT.resolve(strict=True)
    assert native == site / package.__name__ / "_native"
    return str(Path(package.__file__).resolve().relative_to(tmp_path))


def _nodes(namespace, depth):
    from slabstream import ExecutionBackend, SlabStreamConfig

    classes = namespace.NODE_CLASS_MAPPINGS
    display = {
        "SlabStreamModelPatcher": "SlabStream Model Patcher",
        "SlabStreamVRAMConfig": "SlabStream VRAM Config",
    }
    assert namespace.NODE_DISPLAY_NAME_MAPPINGS == display
    assert classes.keys() == display.keys()
    for key, cls in classes.items():
        assert cls.__name__ == key and cls is getattr(namespace.slabstream_nodes, key)
        assert cls.__module__ == namespace.slabstream_nodes.__name__
    patcher = classes["SlabStreamModelPatcher"]()
    builder = classes["SlabStreamVRAMConfig"]()
    assert patcher.FUNCTION == "patch_model" and patcher.RETURN_TYPES == ("MODEL",)
    assert builder.FUNCTION == "build_config" and builder.RETURN_TYPES == ("SLABSTREAM_CONFIG",)
    config, = builder.build_config(vram_budget_gb=12.0, activation_reserve_gb=1.6,
                                   ring_depth=depth, backend="cpu_simulated")
    assert isinstance(config, SlabStreamConfig) and config.backend is ExecutionBackend.CPU_SIMULATED
    assert (config.vram_budget_gb, config.activation_reserve_gb) == (12.0, 1.6)
    assert config.ring_depth == depth
    return patcher, builder


def _codec(host, native_root):
    from ctypes import c_uint32
    from hashlib import sha256
    import numpy as np
    import pytest
    from slabstream import build_v5_host_library, load_v5_engine
    from slabstream.slab_abi_bridge import SlabAbiError
    from slabstream.slab_oracle import count_differing_bits

    library = build_v5_host_library(host, opt_level=1, native_root=native_root)
    assert library.resolve(strict=True).parent == host
    engine = load_v5_engine(library)
    sizes = (c_uint32 * 4)()
    engine.library.ixs_v5_struct_sizes(sizes)
    abi = engine.library.ixs_v5_abi_version()
    assert (abi, tuple(sizes)) == (5, (64, 8656, 8, 64))

    def verify(payload, bits):
        result = engine.decode_v3(payload)
        assert result.shape == bits.shape and result.dtype == bits.dtype
        assert np.array_equal(result, bits)
        difference = count_differing_bits(result, bits)
        assert difference == 0
        return difference

    digest = sha256()
    lengths, differing, rejected = [], 0, 0
    for length in (1, 127, 4095, 4096, 4097):
        bits = np.arange(length, dtype=np.uint16)
        payload = engine.encode_v3(bits.copy())
        original = payload.tobytes()
        digest.update(original)
        assert payload.dtype == np.uint8 and original[:4] == b"IXV3"
        differing += verify(payload, bits)
        damaged = payload.copy()
        damaged[0] ^= 1
        with pytest.raises(SlabAbiError, match="MAGIC") as caught:
            engine.decode_v3(damaged)
        assert caught.type is SlabAbiError
        rejected += 1
        assert payload.tobytes() == original
        differing += verify(payload, bits)
        assert payload.tobytes() == original
        lengths.append(bits.size)
    return dict(abi=abi, codec_lengths=lengths, payload_sha256=digest.hexdigest(),
                differing_bits=differing, magic_rejections=rejected)


def _schedule(depth=2, tile_bytes=128 * 2**20):
    from slabstream.dropin_adapters import StreamScheduleConfig
    from slabstream.slab_oracle import CodecMode

    return StreamScheduleConfig(ring_depth=depth, tile_bytes=tile_bytes, warp_unpack_width=32,
                                codec=CodecMode.LOSSLESS_BF16, lookahead_blocks=1,
                                boundary_lead_steps=0)


def _check_plan(plan, n, depth):
    from itertools import batched
    from slabstream.dropin_adapters import Framework, HookPhase

    assert plan.framework is Framework.COMFYUI
    assert plan.schedule.ring_depth == depth and plan.schedule.lookahead_blocks == 1
    assert plan.slab_bytes == 512 and plan.ring_bytes == 512 * depth
    assert len(plan.hooks) == 4 * n
    for step in range(2):
        assert plan.step_offsets(step) == tuple((j % depth) * 512 for j in range(n))
    for index, (pre, post) in enumerate(batched(plan.hooks, 2)):
        step, j = divmod(index, n)
        assert pre.phase is HookPhase.PRE_FORWARD and post.phase is HookPhase.POST_FORWARD
        for hook in (pre, post):
            assert (hook.step, hook.pass_index, hook.module_index) == (step, 0, j)
            assert (hook.slot, hook.slab_byte_offset) == (j % depth, (j % depth) * 512)


def _boundaries():
    import random
    from collections import Counter
    from math import inf, nan
    import pytest
    from slabstream.dropin_adapters import (
        CatalogBlock, HookPlanError, ScheduleConfigError, plan_comfyui_hooks,
    )
    from slabstream.slabstream_runtime import SlabStreamConfig, SlabStreamError
    from slabstream.wan_prefetcher import plan_expert_prefetch

    seed = 82026
    rng = random.Random(seed)
    cases, rejected = Counter(), Counter()

    def exercise(call, *args, **kwargs):
        cases[call.__name__] += 1
        return call(*args, **kwargs)

    def reject(error, call, *args, match=None, **kwargs):
        with pytest.raises(error, match=match) as caught:
            exercise(call, *args, **kwargs)
        assert caught.type is error
        if error is ScheduleConfigError:
            assert caught.value.field == "tile_bytes"
        rejected[caught.type.__name__] += 1

    def prefetch(count, size):
        return plan_expert_prefetch(timesteps=(1.0, 0.5, 0.0), boundary=0.5, block_count=count,
                                    guidance_passes=1, lookahead=1, staging_bytes=size,
                                    staging_bytes_per_s=1.0, step_time_s=1.0)

    def bad_config(field, value):
        reject(SlabStreamError, SlabStreamConfig, match=f"^{field} ", **{field: value})

    for count in (0, 1, 2):
        reject(ValueError, prefetch, count, 1, match="invalid pass count or lookahead")
    for size in (0, -1):
        reject(ValueError, prefetch, 3, size, match="staging must be positive")

    low, high = 128 * 2**20, 2048 * 2**20
    schedule, blocks = _schedule(), [CatalogBlock(129)]
    reject(HookPlanError, plan_comfyui_hooks, schedule, [])
    for value in (0, -1):
        reject(HookPlanError, plan_comfyui_hooks, schedule, [CatalogBlock(value)])
        for key in ("steps", "guidance_passes"):
            reject(HookPlanError, plan_comfyui_hooks, schedule, blocks, **{key: value})
    for tile in (0, -256, low - 256, low + 1, high - 128, high + 256):
        reject(ScheduleConfigError, plan_comfyui_hooks, _schedule(tile_bytes=tile), blocks)
    for field in ("vram_budget_gb", "host_pin_budget_gb"):
        for value in (0, -1, nan, inf, -inf):
            bad_config(field, value)
    for reserve in (12.0, 12.5):
        bad_config("activation_reserve_gb", reserve)
    for depth in (-1, 0, 1, 9):
        bad_config("ring_depth", depth)

    iterations = 0
    for _ in range(32):
        negative = -rng.randint(1, 2**32)
        reject(ValueError, prefetch, negative, 1, match="invalid pass count or lookahead")
        reject(ValueError, prefetch, 3, negative, match="staging must be positive")
        reject(OverflowError, prefetch, 3, 1 << rng.randint(1024, 1152))
        reject(HookPlanError, plan_comfyui_hooks, schedule, [CatalogBlock(negative)])
        tile = (1 << rng.randint(65, 128)) + low
        reject(ScheduleConfigError, plan_comfyui_hooks, _schedule(tile_bytes=tile), blocks)
        bad_config(rng.choice(("vram_budget_gb", "host_pin_budget_gb")), negative)
        iterations += 1

    for size in (1, 1 << 64, (1 << 64) + 1):
        plan = exercise(prefetch, 3, size)
        assert type(plan.lead_steps) is int and plan.lead_steps == size
        assert plan.boundary_step == 2 and len(plan.queue) == 9
    for tile in (low, high):
        plan = exercise(plan_comfyui_hooks, _schedule(tile_bytes=tile), blocks)
        assert plan.schedule.tile_bytes == tile
        _check_plan(plan, 1, 2)
    for depth in (2, 8):
        cfg = exercise(SlabStreamConfig, vram_budget_gb=12.0, activation_reserve_gb=0,
                       ring_depth=depth)
        assert (cfg.vram_budget_gb, cfg.activation_reserve_gb, cfg.ring_depth) == (12.0, 0, depth)
    return dict(seed=seed, iterations=iterations, case_counts=cases, rejection_counts=rejected)


def _probe():
    import pytest
    import slabstream as package
    from slabstream import comfyui_nodes as public, _comfyui_nodes as bundled

    origin = _origins(package, (public, bundled))
    with pytest.raises(ModuleNotFoundError) as caught:
        import comfyui_nodes
    assert caught.type is ModuleNotFoundError and caught.value.name == "comfyui_nodes"
    for namespace in (public, bundled):
        _nodes(namespace, 3)
    codec = _codec(Path.cwd() / "host", package.cuda_build_gate.NATIVE_ROOT)
    return dict(version=package.__version__, installed_origin=origin,
                node_keys=sorted(public.NODE_CLASS_MAPPINGS), **codec, **_boundaries())


def _concurrent():
    import threading
    from concurrent.futures import ThreadPoolExecutor, wait

    barrier = threading.Barrier(8, timeout=5)

    def make_plan(n, depth):
        from slabstream.dropin_adapters import CatalogBlock, plan_comfyui_hooks

        blocks = [CatalogBlock(129) for _ in range(n)]
        return plan_comfyui_hooks(_schedule(depth), blocks, steps=2, guidance_passes=1)

    def worker(index):
        barrier.wait()
        import slabstream as package
        from slabstream import comfyui_nodes, _comfyui_nodes

        namespaces = (comfyui_nodes, _comfyui_nodes)
        _origins(package, namespaces)
        snapshots = [(ns, ns.NODE_CLASS_MAPPINGS.copy(), ns.NODE_DISPLAY_NAME_MAPPINGS.copy())
                     for ns in namespaces]
        rounds = []
        for r in range(32):
            barrier.wait()
            n, depth = 3 + (index + r) % 4, 2 + (index + r) % 3
            nodes = [node for ns in namespaces for node in _nodes(ns, depth)]
            plan = make_plan(n, depth)
            _check_plan(plan, n, depth)
            rounds.append((nodes, plan))
        return threading.get_ident(), snapshots, rounds

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(worker, i) for i in range(8)]
        done, pending = wait(futures, timeout=10)
        assert not pending
        errors = [exc for f in done if (exc := f.exception()) is not None]
        if errors:
            raise BaseExceptionGroup("Concurrent node construction failed", errors)
        results = [future.result() for future in futures]

    # Keep the worker imports cold.
    workers = len({ident for ident, _, _ in results})
    assert workers == 8
    identities, completed = set(), 0
    for index, (_, snapshots, rounds) in enumerate(results):
        for ns, classes, display in snapshots:
            assert ns.NODE_CLASS_MAPPINGS == classes and ns.NODE_DISPLAY_NAME_MAPPINGS == display
        assert len(rounds) == 32
        for r, (nodes, plan) in enumerate(rounds):
            identities.update(map(id, nodes))
            assert plan == make_plan(3 + (index + r) % 4, 2 + (index + r) % 3)
            completed += 1
    assert completed == 256 and len(identities) == 4 * completed
    return dict(worker_count=workers, completed_rounds=completed, distinct_nodes=len(identities))


def test_packaging_release(tmp_path):
    stage, purelib = tmp_path / "stage", tmp_path / "purelib"
    wheelhouse, site = tmp_path / "wheelhouse", tmp_path / "site"
    sources = _stage(stage)
    wheelhouse.mkdir()
    env = dict(PATH=os.defpath, CUDA_VISIBLE_DEVICES="", PIP_NO_INDEX="1",
               PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_CONFIG_FILE=os.devnull,
               PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               ASAN_OPTIONS="detect_leaks=0:halt_on_error=1")
    for key in ("HOME", "TMPDIR", "XDG_CACHE_HOME"):
        directory = tmp_path / key.lower()
        directory.mkdir()
        env[key] = str(directory)

    def run(argv):
        try:
            return subprocess.run(argv, cwd=tmp_path, env=env, text=True, capture_output=True,
                                  check=True, timeout=15).stdout
        except subprocess.CalledProcessError as error:
            pytest.fail(f"{argv[:4]} exited {error.returncode}\n{error.stdout}\n{error.stderr}")

    run([sys.executable, "-I", "-B", "-m", "venv", str(tmp_path / "tools")])
    tools_python = tmp_path / "tools" / "bin" / "python"
    builder_src = _program(_build_wheel)
    built = run([str(tools_python), "-I", "-B", "-c", builder_src,
                 str(stage), str(purelib), str(wheelhouse)])
    wheel = wheelhouse / f"{DIST}-py3-none-any.whl"
    assert list(wheelhouse.iterdir()) == [wheel] and json.loads(built) == str(wheel)
    native_count = _inspect_wheel(wheel, sources)
    site_existed = site.exists()
    assert not site_existed
    run([str(tools_python), "-I", "-B", "-m", "pip", "--isolated", "--disable-pip-version-check",
         "--no-cache-dir", "install", "--no-index", "--no-deps", "--no-build-isolation",
         "--no-compile", "--target", str(site), str(wheel)])
    for name, source in sources.items():
        assert (site / name).read_bytes() == source.read_bytes(), name
    direct = json.loads((site / INFO / "direct_url.json").read_bytes())
    assert direct["url"] == wheel.as_uri()
    wheel_hash = hashlib.sha256(wheel.read_bytes()).hexdigest()
    assert direct["archive_info"]["hashes"]["sha256"] == wheel_hash

    # Run the source reference on the pytest thread.
    with patch.dict(os.environ, env, clear=True):
        reference = _codec(tmp_path / "reference", stage / "native") | _boundaries()

    numpy_site = Path(numpy.__file__).resolve().parents[1]
    env["PYTHONPATH"] = os.pathsep.join((str(site), str(numpy_site)))
    python = [sys.executable, "-B", "-P", "-S", "-c"]
    common = (_origins, _nodes, _schedule, _check_plan)
    probe = _program(_probe, *common, _codec, _boundaries)
    evidence = json.loads(run([*python, probe]))
    assert {k: evidence[k] for k in reference} == reference
    concurrency = json.loads(run([*python, _program(_concurrent, *common)]))
    witness = dict(wheel=wheel.name, wheel_sha256=wheel_hash, native_file_count=native_count,
                   state_delta_observed=site.is_dir() and not site_existed,
                   **evidence, **concurrency)
    assert witness["state_delta_observed"] is True
    assert witness["installed_origin"] == f"site/{PACKAGE}/__init__.py"
    assert witness["codec_lengths"] == [1, 127, 4095, 4096, 4097]
    assert witness["magic_rejections"] == 5 and witness["differing_bits"] == 0
    assert witness["iterations"] == 32 and witness["seed"] == 82026
    assert witness["case_counts"] == dict(prefetch=104, plan_comfyui_hooks=79, SlabStreamConfig=50)
    assert witness["rejection_counts"] == dict(ValueError=69, OverflowError=32, HookPlanError=39,
                                              ScheduleConfigError=38, SlabStreamError=48)
    assert witness["worker_count"] == 8 and witness["completed_rounds"] == 256
    witness_file = tmp_path / "packaging_release_witness.json"
    assert not witness_file.exists()
    (tmp_path / "packaging_release_witness.json").write_text(
        json.dumps(witness, sort_keys=True, allow_nan=False), encoding="utf-8")
    assert json.loads(witness_file.read_text(encoding="utf-8")) == witness
