<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/ixapta-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/ixapta-logo-light.svg">
    <img alt="Ixapta" src="assets/ixapta-logo-light.svg" width="96">
  </picture>
</p>

# SlabStream

**Experimental / Research Preview (CONDITIONAL-GO)** — part of the [Ixapta](https://github.com/Ixapta/slabstream) video acceleration suite.

SlabStream stages diffusion transformer blocks through a preallocated ring to
overlap transfers with inference. It includes a lossless BF16 codec and
ComfyUI custom nodes.

## Installation

For all-in-one ComfyUI installation across the Ixapta video suite, use
[ComfyUI-Ixapta](https://github.com/Ixapta/ComfyUI-Ixapta).

In the Python 3.12+ environment used for inference, install the checkout with
`python -m pip install .`, or with `python -m pip install -e .` to edit it in
place. Both include the native sources and the ComfyUI nodes. You can obtain
the checkout via ComfyUI Manager's **Install via Git URL** where available.
Link or copy `comfyui_nodes/` from the checkout to
`ComfyUI/custom_nodes/SlabStream` and restart ComfyUI.

Connect `SlabStreamVRAMConfig` and the workflow's MODEL to
`SlabStreamModelPatcher`, then pass its MODEL output to the sampler. The
patcher attaches to a private module tree and removes hooks on unpatch.

## diffusers and PyTorch

```python
from slabstream import apply_slabstream_offload

handle = apply_slabstream_offload(model, vram_budget_gb=12.0)
```

Apply the handle to your transformer and call `handle.close()` to detach,
including after inference errors. The layout supports FP8, packed FP4, INT8,
BF16, FP16 and FP32 storage, `named_buffers()`, and heterogeneous block lists
across stages. Computation uses the model's dtype kernels. Apply offload after
loading LoRA adapters. Choose resident or copacked adapter storage.

To stream through the native CUDA engine, build `libixs_v5_cuda.so` for your
GPU (`sm_86`, `sm_89` or `sm_120`) and pass it as `lib`:

```python
from slabstream import build_v5_cuda_library, load_v5_engine

handle = apply_slabstream_offload(
    model, backend="cuda_native", lib=load_v5_engine(build_v5_cuda_library(arch="sm_89")))
```

The build needs `nvcc` from the CUDA toolkit and is cached for later calls.

## Verified Modal L4 measurements

These archived measurements used synthetic workloads on an L4 (sm_89).

| Workload | VRAM cap | Step | vs. naive | vs. diffusers | Above floor |
|---|---:|---:|---:|---:|---:|
| Video 14B, S=2048 | 12 GB | 1419.69 ms | 4.43× | 1.61× | |
| Video 14B, S=2048 | 16 GB | 1346.16 ms | 4.67× | 1.70× | |
| Video 14B, S=4096 | 12 GB | 2454.68 ms | 3.10× | 1.05× | +3.9% |
| Image 12B, 1024×1024 | 10 GB | 1627.86 ms | 3.82× | 1.35× | +7.7% |

| Check | Result |
|---|---|
| Video mixture-of-experts handoff | +215.7 ms reactive stall, +0.49 ms predictive stall, 99.6% reduction |
| IXSB v3 lossless BF16 decode | 134.30 GB/s, 0.6710× compressed/raw size, zero bit errors |
| compute-sanitizer | 4/4 CLEAN |
| Forward parity and fragmentation | 0.0 maximum absolute error, 0 bytes of fragmentation |

From the checkout root, run
`python -m benchmarks.repro_vs_diffusers_naive --mode offline_deterministic`.
The JSON includes the archived `MEASURED_L4_BASELINE` table and the
`EXECUTED_OFFLINE_CPU` comparison of fresh unpinned copies against the CPU
slab ring. It reports bytes and parity across three forwards and excludes
wall-clock timings so repeat runs can be compared byte for byte.

With a C++20 compiler on PATH, run
`python -m benchmarks.verify_package_regression --work-dir ./slabstream_work --mode offline_deterministic`.
The gate builds the native host codec, checks forward parity and ring offsets,
exercises ComfyUI attachment and unhook, and verifies modeled analytical timelines.
It prints canonical JSON and saves the same result as `regression_report.json`
in the work directory. It exits 1 when a check fails.

For live synthetic tests, install CUDA-enabled PyTorch and diffusers with
group offloading support. Both commands accept `--mode local_cuda` on a local
GPU or `--mode modal_l4` inside a provisioned Modal L4 worker. Live benchmark
times cover three synchronized forwards after warmup. The live SlabStream
fixture starts with device-resident tensors to exercise same-device rebinding.

## Before launch

- Verify memory use and parity on real Hugging Face and ComfyUI checkpoints.
- Check compute-bound parity on long-sequence, 81-frame video workloads.
- Compare ComfyUI Dynamic VRAM and Kijai block-swap at equal VRAM limits.
- Measure physical 12–16 GB cards with desktop and WDDM overhead. Measure
  peak host RAM for checkpoint weights, pinned buffers, and the pipeline.
- Reproduce the diffusers `use_stream=True` race with pinned versions and
  publish the configuration. The live comparator uses synchronous group offload.

[DFloat11](https://arxiv.org/abs/2504.11651) is prior art for GPU lossless BF16
compression based on the low entropy of weight exponents.

[MIT License](LICENSE)
