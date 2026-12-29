"""Pack blocks of numpy arrays, PyTorch tensors or SlabTensor records into aligned slabs."""

import re
from collections import Counter, namedtuple
from collections.abc import Iterable, Sized
from enum import StrEnum
from math import prod
from operator import attrgetter

import numpy as np


class SlabLayoutError(ValueError):
    """A tensor, slab or model that cannot be laid out."""


class SlabDtype(StrEnum):
    FP8_E4M3 = "float8_e4m3fn"
    FP8_E5M2 = "float8_e5m2"
    FP4_PACKED = "fp4_packed"  # two values per byte
    INT8 = "int8"
    UINT8 = "uint8"
    BF16 = "bfloat16"
    FP16 = "float16"
    FP32 = "float32"
    FP64 = "float64"
    INT16 = "int16"
    INT32 = "int32"
    INT64 = "int64"
    BOOL = "bool"


TensorKind = StrEnum("TensorKind", "PARAMETER BUFFER LORA_ADAPTER")
LoraPolicy = StrEnum("LoraPolicy", "PINNED COPACKED")
MicroSlabMode = StrEnum("MicroSlabMode", "WHOLE_BLOCK ATTN_MLP_SPLIT")

SlabTensor = namedtuple("SlabTensor", "raw slab_dtype slab_shape")
TensorSlice = namedtuple("TensorSlice", "name kind dtype shape byte_offset byte_length")
MixedBlockLayout = namedtuple("MixedBlockLayout", "slices slab_bytes alignment pinned_adapters")
StageDescriptor = namedtuple(
    "StageDescriptor", "path block_indices max_slab_bytes dtype_histogram")
MicroSlab = namedtuple("MicroSlab", "role layout")

_STORAGE = dict(zip(SlabDtype, "u1 u1 u1 i1 u1 <u2 <f2 <f4 <f8 <i2 <i4 <i8 ?".split(), strict=True))
_ADAPTER = re.compile("lora_(A|B|up|down)|adapter_weight")
# Names are relative to a block. The anchored ones are direct children of Wan and Flux blocks.
_ROLES = {
    "attn": re.compile(r"attn|attention|qkv|\bto_[qkv]"
                       r"|^(self|cross)_[qkvo]\b|^(img|txt)_(proj|mod)\b"),
    "mlp": re.compile(r"mlp|feed_?forward|\bff(n|_|\b)|^linear[12]\b"),
}


def _describe(name, kind, tensor):
    raw, dtype, shape = tensor if isinstance(tensor, SlabTensor) else (
        tensor, str(tensor.dtype).rpartition(".")[2], tensor.shape)
    if dtype not in _STORAGE:
        raise SlabLayoutError(f"{name}: unsupported dtype {dtype}")
    bits = 4 if dtype == SlabDtype.FP4_PACKED else 8 * np.dtype(_STORAGE[dtype]).itemsize
    length = (prod(shape) * bits + 7) // 8
    if raw.nbytes != length:
        raise SlabLayoutError(f"{name}: expected {length} bytes")
    return TensorSlice(name, kind, SlabDtype(dtype), tuple(shape), 0, length)


def _raw_bytes(tensor):
    raw = getattr(tensor, "raw", tensor)
    if hasattr(raw, "detach"):
        import torch
        return raw.detach().cpu().flatten().contiguous().view(torch.uint8).numpy()
    return np.ascontiguousarray(raw).reshape(-1).view(np.uint8)


def _place(slices, alignment, pinned=()):
    if alignment < 256 or alignment % 256:
        raise SlabLayoutError("alignment must be a multiple of 256")
    placed, end = [], 0
    for item in slices:
        placed.append(item._replace(byte_offset=end))
        end += -(-item.byte_length // alignment) * alignment
    return MixedBlockLayout(tuple(placed), end, alignment, pinned)


def _plan(block, alignment=256, policy=LoraPolicy.PINNED):
    tensors, base, adapters = {}, [], []
    for kind, named in ((TensorKind.PARAMETER, block.named_parameters()),
                        (TensorKind.BUFFER, block.named_buffers())):
        for name, tensor in named:
            if name in tensors:
                raise SlabLayoutError(f"{name}: duplicate name")
            tensors[name] = tensor
            if _ADAPTER.search(name):
                adapters.append(_describe(name, TensorKind.LORA_ADAPTER, tensor))
            else:
                base.append(_describe(name, kind, tensor))
    if LoraPolicy(policy) is LoraPolicy.COPACKED:
        return _place(base + adapters, alignment), tensors
    pinned = tuple((item.name, tensors[item.name]) for item in adapters)
    return _place(base, alignment, pinned), tensors


def pack_mixed_block_layout(
    block: object, *, alignment: int = 256, lora_policy: LoraPolicy = LoraPolicy.PINNED,
) -> tuple[np.ndarray, MixedBlockLayout]:
    """Copy the bits of every tensor but the pinned adapters into a zero-padded slab."""
    layout, tensors = _plan(block, alignment, lora_policy)
    slab = np.zeros(layout.slab_bytes, np.uint8)
    for item in layout.slices:
        slab[item.byte_offset:][:item.byte_length] = _raw_bytes(tensors[item.name])
    return slab, layout


def unpack_mixed_block_layout(
    slab_bytes: np.ndarray, layout: MixedBlockLayout,
) -> dict[str, np.ndarray]:
    """Return views of a uint8 slab by name: FP8 and BF16 as raw bits, FP4_PACKED as bytes."""
    if slab_bytes.nbytes != layout.slab_bytes:
        raise SlabLayoutError(f"expected {layout.slab_bytes} slab bytes")
    tensors, end = {}, 0
    for item in layout.slices:
        begin, at, end = end, item.byte_offset, item.byte_offset + item.byte_length
        if at % 256 or not begin <= at <= end <= slab_bytes.nbytes:
            raise SlabLayoutError(f"misaligned or overlapping slice {item}")
        view = slab_bytes[at:end].view(_STORAGE[item.dtype])
        tensors[item.name] = view if item.dtype == "fp4_packed" else view.reshape(item.shape)
    return tensors


def _is_block(value):  # a lone linear or norm layer has no dotted names
    return hasattr(value, "named_parameters") and any(
        "." in name for name, _ in value.named_parameters())


def _walk(module, prefix=""):
    """Yield the outermost sequences that hold only blocks, in definition order."""
    torch_like = hasattr(module, "named_children")
    children = module.named_children() if torch_like else vars(module).items()
    for name, child in children:
        listed = isinstance(child, Sized) and not hasattr(child, "dtype")
        if listed and len(child) and all(map(_is_block, child)):
            yield prefix + name, tuple(child)
        elif hasattr(child, "named_parameters"):
            yield from _walk(child, f"{prefix}{name}.")


def discover_model_stages(
    model: object, *, explicit_attrs: Iterable[str] = (),
) -> tuple[StageDescriptor, ...]:
    """Describe each block list, found by structure alone or named by a dotted path."""
    named, stages = [(path, tuple(attrgetter(path)(model))) for path in explicit_attrs], []
    for path, blocks in named if named else _walk(model):
        layouts = [_plan(block)[0] for block in blocks]
        dtypes = Counter(item.dtype for layout in layouts for item in layout.slices)
        stages.append(StageDescriptor(
            path, tuple(range(len(blocks))), max(layout.slab_bytes for layout in layouts),
            tuple(sorted(dtypes.items()))))
    if not stages:
        raise SlabLayoutError("no block list found")
    return tuple(stages)


def partition_micro_slabs(
    block_layout: MixedBlockLayout, *, mode: MicroSlabMode = MicroSlabMode.ATTN_MLP_SPLIT,
) -> tuple[MicroSlab, ...]:
    """Divide the slices among slabs with offsets of their own."""
    if MicroSlabMode(mode) is MicroSlabMode.WHOLE_BLOCK:
        return (MicroSlab("block", block_layout),)
    parts = {}
    for item in block_layout.slices:
        role = next((role for role in _ROLES if _ROLES[role].search(item.name)), "shared")
        parts.setdefault(role, []).append(item)
    return tuple(
        MicroSlab(role, _place(part, block_layout.alignment)) for role, part in parts.items())
