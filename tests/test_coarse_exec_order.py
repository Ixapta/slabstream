"""Blocks stream as two micro-slabs at most, in the order that Step 0 shows."""

import re
from functools import partial, partialmethod
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from slabstream import apply_slabstream_offload

WAN = ("norm1 self_q self_k self_v self_o norm3 cross_q cross_k cross_v cross_o "
       "norm2 ffn_0 ffn_2").split()
FLUX = ("img_mod txt_mod img_qkv txt_qkv img_proj txt_proj "
        "img_mlp_fc1 img_mlp_fc2 txt_mlp_fc1 txt_mlp_fc2").split()
RNG = np.random.default_rng(4)


class Module:
    def __init__(self, size=64, order=(), **children):
        self.order, self.children, self.hooks = order, children, ([], [])
        vars(self).update(children, weight=RNG.random(size, "f4"))

    def register_forward_pre_hook(self, hook, after=0):
        self.hooks[after].append(hook)
        return SimpleNamespace(remove=partial(self.hooks[after].remove, hook))

    register_forward_hook = partialmethod(register_forward_pre_hook, after=1)
    named_buffers = {}.items

    def named_parameters(self):
        yield "weight", self.weight
        for name, child in self.children.items():
            yield from ((f"{name}.{key}", value) for key, value in child.named_parameters())

    def forward(self, x):
        for hook in [*self.hooks[0]]:
            hook(self, x)
        for name in self.order:
            x = self.children[name](x)
        self.at = self.weight.ctypes.data
        x = np.tanh(np.roll(x, 1) + self.weight[:64] + self.weight.sum() / 99)
        for hook in [*self.hooks[1]]:
            hook(self, x, x)
        return x

    __call__ = forward


def stream(share, depth, hookable=True, fails=0, **stages):
    """Check five steps. Return the slot size and hooks: a streamed unit of three has 10 00 01."""
    model = Module()
    for stage, (count, sizes, order) in stages.items():
        blocks = [Module(64, order, **{name: Module(size) for name, size in sizes.items()})
                  for _ in range(count)]
        setattr(model, stage, blocks)
        model.children |= {f"{stage}.{at}": block for at, block in enumerate(blocks)}
    model.order, blocks = [*model.children], model.children.values()
    children = [child for b in blocks for child in b.children.values()]
    before, inputs = dict(model.named_parameters()), RNG.random((5, 64))
    outputs, steps = [model(x).tobytes() for x in inputs], []
    model.forward = hookable and model.forward
    budget = share * sum(value.nbytes for value in before.values())
    handle = apply_slabstream_offload(model, budget / 2**30, activation_reserve_gb=0,
                                      ring_depth=depth, residency="micro_slab_split")
    stats, base = handle.stats, handle._arena.memory.ctypes.data
    for child in [fails and children[fails], *children[::5]]:
        if child:
            child.order = "?"
            with pytest.raises(KeyError):
                model(inputs[0])
            child.order, steps = (), []
        for x, output in zip(inputs, outputs):
            sent = stats.uploaded_bytes
            assert model(x).tobytes() == output and not handle._active
            steps.append((stats.uploaded_bytes - sent, [child.at - base for child in children]))
        # If torch never calls the model, Step 0 ends as Step 1 begins.
        assert all(step == (stats.streamed_bytes, steps[4][1]) for step in steps[2 - hookable:])
    assert stats.ring_allocations == 1 and not stats.frag_delta_bytes
    assert stats.peak_vram_bytes <= budget
    assert not any(sum(module.hooks, []) for module in (model, *blocks))
    hooks = ["".join(f"{len(some)}" for child in dict.fromkeys(map(b.children.get, b.order))
                     for some in child.hooks if child.at - base < depth * stats.slot_bytes)
             for b in blocks]
    assert all(re.fullmatch("(10(00)*01|11){,2}|11111001", digits) for digits in hooks)
    handle.close()
    assert not any(sum(child.hooks, []) for child in children)
    assert dict(model.named_parameters()) == before  # the same arrays
    return stats.slot_bytes, hooks


def test_wan_blocks_stream_as_two_slabs():
    sizes = {name: 64 if "norm" in name else 1024 for name in WAN}
    for depth in (2, 3):
        slot_bytes, hooks = stream(.75, depth, blocks=(8, sizes, WAN))
        assert slot_bytes == 8 * 4096 and "10000000000000011001" in hooks


def test_flux_streams_in_execution_order():
    sizes = [(name, 1024 * (8 if "mod" in name else 3)) for name in sorted(FLUX)]
    single = dict.fromkeys(["modulation_lin", "linear1", "linear2"], 4096)
    for depth, flip in product((2, 3), (1, -1)):
        _, hooks = stream(.65, depth, double_blocks=(4, dict(sizes[::flip]), FLUX),
                          single_blocks=(8, single, single))
        assert "10000000000110000001" in hooks


def test_mixed_and_repeated_children():
    sizes = dict.fromkeys("abcd", 1024)
    found = {"acbd": "10011001", "aabcd": "11111001", "abacd": "11111001"}
    for order, depth, hookable, fails in product(found, (2, 3), (True, False), (0, 12, 13)):
        slot_bytes, hooks = stream(.7, depth, hookable, fails, blocks=(7, sizes, order))
        assert slot_bytes == 2 * 4096 and found[order] in hooks
