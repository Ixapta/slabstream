"""ComfyUI nodes that stream a diffusion model through a static VRAM ring.

The patched clone gets its own module tree, over the tensor memory of the caller's.
"""

import copy
from collections import Counter
from inspect import signature
from itertools import zip_longest

from slabstream.slabstream_runtime import (
    _HANDLE, SlabStreamConfig, SlabStreamHandle, _is_torch, _named, discover_v5_cuda_engine,
    remove_slabstream_offload,
)

CATEGORY = "Ixapta/SlabStream"
_VRAM_BUDGET = "FLOAT", {"default": 12.0, "min": 2.0, "max": 128.0, "step": 0.1}


def _choices(default):
    return [str(member) for member in type(default)], {"default": str(default)}


def _locate(patcher):
    """Return the owner (None for a bare model) and the diffusion model."""
    for owner in (getattr(patcher, "model", None), patcher):
        if hasattr(owner, "diffusion_model"):
            return owner, owner.diffusion_model
    return None, patcher


def _alias(tensor, source):
    """Return a tensor of the same kind over the host memory of source."""
    if not hasattr(tensor, "detach"):
        return source.view()
    import torch
    data = source.detach().cpu()
    kind = torch.nn.Parameter
    return kind(data, tensor.requires_grad) if isinstance(tensor, kind) else data


def _is_hook(item):
    """Tell if a registry entry holds a hook of a handle."""
    if isinstance(item, tuple):
        return any(map(_is_hook, item))
    method = getattr(item, "func", None)  # of a partial
    return isinstance(getattr(method, "__self__", None), SlabStreamHandle)


def _private_tree(root, backup, handles):
    """Copy the modules, without tensor memory or hooks. backup holds weights LoRAs replaced."""
    memo = {id(handle): handle for handle in handles}
    hosts = {id(shown): binding.original for handle in handles
             for binding in handle._bindings.values() for shown in (binding.tensor, binding.view)}
    for kind in ("named_parameters", "named_buffers"):
        for name, tensor in getattr(root, kind, tuple)():
            key = f"diffusion_model.{name}"
            source = backup[key].weight if key in backup else hosts.get(id(tensor), tensor)
            tensor, source = (getattr(item, "raw", item) for item in (tensor, source))
            memo[id(tensor)] = _alias(tensor, source)
    tree = copy.deepcopy(root, memo)
    for copied in memo.values():
        if isinstance(copied, (dict, list)):
            entries = copied.items() if isinstance(copied, dict) else enumerate(copied)
            for key, item in [*entries][::-1]:
                if _is_hook(item):
                    del copied[key]
    return _pristine(tree)


def _pristine(copied):
    """Make a copy forget the handle and the wrapped methods of its source."""
    state = vars(copied)
    state.pop(_HANDLE, None)
    for name, method in state.pop("slabstream_unwrapped", {}).items():
        state.pop(name, None)
        if method is not None:  # else the class has it
            state[name] = method
    return copied


def _shell(owner):
    shell = _pristine(copy.copy(owner))
    if hasattr(shell, "_modules"):  # torch copies share it
        shell._modules = dict(shell._modules)
    return shell


def _private_clone(model):
    """Clone a patcher, or a bare model, without sharing any module with it."""
    owner, root = _locate(model)
    handles = [getattr(item, _HANDLE) for item in (model, owner, root) if hasattr(item, _HANDLE)]
    if owner is None:
        return _private_tree(root, {}, handles)
    # A dynamic patcher would page the weights itself.
    options = {"disable_dynamic": True} if getattr(model, "is_dynamic", bool)() else {}
    patched = _pristine(model.clone(**options)) if hasattr(model, "clone") else _shell(model)
    root = _private_tree(root, getattr(model, "backup", {}), handles)
    if owner is not model:
        patched.model = _shell(owner)
    _locate(patched)[0].diffusion_model = root
    for name in ("backup", "backup_buffers", "object_patches_backup", "hook_backup", "pinned"):
        if hasattr(patched, name):  # the clone shares these records of the caller's tree
            setattr(patched, name, type(getattr(patched, name))())
    if hasattr(patched, "backup"):
        patched.unpatch_model()  # forgets how the caller's tree was loaded
    return patched


def _has_torch_tensors(root):
    """Tell, without importing torch, if a model holds torch tensors."""
    return any(map(_is_torch, _named(root).values()))


def _norm_dtype(dtype) -> str | None:
    return None if dtype is None else str(dtype).removeprefix("torch.")


def _resolve_compute_dtype(owner, root) -> str | None:
    dtype = getattr(owner, "manual_cast_dtype", None)
    if dtype is None:
        get_dtype = getattr(owner, "get_dtype", None)
        if callable(get_dtype):
            dtype = get_dtype()
    if dtype is not None:
        return _norm_dtype(dtype)
    dtypes = (_norm_dtype(getattr(tensor, "dtype", None)) for tensor in _named(root).values())
    counts = Counter(dtype for dtype in dtypes if dtype is not None)
    return max(counts, key=counts.get, default=None)


def _module_dtypes_match(module, compute_dtype) -> bool:
    tensors = getattr(module, "weight", None), getattr(module, "bias", None)
    dtypes = {_norm_dtype(t.dtype) for t in tensors if hasattr(t, "dtype")}
    return compute_dtype is not None and dtypes == {compute_dtype}


def _no_pin(*_, **__):
    """Stands in for pin_weight_to_device: the handle stages the weights that stream."""


class SlabStreamSession:
    """The attachment shared by a patcher and its later clones.

    Without a lib, a torch model gets the CUDA engine that engine_loader finds, if any.
    """

    def __init__(self, root, config, *, owner=None, lib=None,
                 engine_loader=discover_v5_cuda_engine):
        self._owner = owner
        self.root, self.config, self.handle = root, config, None
        self.lib, self.engine_loader, self._saved_cast_weights = lib, engine_loader, []

    @property
    def backend_active(self):
        return None if self.handle is None else self.handle.backend_active

    @property
    def slabs_streamed(self):
        return 0 if self.handle is None else self.handle.stats.slabs_streamed

    def start(self):
        # A repeated load can change the compute dtype or attach new LoRAs.
        self._restore_cast_weights()
        compute_dtype = _resolve_compute_dtype(self._owner, self.root)
        if not hasattr(self.root, _HANDLE):
            engine = self.lib
            if engine is None and callable(self.engine_loader) and _has_torch_tensors(self.root):
                engine = self.engine_loader()
            self.handle = SlabStreamHandle(self.root, self.config, lib=engine)
        # The arena handles device placement. Comfy still handles dtype changes and patches.
        for module in getattr(self.root, "modules", tuple)():
            if (getattr(module, "comfy_cast_weights", None)
                    and not getattr(module, "prev_comfy_cast_weights", None)
                    and not getattr(module, "weight_function", None)
                    and not getattr(module, "bias_function", None)
                    and _module_dtypes_match(module, compute_dtype)):
                self._saved_cast_weights.append((module, module.comfy_cast_weights))
                module.comfy_cast_weights = False

    def _restore_cast_weights(self):
        for module, flag in self._saved_cast_weights:
            module.comfy_cast_weights = flag
        self._saved_cast_weights.clear()

    def manage(self, patcher):
        """Attach after comfy loads the model; detach before it restores the weights."""
        if self._owner is None:
            self._owner = _locate(patcher)[0]
        _pristine(patcher)  # clone() let the sessions of its source manage it before
        unpatch, load = getattr(patcher, "unpatch_model", None), getattr(patcher, "load", None)

        def unpatch_model(*args, **options):
            if options.get("unpatch_weights") is not False:  # else comfy keeps it loaded
                self._restore_cast_weights()
                remove_slabstream_offload(self.root)
            return None if unpatch is None else unpatch(*args, **options)

        def load_streamed(*args, **options):
            # Weights stay on the host; LoRAs apply as each layer runs.
            forced = {"lowvram_model_memory": 1, "full_load": False}
            names = [*signature(load).parameters][:len(args)]
            args = [forced.pop(name, value) for name, value in zip_longest(names, args)]
            if not hasattr(patcher, "pin_weight_to_device"):
                result = load(*args, **options | forced)
            else:  # comfy would page-lock every weight that it leaves on the host
                getattr(patcher, "unpin_all_weights", _no_pin)()
                own = vars(patcher).get("pin_weight_to_device")
                patcher.pin_weight_to_device = _no_pin
                try:
                    result = load(*args, **options | forced)
                finally:
                    vars(patcher).pop("pin_weight_to_device", None)
                    if own is not None:
                        patcher.pin_weight_to_device = own
            self.start()
            return result

        wrapped = {"unpatch_model": unpatch_model} | ({"load": load_streamed} if load else {})
        patcher.slabstream_unwrapped = {name: vars(patcher).get(name) for name in wrapped}
        vars(patcher).update(wrapped, slabstream_session=self)


class SlabStreamVRAMConfig:
    RETURN_TYPES = ("SLABSTREAM_CONFIG",)
    FUNCTION = "build_config"
    CATEGORY = CATEGORY

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "vram_budget_gb": _VRAM_BUDGET,
            "activation_reserve_gb": (
                "FLOAT", {"default": 1.6, "min": 0.25, "max": 32.0, "step": 0.05}),
            "ring_depth": ("INT", {"default": 3, "min": 2, "max": 8}),
            "residency": _choices(SlabStreamConfig.residency),
            "lora_policy": _choices(SlabStreamConfig.lora_policy),
            "micro_slab_mode": _choices(SlabStreamConfig.micro_slab_mode),
        }}

    def build_config(self, **settings):
        return (SlabStreamConfig(**settings),)


class SlabStreamModelPatcher:
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch_model"
    CATEGORY = CATEGORY

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",)}, "optional": {
            "slabstream_config": ("SLABSTREAM_CONFIG",), "vram_budget_gb": _VRAM_BUDGET}}

    def patch_model(self, model, slabstream_config=None, vram_budget_gb=12.0):
        """Return a streaming clone, attached in its load() if it has one, else at once."""
        patched = _private_clone(model)
        session = SlabStreamSession(
            _locate(patched)[1], slabstream_config or SlabStreamConfig(vram_budget_gb))
        session.manage(patched)
        if not hasattr(patched, "load"):
            session.start()
        elif hasattr(patched, "add_callback_with_key"):
            patched.add_callback_with_key(  # CallbacksMP.ON_CLONE
                "on_clone", "slabstream", lambda _, clone: session.manage(clone))
        return (patched,)


NODE_CLASS_MAPPINGS = {
    "SlabStreamModelPatcher": SlabStreamModelPatcher,
    "SlabStreamVRAMConfig": SlabStreamVRAMConfig,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "SlabStreamModelPatcher": "SlabStream Model Patcher",
    "SlabStreamVRAMConfig": "SlabStream VRAM Config",
}
