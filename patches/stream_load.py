"""Stream safetensors directly into VRAM on the legacy --highvram loader.

With DynamicVRAM disabled (--highvram / --gpu-only), ComfyUI builds the text
encoder on the GPU and then copies every checkpoint tensor through host memory
with `load_state_dict`. For a 9B int8 encoder that leaves several GB of host
staging behind and can push a 16GB machine into swap.

This patch reads each weight straight from the file into VRAM through a small
reusable pinned host buffer: a synchronous `pread` of the file slice, then a
synchronous `copy_` to the device tensor. The host footprint is just that one
buffer, so loading barely touches swap and re-reads little from disk.

It deliberately does NOT use comfy-aimdo's native async file reader. That reader
keeps a single completion slot and maps/unmaps VRAM/host pages around an async
SDMA copy; on gfx906 (no XNACK retry) a copy still in flight when those pages
move faults the GPU (mmhub0/XDMA no-retry page fault) or hangs the device. A
synchronous pread + copy_ has no async lifetime to get wrong, and needs no aimdo
device initialisation. The legacy ModelPatcher and its resident decode path are
kept; only the host-side copy into CUDA modules is replaced. Quantized
Linear/Embedding weights go through their module-specific loaders; every other
plain parameter/buffer (fp16/bf16/fp8 diffusion weights, Conv/Norm layers,
non-quantized text encoders, VAE) is staged by a generic
Module._load_from_state_dict hook.

Everything here is gated on --highvram and the target module being on CUDA. Any
tensor without a file slice, or any failed read, falls back to the shipped
`load_state_dict` path.

Unload is file-backed too. The legacy unload copies weights VRAM->CPU anonymous
RAM and keeps them for a fast switch-back; on a small-RAM machine two large
models' copies coexist and thrash swap. When host RAM cannot hold the offload
copy (available < loaded weight bytes + headroom), the unload hooks restore the
parameters and buffers to their mmap file views instead -- reclaimable page
cache, no anonymous accumulation -- and reload uses the normal model.to(gpu)
path. The remapped
state dict is stashed on the submodule at load time (shallow copy before _stage
mutates it) so the mmap views survive for unload. LoRA/weight-patch models are
covered too: patch_weight_to_device pre-seeds a file-backed base-weight backup,
unload restores it and reload re-applies the patch. Only anonymous or
inplace-updated backups fall back to the legacy copy; file-backed views are
never pinned.
"""

import collections
import dataclasses
import json
import logging
import mmap
import os
import struct
import threading
import warnings

import torch

import comfy.memory_management
import comfy.model_management
import comfy.model_patcher
import comfy.ops
import comfy.storage
import comfy.system_memory
import comfy.utils
from comfy.cli_args import args
from comfy.quant_ops import QuantizedTensor


_state = {
    "active": False,
    "reason": "not installed",
    "streamed": 0,
    "bytes": 0,
    "fallbacks": 0,
}

_PATCHED = False

# One reusable pinned staging buffer, grown to the largest weight seen. Keeping
# it pinned makes the H2D a real DMA copy; reusing it bounds host footprint.
_PINNED_BUF = None


def _env_enabled():
    return os.getenv("COMFY_GPU_TUNE_STREAM_LOAD", "1").strip().lower() not in ("0", "off", "false", "no")


def _read_safetensors_mmap(ckpt):
    """Parse a safetensors file and return CPU mmap-view tensors with file slices.

    The mapping is virtual only: big quantized weights are pread from the file
    in _stage (their mmap pages never fault), so this costs almost no RAM. The
    file object stays open for those preads; the mmap is kept alive by refs on
    each tensor storage.
    """
    file_size = os.path.getsize(ckpt)
    if file_size < 8:
        raise ValueError("safetensors header incomplete: %s" % ckpt)
    f = open(ckpt, "rb", buffering=0)
    try:
        header_size = struct.unpack("<Q", f.read(8))[0]
        if header_size > comfy.utils._SAFETENSORS_MAX_HEADER_SIZE or 8 + header_size > file_size:
            raise ValueError("safetensors header invalid: %s" % ckpt)
        header = json.loads(f.read(header_size))
    except Exception:
        f.close()
        raise
    data_base = 8 + header_size
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    mv = memoryview(mm)[data_base:]
    lock = threading.Lock()
    types = comfy.utils._TYPES

    sd = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        dtype = types[info["dtype"]]
        shape = info["shape"]
        if start == end:
            sd[name] = torch.empty(shape, dtype=dtype)
            continue
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The given buffer is not writable")
            t = torch.frombuffer(mv[start:end], dtype=dtype).view(shape)
        storage = t.untyped_storage()
        storage._comfy_tensor_file_slice = comfy.memory_management.TensorFileSlice(
            f, lock, data_base + start, end - start)
        storage._comfy_tensor_mmap_refs = (mm, mv)
        sd[name] = t
    return sd, header.get("__metadata__", {})


def _load_torch_file(original):
    def load_torch_file(ckpt, safe_load=False, device=None, return_metadata=False):
        if not _state["active"] or not str(ckpt).lower().endswith((".safetensors", ".sft")):
            return original(ckpt, safe_load, device, return_metadata)
        try:
            sd, metadata = _read_safetensors_mmap(ckpt)
        except Exception as exc:
            logging.warning("gpu-tune: stream load fell back for %s: %s", ckpt, exc)
            return original(ckpt, safe_load, device, return_metadata)
        comfy.storage.annotate_state_dict(sd, ckpt)
        return (sd, metadata) if return_metadata else sd

    load_torch_file._gfx906_stream = True
    return load_torch_file


def _pinned_buf(size):
    global _PINNED_BUF
    if _PINNED_BUF is None or _PINNED_BUF.numel() < size:
        _PINNED_BUF = torch.empty(size, dtype=torch.uint8, pin_memory=True)
    return _PINNED_BUF


def _pread_slice(info, buf):
    """Synchronously read a file slice into the pinned buffer's first `size` bytes."""
    size = info.size
    view = memoryview(buf.numpy())[:size]
    with info.lock:
        f = info.file_ref
        f.seek(info.offset)
        done = 0
        while done < size:
            n = f.readinto(view[done:])
            if n <= 0:
                raise IOError("short read at offset %d (%d/%d)" % (info.offset, done, size))
            done += n


def _file_slice_of(t):
    st = t._qdata.untyped_storage() if isinstance(t, QuantizedTensor) else t.untyped_storage()
    return getattr(st, "_comfy_tensor_file_slice", None)


def _stage_tensor_sync(src, dest):
    """Copy one CPU file-slice tensor into a same-shape device tensor, synchronously."""
    info = _file_slice_of(src)
    size = src.numel() * src.element_size()
    # pread reconstructs the file bytes in storage order; only a contiguous,
    # zero-offset tensor whose nbytes match the slice can be rebuilt that way.
    if (info is None or info.size == 0 or info.size != size
            or src.storage_offset() != 0 or not src.is_contiguous()):
        dest.copy_(src, non_blocking=False)
        return
    buf = _pinned_buf(size)
    _pread_slice(info, buf)
    view = buf[:size].view(src.dtype).view(src.shape)
    dest.copy_(view, non_blocking=False)


def _stage(weight, device):
    """Stream one weight straight to `device`; None means fall back to host copy."""
    dest = None
    try:
        dest = torch.empty_like(weight, device=device)
        if isinstance(weight, QuantizedTensor):
            _stage_tensor_sync(weight._qdata, dest._qdata)
            dst_orig_dtype = dest._params.orig_dtype
            dest._params.copy_from(weight._params, non_blocking=False)
            dest._params = dataclasses.replace(dest._params, orig_dtype=dst_orig_dtype)
        else:
            _stage_tensor_sync(weight, dest)
    except Exception as exc:
        logging.warning("gpu-tune: stream stage fell back: %s", exc)
        if dest is not None:
            del dest
        _state["fallbacks"] += 1
        return None
    _state["streamed"] += 1
    _state["bytes"] += weight.numel() * weight.element_size()
    return dest


def _stage_state_key(state_dict, key, device):
    weight = state_dict.get(key)
    if (not torch.is_tensor(weight) or weight.device.type != "cpu"
            or _file_slice_of(weight) is None):
        return
    dest = _stage(weight, device)
    if dest is not None:
        state_dict[key] = dest


def _load_quantized_module(original):
    def load_quantized_module(module, super_load, state_dict, prefix, local_metadata,
                              strict, missing_keys, unexpected_keys, error_msgs,
                              load_extra_params=False):
        device = getattr(module, "factory_kwargs", {}).get("device")
        if device is not None:
            device = torch.device(device)
            if device.type == "cuda":
                _stage_state_key(state_dict, prefix + "weight", device)
        return original(module, super_load, state_dict, prefix, local_metadata,
                        strict, missing_keys, unexpected_keys, error_msgs,
                        load_extra_params)

    load_quantized_module._gfx906_stream = True
    return load_quantized_module


def _embedding_load(original):
    def load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                             missing_keys, unexpected_keys, error_msgs):
        weight = getattr(self, "weight", None)
        device = getattr(weight, "device", None)
        if device is None or device.type != "cuda":
            return original(self, state_dict, prefix, local_metadata, strict,
                            missing_keys, unexpected_keys, error_msgs)

        _stage_state_key(state_dict, prefix + "weight", device)
        result = original(self, state_dict, prefix, local_metadata, strict,
                          missing_keys, unexpected_keys, error_msgs)

        # Unlike the Linear loader, the Embedding loader builds QuantizedTensor
        # params (the per-row scale) on the CPU. With the qdata already on the
        # GPU, .to(device) is a no-op and would leave the scale behind.
        weight = getattr(self, "weight", None)
        params = getattr(weight, "_params", None)
        if getattr(weight, "device", None) == device and params is not None and hasattr(params, "to_device"):
            weight._params = params.to_device(device)
        return result

    load_from_state_dict._gfx906_stream = True
    return load_from_state_dict


def _mixed_precision_ops(original):
    def mixed_precision_ops(*args, **kwargs):
        ops = original(*args, **kwargs)
        # `ops.Embedding` only exists on the factory's own class; patching an
        # inherited manual_cast.Embedding would change every other model too.
        embedding = ops.__dict__.get("Embedding", None)
        if embedding is not None and not getattr(embedding._load_from_state_dict, "_gfx906_stream", False):
            embedding._load_from_state_dict = _embedding_load(embedding._load_from_state_dict)
        return ops

    mixed_precision_ops._gfx906_stream = True
    return mixed_precision_ops


def _plain_module_load(original):
    """Stream plain (non-QuantizedTensor) params/buffers of CUDA modules.

    Covers everything the quantized hooks do not: fp16/bf16/fp8 diffusion
    weights, Conv/LayerNorm/RMSNorm, non-quantized text encoders, VAE on GPU.
    The stock loader then does a device-to-device copy_ into the parameter,
    which also handles any dtype conversion. Quantized entries are already on
    the GPU by the time this runs (staged by the module-specific hooks) and
    are skipped by the CPU check in _stage_state_key.
    """
    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        if _state["active"]:
            for name, p in self._parameters.items():
                if p is not None and p.device.type == "cuda":
                    _stage_state_key(state_dict, prefix + name, p.device)
            for name, b in self._buffers.items():
                if b is not None and b.device.type == "cuda":
                    _stage_state_key(state_dict, prefix + name, b.device)
        return original(self, state_dict, prefix, local_metadata, strict,
                        missing_keys, unexpected_keys, error_msgs)

    _load_from_state_dict._gfx906_stream = True
    return _load_from_state_dict


# --- File-backed unload: restore mmap views instead of anonymous CPU copies ---
#
# The legacy unload copies weights VRAM->CPU anonymous RAM and keeps them there
# for a fast switch-back. On a small-RAM machine two large models' copies coexist
# and thrash swap. When host RAM cannot comfortably hold the offload copy, restore
# the weights to their mmap file views instead: file-backed page cache the kernel
# can reclaim, no anonymous accumulation. Reload then uses the normal model.to(gpu)
# path (copies the mmap views back), so no meta-device recovery is needed.

def _wrap_load_state_dict(original):
    def load_state_dict(self, state_dict, *a, **k):
        # Stash a shallow copy of the (key-remapped) streaming sd before _stage
        # mutates the original dict entries to GPU tensors. The copy keeps the
        # mmap views + file slices for a later file-backed unload.
        try:
            if any(getattr(getattr(v, "untyped_storage", lambda: None)(),
                           "_comfy_tensor_file_slice", None) is not None
                   for v in state_dict.values() if hasattr(v, "untyped_storage")):
                self._gfx906_sd = dict(state_dict)
        except Exception:
            pass
        return original(self, state_dict, *a, **k)

    load_state_dict._gfx906_stream = True
    return load_state_dict


def _should_mmap_unload(model):
    try:
        avail = comfy.system_memory.virtual_memory_available()
    except Exception:
        return False
    headroom = int(float(os.getenv("COMFY_GPU_TUNE_STREAM_UNLOAD_HEADROOM_GB", "2")) * 1024 ** 3)
    need = getattr(model, "model_loaded_weight_memory", 0) + headroom
    return avail < need


def _is_file_backed(w):
    return _file_slice_of(w) is not None


def _file_backed_base_weight(model, key):
    """The mmap base weight for a model key, wrapped like the resident weight."""
    cpu = torch.device("cpu")
    for sub_name, sub in model.named_modules():
        sd = getattr(sub, "_gfx906_sd", None)
        if not sd:
            continue
        prefix = sub_name + "." if sub_name else ""
        if not key.startswith(prefix):
            continue
        mmap_view = sd.get(key[len(prefix):])
        if mmap_view is None or mmap_view.device.type != "cpu":
            continue
        w = comfy.model_patcher.get_key_weight(model, key)[0]
        if isinstance(w, QuantizedTensor):
            if mmap_view.dtype != w._qdata.dtype or mmap_view.shape != w._qdata.shape:
                return None
            return QuantizedTensor(mmap_view, w._layout_cls, w._params.to_device(cpu))
        if mmap_view.dtype != w.dtype or mmap_view.shape != w.shape:
            return None
        return mmap_view
    return None


def _wrap_patch_weight_to_device(original):
    def patch_weight_to_device(self, key, device_to=None, inplace_update=False,
                               return_weight=False, force_cast=False):
        # Pre-seed a file-backed base-weight backup so the legacy loader does not
        # create an anonymous CPU copy. Unload then restores this mmap backup and
        # reload re-applies the patch from it. Quantized weights stay quantized.
        if (not return_weight and key not in self.backup and key in self.patches
                and not (self.weight_inplace_update or inplace_update)):
            bw = _file_backed_base_weight(self.model, key)
            if bw is not None:
                self.backup[key] = collections.namedtuple(
                    'Dimension', ['weight', 'inplace_update'])(bw, False)
        return original(self, key, device_to, inplace_update, return_weight, force_cast)

    patch_weight_to_device._gfx906_stream = True
    return patch_weight_to_device


def _restore_mmap_weights(model, skip_keys=frozenset(), dry_run=False):
    """Replace resident GPU parameters/buffers with their mmap file views.

    Matches every direct parameter (weight, bias, dt_bias, ...) and buffer of
    the model against the stashed state dicts by full key. Keys in skip_keys
    (LoRA-patched weights) are left for the backup restore, which carries the
    correct base params. With dry_run, only count: returns (restorable,
    total_cuda) so callers can require an all-or-nothing takeover.
    """
    views = {}
    for sub_name, sub in model.named_modules():
        sd = getattr(sub, "_gfx906_sd", None)
        if not sd:
            continue
        prefix = sub_name + "." if sub_name else ""
        for k, v in sd.items():
            views.setdefault(prefix + k, v)
    restored = 0
    cuda_total = 0
    cpu = torch.device("cpu")
    for mod_name, mod in model.named_modules():
        base = mod_name + "." if mod_name else ""
        for pname, p in mod.named_parameters(recurse=False):
            full_key = base + pname
            if full_key in skip_keys or p.device.type != "cuda":
                continue
            mmap_view = views.get(full_key)
            if mmap_view is None:
                # Constructed parameter (e.g. logit_scale), not a checkpoint
                # weight: copy it to CPU anonymously and keep it out of the gate.
                if not dry_run:
                    comfy.utils.set_attr_param(mod, pname, p.to(cpu))
                continue
            cuda_total += 1
            if mmap_view.device.type != "cpu":
                continue
            try:
                if isinstance(p, QuantizedTensor):
                    if mmap_view.dtype != p._qdata.dtype or mmap_view.shape != p._qdata.shape:
                        continue
                    new_w = QuantizedTensor(mmap_view, p._layout_cls, p._params.to_device(cpu))
                else:
                    # A post-load dtype cast (e.g. VAE .to(vae_dtype)) makes the
                    # file view incompatible; leave those to the legacy copy.
                    if mmap_view.dtype != p.dtype or mmap_view.shape != p.shape:
                        continue
                    new_w = mmap_view
                if not dry_run:
                    setattr(mod, pname, torch.nn.Parameter(new_w, requires_grad=False))
                restored += 1
            except Exception as exc:
                logging.warning("gpu-tune: mmap restore skipped %s: %s", full_key, exc)
        for bname, b in mod.named_buffers(recurse=False):
            full_key = base + bname
            if full_key in skip_keys or b is None or b.device.type != "cuda":
                continue
            mmap_view = views.get(full_key)
            if mmap_view is None:
                # Computed buffer (sigmas, alphas_cumprod, ...), not a checkpoint
                # weight: a few KB, just copy it to CPU and keep it out of the gate.
                if not dry_run:
                    mod._buffers[bname] = b.to(cpu)
                continue
            cuda_total += 1
            if mmap_view.device.type != "cpu":
                continue
            if mmap_view.dtype != b.dtype or mmap_view.shape != b.shape:
                continue
            try:
                if not dry_run:
                    mod._buffers[bname] = mmap_view
                restored += 1
            except Exception as exc:
                logging.warning("gpu-tune: mmap restore skipped %s: %s", full_key, exc)
    if dry_run:
        return restored, cuda_total
    return restored


def _wrap_unpatch_model(original):
    def unpatch_model(self, device_to=None, unpatch_weights=True):
        if (unpatch_weights and device_to is not None
                and torch.device(device_to).type == "cpu" and _should_mmap_unload(self.model)):
            # Patched weights are restored from their (file-backed) backup by the
            # original; restore the rest to mmap here.
            n = _restore_mmap_weights(self.model, skip_keys=set(self.backup.keys()))
            if n:
                logging.info("gpu-tune: stream unload restored %d weights to mmap (RAM low)", n)
        return original(self, device_to, unpatch_weights)

    unpatch_model._gfx906_stream = True
    return unpatch_model


def _wrap_partially_unload(original):
    def partially_unload(self, device_to, memory_to_free=0, force_patch_weights=False):
        # A RAM-low partial unload becomes a full file-backed offload: restore
        # non-patched weights to mmap and patched weights from their file-backed
        # backup, mark the model unloaded and zero the loaded accounting. Reload
        # re-streams and re-applies patches via the normal load path. Falls back
        # to the legacy copy if any backup is anonymous or inplace-updated.
        if (device_to is not None and torch.device(device_to).type == "cpu"
                and _should_mmap_unload(self.model)
                and all((not bk.inplace_update) and _is_file_backed(bk.weight)
                        for bk in self.backup.values())):
            skip = set(self.backup.keys())
            restorable, cuda_total = _restore_mmap_weights(self.model, skip_keys=skip, dry_run=True)
            # Only take over when every non-patched CUDA weight can go back to its
            # file view; otherwise the legacy copy keeps the accounting honest.
            if restorable == cuda_total and (restorable or self.backup):
                n = _restore_mmap_weights(self.model, skip_keys=skip)
                for key, bk in self.backup.items():
                    comfy.utils.set_attr_param(self.model, key, bk.weight)
                if self.backup:
                    self.unpatch_hooks()
                    self.backup.clear()
                self.unpin_all_weights()
                for m in self.model.modules():
                    if hasattr(m, "comfy_patched_weights"):
                        m.comfy_patched_weights = False
                freed = self.model.model_loaded_weight_memory
                self.model.model_loaded_weight_memory = 0
                self.model.model_offload_buffer_memory = 0
                self.model.model_lowvram = False
                logging.info("gpu-tune: stream partial-unload offloaded %d weights to mmap (RAM low)", n)
                return freed
        return original(self, device_to, memory_to_free, force_patch_weights)

    partially_unload._gfx906_stream = True
    return partially_unload


def _wrap_pin_memory(original):
    def pin_memory(tensor, evict_active=True):
        # Never pin file-backed mmap views: pinning would lock reclaimable page
        # cache into RAM and defeat the point of the file-backed unload.
        if getattr(getattr(tensor, "untyped_storage", lambda: None)(),
                   "_comfy_tensor_file_slice", None) is not None:
            return False
        return original(tensor, evict_active)

    pin_memory._gfx906_stream = True
    return pin_memory


def install():
    global _PATCHED
    if _PATCHED:
        return True
    if not _env_enabled():
        _state["reason"] = "COMFY_GPU_TUNE_STREAM_LOAD=0"
        return False
    if not getattr(args, "highvram", False):
        # The DynamicVRAM loader already reads file slices itself.
        _state["reason"] = "not --highvram"
        return False
    if comfy.memory_management.aimdo_enabled:
        _state["reason"] = "dynamic vram active"
        return False
    if not hasattr(comfy.ops, "_load_quantized_module"):
        _state["reason"] = "core quantized loader unavailable"
        return False

    _state["active"] = True
    comfy.utils.load_torch_file = _load_torch_file(comfy.utils.load_torch_file)
    comfy.ops._load_quantized_module = _load_quantized_module(comfy.ops._load_quantized_module)
    if hasattr(comfy.ops, "mixed_precision_ops"):
        comfy.ops.mixed_precision_ops = _mixed_precision_ops(comfy.ops.mixed_precision_ops)
    torch.nn.Module.load_state_dict = _wrap_load_state_dict(torch.nn.Module.load_state_dict)
    torch.nn.Module._load_from_state_dict = _plain_module_load(torch.nn.Module._load_from_state_dict)
    comfy.model_patcher.ModelPatcher.unpatch_model = _wrap_unpatch_model(comfy.model_patcher.ModelPatcher.unpatch_model)
    comfy.model_patcher.ModelPatcher.partially_unload = _wrap_partially_unload(comfy.model_patcher.ModelPatcher.partially_unload)
    comfy.model_patcher.ModelPatcher.patch_weight_to_device = _wrap_patch_weight_to_device(comfy.model_patcher.ModelPatcher.patch_weight_to_device)
    comfy.model_management.pin_memory = _wrap_pin_memory(comfy.model_management.pin_memory)
    _PATCHED = True
    _state["reason"] = "highvram"
    logging.info("gpu-tune: stream load on (synchronous pread -> VRAM; file-backed mmap unload when RAM low)")
    return True


def summary():
    if _state["active"]:
        text = (f"on: {_state['streamed']} tensors / "
                f"{_state['bytes'] / 1024 ** 3:.2f}GB direct")
        if _state["fallbacks"]:
            text += f", {_state['fallbacks']} fallback"
        return text
    return f"off ({_state['reason']})"
