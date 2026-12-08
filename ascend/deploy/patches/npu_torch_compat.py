"""Torch compatibility shims for an aclnn-less Ascend build.

CANN 9.2.1 on this host has no Ascend 950 operator package, so any op that
dispatches to aclnn raises, e.g. "aclnnInplaceCopy ... not found".  Tensor
allocations (torch.empty), raw aclrtMemcpy (see npu_memcpy) and the
project-specific Ascend kernels still work, so this module re-implements the
handful of generic tensor primitives the loader / engine need:

  * Tensor.copy_, Tensor.to, Tensor.cuda, Tensor.cpu, Tensor.zero_, fill_
  * torch.zeros / ones / full / arange / tensor / as_tensor / cat

The shims only take over when an NPU is involved and when the semantics can be
reproduced exactly (same dtype/shape, or an explicit host-side dtype cast).
Everything else falls through to the original implementation, so on a complete
CANN install this module is a no-op apart from a dict lookup.
"""

from __future__ import annotations

import torch

from deepinfer import npu_memcpy

_ORIGINAL = {}
_installed = False


def _is_npu(tensor) -> bool:
    return isinstance(tensor, torch.Tensor) and tensor.device.type == "npu"


def _cpu_copy(tensor: torch.Tensor) -> torch.Tensor:
    out = torch.empty(tuple(tensor.shape), dtype=tensor.dtype, device="cpu")
    return npu_memcpy.d2h(out, tensor)


def _npu_copy(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    out = torch.empty(tuple(tensor.shape), dtype=tensor.dtype, device=device)
    return npu_memcpy.h2d(out, tensor)


def _to_device(tensor: torch.Tensor, device: torch.device, dtype) -> torch.Tensor:
    target_dtype = tensor.dtype if dtype is None else dtype
    source = tensor
    if source.device.type == "npu" and target_dtype != source.dtype:
        source = _cpu_copy(source)
    if source.device.type == "cpu" and source.dtype != target_dtype:
        source = _ORIGINAL["to_cpu_dtype"](source, target_dtype)
    if device.type == "npu":
        return _npu_copy(source, device) if source.device.type == "cpu" else source.to(device=source.device)
    return _cpu_copy(source) if source.device.type == "npu" else source


def _parse_to(args, kwargs):
    device = kwargs.get("device")
    dtype = kwargs.get("dtype")
    non_blocking = kwargs.get("non_blocking", False)
    copy = kwargs.get("copy", False)
    memory_format = kwargs.get("memory_format")
    rest = list(args)
    if rest:
        first = rest.pop(0)
        if isinstance(first, torch.dtype):
            dtype = first
        elif isinstance(first, (str, torch.device, int)):
            device = first
        else:
            return None
        if rest:
            if isinstance(rest[0], torch.dtype):
                dtype = rest[0]
            rest = rest[1:]
        if rest:
            non_blocking = rest.pop(0)
        if rest:
            copy = rest.pop(0)
        if rest:
            return None
    return device, dtype, non_blocking, copy, memory_format


def _patched_to(self, *args, **kwargs):
    parsed = _parse_to(args, kwargs)
    if parsed is None:
        return _ORIGINAL["to"](self, *args, **kwargs)
    device, dtype, _non_blocking, copy, memory_format = parsed
    if memory_format is not None:
        return _ORIGINAL["to"](self, *args, **kwargs)
    target_device = self.device if device is None else torch.device(device)
    if target_device.type != "npu" and self.device.type != "npu":
        return _ORIGINAL["to"](self, *args, **kwargs)
    if target_device == self.device and (dtype is None or dtype == self.dtype) and not copy:
        return self
    return _to_device(self, target_device, dtype)


def _patched_cuda(self, device=None, non_blocking=False):
    target = torch.device("npu") if device is None else torch.device("npu", device) if isinstance(device, int) else torch.device(device)
    return _patched_to(self, device=target, non_blocking=non_blocking)


def _patched_cpu(self, memory_format=None):
    if self.device.type != "npu":
        return _ORIGINAL["cpu"](self, memory_format) if memory_format is not None else _ORIGINAL["cpu"](self)
    if memory_format is not None:
        raise NotImplementedError("cpu() with memory_format is not supported on this build")
    return _cpu_copy(self)


def _patched_copy_(self, src, non_blocking=False):
    if not isinstance(src, torch.Tensor):
        src = _ORIGINAL["as_tensor"](src)
    npu_involved = self.device.type == "npu" or src.device.type == "npu"
    exact = tuple(self.shape) == tuple(src.shape) and self.dtype == src.dtype
    if npu_involved and exact:
        npu_memcpy.copy_into(self, src)
        return self
    return _ORIGINAL["copy_"](self, src, non_blocking)


def _patched_zero_(self):
    if self.device.type == "npu":
        return npu_memcpy.fill_(self, 0)
    return _ORIGINAL["zero_"](self)


def _patched_fill_(self, value):
    if self.device.type == "npu":
        return npu_memcpy.fill_(self, value)
    return _ORIGINAL["fill_"](self, value)


def _resolve_device(kwargs, default=None):
    device = kwargs.get("device", default)
    return None if device is None else torch.device(device)


def _patched_zeros(*size, **kwargs):
    device, dtype = _resolve_device(kwargs), kwargs.get("dtype")
    if device is None or device.type != "npu":
        return _ORIGINAL["zeros"](*size, **kwargs)
    out = torch.empty(*size, dtype=dtype, device=device)
    return npu_memcpy.fill_(out, 0)


def _patched_ones(*size, **kwargs):
    device, dtype = _resolve_device(kwargs), kwargs.get("dtype")
    if device is None or device.type != "npu":
        return _ORIGINAL["ones"](*size, **kwargs)
    out = torch.empty(*size, dtype=dtype, device=device)
    return npu_memcpy.fill_(out, 1)


def _patched_full(size, fill_value, *args, **kwargs):
    device = _resolve_device(kwargs)
    if device is None or device.type != "npu":
        return _ORIGINAL["full"](size, fill_value, *args, **kwargs)
    out = torch.empty(size, dtype=kwargs.get("dtype"), device=device)
    return npu_memcpy.fill_(out, fill_value)


def _patched_arange(*args, **kwargs):
    device = _resolve_device(kwargs)
    if device is None or device.type != "npu":
        return _ORIGINAL["arange"](*args, **kwargs)
    host_kwargs = {k: v for k, v in kwargs.items() if k != "device"}
    host = _ORIGINAL["arange"](*args, **host_kwargs)
    return _npu_copy(host, device)


def _patched_tensor(data, *args, **kwargs):
    device = _resolve_device(kwargs)
    if device is None or device.type != "npu":
        return _ORIGINAL["tensor"](data, *args, **kwargs)
    host_kwargs = {k: v for k, v in kwargs.items() if k != "device"}
    host = _ORIGINAL["tensor"](data, *args, **host_kwargs)
    return _npu_copy(host, device)


def _patched_as_tensor(data, *args, **kwargs):
    device = _resolve_device(kwargs)
    if device is None or device.type != "npu":
        return _ORIGINAL["as_tensor"](data, *args, **kwargs)
    host_kwargs = {k: v for k, v in kwargs.items() if k != "device"}
    host = _ORIGINAL["as_tensor"](data, *args, **host_kwargs)
    return _npu_copy(host, device)


def _patched_cat(tensors, dim=0, *, out=None):
    tensors = list(tensors)
    npu = [t for t in tensors if _is_npu(t)]
    if not npu:
        return _ORIGINAL["cat"](tensors, dim=dim, out=out) if out is not None else _ORIGINAL["cat"](tensors, dim=dim)
    parts = [t if t.device.type == "cpu" else _cpu_copy(t) for t in tensors]
    merged = _ORIGINAL["cat"](parts, dim=dim)
    device = npu[0].device
    result = _npu_copy(merged, device)
    if out is not None:
        npu_memcpy.copy_into(out, result)
        return out
    return result


def _patched_stack(tensors, dim=0, *, out=None):
    tensors = list(tensors)
    npu = [t for t in tensors if _is_npu(t)]
    if not npu:
        return _ORIGINAL["stack"](tensors, dim=dim, out=out) if out is not None else _ORIGINAL["stack"](tensors, dim=dim)
    parts = [t if t.device.type == "cpu" else _cpu_copy(t) for t in tensors]
    merged = _ORIGINAL["stack"](parts, dim=dim)
    result = _npu_copy(merged, npu[0].device)
    if out is not None:
        npu_memcpy.copy_into(out, result)
        return out
    return result


def install_acl_compat() -> bool:
    """Patch torch primitives to avoid aclnn.  Idempotent; returns True if active."""
    global _installed
    if _installed:
        return True
    if not torch.npu.is_available():
        return False
    _ORIGINAL.update(
        to=torch.Tensor.to,
        cpu=torch.Tensor.cpu,
        copy_=torch.Tensor.copy_,
        zero_=torch.Tensor.zero_,
        fill_=torch.Tensor.fill_,
        zeros=torch.zeros,
        ones=torch.ones,
        full=torch.full,
        arange=torch.arange,
        tensor=torch.tensor,
        as_tensor=torch.as_tensor,
        cat=torch.cat,
        stack=torch.stack,
        to_cpu_dtype=torch.Tensor.to,
    )
    torch.Tensor.to = _patched_to
    torch.Tensor.cuda = _patched_cuda
    torch.Tensor.cpu = _patched_cpu
    torch.Tensor.copy_ = _patched_copy_
    torch.Tensor.zero_ = _patched_zero_
    torch.Tensor.fill_ = _patched_fill_
    torch.zeros = _patched_zeros
    torch.ones = _patched_ones
    torch.full = _patched_full
    torch.arange = _patched_arange
    torch.tensor = _patched_tensor
    torch.as_tensor = _patched_as_tensor
    torch.cat = _patched_cat
    torch.stack = _patched_stack
    _installed = True
    return True


def uninstall_acl_compat() -> None:
    """Restore every patched primitive (used by tests)."""
    global _installed
    if not _installed:
        return
    torch.Tensor.to = _ORIGINAL["to"]
    torch.Tensor.cpu = _ORIGINAL["cpu"]
    torch.Tensor.copy_ = _ORIGINAL["copy_"]
    torch.Tensor.zero_ = _ORIGINAL["zero_"]
    torch.Tensor.fill_ = _ORIGINAL["fill_"]
    torch.zeros = _ORIGINAL["zeros"]
    torch.ones = _ORIGINAL["ones"]
    torch.full = _ORIGINAL["full"]
    torch.arange = _ORIGINAL["arange"]
    torch.tensor = _ORIGINAL["tensor"]
    torch.as_tensor = _ORIGINAL["as_tensor"]
    torch.cat = _ORIGINAL["cat"]
    torch.stack = _ORIGINAL["stack"]
    _installed = False

