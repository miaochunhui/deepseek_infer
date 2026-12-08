"""Direct AscendCL copies for the HF weight loader.

CANN 9.2.1 on this host ships no aclnn operator package for Ascend 950, so
aclnn-backed torch ops (Tensor.copy_, Tensor.to(device), device-side
torch.cat, ...) raise "aclnnInplaceCopy ... not found".  Device allocation
and raw aclrtMemcpy do work, so every host<->device transfer in the weight
loader goes through this module.

Copies follow *logical* tensor semantics.  A contiguous destination is one
aclrtMemcpy; the packed expert scales are a transposed 2-D view, which is
materialised as src.t().contiguous() before the flat copy.  Any other
strided destination raises instead of silently writing the wrong layout.
"""

from __future__ import annotations

import ctypes
from typing import Optional

import torch

_ACL_MEMCPY_H2D = 1
_ACL_MEMCPY_D2H = 2
_ACL_MEMCPY_D2D = 3

_lib: Optional[ctypes.CDLL] = None


def _acl() -> ctypes.CDLL:
    global _lib
    if _lib is None:
        lib = ctypes.CDLL("libascendcl.so")
        lib.aclrtMemcpy.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        lib.aclrtMemcpy.restype = ctypes.c_int
        lib.aclrtMemset.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_size_t]
        lib.aclrtMemset.restype = ctypes.c_int
        _lib = lib
    return _lib


def is_npu(tensor: torch.Tensor) -> bool:
    """True for tensors living on the Ascend device (torch_npu registers "npu")."""
    return tensor.device.type == "npu"


def _check_device(tensor: torch.Tensor) -> None:
    index = tensor.device.index
    if index is None:
        return
    try:
        current = torch.npu.current_device()
    except Exception:  # noqa: BLE001 - device not initialised yet
        return
    if int(index) != int(current):
        raise RuntimeError(
            f"ACL copy targets device {index} while device {current} is current; "
            "call torch.npu.set_device() first"
        )


def _nbytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def _memcpy(dst: torch.Tensor, src: torch.Tensor, kind: int) -> None:
    size = _nbytes(dst)
    if size != _nbytes(src):
        raise ValueError(
            f"copy size mismatch: dst {tuple(dst.shape)} {dst.dtype} = {size} bytes, "
            f"src {tuple(src.shape)} {src.dtype} = {_nbytes(src)} bytes"
        )
    if size == 0:
        return
    _check_device(dst)
    rc = _acl().aclrtMemcpy(
        ctypes.c_void_p(dst.data_ptr()), size, ctypes.c_void_p(src.data_ptr()), size, kind
    )
    if rc != 0:
        raise RuntimeError(f"aclrtMemcpy(kind={kind}, bytes={size}) failed with rc={rc}")


def _staging(dst: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """Return a contiguous source that carries the physical byte order of dst."""
    if dst.is_contiguous():
        return src
    if dst.dim() == 2 and tuple(dst.stride()) == (1, dst.shape[0]):
        return src.t().contiguous()
    raise ValueError(
        f"unsupported strided ACL destination: shape={tuple(dst.shape)} stride={tuple(dst.stride())}"
    )


def h2d(dst: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """Copy a CPU tensor into a device tensor, preserving the logical layout."""
    if not is_npu(dst) or is_npu(src):
        raise TypeError("h2d expects (npu destination, cpu source)")
    _memcpy(dst, _staging(dst, src), _ACL_MEMCPY_H2D)
    return dst


def d2h(dst: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """Copy a device tensor into a CPU tensor, preserving the logical layout."""
    if is_npu(dst) or not is_npu(src):
        raise TypeError("d2h expects (cpu destination, npu source)")
    if not src.is_contiguous():
        raise ValueError(f"d2h source must be contiguous, got stride={tuple(src.stride())}")
    if dst.is_contiguous():
        _memcpy(dst, src, _ACL_MEMCPY_D2H)
    else:
        staging = torch.empty(tuple(src.shape), dtype=src.dtype, device="cpu")
        _memcpy(staging, src, _ACL_MEMCPY_D2H)
        dst.copy_(staging)
    return dst


def d2d(dst: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """Copy between two device tensors, preserving the logical layout."""
    if not is_npu(dst) or not is_npu(src):
        raise TypeError("d2d expects (npu destination, npu source)")
    if not src.is_contiguous():
        raise ValueError(f"d2d source must be contiguous, got stride={tuple(src.stride())}")
    _memcpy(dst, _staging(dst, src), _ACL_MEMCPY_D2D)
    return dst


def copy_into(dst: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """Logical dst.copy_(src) that never reaches an aclnn operator."""
    if is_npu(dst):
        if is_npu(src):
            return d2d(dst, src)
        return h2d(dst, src)
    if is_npu(src):
        return d2h(dst, src)
    dst.copy_(src)
    return dst


def to_device(tensor: torch.Tensor, device) -> torch.Tensor:
    """tensor.to(device) without aclnn: allocate on device, then aclrtMemcpy."""
    if device is None:
        return tensor
    target = torch.device(device)
    if target.type == "cpu":
        if tensor.device.type == "cpu":
            return tensor
        return d2h(torch.empty(tuple(tensor.shape), dtype=tensor.dtype), tensor)
    if target.type != "npu":
        return tensor.to(device=target)
    out = torch.empty(tuple(tensor.shape), dtype=tensor.dtype, device=target)
    return h2d(out, tensor)


def fill_(tensor: torch.Tensor, value) -> torch.Tensor:
    """In-place fill of a device tensor without aclnn (0 uses aclrtMemset)."""
    if not is_npu(tensor):
        tensor.fill_(value)
        return tensor
    if tensor.is_contiguous() and float(value) == 0.0:
        size = _nbytes(tensor)
        if size:
            _check_device(tensor)
            rc = _acl().aclrtMemset(ctypes.c_void_p(tensor.data_ptr()), size, 0, size)
            if rc != 0:
                raise RuntimeError(f"aclrtMemset(bytes={size}) failed with rc={rc}")
        return tensor
    return h2d(tensor, torch.full(tuple(tensor.shape), value, dtype=tensor.dtype))


def sync() -> None:
    """Wait for every queued device operation."""
    torch.npu.synchronize()
