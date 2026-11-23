"""gfx906 HIP fused Sol-Attn: routed token blocks + one pooled tail term."""

import ctypes

import torch

from .. import runtime

_LIB = None
_PROBED = False


def _load():
    global _LIB, _PROBED
    if _PROBED:
        return _LIB
    _PROBED = True
    lib = runtime.load("sol_attn", "HIP Sol-Attn")
    if lib is None:
        return None
    lib.gfx906_sol_attn_fwd.restype = ctypes.c_int
    lib.gfx906_sol_attn_fwd.argtypes = ([ctypes.c_void_p] * 15 + [ctypes.c_int] * 9
                                        + [ctypes.c_float, ctypes.c_int, ctypes.c_void_p])
    _LIB = lib
    return lib


def available():
    return _load() is not None


def attention_fwd(q, k_centered, v, info, scale, tail, exact_tail=False):
    """q/k/v: [B,S,H,D] fp16 contiguous; info from _merge_query_blocks."""
    lib = _load()
    if lib is None:
        return None
    b, s, h, d = q.shape
    out = torch.empty_like(q)
    m_pool = (info["m_pool"] / 1.4426950408889634).contiguous()
    lengths = info["lengths"].contiguous()
    rc = lib.gfx906_sol_attn_fwd(
        q.data_ptr(), k_centered.data_ptr(), v.data_ptr(), out.data_ptr(),
        info["packed"].data_ptr(), info["counts"].data_ptr(),
        m_pool.data_ptr(), info["l_pool"].data_ptr(), info["num_pool"].data_ptr(),
        lengths.data_ptr(), info["aug_idx"].data_ptr(), info["aug_count"].data_ptr(),
        info["kc16"].data_ptr(), info["vc32"].data_ptr(), info["exact_map64"].data_ptr(),
        b, s, s, h, info["nkb"], info["nqb"], d, info["aug_stride"], int(bool(exact_tail)),
        ctypes.c_float(scale), int(bool(tail)),
        ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    if rc != 0:
        raise RuntimeError(f"gfx906 HIP Sol-Attn launch failed ({rc})")
    return out
