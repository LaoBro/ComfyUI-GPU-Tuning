"""Serve comfy_kitchen's Sol-Attn contract with a gfx906 Triton kernel.

core's BlockSparseAttention node asks ck.sol_attn_is_available() and then calls
ck.sol_attn(); upstream's HIP backend needs WMMA, which gfx906 does not have, so
the node silently runs dense. Replacing those top-level symbols keeps the node
and its callers unchanged.
"""

import logging

import torch

_gt = None


def _state():
    global _gt
    if _gt is None:
        try:
            from .. import gpu_tuning as module
        except ImportError:
            import gpu_tuning as module
        _gt = module
    return _gt._state


def patch_sol_attn():
    import comfy_kitchen as ck

    if getattr(ck, "_gfx906_sol_attn", False):
        return True
    if not torch.cuda.is_available():
        return False

    # Never shadow a working native backend (other AMD cards with WMMA).
    native_available = getattr(ck, "sol_attn_is_available", None)
    if native_available is not None and native_available(torch.device("cuda")):
        return False

    try:
        from ..kernels.triton import sol_attn as kernel
    except ImportError:
        from kernels.triton import sol_attn as kernel
    if not kernel.available():
        return False

    def shim(q, k, v, tau=1.0, scale=None, sink_blocks=None, sink_q=None,
             key_bias=None, topk_ratio=0.0, tail=True, block_len=None,
             coarse_gate=None, token_aug=0):
        state = _state()
        state["sol_attn_calls"] = state.get("sol_attn_calls", 0) + 1
        q16, k16, v16 = q.half(), k.half(), v.half()
        return kernel.sol_attn(q16, k16, v16, tau=tau, scale=scale,
                               sink_blocks=sink_blocks, sink_q=sink_q,
                               key_bias=key_bias, topk_ratio=topk_ratio, tail=tail,
                               block_len=block_len, coarse_gate=coarse_gate,
                               token_aug=token_aug, exact_tail=True)

    def available(device=None):
        if device is not None and getattr(device, "type", "cuda") != "cuda":
            return False
        return bool(torch.cuda.is_available() and kernel.available()
                    and _state().get("sol_attn_enabled", True))

    def chunked(*args, **kwargs):
        raise RuntimeError(
            "gfx906 sol-attn: the chunked producer path is not implemented; "
            "MiniMax H3 runs fp32 here and uses the generic attention override instead")

    ck.sol_attn = shim
    ck.sol_attn_is_available = available
    ck.sol_attn_chunked = chunked
    ck._gfx906_sol_attn = True

    state = _state()
    state["sol_attn_patched"] = True
    state.setdefault("sol_attn_enabled", True)
    state.setdefault("sol_attn_calls", 0)
    logging.info("gpu-tune: comfy_kitchen sol_attn served by the gfx906 Triton kernel")
    return True
