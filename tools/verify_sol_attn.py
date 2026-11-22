"""Numerics of the gfx906 Triton sol-attn against comfy_kitchen's eager reference.

The reference materializes T^2 scores and is only usable at small T; these
shapes exercise the routing math, not the production sequence length.
"""

import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from kernels.triton import sol_attn as kernel  # noqa: E402
from comfy_kitchen.backends.eager.sol_attn import sol_attn as reference  # noqa: E402


def compare(q, k, v, label, **kwargs):
    got = kernel.sol_attn(q, k, v, **kwargs)
    expect = reference(q, k, v, **kwargs)
    cos = torch.nn.functional.cosine_similarity(
        got.float().flatten(), expect.float().flatten(), dim=0).item()
    rel = ((got.float() - expect.float()).norm() / expect.float().norm()).item()
    print(f"{label:32s} cos {cos:.6f}  relL2 {rel:.6f}")
    return cos > 0.998


def exact_tail_follows_blocks():
    """The centroid tail must score each block against its own centroid.

    Per-block offsets make every centroid distinct, so a centroid buffer whose
    n and h axes are swapped scores the tail against another block and lands
    far from dense attention. Uniform random data hides that: every centroid is
    near zero and any permutation looks the same.
    """
    t, heads, blk = 1024, 8, 64
    torch.manual_seed(5)
    blocks = t // blk
    k_off = torch.randn(blocks, heads, 128, device="cuda") * 3.0
    v_off = torch.randn(blocks, heads, 128, device="cuda") * 3.0
    which = torch.arange(t, device="cuda") // blk
    q = torch.randn(1, t, heads, 128, device="cuda", dtype=torch.float16)
    k = (torch.randn(t, heads, 128, device="cuda") + k_off[which]).half().unsqueeze(0)
    v = (torch.randn(t, heads, 128, device="cuda") + v_off[which]).half().unsqueeze(0)
    got = kernel.sol_attn(q, k, v, tau=1.0, exact_tail=True)
    heads_first = lambda x: x[0].permute(1, 0, 2).unsqueeze(0)
    expect = torch.nn.functional.scaled_dot_product_attention(
        heads_first(q), heads_first(k), heads_first(v)).squeeze(0).permute(1, 0, 2)
    cos = torch.nn.functional.cosine_similarity(
        got.float().flatten(), expect.float().flatten(), dim=0).item()
    print(f"{'exact_tail vs dense':32s} cos {cos:.6f}")
    return cos > 0.98


def main():
    torch.manual_seed(42)
    b, h, d = 1, 4, 128
    q = torch.randn(b, 512, h, d, device="cuda", dtype=torch.float16)
    k = torch.randn(b, 512, h, d, device="cuda", dtype=torch.float16)
    v = torch.randn(b, 512, h, d, device="cuda", dtype=torch.float16)
    ok = [
        compare(q, k, v, "tau=1.0", tau=1.0),
        compare(q, k, v, "tau=1.3", tau=1.3),
        compare(q, k, v, "topk=0.1", topk_ratio=0.1),
        compare(q, k, v, "sinks kv+q", tau=1.0, sink_blocks=[0, 2], sink_q=[0, 1]),
        compare(q, k, v, "tail=False", tau=1.0, tail=False),
    ]
    short_q = q[:, :200]
    short_k = k[:, :200]
    short_v = v[:, :200]
    lengths = torch.full((4,), 64, device="cuda", dtype=torch.int32)
    lengths[-1] = 8
    ok.append(compare(short_q, short_k, short_v, "ragged block_len", tau=1.0, block_len=lengths))
    bias = torch.randn(b, 512, device="cuda", dtype=torch.float32)
    ok.append(compare(q, k, v, "key_bias", tau=1.0, key_bias=bias,
                      sink_blocks=[0, 8]))
    # eager ignores token_aug, so only smoke-test the extra-token path
    aug = kernel.sol_attn(q, k, v, tau=1.3, token_aug=64)
    finite = bool(torch.isfinite(aug).all())
    print(f"{'token_aug=64 (smoke)':32s} finite {finite}")
    ok.append(finite)
    ok.append(exact_tail_follows_blocks())

    import comfy_kitchen as ck
    from patches.sol_attn import patch_sol_attn
    before = ck.sol_attn_is_available(torch.device("cuda"))
    patched = patch_sol_attn()
    after = ck.sol_attn_is_available(torch.device("cuda"))
    print(f"patch: native {before}, installed {patched}, available {after}, "
          f"idempotent {patch_sol_attn()}")
    if patched and not after:
        ok.append(False)
    return 0 if all(ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
