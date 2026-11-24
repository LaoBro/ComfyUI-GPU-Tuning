"""Numerical check for the INT8 attention kernel.

Two references, because two different errors are worth separating:

* dequantized: softmax over exactly the int8 Q/K/V the kernel sees. Any gap
  here is a kernel bug (P quantization shows up too, as the only difference
  left: the kernel quantizes P to 8 bits, the reference does not).
* original: softmax over the fp32 inputs. The gap is what the quantization
  costs, which is the number that decides whether the mode is usable.

Usage: python tools/verify_int8_attn.py [--shapes small,mid,big]
"""

import argparse
import ctypes
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kernels.hip import attention_i8  # noqa: E402

SHAPES = {
    "small": (1, 100, 100, 3, 64),
    "mid": (1, 256, 320, 4, 128),
    "tail": (1, 300, 130, 2, 128),
    "gqa": (1, 192, 256, 4, 128),     # heads -> run with hkv=2
    "big": (1, 1024, 1024, 8, 128),
}


def ref_attention(q, k, v, scale, hkv=None):
    """fp32 reference on [B, S, H, D]; q/k/v already dequantized."""
    b, sq, h, d = q.shape
    if hkv is None:
        hkv = k.shape[2]
    k = k.repeat_interleave(h // hkv, dim=2)
    v = v.repeat_interleave(h // hkv, dim=2)
    s = torch.einsum("bqhd,bkhd->bhqk", q.float(), k.float()) * scale
    p = torch.softmax(s, dim=-1)
    return torch.einsum("bhqk,bkhd->bqhd", p, v.float())


def rel(a, b):
    a = a.float()
    b = b.float()
    return (a - b).norm() / b.norm()


def dequant_v(vq, vs, b, h, sk, d):
    n = vq.shape[2] * 4
    return (vq.view(torch.int8).reshape(b, h, n // 4, d, 4)
            .permute(0, 1, 2, 4, 3).reshape(b, h, n, d)
            .permute(0, 2, 1, 3)[:, :sk].float() * vs.unsqueeze(1))


def ref_sparse_attention(q, k, v, idx, counts, valid, scale):
    b, sq, h, d = q.shape
    sk = k.shape[1]
    nkb = (sk + 63) // 64
    block_mask = torch.zeros((b, h, sq // 128, nkb), dtype=torch.bool,
                             device=q.device)
    for bi in range(b):
        for hi in range(h):
            for qi in range(sq // 128):
                count = int(counts[bi, hi, qi])
                if count:
                    block_mask[bi, hi, qi, idx[bi, hi, qi, :count].long()] = True
    key_mask = block_mask.repeat_interleave(64, dim=-1)[..., :sk]
    lanes = torch.arange(64, device=q.device)
    valid_rows = (lanes[None, :] < valid[:nkb, None]).reshape(-1)[:sk]
    key_mask &= valid_rows[None, None, None, :]
    scores = torch.einsum("bqhd,bkhd->bhqk", q.float(), k.float()) * scale
    mask = key_mask.repeat_interleave(128, dim=2)
    probs = torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1)
    probs = probs.nan_to_num(0.0)
    return torch.einsum("bhqk,bkhd->bqhd", probs, v.float())


def run_sparse(name, b, sq, sk, h, d, *, density=0.25, empty=False,
               vscale=1.0, valid_tail=None):
    torch.manual_seed(17)
    q = torch.randn(b, sq, h, d, device="cuda", dtype=torch.float16)
    k = torch.randn(b, sk, h, d, device="cuda", dtype=torch.float16)
    v = torch.randn_like(k) * vscale
    nqb, nkb = sq // 128, (sk + 63) // 64
    sidx = 1 if empty else max(1, min(nkb, round(nkb * density)))
    if empty:
        idx = torch.zeros((b, h, nqb, sidx), device="cuda", dtype=torch.int32)
    else:
        idx = torch.stack([
            torch.stack([torch.randperm(nkb, device="cuda")[:sidx].sort().values
                         for _ in range(nqb)])
            for _ in range(b * h)
        ]).reshape(b, h, nqb, sidx).to(torch.int32).contiguous()
    counts = torch.full((b, h, nqb), 0 if empty else sidx,
                        device="cuda", dtype=torch.int32)
    valid = torch.full((nkb,), 64, device="cuda", dtype=torch.int32)
    valid[-1] = (min(64, sk - (nkb - 1) * 64)
                 if valid_tail is None else valid_tail)

    kmean = k.float().mean(dim=1)
    q8, qs = attention_i8.rotate_quant(q)
    k8, ks = attention_i8.center_rotate_quant(k, kmean)
    qs, ks = qs.view(b, sq, h), ks.view(b, sk, h)
    vq, vs = attention_i8.quantize_v_packed(v)
    if sq == sk:
        out = attention_i8.attention_sparse(q, k, v, idx, counts, valid)
    else:
        out = attention_i8.attention_fwd_sparse(
            q8, qs, k8, ks, vq, vs, idx, counts, valid,
            sq, sk, vq.shape[2] * 4, h, d, nqb, sidx)
    assert out.shape == q.shape and out.dtype == torch.float16
    assert bool(torch.isfinite(out).all())
    if empty:
        assert int(torch.count_nonzero(out)) == 0
        print(f"{name:16s} empty list -> finite zeros")
        return 0.0

    dq = q8.float() * qs.unsqueeze(-1)
    dk = k8.float() * ks.unsqueeze(-1)
    dv = dequant_v(vq, vs, b, h, sk, d)
    scale = d ** -0.5
    e_deq = rel(out, ref_sparse_attention(dq, dk, dv, idx, counts, valid, scale))
    e_orig = rel(out, ref_sparse_attention(q, k, v, idx, counts, valid, scale))
    assert e_deq < 0.01, (name, e_deq)
    assert e_orig < 0.02, (name, e_orig)

    if b > 1:
        try:
            attention_i8.attention_fwd_sparse(
                q8, qs, k8, ks, vq, vs, idx[:, 0], counts[:, 0], valid,
                sq, sk, vq.shape[2] * 4, h, d, nqb, sidx)
        except ValueError as error:
            assert "shapes" in str(error)
        else:
            raise AssertionError("batchless sparse metadata was accepted")
    print(f"{name:16s} dequant relL2 {e_deq:.2e}   original relL2 {e_orig:.2e}")
    return float(e_deq)


def verify_fused_quant():
    q = torch.randn(2, 130, 3, 64, device="cuda", dtype=torch.float16)
    k, v = torch.randn_like(q), torch.randn_like(q)
    finite = torch.zeros(1, device="cuda", dtype=torch.int32)
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    assert attention_i8._LIBQ.gfx906_check_finite(
        q.data_ptr(), k.data_ptr(), v.data_ptr(), finite.data_ptr(),
        q.numel(), stream) == 0
    assert int(finite.item()) == 0
    k[0, 0, 0, 0] = float("nan")
    finite.zero_()
    assert attention_i8._LIBQ.gfx906_check_finite(
        q.data_ptr(), k.data_ptr(), v.data_ptr(), finite.data_ptr(),
        q.numel(), stream) == 0
    assert int(finite.item()) == 1
    print("fused finite check: clean inputs pass, NaN detected")

    for d in (64, 128):
        b, sk, h = 2, 130, 3
        torch.manual_seed(23)
        k = torch.randn(b, sk, h, d, device="cuda", dtype=torch.float16)
        mean = k.float().mean(dim=1)
        k8, ks = attention_i8.center_rotate_quant(k, mean)
        old8, olds = attention_i8.rotate_quant(
            k - mean[:, None].to(k.dtype))
        assert torch.equal(k8, old8) and torch.equal(ks, olds)

        v = torch.randn_like(k)
        vq, vs = attention_i8.quantize_v_packed(v)
        refq, refs = attention_i8.quantize_v(v)
        assert torch.equal(vs, refs)
        byte_rel = rel(vq.view(torch.int8), refq.view(torch.int8))
        assert byte_rel < 5e-4, (d, byte_rel)
        print(f"fused quant d{d}: centered K bit-exact, V byte relL2 {byte_rel:.2e}")


def run(name, shape, rotate, hkv=None, outlier=0.0):
    b, sq, sk, h, d = shape
    torch.manual_seed(7)
    q = torch.randn(b, sq, h, d, device="cuda", dtype=torch.float32)
    k = torch.randn(b, sk, h if hkv is None else hkv, d, device="cuda", dtype=torch.float32)
    v = torch.randn(b, sk, h if hkv is None else hkv, d, device="cuda", dtype=torch.float32)
    if outlier:
        # one channel 40x the rest: the case the rotation switch exists for
        q[..., 0] *= outlier
        k[..., 0] *= outlier
    scale = d ** -0.5

    out = attention_i8.attention(q, k, v, rotate=rotate)
    assert out.shape == q.shape and out.dtype == torch.float16

    q8, qs = attention_i8.quantize_qk(q, rotate)
    k8, ks = attention_i8.quantize_qk(k, rotate)
    vq, vs = attention_i8.quantize_v(v)
    dq = q8.float() * qs.unsqueeze(-1)
    dk = k8.float() * ks.unsqueeze(-1)
    # invert the rotation for the reference only; the kernel already ran on
    # the rotated forms and that is the point of the transform
    if rotate:
        g = min(rotate, d)
        hv = attention_i8._hadamard(g, q.device, torch.float32)
        dq = attention_i8._rotate(dq, g, hv)
        dk = attention_i8._rotate(dk, g, hv)
    n = vq.shape[2] * 4
    dv = (vq.view(torch.int8).reshape(b, v.shape[2], n // 4, d, 4)
          .permute(0, 1, 2, 4, 3).reshape(b, v.shape[2], n, d)
          .permute(0, 2, 1, 3)[:, :sk].float() * vs.unsqueeze(1))

    e_deq = rel(out, ref_attention(dq, dk, dv, scale, hkv))
    e_orig = rel(out, ref_attention(q, k, v, scale, hkv))
    print(f"{name:6s} rot={rotate:3d} hkv={h if hkv is None else hkv}  "
          f"dequant relL2 {e_deq:.2e}   original relL2 {e_orig:.2e}")
    return e_deq


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shapes", default="small,mid,tail,gqa")
    args = parser.parse_args()
    if not attention_i8.available():
        print("INT8 attention kernel is not built or not on gfx906")
        return 1
    worst = 0.0
    for name in args.shapes.split(","):
        shape = SHAPES[name]
        for rotate in (0, 64, 128):
            hkv = shape[3] // 2 if name == "gqa" else None
            worst = max(worst, run(name, shape, rotate, hkv))
    print(f"worst dequantized relL2 {worst:.2e}")
    print("\noutlier channel (q/k channel 0 x40), mid shape:")
    for rotate in (0, 64, 128):
        run("outlr", SHAPES["mid"], rotate, outlier=40.0)

    print("\nfused sparse preprocessing:")
    verify_fused_quant()

    print("\nblock-sparse paths:")
    sparse_worst = 0.0
    sparse_worst = max(sparse_worst, run_sparse(
        "sparse-b2-d64", 2, 256, 256, 3, 64, density=0.5, valid_tail=32))
    sparse_worst = max(sparse_worst, run_sparse(
        "sparse-tail-d128", 1, 256, 130, 2, 128, density=0.5))
    sparse_worst = max(sparse_worst, run_sparse(
        "sparse-empty", 1, 128, 128, 1, 128, empty=True))
    sparse_worst = max(sparse_worst, run_sparse(
        "sparse-long", 1, 128, 19811, 1, 128, density=1.0, vscale=1024.0))
    sparse_worst = max(sparse_worst, run_sparse(
        "sparse-long-tq2", 1, 128, 19811, 1, 128,
        density=16 / 310, vscale=1024.0))
    print(f"worst sparse dequantized relL2 {sparse_worst:.2e}")

    # The patched prequantize path centres K before int8 quantization. A common
    # offset in K is softmax-invariant but blows up int8 range without centring.
    import gpu_tuning as tuning
    import comfy_kitchen as ck

    tuning.apply()
    tuning.configure(int8_attn="on", int8_attn_rotate="128")
    print("\npatched prequantize, K with a common offset [B,H,S,D]:")
    ok = True
    b, h, s, d = 1, 8, 512, 128
    for offset in (0.0, 5.0, 10.0):
        torch.manual_seed(11)
        q = torch.randn(b, h, s, d, device="cuda", dtype=torch.float32)
        k = torch.randn(b, h, s, d, device="cuda", dtype=torch.float32) + offset
        v = torch.randn(b, h, s, d, device="cuda", dtype=torch.float32)
        score = torch.einsum("bhqd,bhkd->bhqk", q, k) * (d ** -0.5)
        ref = torch.einsum("bhqk,bhkd->bhqd", torch.softmax(score, -1), v)
        packed = ck.prequantize_int8_attention(q, k, v)
        assert packed.fallback is None
        out = ck.int8_attention_from_prequantized(packed)
        e = ((out.float() - ref).norm() / ref.norm()).item()
        print(f"offset {offset:4.1f}  relL2 {e:.2e}")
        ok = ok and e < 0.02
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
