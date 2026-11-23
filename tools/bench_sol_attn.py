"""Sol-Attn (gfx906 Triton) vs the fused fp16 HIP attention at DiT lengths.

Times the whole sol-attn path (routing prepass + kernel), since that is what
the sparse node pays. The clock reference is the same 4096^3 fp16 matmul the
profiler prints, so numbers can be compared across runs on this card.

Usage: python tools/bench_sol_attn.py [--shapes 6040x56,19811x56]
"""

import argparse
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from kernels.triton import sol_attn as sparse  # noqa: E402
from kernels.hip import attention as hip_attention  # noqa: E402


def clock_ref(runs=4):
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    b = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    samples = []
    for _ in range(runs):
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        a @ b
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    del a, b
    return sorted(samples)[1]


def timeit(fn, runs=3):
    fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(runs):
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    return min(samples)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shapes", default="6040x56,19811x56")
    parser.add_argument("--tau", type=float, default=1.3)
    args = parser.parse_args()
    if not hip_attention.available():
        print("HIP attention kernel is not built")
        return 1
    print(f"{'shape':14s} {'dense hip':>10s} {'sparse':>9s} {'speedup':>8s} "
          f"{'ref ms':>8s} {'sparse/ref':>10s}")
    first_ref = last_ref = None
    for spec in args.shapes.split(","):
        t, h = (int(v) for v in spec.split("x"))
        q = torch.randn(1, t, h, 128, device="cuda", dtype=torch.float16)
        k = torch.randn(1, t, h, 128, device="cuda", dtype=torch.float16)
        v = torch.randn(1, t, h, 128, device="cuda", dtype=torch.float16)
        before = clock_ref()
        t_dense = timeit(lambda: hip_attention.attention_fwd(q, k, v))
        # The shipped patch always enables exact_tail, so time that path.
        t_sparse = timeit(lambda: sparse.sol_attn(q, k, v, tau=args.tau, exact_tail=True))
        after = clock_ref()
        ref = 0.5 * (before + after)
        first_ref = before if first_ref is None else first_ref
        last_ref = after
        print(f"{spec:14s} {t_dense:10.2f} {t_sparse:9.2f} "
              f"{t_dense / t_sparse:8.2f} {ref:8.2f} {t_sparse / ref:10.4f}")
    if first_ref is not None:
        print(f"\nclock ref {first_ref:.2f} -> {last_ref:.2f} ms; "
              "compare sparse/ref across runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
