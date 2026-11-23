"""Sweep a GCN target's HIP int8 GEMM compile-time tile on real shapes.

tools/tile_sweep.py measures comfy_kitchen's Triton int8_linear; the shipped
H3 path never takes it (profile: 7248 hip gemm / 0 triton). The HIP kernel's
tile is compiled into int8_gemm.cu, so each candidate here is a separate .so.

The source and --offload-arch come from the target. The extern "C" symbol name
gfx906_int8_gemm is kept in every ported copy of the .cu, so it is the same on
all targets -- it is a symbol, not a GPU identity.

Usage:
    python tools/tile_sweep_hip.py
    python tools/tile_sweep_hip.py --arch gfx1030 --variants base,tm4
    python tools/tile_sweep_hip.py --tile tm=8,tn=8,bk=64,nt=128,lbpb=1,gm=8
"""

import argparse
import ctypes
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

NODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(NODE_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
import build_hip_attn  # noqa: E402
import refs  # noqa: E402
from kernels import manifest as mf  # noqa: E402

# (TM, TN, BK, NT, LBPB, GM) in the order used by int8_gemm.cu defaults.
VARIANTS = {
    "base": (8, 8, 64, 256, 1, 32),
    "tm4": (4, 8, 64, 256, 1, 32),
    "tm16": (16, 8, 64, 256, 1, 32),
    "tn4": (8, 4, 64, 256, 1, 32),
    "tn16": (8, 16, 64, 256, 1, 32),
    "bk32": (8, 8, 32, 256, 1, 32),
    "bk128": (8, 8, 128, 256, 1, 32),
    "gm8": (8, 8, 64, 256, 1, 8),
    "gm16": (8, 8, 64, 256, 1, 16),
    "gm64": (8, 8, 64, 256, 1, 64),
    "lb2": (8, 8, 64, 256, 2, 32),
}

# H3 DiT: (M, N, K) from the int8_linear shapes in the profiler. 28672 is the
# swiglu gate+up output (K=hidden), 5376 is the MLP down output (K=ffn).
SHAPES = [(19811, 7168, 5376), (19811, 28672, 5376), (19811, 5376, 14336)]


def parse_tile(text):
    """A custom tile spec: tm=,tn=,bk=,nt=,lbpb=,gm= (missing keys use base)."""
    values = list(VARIANTS["base"])
    names = ("tm", "tn", "bk", "nt", "lbpb", "gm")
    for part in text.split(","):
        key, sep, value = part.strip().lower().partition("=")
        if not sep or key not in names:
            raise ValueError(f"bad tile key {key!r}; use {','.join(names)}")
        values[names.index(key)] = int(value)
    return tuple(values)


def compile_variant(hipcc, rocm, src, out, arch, tm, tn, bk, nt, lbpb, gm):
    cmd = [hipcc, "-O3", "-std=c++17", f"--offload-arch={arch}", f"--rocm-path={rocm}"]
    cmd += build_hip_attn.EXTRA_CFLAGS.get(arch, [])
    cmd += [f"-DTM={tm}", f"-DTN={tn}", f"-DBK={bk}", f"-DNT={nt}",
            f"-DLBPB={lbpb}", f"-DGM={gm}", "-shared", "-fPIC", str(src), "-o", str(out)]
    if rocm:
        cmd += ["-lamdhip64", f"-L{rocm}/lib"]
    else:
        cmd.append("-lamdhip64")
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def load_lib(path):
    lib = ctypes.CDLL(str(path))
    lib.gfx906_int8_gemm.restype = ctypes.c_int
    lib.gfx906_int8_gemm.argtypes = ([ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
                                     + [ctypes.c_int] * 4 + [ctypes.c_void_p])
    return lib


def bench(fn, iters, warmup):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        samples.append(a.elapsed_time(b))
    return statistics.median(samples)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arch", default=mf.device_arch() or "gfx906",
                   help="GCN target (default: this GPU's gcnArchName)")
    p.add_argument("--variants", default=",".join(VARIANTS),
                   help="comma separated variant names")
    p.add_argument("--tile", action="append", default=[],
                   help="extra tile spec tm=,tn=,bk=,nt=,lbpb=,gm=; replaces the presets")
    p.add_argument("--shapes", default=",".join(f"{m}x{n}x{k}" for m, n, k in SHAPES),
                   help="comma separated MxNxK shapes (output shape and K)")
    p.add_argument("--iters", type=int, default=3)
    p.add_argument("--warmup", type=int, default=2)
    args = p.parse_args()

    if not torch.cuda.is_available():
        print("no CUDA/ROCm device")
        return 1
    detected = mf.device_arch()
    if detected != args.arch:
        print(f"tile sweep times the GPU it compiles for; target {args.arch!r} but "
              f"this process sees {detected!r}", file=sys.stderr)
        return 1
    hipcc = build_hip_attn.find_hipcc()
    if hipcc is None:
        print("hipcc not found")
        return 1
    rocm = build_hip_attn.stage_sdk()
    src = NODE_DIR / "arch" / args.arch / "kernels" / "int8_gemm.cu"
    if not src.exists():
        print(f"no source at {src}; run port_arch.py {args.arch} scaffold", file=sys.stderr)
        return 1

    if args.tile:
        variants = [parse_tile(spec) for spec in args.tile]
        names = [f"custom{i}" for i in range(len(variants))]
        candidates = dict(zip(names, variants))
    else:
        names = [v.strip() for v in args.variants.split(",") if v.strip()]
        bad = [v for v in names if v not in VARIANTS]
        if bad:
            print(f"unknown variants: {bad}; choose from {list(VARIANTS)}")
            return 1
        candidates = {name: VARIANTS[name] for name in names}
    shapes = []
    for item in args.shapes.split(","):
        m, n, k = (int(x) for x in item.split("x"))
        shapes.append((m, n, k))

    tmp = Path(tempfile.mkdtemp(prefix="hip_int8_tile_"))
    libs = {}
    for name in names:
        out = tmp / f"libint8_{name}.so"
        try:
            compile_variant(hipcc, rocm, src, out, args.arch, *candidates[name])
        except subprocess.CalledProcessError as exc:
            print(f"{name}: compile failed: {exc.output.decode()[-500:]}")
            continue
        try:
            libs[name] = load_lib(out)
        except OSError as exc:
            print(f"{name}: load failed: {exc}")
    baseline = "base" if "base" in libs else next(iter(libs), None)
    if baseline is None:
        print("no variant built; cannot compare")
        return 1

    print(f"arch {args.arch} | {len(libs)}/{len(names)} variants built | "
          f"{len(shapes)} shapes | tmp {tmp}")
    print("all timings are the HIP kernel via ctypes; Triton is not involved")
    totals = {name: [] for name in libs}
    for m, n, k in shapes:
        torch.manual_seed(11)
        x8 = torch.randint(-127, 127, (m, k), device="cuda", dtype=torch.int8)
        w8 = torch.randint(-127, 127, (n, k), device="cuda", dtype=torch.int8)
        xs = torch.rand(m, device="cuda") * 0.01
        ws = torch.rand(n, device="cuda") * 0.01
        # One output buffer for all variants: at H3 M/N this is already 2 GB.
        out = torch.empty((m, n), device="cuda", dtype=torch.float32)
        # Independent torch reference for the leading 64x64 tile (the same
        # slice the variants are compared on). This proves the GEMM computes
        # the right answer; rel vs base only proves variants agree with each
        # other, so both are reported.
        torch_ref = refs.int8_reference_rowwise(x8, w8, xs, ws)
        ref = None
        row = []
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        for name, lib in libs.items():
            rc = lib.gfx906_int8_gemm(x8.data_ptr(), xs.data_ptr(), w8.data_ptr(), ws.data_ptr(),
                                      ctypes.c_int(0), None, out.data_ptr(),
                                      ctypes.c_int(m), ctypes.c_int(n), ctypes.c_int(k),
                                      ctypes.c_int(2), stream)
            if rc != 0:
                print(f"  {name}: launch failed ({rc})")
                continue
            ms = bench(lambda: lib.gfx906_int8_gemm(
                x8.data_ptr(), xs.data_ptr(), w8.data_ptr(), ws.data_ptr(),
                ctypes.c_int(0), None, out.data_ptr(), ctypes.c_int(m), ctypes.c_int(n),
                ctypes.c_int(k), ctypes.c_int(2), stream), args.iters, args.warmup)
            tile = out[:64, :64]
            if name == baseline:
                ref = tile.clone()
            rel_base = ((tile - ref).norm() / ref.norm()).item() if ref is not None else 0.0
            rel_torch = ((tile - torch_ref).norm() / torch_ref.norm()).item()
            totals[name].append(ms)
            row.append((ms, name, rel_base, rel_torch))
        row.sort()
        print(f"M{m} N{n} K{k}: " + ", ".join(
            f"{nm} {ms:.2f} ms rel_base{relb:.1e} rel_torch{relt:.1e}"
            for ms, nm, relb, relt in row), flush=True)
        worst_torch = max(r[3] for r in row)
        print(f"  worst rel_torch {worst_torch:.2e} (torch row/col-scale fp32 reference)", flush=True)
        del x8, w8, xs, ws, out, ref, torch_ref
        torch.cuda.empty_cache()

    print("\nrank by sum over shapes (lower is faster):")
    for name, ms in sorted(totals.items(), key=lambda kv: sum(kv[1])):
        if ms:
            print(f"  {name:6s} {sum(ms):8.2f} ms  ({', '.join(f'{v:.1f}' for v in ms)})")
    print("\ndefaults are unchanged; to adopt a winner, edit the #define block at the top")
    print(f"of {src} and rebuild with tools/build_hip_attn.py --arch {args.arch}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
