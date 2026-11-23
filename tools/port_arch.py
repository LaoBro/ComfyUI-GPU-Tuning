"""Scaffold and validate a new GCN target from the shipped gfx906 port.

    python tools/port_arch.py gfx1030 scaffold   # arch dir, .cu sources, manifest skeleton
    python tools/port_arch.py gfx1030 build      # hipcc --offload-arch=gfx1030
    python tools/port_arch.py gfx1030 check      # occupancy + numerics, on the target GPU
    python tools/port_arch.py gfx1030 bench      # bench.py --all --write, on the target GPU
    python tools/port_arch.py gfx1030 tile       # HIP int8 GEMM tile sweep, on the target GPU
    python tools/port_arch.py gfx1030 audit      # source-level wave64 hazard scan, no GPU needed
    python tools/port_arch.py gfx1030            # scaffold + build + check

scaffold copies the gfx906 sources verbatim as a starting point. They hardcode a
64-lane wavefront (>>6, &63, __shfl_xor(..., 64)); RDNA2 gfx103x is 32-lane, so
those sites must be adapted before `check` can pass. See docs/RDNA2_PORTABILITY.md.
`build` can cross-compile anywhere hipcc runs; `check` and `bench` need the GPU.
`audit` is a source-only scan: it flags sites to fix but cannot prove correctness
-- a gfx1030 cross-build succeeding says nothing about width-64 shuffles on a
32-lane wave, which fail silently. See docs/RDNA2_KERNELS.md.
"""

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

NODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(NODE_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kernels import manifest as mf                                  # noqa: E402
from kernels import manifest_write as mw                            # noqa: E402
import build_hip_attn                                               # noqa: E402

TEMPLATE = "gfx906"
SOURCES = ["README.md", "attn_quant.cu", "fp16_gemm.cu", "hip_attn.cu",
           "hip_attn_i8.cu", "int8_gemm.cu", "rotate.cu", "sol_attn.cu",
           "w4a16.cu"]
# Source-only wave64 patterns. These flag sites to rewrite for a 32-lane wave;
# they do not prove anything about the compiled code object.
WAVE64 = re.compile(r">>\s*6\b|&\s*63\b|__shfl\w*\s*\([^)]*,\s*64\s*\)|\bRPB\s*=|/\s*64\b|%\s*64\b|shfl_xor\([^)]*,\s*(?:24|32|48)\b")
# Kernel difficulty classes from the wave64 audit (docs/RDNA2_PORTABILITY.md).
CLASSES = {
    "wave-neutral": ("int8_gemm.cu", "fp16_gemm.cu", "w4a16.cu"),
    "hadamard": ("attn_quant.cu", "rotate.cu"),
    "attention": ("hip_attn.cu", "sol_attn.cu", "hip_attn_i8.cu"),
}
# check() runs these; see their docstrings at the call sites for coverage.
# verify_backends: dispatch parity (reads gcnArchName)
# verify_int8_attn: HIP attn_i8 via runtime.load -> target arch
# verify_sol_attn: Triton sol_attn numerics (NOT the HIP kernel)
VERIFY = ("verify_sol_attn.py", "verify_int8_attn.py", "verify_backends.py")


def paths(arch):
    return NODE_DIR / "arch" / arch


def scaffold(arch):
    """Create the target's kernel dir and manifest without touching existing files."""
    src = paths(TEMPLATE) / "kernels"
    dst = paths(arch) / "kernels"
    dst.mkdir(parents=True, exist_ok=True)
    for name in SOURCES:
        target = dst / name
        if target.exists():
            print(f"keep   {target.relative_to(NODE_DIR)}")
            continue
        shutil.copy2(src / name, target)
        print(f"copy   {name} -> {target.relative_to(NODE_DIR)}")
    table = paths(arch) / "manifest.toml"
    if table.exists():
        print(f"keep   {table.relative_to(NODE_DIR)}")
    else:
        mw.save(table, mw.skeleton(arch, mf.UNMEASURED))
        print(f"write  {table.relative_to(NODE_DIR)} (fingerprint {mf.UNMEASURED})")
    return 0


def build(arch):
    return build_hip_attn.build(arch, force=True)


def hazards(arch):
    """Source-level wave64 scan; no GPU needed, proves nothing about correctness."""
    kernel_dir = paths(arch) / "kernels"
    cls = {name: kind for kind, names in CLASSES.items() for name in names}
    print(f"source-only wave64 audit for {arch} (flags sites to rewrite, not a correctness proof)")
    print(f"{'kernel':18s} {'sites':>5s}  class")
    total = 0
    for name in SOURCES:
        if not name.endswith(".cu"):
            continue
        path = kernel_dir / name
        if not path.exists():
            continue
        hits = [(i, line.strip()) for i, line in enumerate(path.read_text().splitlines(), 1)
                if WAVE64.search(line)]
        total += len(hits)
        print(f"{name:18s} {len(hits):5d}  {cls.get(name, '?')}")
        for i, line in hits[:6]:
            print(f"    {name}:{i}: {line[:76]}")
        if len(hits) > 6:
            print(f"    ... {len(hits) - 6} more")
    print(f"total wave64 sites: {total}")
    return 0


def audit(arch):
    return hazards(arch)


def check(arch):
    """Numeric and occupancy checks; refuse to run against a different GPU.

    Coverage: occupancy_audit (VGPR/LDS/spill), verify_backends (dispatch parity,
    reads gcnArchName), verify_int8_attn (HIP attn_i8 via runtime.load -> target
    arch), verify_sol_attn (Triton sol_attn numerics, NOT the HIP kernel). int8
    GEMM numerics are NOT in verify_*.py: the tile stage reports both rel_base
    (variants agree with each other) and rel_torch (HIP kernel vs the fp32
    torch reference in tools/refs.py -- the real correctness check).
    """
    detected = mf.device_arch()
    if detected != arch:
        print(f"check needs the {arch} GPU, but this process sees {detected!r}; "
              "run on the target machine", file=sys.stderr)
        return 1
    hazards(arch)
    libs = sorted(str(p) for p in (paths(arch) / "kernels").glob("*.so"))
    if not libs:
        print(f"no {arch} libraries built; run `port_arch.py {arch} build` first", file=sys.stderr)
        return 1
    steps = [(NODE_DIR / "tools" / "occupancy_audit.py", libs)]
    steps += [(NODE_DIR / "tools" / name, []) for name in VERIFY]
    for script, extra in steps:
        print(f"\n=== {script.name} ===")
        if subprocess.run([sys.executable, str(script), *extra]).returncode:
            return 1
    return 0


def bench(arch):
    detected = mf.device_arch()
    if detected != arch:
        print(f"bench needs the {arch} GPU, but this process sees {detected!r}",
              file=sys.stderr)
        return 1
    return subprocess.run([sys.executable, str(NODE_DIR / "tools" / "bench.py"),
                           "--all", "--write"]).returncode


def tile(arch):
    detected = mf.device_arch()
    if detected != arch:
        print(f"tile needs the {arch} GPU, but this process sees {detected!r}",
              file=sys.stderr)
        return 1
    return subprocess.run([sys.executable, str(NODE_DIR / "tools" / "tile_sweep_hip.py"),
                           "--arch", arch]).returncode


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", help="GCN target, e.g. gfx1030")
    ap.add_argument("stage", nargs="?", default="all",
                    choices=("all", "scaffold", "build", "audit", "check", "bench", "tile"))
    args = ap.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_]+", args.target):
        print(f"invalid target: {args.target}", file=sys.stderr)
        return 1
    stages = ("scaffold", "build", "check") if args.stage == "all" else (args.stage,)
    for stage in stages:
        print(f"\n=== port {args.target}: {stage} ===")
        rc = globals()[stage](args.target)
        if rc:
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
