"""End-to-end timing for MiniMax H3's video and audio VAE, with an audio breakdown.

Loads the real VAE checkpoints and times first_stage_model.encode/decode with
CUDA events. For the audio VAE it also hooks the module subtrees (Encoder,
BigVGAN, EncoderBlock, AMPBlock1, the conv layers, ...) and prints a self-time
table so the hotspot can be attributed. Runs in its own process: no core file
is changed and no patch is left installed.

    cd /home/liu/ComfyUI-0.39.0
    .venv/bin/python custom_nodes/ComfyUI-GPU-Tuning/tools/vae_profile.py

    # smoke test first (small shapes, one iteration)
    ... --video-shape 1x3x17x64x64 --audio-len 8000 --iters 1
    ... --video        # only video
    ... --audio        # only audio

The default audio length (800000 samples = 25 s) is realistic but large; use
--audio-len 80000 for a quick run. Event hooks add a little overhead, so the
per-module self times are indicative, not exact.
"""

import argparse
import gc
import json
import os
import statistics
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
NODE_DIR = TOOLS_DIR.parent
sys.path.insert(0, str(NODE_DIR))
sys.path.insert(0, str(NODE_DIR.parent.parent))          # ComfyUI root

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import comfy.options                                      # noqa: E402

comfy.options.enable_args_parsing(True)

import torch                                              # noqa: E402

FILES = {
    "video": "minimax_h3_video_vae_int8_convrot.safetensors",
    "audio": "minimax_h3_audio_vae_fp32.safetensors",
}

# Classes worth a row in the audio breakdown. Conv keys are tagged with dtype.
AUDIO_CLASSES = {
    "Encoder", "BigVGAN", "EncoderBlock", "AMPBlock1", "CausalAttention",
    "AttnProjection", "GeGluMlp", "Activation1d", "ResidualUnit",
    "Conv1d", "ConvTranspose1d",
}
MAX_RECORDS = 20000

_records = {}          # key -> [(parent_key, start_event, end_event)]
_stack = []            # active module keys, strict LIFO
_dropped = 0
_hooks = []


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", action="store_true", help="profile the video VAE")
    p.add_argument("--audio", action="store_true", help="profile the audio VAE")
    p.add_argument("--video-shape", default="1x3x17x256x256")
    p.add_argument("--audio-len", type=int, default=800000)
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--device", default="cuda")
    p.add_argument("--json", action="store_true", help="also dump raw timings as JSON")
    args, passthrough = p.parse_known_args()
    # Leave ComfyUI's own flags for comfy.cli_args (imported lazily later).
    sys.argv = [sys.argv[0]] + passthrough
    return args


def load_and_place(name, device):
    import folder_paths
    import comfy.model_management
    import comfy.sd
    import comfy.utils
    path = folder_paths.get_full_path("vae", name)
    if path is None:
        raise FileNotFoundError(f"VAE not found in models/vae: {name}")
    sd = comfy.utils.load_torch_file(path)
    vae = comfy.sd.VAE(sd, device=device)
    fsm = vae.first_stage_model
    # load_models_gpu honours the VAE's working_dtypes and the video VAE's
    # int8 mixed_precision ops -- a bare .to(device) recasts the conv bias and
    # breaks fp16 inputs ("Input type (float) and bias type (c10::Half)").
    comfy.model_management.load_models_gpu([vae.patcher], force_full_load=True)
    return vae, fsm


def bench_ms(fn, iters, warmup):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    return min(samples), statistics.median(samples), max(samples)


def fmt_ms(t):
    return f"{t[1]:.1f} ms (min {t[0]:.1f} / max {t[2]:.1f})"


def run_video(args):
    shape = tuple(int(v) for v in args.video_shape.split("x"))
    # Install this pack's int8 linear patches so kitchen dispatches to the
    # triton/HIP kernels instead of eager torch._int_mm (which fails on gfx906).
    import gpu_tuning
    gpu_tuning.apply()
    vae, fsm = load_and_place(FILES["video"], args.device)
    try:
        x = torch.randn(shape, device=args.device, dtype=torch.float16) * 2.0 - 1.0
        z = fsm.encode(x)
        # encode returns fp32 latents; the decoder's convs carry fp16 bias, so
        # feed it vae_dtype just as comfy.sd.VAE.decode does (a.to(vae_dtype)).
        z = z.to(vae.vae_dtype)
        enc = bench_ms(lambda: fsm.encode(x), args.iters, args.warmup)
        dec = bench_ms(lambda: fsm.decode(z), args.iters, args.warmup)
        print(f"video encode {fmt_ms(enc)}  {tuple(x.shape)} -> {tuple(z.shape)}")
        print(f"video decode {fmt_ms(dec)}  {tuple(z.shape)} -> fp32 video")
        return {"video_encode_ms": enc[1], "video_decode_ms": dec[1]}
    finally:
        del vae, fsm
        gc.collect()
        torch.cuda.empty_cache()


def _install_audio_hooks(fsm):
    """Hook target classes on this module instance; events measure GPU regions."""
    for module in fsm.modules():
        name = type(module).__name__
        if name not in AUDIO_CLASSES:
            continue
        key = name
        if name in ("Conv1d", "ConvTranspose1d"):
            weight = getattr(module, "weight", None)
            dtype = weight.dtype if weight is not None else torch.float32
            key = f"{name}[{str(dtype).replace('torch.', '')}]"

        def pre(mod, _inputs, _k=key):
            if torch.cuda.is_current_stream_capturing():
                return
            start, end = torch.cuda.Event(True), torch.cuda.Event(True)
            start.record()
            _stack.append((_k, start, end))

        def post(mod, _inputs, _output, _k=key):
            if not _stack:
                return
            k, start, end = _stack.pop()
            end.record()
            rows = _records.setdefault(k, [])
            if len(rows) < MAX_RECORDS:
                rows.append((_stack[-1][0] if _stack else None, start, end))

        _hooks.append((module, module.register_forward_pre_hook(pre)))
        _hooks.append((module, module.register_forward_hook(post)))


def _audio_summary(iters):
    torch.cuda.synchronize()
    totals, nested = {}, {}
    for key, rows in _records.items():
        totals[key] = sum(start.elapsed_time(end) for _, start, end in rows) / iters
        for parent, _, _ in rows:
            if parent is not None and parent != key:
                nested.setdefault(parent, set()).add(key)
    selfs = {k: max(v - sum(totals.get(c, 0.0) for c in nested.get(k, ())), 0.0)
             for k, v in totals.items()}
    roots = {k for k, rows in _records.items() if any(p is None for p, _, _ in rows)}
    return totals, selfs, roots


def run_audio(args):
    vae, fsm = load_and_place(FILES["audio"], args.device)
    try:
        w = torch.randn(1, 2, args.audio_len, device=args.device, dtype=torch.float32) * 2.0 - 1.0
        z = fsm.encode(w)                      # decode input; also warms up encode
        fsm.decode(z)                          # warm decode once before hooks
        _install_audio_hooks(fsm)
        enc = bench_ms(lambda: fsm.encode(w), args.iters, args.warmup)
        # decode was already warmed above; pass warmup=0 so the hook records
        # only the timed iterations (otherwise totals double-count warmups).
        _records.clear()
        dec = bench_ms(lambda: fsm.decode(z), args.iters, 0)
        totals, selfs, roots = _audio_summary(args.iters)

        print(f"audio encode {fmt_ms(enc)}  {tuple(w.shape)} -> {tuple(z.shape)}")
        print(f"audio decode {fmt_ms(dec)}  {tuple(z.shape)} -> {tuple(w.shape)}")
        print("audio decode breakdown (per call, self time, de-duplicated):")
        for key in sorted(selfs, key=lambda k: -selfs[k]):
            mark = "*" if key in roots else " "
            print(f"  {mark} {key:24s} self {selfs[key]:8.1f} ms  "
                  f"total {totals[key]:8.1f} ms")
        print("  (root * = has at least one call outside a hooked parent; "
              "self time is already de-duplicated)")
        # The decoder's top-level region (BigVGAN) is the attributable baseline;
        # summing all roots would double-count convs that also run inside it.
        decoder_total = totals.get("BigVGAN")
        if decoder_total is not None:
            print(f"  BigVGAN total {decoder_total:.1f} ms / decode median {dec[1]:.1f} ms "
                  f"({decoder_total / dec[1] * 100:.0f}% attributed; rest = dec_in_proj / dispatch)")
        return {"audio_encode_ms": enc[1], "audio_decode_ms": dec[1],
                "audio_self_ms": selfs}
    finally:
        for module, handle in _hooks:
            handle.remove()
        _hooks.clear()
        del vae, fsm
        gc.collect()
        torch.cuda.empty_cache()


def main():
    args = parse_args()
    want_video = args.video or not args.audio
    want_audio = args.audio or not args.video
    out = {}
    if want_video:
        out.update(run_video(args))
    if want_audio:
        out.update(run_audio(args))
    if args.json:
        print(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
