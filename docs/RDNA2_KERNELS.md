# 给 RDNA2 改写 HIP 内核

这篇讲怎么把本节点的 gfx906 HIP 内核改到 RDNA2（gfx1030–gfx1036）。
功能分级/测量流程看 [PORTING.md](PORTING.md)，内核编写通用方法看
[HIP_KERNELS.md](HIP_KERNELS.md)，可移植性审查（哪些架构参数化、为什么 RDNA2
值得支持）看 [RDNA2_PORTABILITY.md](RDNA2_PORTABILITY.md)。

**本文只讲方法和判断，不声称 gfx1030 上任何改动已验证。** 本节点随包只在 gfx906
实测；交叉编译 `--offload-arch=gfx1030` 能过**不代表正确**——见「危险点」一节。

## 先分清三类内核

8 个 `.cu` 按 64→32 lane wavefront 的改法分三类，可用
`tools/port_arch.py gfx1030 audit` 在源码上标出待改站点（源码级，不证明正确性）：

| 类 | 内核 | wave64 站点 | 改法 |
|---|---|---|---|
| wave-neutral | `int8_gemm.cu`、`fp16_gemm.cu`、`w4a16.cu` | 0 | tile/occupancy 重测 + 内置函数验证，无需改 wave 映射 |
| Hadamard | `attn_quant.cu`、`rotate.cu` | 12 / 14 | H64/H256 butterfly 加 LDS 跨 wave 折叠，算法改 |
| 注意力 | `hip_attn.cu`、`sol_attn.cu`、`hip_attn_i8.cu` | 7 / 11 / 16 | tile 几何重推导，算法改；`hip_attn_i8` 最难 |

`w4a16.cu` 实际已按 32-lane 组织（`KP=32` 条 lane 对应一行，shuffle mask 都 <32
用隐式宽度），只需改注释和重测占用。三个 GEMM 用 16-lane chunk phase，32/64 wave
都成立。

## wave-neutral 内核：只重测，不改写

`int8_gemm.cu` / `fp16_gemm.cu` / `w4a16.cu` 没有 `>>6`、`&63`、width-64 shuffle。
要做的是：

1. 内置函数确认——见下表，按目标架构选对 lower。
2. tile 重扫：`tools/tile_sweep_hip.py --arch gfx1030`，必要时 `--tile tm=,tn=,bk=,nt=,lbpb=,gm=`
   自定义（RDNA2 的 32-lane 可能需要不同于 gfx906 的 `NT`/`TM`）。
3. occupancy 审计：`tools/port_arch.py gfx1030 check`（在目标机上），看 VGPR/spill/LDS。
4. 本节点的 `arch/gfx906/kernels/int8_gemm.cu` 本身就是 SIMT `sdot4` 内核，
   是最好的参考源码——它已有 flat `extern "C"` ABI、`#ifndef` tile 宏、
   fused convrot 与 v2 residual，照它改写即可；逐行读内核与契约见
   `arch/gfx906/kernels/README.md`。上游 RDNA2 实现只作对照链接（见末节）。

## Hadamard 类：butterfly 跨 wave 折叠

`attn_quant.cu`（H64 旋转+量化）和 `rotate.cu`（H256 激活旋转）用 radix-4 butterfly：
三/四级 shuffle，mask 到 16/32/48（`attn_quant.cu:36-38`、`rotate.cu:46-48`）。
在 64-lane wave 上一次 wave 覆盖一行；32-lane wave 上 mask 32/48 越界。

改法：把跨 wave 的那一 stage 换成 **LDS 中转**——

- `rotate.cu`：H256 原来 4 个 wave 各持 64 lane（`q=tid&63, sel=tid>>6`，
  `stage[q+64*sel]`，`rotate.cu:57-73`）。32-lane wave 上改成 8 个 wave
  （`q=tid&31, sel=tid>>5`），8 个 `stage[q+32*w]` 经 LDS 折叠；
  D=16 那一级的 mask 32/48 也要换成一次 LDS stage。
- `attn_quant.cu`：H64 原来一行占一个 64-lane 子 wave，`RPB=NTQ/64`
  （`attn_quant.cu:27,58-59`）。32-lane 上 `RPB=NTQ/32`，H64 butterfly 的
  第三/四级走 LDS。注意该文件里的 `rot_pack_v_kernel` 已按 8 个 32-lane 组
  组织（`attn_quant.cu:99-100`），不用改。
- 两处的 `wave_max` 都要从 6 级（mask 1/2/4/8/16/32）改成 5 级（1/2/4/8/16）。

## 注意力类：tile 几何重推导

`hip_attn.cu` / `sol_attn.cu` 的 tile 和 64-lane wave 绑死：

- `warp = threadIdx.x >> 6, lane = threadIdx.x & 63`（`hip_attn.cu:59`、
  `sol_attn.cu:52`），`r = lane&7, j = lane>>3`，每 wave 32 个 Q 行、8 个 j-lane
  各持 8 个 key（`key0=8*j`）。
- 跨 8 个 j-lane 的 3 段 reduction 用 `__shfl_xor(..., 8/16/32, 64)`
  （`hip_attn.cu:192-194,214-216`、`sol_attn.cu:203-205,227-229`）。
- XOR swizzle 的 `(row&7)` / `(chunk^c)` 相位匹配 8 j-lane / 8 r-lane。

32-lane wave 上 j 只有 0..3，必须重排 tile：`TK` 加倍到 16 或 `NK` 减半到 32，
reduction 改成 2 段（mask 8/16），swizzle 按新的 lane 分组重推 bank 冲突。
`sol_attn.cu` 还多一层：`qb64 = 2*qb + (warp>>1)` 把 4 个 wave 映射到两个
64-token query block（`sol_attn.cu:127,354`），token_aug 的质心打分用 `j*(DPT/8)`
覆盖 128 维（`sol_attn.cu:319,337`）——这些都要跟着重排。

`hip_attn_i8.cu` 最难：除上述问题外，它的 H64 **unrotate** 用 width-64
mask 8/16/24/32（`hip_attn_i8.cu:402-404,413-414`），本质是 64-lane 算法，
32-lane wave 无法表达——要换算法（LDS 辅助重分解），不是把常量改成 32。
其 `4*j+32*i` 的 V/scale 维度覆盖（`hip_attn_i8.cu:327,356`）也依赖 j=0..7。

## 内置函数映射

| 用途 | gfx906 写法 | gfx1030（RDNA2） | gfx11/12（RDNA3/4） |
|---|---|---|---|
| int8 点积 | `__builtin_amdgcn_sdot4` | `v_dot4c_i32_i8`（同名 builtin，需验证 lower） | `__builtin_amdgcn_sudot4`（`v_dot4_i32_iu8`） |
| fp16 点积 | `v_dot2_f32_f16` / `__builtin_amdgcn_fdot2` | 同指令，验证 lower | 同 |
| wave 归约 | `__shfl_xor(v, off, 64)`，mask 到 32 | `kWave=32`，mask 到 16 | 依架构 |

上游 RDNA2 实现（链接见末节）里两条已实测、值得照搬的模式：

- **K-block 循环 `#pragma unroll 1`**：全展开会让编译器把每个 LDS load 提前、
  吃满 VGPR，实测慢 6×。本节点 `int8_gemm.cu` 也对 full unroll 敏感
  （见 `docs/GFX906_EXPERIMENTS.md`）。
- **分组块序 `kGroupM=4`**：连续 block 在同一组里沿 M 前进，让驻留块共享一个
  权重 tile，而不是每次流式扫完整张权重矩阵（L2 局部性）。本节点 int8 GEMM
  已有同一机制（tile 索引里的 `GM`，`int8_gemm.cu` 顶部 `#define GM`）。

## 危险点：交叉编译通过不代表正确

`--offload-arch=gfx1030` 能在任何有 hipcc 的机器上编译，但
`__shfl_xor(..., 64)` 在 32-lane wave 上**静默改变语义**——不报错、结果错。
所以：

- `port_arch.py <arch> scaffold` + `build` 在任意机器可做，只证明代码能编译；
- `check` / `bench` / `tile` 用 `device_arch()` 守卫，只在目标 GPU 上跑；
- `audit` 是源码级标记，不能替代真机验证；
- 任何内核改动都要在 RDNA2 真机上跑 `check` 的数值对比和 `tile` 的 `rel` 检查。

## 先测量后移植的工作流

在有 RDNA2 真机的机器上（命令以 gfx1030 为例）：

```bash
cd /path/to/ComfyUI
.venv/bin/python custom_nodes/ComfyUI-GPU-Tuning/tools/port_arch.py gfx1030 scaffold
.venv/bin/python custom_nodes/ComfyUI-GPU-Tuning/tools/port_arch.py gfx1030 audit    # 源码 wave64 站点
.venv/bin/python custom_nodes/ComfyUI-GPU-Tuning/tools/port_arch.py gfx1030 build
.venv/bin/python custom_nodes/ComfyUI-GPU-Tuning/tools/port_arch.py gfx1030 tile    # 扫生产 HIP tile
.venv/bin/python custom_nodes/ComfyUI-GPU-Tuning/tools/port_arch.py gfx1030 check   # occupancy + 数值
.venv/bin/python custom_nodes/ComfyUI-GPU-Tuning/tools/port_arch.py gfx1030 bench   # 写本机 manifest
.venv/bin/python custom_nodes/ComfyUI-GPU-Tuning/tools/status.py                    # measured ... in use
```

`tile_sweep_hip.py --arch gfx1030 --tile ...` 可单独扫自定义 tile；
每个逻辑名（int8/attn/…）的 `.so` 按 `arch/<arch>/kernels/lib<arch>_<name>.so`
定位（[HIP_KERNELS.md](HIP_KERNELS.md) 的构建/loader 一节）。没有 manifest 的卡
测量门默认关、走通用路径，这是预期行为——`bench.py --all --write` 后再用。

## 参考源码与外部链接

**首选参考是本节点自己的内核**：`arch/gfx906/kernels/int8_gemm.cu`（SIMT `sdot4`
GEMM，flat ABI + tile 宏 + convrot + v2 residual）、`hip_attn.cu` / `sol_attn.cu`
（注意力）、`attn_quant.cu` / `rotate.cu`（Hadamard）、`w4a16.cu`（已是 32-lane
组织）；逐站点契约见 `arch/gfx906/kernels/README.md`。它们与本节点 dispatch、
manifest、构建工具是一套，照改后能直接被 `port_arch.py` 接上。

外部对照链接（只给链接，不 vendor 源码）：

- KornienkoDev/comfy-kitchen 的 `rdna2-int8-simt` 分支，SIMT int8 GEMM 见
  commit `601d3d8`（`Add a SIMT INT8 GEMM for architectures without matrix cores`）
  与 `943bbc6`（w4a8 接线）：
  `https://github.com/KornienkoDev/comfy-kitchen/tree/rdna2-int8-simt`。
  其实现为 Apache-2.0 / Comfy Org；上文的两条模式与内置函数映射来自该实现，
  仅作对照，不引入本仓库。
