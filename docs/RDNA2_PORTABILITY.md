# RDNA2 可移植性调研（2026-11-23，只研究未改代码）

目标：评估 RDNA2（gfx1030–gfx1036）用户用 agent 快速测量/移植本节点 HIP 内核的可行性。
RDNA2 与 gfx906 的共同点：**都没有 matrix core（无 WMMA）**，且 comfy-kitchen HIP 后端
在 RDNA2 上同样不提供 int8_linear 等 GEMM，回退到 Triton/eager 后撞上 hipblaslt 缺失。
因此这是一条真实的、值得支持的用户路径。

## 结论先说

**能，但要分清“测量/接线”和“写内核”两件事**：

- **测量、构建、接线、验证**：agent 今天就能完整代劳，因为 build 脚本、runtime 加载、
  manifest、bench 工具链都已经按 arch 参数化。这部分是体力活，agent 很强。
- **写可移植的 HIP 内核**：agent 能改写 64→32 lane wavefront 的假设，但**没有 RDNA2
  真机就无法验证**——而移植的正确性恰恰只能在真机上证明。最好路径不是从零移植本节点
  的 8 个 `.cu`，而是复用 KornienkoDev 分支已经写好的 SIMT int8 GEMM（见下）。
- 所以“agent 快速完成”的准确表述是：**agent 把 90% 的工程工作（测量/构建/接线/回归）
  做完，人类在 RDNA2 真机上做最终验证和拍板**。这已经比让用户自己读 ISA 强很多。

## 本节点有多少是架构参数化的（利好）

| 层 | 现状 | 对 RDNA2 意味着 |
|---|---|---|
| `tools/build_hip_attn.py` | `build(arch=...)`、`--arch`、产物按 `arch/<gcn>/kernels/lib<arch>_*.so` | 传 `--arch gfx1030` 即可，无需改构建脚本 |
| `kernels/runtime.py` | `current_arch()` 经 `device_arch()` 读 `gcnArchName`，按 arch 派生库名 | 检测是自动的，RDNA2 用户零配置 |
| `kernels/manifest.py` | `device_arch()` 按 gfx target 分表；指纹含 target | 可为 gfx1030 单独写 manifest，不与 gfx906 串味 |
| `tools/occupancy_audit.py` / `bench*.py` | 读 `.so` 路径 / arch | 改个参数就能复用 |
| dispatch | 大量 `_gfx906_*` 标记只是“是否已安装”的幂等标志，不是 arch 白名单 | 真正阻止 RDNA2 的是下面的硬编码，不是这些标志 |

**缺口 1**：`build --arch gfx1030` 会去 `arch/gfx1030/kernels/` 找 `.cu` 源码，而那里
只有 `arch/gfx906/kernels/`。需要先把源码复制/软链过去（agent 可做）。

**缺口 2**：所有 manifest 与 selftest 默认 gfx906。RDNA2 需要新建
`arch/gfx1030/manifest.toml`（骨架 + bench 写入），agent 可生成。

## 真正的移植难点：64-lane wavefront 硬编码

8 个 HIP 内核全部假设 GCN/Vega 的 **64 线程 wavefront**：

- `hip_attn.cu` / `hip_attn_i8.cu` / `sol_attn.cu`：`warp = threadIdx.x >> 6`、
  `lane = threadIdx.x & 63`、`__shfl_xor(..., 64)`（cross-lane reduce 用 8/16/32 mask）
- `attn_quant.cu` / `rotate.cu`：butterfly 明确写 `RPB = NTQ/64`、`__shfl_xor(v, D, 64)`
- `int8_gemm.cu`：`NT=256, TM=8, TN=8`，lanes per row 按 16B chunk 划分（与 wave 宽度
  耦合较弱，但仍要重测 tile/occupancy）
- `fp16_gemm.cu`：`v_dot2_f32_f16` 的 128-VGPR/2-block 预算是 gfx906 实测

**RDNA2 是 32-lane wavefront**。直接 `--offload-arch=gfx1030` 编译能过，但
`__shfl_xor(..., 64)` 在 32-wide wave 上语义改变，结果会**静默算错**——这是最危险的地方，
不是编译错误。所以移植不是“换个 arch 重编”，而是要系统性地把 wave 相关的
`>>6 / &63 / shfl(...,64)` 改成可参数化的 `WAVE` 常量（32/64 两值），并在真机上验证。

这也是为什么“agent 能写但无法独立验证”：它改完代码，本地（gfx906）只能证明没破坏
gfx906，证明不了 gfx1030 正确。

## KornienkoDev 分支：可直接借力的部分

分支 `rdna2-int8-simt` 的两个关键 commit：

- `601d3d8 Add a SIMT INT8 GEMM for architectures without matrix cores`
- `943bbc6 run w4a8_int8_linear on RDNA2 via SIMT int8_linear`

它做的事与本节点的 `int8_gemm.cu` **契约几乎一致**：row-major A、`[N,K]` int8 权重、
per-row/per-channel scale、bias、三种输出 dtype。实现要点（对 agent 极有价值的已知结论）：

- 用 `v_dot4c_i32_i8`（RDNA2 的旧 builtin，RDNA3/4 用 `v_dot4_i32_iu8`），
  无 matrix core 也能跑
- 128×128×64 tile、256 线程、16×4 寄存器/thread、8-byte LDS 读
- **K-block 循环不能 unroll**：编译会把所有 LDS load 提前、吃满 VGPR，慢 6×
- **block 按 4 个 M tile 分组排序**：让同时驻留的 block 共享一份 weight tile（L2 局部性）
- 实测 gfx1030：4608×24576×4096 上 43.5 TOPS vs Triton 27.8；1024×1024 diffusion
  step 3.34→2.45 s；对 int32 乘积 bit-exact

这意味着：本节点最关键的 int8_linear 路径**不需要自己从零移植 SIMT 内核**——可以
直接采用/适配这个已被 upstream 接纳的实现，agent 的工作变成集成而不是创作。但要核对
本节点多出来的东西：fused convrot 旋转、`residual` epilogue（v2 的 `addcmul` 语义）、
以及 `w4a8`/激活量化入口，分支的 SIMT 内核是否覆盖需要逐项比对。

## agent 具体能替 RDNA2 用户做什么（按可行性排序）

1. **跑通与测量（高可行，今天就能）**
   - 复制 `.cu` 到 `arch/gfx1030/kernels/`，生成 manifest 骨架，`build --arch gfx1030`
   - `tools/status.py` 看测量门，`bench.py --all --write` 在真机上写本机 manifest
   - 把测量门 C 类（tile、feature on/off）按数据决定，而不是猜
2. **wavefront 参数化改造（中高可行，需真机验证）**
   - 把 `>>6/&63/shfl(...,64)` 集中成 `WAVE` 常量，给 32/64 两套配置
   - 用 `tools/occupancy_audit.py` 核对 VGPR/LDS/spill，改 tile
   - agent 能在 gfx906 上证明“没退化”，在 gfx1030 上跑 `verify_*.py` 证明“正确”
3. **集成 KornienkoDev SIMT int8 GEMM（中可行，需契约核对）**
   - 比对 scale/bias/dtype/residual 契约，把本节点的 fused convrot 接上去
   - 用本节点 `tile_sweep_hip.py` 的思路在 gfx1030 上扫 tile（注意它现在硬编码 gfx906）
4. **注意力内核移植（中低可行，工作量大）**
   - `hip_attn.cu` / `hip_attn_i8.cu` / `sol_attn.cu` 三套都要改 wave 语义
   - 但 Triton 后端在 RDNA2 可用，可作为 fallback；不必第一时间移全部

## 要让“agent 快速完成”成立，本节点应该补的东西

这些是给维护者的改进建议，不是当前已具备的能力：

- **已落地**：`tools/port_arch.py <target>` 固化了 scaffold（复制 gfx906 源码 + manifest
  骨架）、build、check（occupancy + 三个 verify）、bench 四个阶段，scaffold/build 可在任意
  有 hipcc 的机器跑，check/bench 用 `device_arch()` 守卫只在目标 GPU 上跑。实测
  `gfx1030 scaffold` 复制 9 个源码 + 写 `fingerprint = "unmeasured"` 的 manifest，
  `build` 把 8 个内核全部交叉编译通过，`check` 在 gfx906 上正确拒绝运行。
- **已落地**：`tools/tile_sweep_hip.py` 加 `--arch`（默认当前 GPU 的 gcnArchName），源码路径
  和 `--offload-arch` 随目标派生，`--tile tm=,tn=,bk=,nt=,lbpb=,gm=` 可自定义 tile（RDNA2
  的 32-lane wave 需要不同于 gfx906 的 NT/TM）。`extern "C" 符号 gfx906_int8_gemm` 保留，
  因为它是复制的 `.cu` 里的符号名，与 GPU 无关。已接入 `port_arch.py <arch> tile`，
  同 check/bench 用 `device_arch()` 守卫只在目标 GPU 上跑。实测 gfx906 上默认预设路径与
  自定义 tile 都能编译计时，错 arch 被拒绝。
- **已落地**：`build_hip_attn.py` 的 `EXTRA_CFLAGS = {"gfx1030": ["-DWAVE=32"]}` 提供构建期
  宏 pass-through（内核采用 `WAVE` 前惰性），`tile_sweep_hip.py` 同步。
- **已落地**：`docs/RDNA2_KERNELS.md` 按三类内核给出 64→32 具体改法、内置函数映射、
  交叉编译陷阱和工具工作流；参考源码用本节点自己的 `arch/gfx906/kernels/*.cu`，
  KornienkoDev 上游实现只在文档里给链接。内核算法本身未改，正确性仍须 RDNA2 真机验证。

## 回答你的问题（一句话版）

**可以，但准确的定位是“agent 做工程、人在真机拍板”**：测量、构建、manifest、
wavefront 参数化改造、bench 回归这些占工作量大头的事 agent 能快速完成；但 RDNA2 的
正确性只能由 RDNA2 真机证明，而本节点当前最大的障碍（64-lane 硬编码）恰恰是静默错误
型，所以不能省掉真机验证这一步。最省力的路线是直接集成 KornienkoDev 已实测的 SIMT
int8 GEMM，而不是把本节点 8 个内核逐个重写。
