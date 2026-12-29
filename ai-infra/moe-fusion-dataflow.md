# vLLM-Ascend MoE 通算融合数据流分析

[图文版](https://baolongsun.github.io/ai-infra/moe-fusion-dataflow.html) · [AI Infra](https://baolongsun.github.io/categories/ai-infra/) · [MoE 专题](https://baolongsun.github.io/tags/MoE/)

> 基于 `vllm_ascend/ops/fused_moe/` 业务代码 | MoECommType 枚举 + 选择逻辑 + 数据流对比

---

## 通信方式与融合范围

看这五种方案时，我先问两个问题。一个 token 要发给哪些 rank？从路由、通信到专家计算，哪些步骤合在同一个算子里？下表按这两个问题对照代码。

| 概念 | 维度归属 | 代码枚举/标志 | 本质含义 | 核心代码位置 |
|------|---------|-------------|---------|------------|
| **AllGather** | 通信原语层 | `MoECommType.ALLGATHER` | 所有 rank 先 AllGather 聚合全部 token，各 rank 只计算本地 expert 对应的 token 切片，最后 ReduceScatter 回去。通信与计算完全分离。 | `PrepareAndFinalizeWithAllGather` / `TokenDispatcherWithAllGather` |
| **All2All (All2AllV)** | 通信原语层 | `MoECommType.ALLTOALL` | 实际使用 **AllToAllV**（变长切分）：token 按 expert 归属 permute 后，经 `dist.all_to_all_single` 带 splits 参数（底层 HCCL alltoallv）精准点对点交换，每个 rank 只收自己 expert 的 token。通信与计算分离，前后各一次 AllToAllV。 | `PrepareAndFinalizeWithAll2All` / `TokenDispatcherWithAll2AllV` / `moe_utils.async_all_to_all` |
| **MC2** | 通信原语 + 部分融合 | `MoECommType.MC2` | 使用 CANN 的 `npu_moe_distribute_dispatch_v2` 和 `npu_moe_distribute_combine_v2` 算子，将 routing + 通信 + mask 处理融合在一个 kernel 内。dispatch 和 combine 各一次调用，但 MLP 计算仍然独立执行。 | `TokenDispatcherWithMC2` / `PrepareAndFinalizeWithMC2` |
| **FusedMC2** (fused2mc2) | 通算融合层 | `MoECommType.FUSED_MC2` | 在 MC2 通信基础上，进一步把 dispatch + GMM1 + activation + GMM2 + combine 融合为**单个 kernel 调用** (`dispatch_ffn_combine`)。通信和计算不再可分离，全在一个 C++ op 内完成。 | `FusedMC2CommImpl.fused_experts()` -> `torch.ops._C_ascend.dispatch_ffn_combine` |
| **MegaMoe** | 极致通算融合层 | `use_cann_megamoe()=True` (仍在 FUSED_MC2 内) | CANN 顶层 MegaMoe 算子：在 dispatch_ffn_combine 基础上再融合 shared expert 计算、量化反量化、topk 权重处理等，一个算子完成路由专家 + 共享专家全部前向。 | `FusedMC2CommImpl._apply_cann_mega_moe()` -> `self.mega_moe()` |

> **结论：** AllGather 和 All2All 是同一维度（通信原语选择）；MC2 是通信原语 + 路由融合的中间态；FusedMC2 是在 MC2 通信基础上做通算融合的进阶层；MegaMoe 是 FusedMC2 内部的终极融合算子。后三者是**递进融合关系**，不是并列选择。

---

## 融合层级演进

沿着下面的数据流，从通信和计算分开执行到多个步骤由同一算子完成，可以比较每种方案的启动次数和中间结果读写。

```mermaid
graph LR
    A["AllGather<br/>AG → 本地计算 → RS<br/>3次大通信<br/>计算完全独立"]
    B["All2All<br/>Permute → A2Av → 计算 → A2Av → Unpermute<br/>2次精准通信<br/>计算完全独立"]
    C["MC2<br/>dispatch → 计算 → combine<br/>2次融合通信算子<br/>计算独立但通信已融合"]
    D["FusedMC2<br/>dispatch_ffn_combine<br/>1个kernel: dispatch+GMM1+act+GMM2+combine<br/>通算不可分"]
    E["MegaMoe<br/>mega_moe<br/>1个kernel: 上述全部 + shared expert + 量化 + topk<br/>极致融合"]

    A --> B --> C --> D --> E

    style A fill:#1a2a14,stroke:#3d5a1a,color:#a5c261
    style B fill:#1e2a18,stroke:#3d5a1a,color:#8aab51
    style C fill:#222a1a,stroke:#3d5a1a,color:#b8d266
    style D fill:#2a2018,stroke:#5a2a1a,color:#ff8a65
    style E fill:#2d1a18,stroke:#5a1a1a,color:#ff6b6b
```

**图例：**
- [GREEN] 通信原语层（通信与计算分离）
- [GREEN] 路由通信融合层
- [ORANGE] 通算融合层
- [RED] 极致融合层（含共享专家）

---

## 宏观对比图

用更简洁的视角，从通信与计算的分离/融合程度、pipeline 阶段数两个角度，直观展示五种方案的本质差异。

### 图 A：阶段合并视角 — 从分散到单一

每种方案需要执行的独立阶段数逐渐减少。每个色块代表一次独立的 kernel launch 或通信操作。色块越少 = 融合越深 = 开销越低。

| 方案 | Pipeline 阶段 | 阶段数 |
|------|-------------|-------|
| **AllGather** | `AllGather` -> `路由排序` -> `GMM1` -> `Act` -> `GMM2` -> `Unpermute` -> `ReduceScatter` | 7 阶段 |
| **All2All** | `Permute` -> `AllToAllV` -> `重排` -> `GMM1` -> `Act` -> `GMM2` -> `Unpermute` -> `AllToAllV` -> `合并` | 9 阶段 |
| **MC2** | `dispatch(路由+通信)` -> `GMM1` -> `Act` -> `GMM2` -> `combine(通信+加权)` | 5 阶段 |
| **FusedMC2** | `dispatch_ffn_combine` (dispatch + GMM1 + Act + GMM2 + combine) | **1 阶段** |
| **MegaMoe** | `mega_moe` (上述全部 + shared expert + 量化 + topk加权) | **1 阶段** |

**色块说明：**
- [GREEN SQUARE] 独立通信操作
- [PURPLE SQUARE] 独立计算操作
- [BLUE SQUARE] CANN 融合通信算子
- [ORANGE SQUARE] 通算全融合 kernel
- [RED SQUARE] 极致融合 kernel

### 图 B：Rank 间交互视角 — token 怎么流动

简化的多 rank 视图，只看 token 的流动方向和范围，不看内部计算细节。

#### AllGather

```
R0(token A)  R1(token B)  R2(token C)  R3(token D)
         ↓        全员聚合         ↓
    每个 Rank 都拿到 A+B+C+D
         ↓     各自算本地 expert     ↓
R0(结果 A)   R1(结果 B)   R2(结果 C)   R3(结果 D)
```
> 通信量大：全员拿全部 token

#### All2All

```
R0(A→E0,E3)  R1(B→E1,E2)  R2(C→E0,E2)  R3(D→E1,E3)
         ↔     精准点对点交换     ↔
R0(收E0)     R1(收E1)     R2(收E2)     R3(收E3)
         ↔      结果送回       ↔
R0(结果 A)   R1(结果 B)   R2(结果 C)   R3(结果 D)
```
> 只传必要 token，通信量小

#### MC2

```
R0(A+mask)   R1(B+mask)   R2(C+mask)   R3(D+mask)
         ↓   dispatch(融合路由+通信)   ↓
R0(E0 token) R1(E1 token) R2(E2 token) R3(E3 token)
         ↓     独立计算 GMM     ↓
         ↓   combine(融合通信+加权)  ↓
R0(结果 A)   R1(结果 B)   R2(结果 C)   R3(结果 D)
```
> 路由与通信融合，省 host-side permute

#### FusedMC2

```
R0(A+mask)   R1(B+mask)   R2(C+mask)   R3(D+mask)
    ↓ 单 kernel: dispatch+计算+combine ↓
R0(结果 A)   R1(结果 B)   R2(结果 C)   R3(结果 D)
```
> 中间结果不落 HBM，一个 op 搞定

#### MegaMoe

```
R0(A+topk)   R1(B+topk)   R2(C+topk)   R3(D+topk)
    ↓ 单 kernel: 全部+shared expert ↓
R0(结果A,含shared)  R1(结果B,含shared)  R2(结果C,含shared)  R3(结果D,含shared)
```
> 连共享专家都在里面，上层不用再算

### 图 C：通信量 vs 融合度象限图

横轴=通算融合度（越右越融合），纵轴=通信效率（越高通信开销越小）。

| 方案 | 融合度 | 通信效率 | 定位 |
|------|-------|---------|------|
| AllGather | 低 (10%) | 低 (20%) | 左下角 — 全量聚合，无融合 |
| All2All | 低 (25%) | 中 (45%) | 精准交换优于全量聚合，但无融合 |
| MC2 | 中 (48%) | 中高 (60%) | 开始融合路由与通信 |
| FusedMC2 | 高 (70%) | 高 (75%) | 通算全融合，通信内嵌 |
| MegaMoe | 极高 (90%) | 极高 (88%) | 终极融合，含 shared expert |

> All2All 通信效率高于 AllGather（精准交换 vs 全量聚合），但两者融合度都低。MC2 开始融合路由与通信。FusedMC2 和 MegaMoe 在融合度和通信效率上都达到最高，因为通信已完全内嵌在计算 kernel 中。

### 图 D：All2All vs All2AllV — 等分切分 vs 变长切分

All2AllV 是 All2All 的变长版本（V = variable splits）：每对 rank 之间的收发长度可以不同。MoE 的 token→expert 路由结果是动态不均匀的，所以 vllm-ascend 的 ALLTOALL 路径实际用的是 All2AllV。

| 特性 | All2All（等分切分） | All2AllV（变长切分）← vllm-ascend 实际使用 |
|------|-------------------|--------------------------------------|
| 收发长度 | 每对 rank 之间固定相等 | 由路由统计决定，可以为 0 |
| Padding | 路由不均时必须 padding 补齐到最大长度 | 无需 padding |
| 带宽/显存 | 有浪费 | 按需发送，高效 |
| splits 计算 | 不需要 | `histc(topk_ids)` 算出 input_splits / output_splits |
| 底层调用 | `dist.all_to_all_single()` | `dist.all_to_all_single(output_split_sizes, input_split_sizes)` -> HCCL alltoallv |

> **代码链路：** `TokenDispatcherWithAll2AllV._preprocess()` 统计每 expert 的 token 数得到 splits -> `moe_utils.async_all_to_all()` 调 `dist.all_to_all_single(output_split_sizes, input_split_sizes)` -> HCCL alltoallv。splits 为 None 时才退化为等分 All2All。dispatch 和 combine 各走一次。

---

## 各方案数据流详解

以 4 个 EP rank（Rank 0-3）处理 token 为例，展示每种方案的完整数据流。

### 1. AllGather

`MoECommType.ALLGATHER` | EP=1 或默认 fallback

```mermaid
graph TD
    A["每个 Rank: 本地 token (N_local)"]
    B["DP AllGather<br/>聚合全部 token → N_global"]
    C["npu_moe_init_routing<br/>按 topk_ids 排序, 筛选本地 expert 范围"]
    D["GMM1 (gate+up) → Activation → GMM2 (down)"]
    E["npu_moe_token_unpermute<br/>按权重还原 token 顺序"]
    F["DP ReduceScatter<br/>各 rank 取回自己的 token"]
    G["输出: N_local tokens"]

    A --> B --> C --> D --> E --> F --> G

    style B fill:#1a2a14,stroke:#3d5a1a,color:#a5c261
    style F fill:#1a2a14,stroke:#3d5a1a,color:#a5c261
    style C fill:#221a30,stroke:#3a2055,color:#b388ff
    style D fill:#221a30,stroke:#3a2055,color:#b388ff
    style E fill:#221a30,stroke:#3a2055,color:#b388ff
```

- **通信次数：** 2次（AG + RS）
- **特点：** 每个 rank 看到全部 token，但只计算本地 expert
- **适用：** EP=1, TP 并行, 或作为高 token 数时的 fallback
- **代码：** `prepare_finalize.py: PrepareAndFinalizeWithAllGather` / `token_dispatcher.py: TokenDispatcherWithAllGather`

### 2. All2All

`MoECommType.ALLTOALL` | 高 token 数 fallback / LoRA 场景

```mermaid
graph TD
    A["每个 Rank: 本地 token + topk_ids"]
    B["npu_moe_token_permute<br/>挌 expert 排序 token<br/>计算 input_splits/output_splits"]
    C["AllToAllV #1<br/>发送: 本地→各 rank 的 token<br/>接收: 各 rank→本地 expert 的 token"]
    D["npu_moe_init_routing_v2<br/>按 local expert 重排"]
    E["GMM1 → Activation → GMM2<br/>只处理本地 expert 的 token"]
    F["npu_moe_token_unpermute<br/>挌 expert 还原"]
    G["AllToAllV #2<br/>发送: 计算结果回到原 rank<br/>接收: 本地 token 的结果"]
    H["npu_moe_token_unpermute<br/>加权合并 topk 结果"]
    I["输出: N_local tokens"]

    A --> B --> C --> D --> E --> F --> G --> H --> I

    style C fill:#1a2a14,stroke:#3d5a1a,color:#a5c261
    style G fill:#1a2a14,stroke:#3d5a1a,color:#a5c261
    style B fill:#221a30,stroke:#3a2055,color:#b388ff
    style D fill:#221a30,stroke:#3a2055,color:#b388ff
    style E fill:#221a30,stroke:#3a2055,color:#b388ff
    style F fill:#221a30,stroke:#3a2055,color:#b388ff
    style H fill:#221a30,stroke:#3a2055,color:#b388ff
```

- **通信次数：** 2次 AllToAllV
- **特点：** 精准点对点交换，只传必要 token；有两次 permute/unpermute 开销
- **适用：** token 数超过 MC2 容量(512/rank)时 fallback；LoRA 场景必须用此方案
- **代码：** `token_dispatcher.py: TokenDispatcherWithAll2AllV` / `prepare_finalize.py: PrepareAndFinalizeWithAll2All` / `moe_utils.py: async_all_to_all (all_to_all_single + splits)`

### 3. MC2

`MoECommType.MC2` | EP>1 且 token≤512/rank

```mermaid
graph TD
    A["每个 Rank: 本地 token + topk_ids + mc2_mask"]
    B["Pad 到 DP 对齐长度, TP split 取本 rank 切片"]
    C["npu_moe_distribute_dispatch_v2<br/>routing + 通信 + mask → 一个 kernel<br/>输出: expand_x (已挌expert排好)"]
    D["GMM1 → Activation → GMM2<br/>独立计算阶段"]
    E["npu_moe_distribute_combine_v2<br/>通信 + topk加权合并 → 一个 kernel<br/>输出: 还原后的本地 token"]
    F["AllGather (TP) → Unpad<br/>TP rank 间聚合"]
    G["输出: N_local tokens"]

    A --> B --> C --> D --> E --> F --> G

    style C fill:#0d1f2d,stroke:#155570,color:#4fc3f7
    style E fill:#0d1f2d,stroke:#155570,color:#4fc3f7
    style D fill:#221a30,stroke:#3a2055,color:#b388ff
    style F fill:#1a2a14,stroke:#3d5a1a,color:#a5c261
```

- **通信次数：** 2次 CANN 融合通信算子（dispatch + combine）
- **特点：** routing 与通信在 kernel 内融合，省去 host-side permute；MLP 计算仍独立
- **限制：** 每 rank 最多 512 token（`_MC2_TOKENS_PER_RANK_LIMIT`）
- **代码：** `token_dispatcher.py: TokenDispatcherWithMC2` / `moe_comm_method.py: MC2CommImpl`

### 4. FusedMC2

`MoECommType.FUSED_MC2` | enable_fused_mc2=1, 非 MegaMoe 路径

```mermaid
graph TD
    A["每个 Rank: 本地 token + topk_ids + mc2_mask"]
    B["Pad → TP split (同 MC2 prepare)"]
    C["torch.ops._C_ascend.dispatch_ffn_combine<br/>单 kernel 全融合:<br/>dispatch (MC2通信+路由)<br/>GMM1 (gate+up projection)<br/>activation (swiglu等)<br/>GMM2 (down projection)<br/>combine (MC2通信+topk加权)<br/>全部在一个 C++ op 内完成"]
    D["AllGather (TP) → Unpad"]
    E["输出: N_local tokens"]

    A --> B --> C --> D --> E

    style C fill:#2a1a1a,stroke:#5a2a1a,color:#ff8a65
    style D fill:#1a2a14,stroke:#3d5a1a,color:#a5c261
```

- **通信次数：** 0次独立通信（MC2通信已融合在 kernel 内）
- **特点：** dispatch+计算+combine 全在一个 C++ op 内，中间结果不落 HBM，大幅减少访存
- **限制：** 每 rank 最多 512 token；不支持 LoRA
- **代码：** `moe_comm_method.py: FusedMC2CommImpl.fused_experts()` -> `torch.ops._C_ascend.dispatch_ffn_combine`

### 5. MegaMoe

`use_cann_megamoe()=True` | A5/A3 硬件 + enable_fused_mc2=1

```mermaid
graph TD
    A["每个 Rank: 本地 token + topk_ids + topk_weights"]
    B["Pad → TP split (同 MC2 prepare)"]
    C["self.mega_moe() — CANN MegaMoe 算子:<br/>MC2 dispatch (通信+路由)<br/>Routed GMM1 + activation + GMM2<br/>MC2 combine (通信+加权)<br/>Shared Expert GMM1+act+GMM2<br/>topk 权重缩放 (fold routed_scaling)<br/>量化/反量化 (按需)<br/>输出 = routed + shared 组合结果<br/>一个 CANN 算子完成全部"]
    D["AllGather (TP) → Unpad"]
    E["输出: N_local tokens (已含 shared expert 结果)"]

    A --> B --> C --> D --> E

    style C fill:#2d1a18,stroke:#5a1a1a,color:#ff6b6b
    style D fill:#1a2a14,stroke:#3d5a1a,color:#a5c261
```

- **通信次数：** 0次独立通信（全在 MegaMoe 内）
- **特点：** 终极融合——路由专家+共享专家+通信+量化+加权全在一个算子。上层无需再跑 shared expert forward
- **条件：** 需 CANN_MEGAMOE 硬件支持(A5/A3), EP≤64, 非 LoRA, enable_expert_parallel=True
- **容量：** 每 rank 最多 16384 token（`_MEGA_MOE_TOKENS_PER_RANK_LIMIT`）
- **代码：** `moe_comm_method.py: FusedMC2CommImpl._apply_cann_mega_moe()` / `mega_moe_context.py: symm_buffer 管理`

---

## 选择逻辑（代码中的自动决策）

`select_moe_comm_method()` 函数根据硬件策略、并行配置、token 数量自动选择最优方案。决策优先级从高到低：

| 条件 | 选中方案 | 说明 |
|------|---------|------|
| EP=1 或 world_size=1 | ALLGATHER | 无专家并行时，只能 AllGather |
| LoRA + EP | ALLTOALL | LoRA 无法 patch FusedMC2/mega_moe 的单 C++ op |
| use_cann_megamoe()=True | FUSED_MC2 (MegaMoe路径) | 硬件支持 + enable_fused_mc2=1 + EP并行 + 非LoRA |
| enable_fused_mc2=1 且 EP≤32 | FUSED_MC2 (dispatch_ffn_combine路径) | 非 MegaMoe 硬件时的 fused 路径 |
| token≤512/rank 且 EP>1 | MC2 | 标准 MC2 通信+独立计算 |
| token>512/rank 或 EP<num_experts_per_tok | ALLTOALL / ALLGATHER | 超出 MC2 容量时回退到标准通信原语 |

**三种硬件策略 (MoECommPolicy)：**

- `CAPACITY_AND_EXPERT_DENSITY`：基于容量+专家密度选 MC2/ALLGATHER
- `FUSED_OR_CAPACITY`：优先 FUSED_MC2，否则 MC2，再否则 ALLTOALL
- `CAPACITY_AND_WORLD_SIZE`：基于容量+世界大小选 MC2/ALLTOALL/ALLGATHER

不同硬件 profile 预置不同策略，A5 倾向 MegaMoe，A3 倾向 FusedMC2/MC2。

---

## 总结对比

| 方案 | kernel 数 | 通信次数 | token 限制 | 通算融合 | Shared Expert | 核心优势 |
|------|----------|---------|-----------|---------|--------------|---------|
| AllGather | 3+ | 2 (AG+RS) | 无限制 | 无 | 独立计算 | 通用兼容，无 EP 要求 |
| All2All(V) | 5+ | 2 (A2Av) | 无限制 | 无 | 独立计算 | 变长精准通信，支持 LoRA |
| MC2 | 3 | 2 (融合) | 512/rank | 路由+通信 | 独立计算 | 省 permute 开销，融合通信 |
| FusedMC2 | 1 | 0 (内嵌) | 512/rank | 通算全融合 | 独立计算 | 单 kernel，中间结果不落 HBM |
| MegaMoe | 1 | 0 (内嵌) | 16384/rank | 极致融合 | **融合在内** | 含 shared expert，容量大32x |
