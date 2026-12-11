# NSA-NQS：基于 NSA 稀疏注意力的 Neural Quantum States

> 新增：按照 `NSA_NQS_SAMPLER_AWARE_PSEUDOCODE_CN.md` 实现的采样感知
> 四态复波函数版本位于 `sampler_aware/`，入口为
> `run_sampler_aware.py`。算力平台使用方法见 `PLATFORM_RUN_CN.md`。

采样感知实现现在还提供：严格逐链 ESS/R-hat、物理门控阶段切换、持久链
自适应 rejuvenation、固定目标收敛式恢复与有界并行回火后备、阶段独立且按参数
漂移触发的 VMC 稳定控制、2×2 同约定精确对角化、schema-v9 精确断点续训、
冻结参数多链正式验收、多训练 seed 汇总，以及 oracle 等价的
connected-move 紧凑 LRU 缓存、候选构型去重、批量局域能、残差 K 自适应和
严格校正的混合提案。v7.3.1 保留 v7.1.1 对已判定病态的 determinant fallback 使用
complex128 batched `slogdet`，并以独立 complex128 oracle 分别约束振幅和
相位误差的修复；新增的并行回火只运输构型，热副本绝不进入 VMC 梯度，非对称
提议的 Hastings 校正也不会被错误乘以温度。健康 low-rank 路径仍保持
complex64。相较 v7.2，本版把终态采样资格改为固定波函数的收敛式长链恢复，
给收敛尾部连续通过次数留出严格有界的 grace；Stage 3 的最低步数从实际切换
时刻起计算，并写出两个可恢复的阶段边界 checkpoint。失败 checkpoint 可以做
显式 `diagnostic_only` 的 full-NSA/NSA-residual-ablated 成对评估，但这种报告
无论能量如何都不能获得生产资格。

v7.3.1 进一步加入 checkpoint 字节绑定的 full/ablated 成对证据证书。在线
Stage-2 训练窗口继续作为安全和无回退检查，但不再被误当成冻结目标下 NSA
贡献的唯一统计检验。恢复入口只在外部证据达到预注册 3σ、方差点估计不回退、
采样健康、且在线 gate 唯一阻塞项为 `improvement_ok` 时进入 Stage 3。冻结
资格中的虚部能量检查也改为逐 seed 与 pooled trace 的误差感知零相容性检验。
正式恢复必须同时提供证书及其 full/ablated 两份原始报告；训练器会现场重建并
逐字段比对证书，不信任一份可编辑 JSON 中预先写好的通过布尔值。
成对裁决同时检查逐 seed 与 pooled ESS/R-hat、样本/链形状、接受率、方差点
估计和带精度上限的虚部能量完整性。
正式证据的 checkpoint/JSON 内容与 SHA-256 来自同一稳定字节快照；3σ、3 个
无 RNG 别名的 evaluation seeds、每链 256 draws、ESS/R-hat 与接受率门槛均为
release 硬约束，不能由 CLI 调松。每次正式 resume 还必须重新验证当前 runtime
的 preflight，且 Stage-3 requeue 不会回退到原 Stage-2 candidate。
明日演示入口见外层 `demo/README_DEMO_CN.md`。

正式运行前先执行：

```bash
python preflight_sampler_aware.py --device cpu --output .runtime/preflight.json
python benchmark_sampler_aware_2x2.py --U 4
python benchmark_sampler_aware_performance.py
```

然后把 `--preflight-report .runtime/preflight.json` 传给正式训练。报告绑定当前
源码哈希；修改任何源码后必须重跑。输出目录必须是新的空目录。训练完成只能在
`run_summary.json` 中得到 `optimization_qualified=true`；随后必须运行独立冻结
长链评估，只有其 `qualification.production_qualified=true` 才是正式物理结果。
旧版入口保留用于历史实验，但默认拒绝执行；不要把旧版 clamp、简化
R-hat 或旧 Hamiltonian 约定混入新结果。

## 概述

本项目将 **Native Sparse Attention (NSA)** 稀疏注意力机制应用于 **Neural Quantum States (NQS)**，通过 Variational Monte Carlo (VMC) 方法求解 **二维 Fermi-Hubbard 模型**的基态能量。

Hubbard 模型是凝聚态物理中描述强关联电子系统的基本模型，哈密顿量为：

```
H = -t Σ_⟨i,j⟩,σ (c†_iσ c_jσ + h.c.) + U Σ_i n_i↑ n_i↓
```

其中 `t` 是跳跃能量，`U` 是 onsite Coulomb 相互作用。

**关键创新**：用 NSA（三路并行稀疏注意力：滑动窗口 + 压缩块 + 选择块 + 可学习门控）替代全稠密注意力，在保持表达能力的同时利用物理局域性。

**技术栈**：Python 3.10, PyTorch, NumPy, SciPy

---

## 项目结构

```
nsanqs/
├── README.md                   ← 本文件
│
├── __init__.py                 # 包入口，统一导出所有公共 API
│
├── config.py                   # 配置层：超参数管理
│   ├── Config                  #   主配置 dataclass（格点尺寸/U/t/模型/训练参数）
│   └── NSAConfig               #   NSA 专用配置（窗口大小/压缩块/选择块参数）
│
├── hamiltonian.py              # 物理层：Hubbard 模型
│   ├── build_hubbard_lattice()  #   构建二维周期性格点拓扑（邻居列表）
│   ├── build_hubbard_hamiltonian_sparse()  # 构建稀疏矩阵（精确对角化用）
│   ├── exact_diagonalization() #   Lanczos 求基态能量（小系统精确参考）
│   └── HubbardHamiltonian      #   Hubbard 哈密顿量类
│       ├── _hop_clusters       #   [v2新增] 轨道级跳跃对列表，供 MetropolisExchange 使用
│       ├── get_coupled_configs()  # 给定组态返回耦合组态和矩阵元
│       └── compute_eloc / compute_eloc_batch()  # 局部能量计算
│
├── nqs_model.py                # 模型层 A：含 NSA 自定义注意力模块
│   ├── SlidingWindowAttention  #   滑动窗口注意力 (SWA)
│   ├── CompressedAttention     #   压缩块注意力 (CSA)
│   ├── SelectedAttention       #   选择块注意力 (HCA)：gate_scores 动态选重要块
│   ├── NSparseAttention        #   NSA 三路融合：softmax(gate) * (SWA + CSA + HCA)
│   ├── DenseAttention          #   标准全稠密注意力（对照组）
│   ├── TransformerBlock        #   Pre-LN + Attention + FFN (GELU)
│   ├── NQSNet                  #   核心 NQS 网络
│   │                           #   token_embed → pos_embed → Transformer layers → log_amp_head
│   │                           #   输出：log|ψ(x)| = tanh(head(x)) · max_log_amp
│   └── HubbardNQS              #   Hubbard 专用封装：Marshall 符号规则 + NQSNet
│
├── model.py                    # 模型层 B：QiankunNet / DirectNet 双网络
│   ├── CausalSelfAttention     #   因果注意力（自回归）
│   ├── BidirectionalSelfAttention  # 双向注意力
│   ├── CausalTransformerBlock  #   因果 Transformer 块
│   ├── BidirectionalTransformerBlock  # 双向 Transformer 块
│   ├── QiankunNet              #   自回归波函数：逐轨道输出条件概率
│   │                           #   含 marshall_sign() + log_amp() [v2新增] + psi()
│   └── DirectNet               #   双向波函数：直接输出 log|ψ|
│                               #   含 marshall_sign() + log_amp() [v2新增] + psi()
│
├── sampler.py                  # 采样层：两种采样策略
│   ├── autoregressive_sample() #   自回归逐轨道采样（配合 QiankunNet）
│   ├── metropolis_sample()     #   基本 Metropolis-Hastings 采样
│   └── validate_samples()      #   检查电子数守恒和样本唯一性
│
├── vmc_train.py                # 训练层：统一 MCMC + 诊断 [v2 重写]
│   ├── RobustMCMC              #   统一 Metropolis 采样器 [v2 统一]
│   │   ├── _use_exchange       #   是否启用物理感知提议（MetropolisExchange）
│   │   ├── _step()             #   含 exchange/random 两种提议模式
│   │   ├── sample()            #   采样主循环（接受率监控 + 自动重置）
│   │   ├── thermalize()        #   热化
│   │   └── reset_chains()      #   重置 Markov 链
│   ├── compute_eloc()          #   局部能量计算（批量版，含数值 clamp）
│   ├── fermion_sign_batch()    #   批量费米子符号计算
│   ├── compute_rhat()          #   [v2新增] Gelman-Rubin R_hat 诊断
│   └── compute_ess()           #   [v2新增] 有效样本量 (ESS) 诊断
│
├── train.py                    # 训练层：精确训练 + VMC 训练循环
│   ├── generate_all_configs()  #   枚举所有 C(N, n_e) 组态（小系统）
│   ├── compute_eloc()          #   局部能量计算
│   ├── vmc_loss()              #   REINFORCE 梯度损失
│   ├── compute_energy_exact()  #   对所有组态求精确期望值
│   ├── train_exact()           #   精确训练（小系统，遍历所有组态）
│   └── train_vmc()             #   VMC 训练（大系统，MCMC 采样）
│
├── verify.py                   # 验证层：与精确对角化对比
│   └── verify_model()          #   对 ≤10000 维的希尔伯特空间做精确验证
│
├── experiment_4x4.py           # 实验脚本 A：4×4 Hubbard Dense vs NSA [v2 全改进集成]
│   └── run_4x4_experiment()    #   含 MetropolisExchange + Stats + 动态调整 + U渐进 + amp_reg衰减
│
├── run_4x4.py                  # 实验脚本 B：4×4 使用 DirectNet [v2 重写]
│   ├── train_4x4()             #   训练循环（全部 5 项改进集成）
│   └── run_experiment()        #   实验入口（Dense vs NSA 对比）
│
├── run_experiments.py          # 实验脚本 C：2×2 精确对比
│   └── run_comparison()        #   Dense vs NSA 多配置对比 + 精确验证
│
├── CODE_WIKI.md                # 旧版 Code Wiki 文档（首次生成）
│
├── (QiankunNet 论文请通过原始出版渠道获取)
│
└── .trae/specs/                # 架构分析规格文档
    ├── nqs-architecture-analysis/  # NSA-NQS vs NetKet 架构对比分析
    └── qiankunnet-deep-analysis/   # QiankunNet 架构深度分析
```

---

## 文件详细说明

### `config.py` — 配置层

| 类 | 关键字段 | 说明 |
|---|---------|------|
| `Config` | `nx, ny, U, t` | 格点尺寸和物理参数 |
| | `d_model, n_head, n_layer, d_ffn` | Transformer 架构参数 |
| | `use_nsa, nsa` | NSA 开关和配置 |
| | `batch_size, learning_rate, n_steps` | 训练超参数 |
| `NSAConfig` | `sliding_window_size` | SWA 窗口大小 (默认 4) |
| | `compress_block_size` | CSA 压缩块大小 (默认 8) |
| | `selection_block_size` | HCA 选择块大小 (默认 8) |
| | `num_selected_blocks` | HCA 选中的块数 (默认 2) |

### `hamiltonian.py` — 物理层

**4×4 Hubbard 格点拓扑**：周期边界，每个格点 4 个邻居（右/左/上/下），2 个自旋轨道 → 32 个轨道。

**`_hop_clusters`**（v2 新增）：轨道级跳跃对列表。对每个邻居格点对 `(s1, s2)` 和每个自旋 `σ ∈ {0,1}`，生成轨道对 `(2*s1+σ, 2*s2+σ)`。4×4 产生 64 个轨道对。这是 MetropolisExchange 提议的核心数据结构。

**`exact_diagonalization()`** 适用尺度：

| 尺寸 | n_orbitals | 半填充维数 | 可行性 |
|------|-----------|----------|--------|
| 2×2 | 8 | C(8,4)=70 | ✅ 秒级 |
| 2×3 | 12 | C(12,6)=924 | ✅ 秒级 |
| 2×4 | 16 | C(16,8)=12,870 | ✅ 分钟级 |
| 3×3 | 18 | C(18,9)=48,620 | ✅ 分钟级 |
| 3×4 | 24 | C(24,12)≈2.7M | ⚠️ 边界 |
| 4×4 | 32 | C(32,16)≈6亿 | ❌ 不可行 |

4×4 Hubbard(U/t=4, half-filling) 文献参考能量 ≈ **-13.76** (E₀/N ≈ -0.86)。

### `nqs_model.py` — NSA 注意力 + NQS 网络

**NSA 三路稀疏注意力**（[NSparseAttention:145-156](file:///d:/Desktop/nsanqs/nqs_model.py#L145-L156)）：

```
output = g[0]*SWA(x) + g[1]*CSA(x) + g[2]*HCA(x)
g = softmax(gate)  # 可学习门控，数值天然稳定
```

| 子模块 | 机制 | 复杂度 |
|--------|------|--------|
| SWA | 每个 token 看 ±window/2 邻居 | O(N·W) |
| CSA | 块内 mean → MLP 压缩 → 全局 attend | O(N·B) |
| HCA | learnable gate_score → top-k 块选择 | O(N·k) |

**NQSNet 前向传播**：`token_embed(x) → +pos_embed → Transformer layers → log_amp_head → tanh clamp → sum → log|ψ|`

**HubbardNQS** 封装了 Marshall 符号规则：子格 A 的电子产生 -1 符号（费米子反对称性）。`marshall_sign(x) = cos(π · n_A)`。

### `model.py` — QiankunNet / DirectNet

**QiankunNet**（自回归）：用 CausalSelfAttention 逐轨道输出条件概率 p(x_i|x_{<i})，适合自回归采样。

**DirectNet**（双向）：用 BidirectionalSelfAttention 直接输出 log|ψ(x)|，适合 Metropolis 采样。

两者都实现了统一的接口：`log_amp(x)`, `marshall_sign(x)`, `psi(x)`。

### `sampler.py` — 采样层

**`autoregressive_sample()`**：逐轨道采样。每步根据已生成的 x_{<i} 计算 p(x_i|x_{<i})，用电子数守恒 mask 确保正确性。产生独立样本，无接受率问题。但需要自回归模型（QiankunNet）。

**`metropolis_sample()`**：基本 MCMC。随机选占据/空轨道交换。简单但训练后期接受率极低。

### `vmc_train.py` — 统一 MCMC + 诊断（v2 重写）

这是 v2 改进的核心文件。原来的 3 个 MCMC 采样器（RobustMCMC、PersistentMCMC、sampler._mh_step）统一为一个。

**`RobustMCMC`**：
- **Exchange 模式**（默认）：从 `_hop_clusters` 随机选轨道对 → 只交换 σ[i]≠σ[j] 的对。提议空间缩减到 64 种（全物理有意义），接受率预期 30-50%。
- **Random 模式**（回退）：经典的随机 occ/emp 交换。当没有 hamiltonian 时自动启用。

**`compute_eloc()`**：高效版本的局部能量计算。分块处理耦合组态，含数值 clamp 防溢出。

**`compute_rhat()`**：Gelman-Rubin 统计量。R_hat≈1 表示链已混合，>1.2 表示混合不足。

**`compute_ess()`**：有效样本量。估计 256 个名义样本中实际独立样本的数量。

### `train.py` — 训练循环

**`train_exact()`**：对小系统（2×2）遍历所有组态，精确计算能量期望值。用于验证模型表达能力。

**`train_vmc()`**：标准 VMC 训练。每步：采样 → 计算 eloc → REINFORCE 损失 → backward。

**`vmc_loss()`**：`loss = 2.0 * ⟨(e_loc - baseline) · log_amp⟩ + reg`。等价于梯度 `∇_θ⟨H⟩`。

### `verify.py` — 精确验证

对希尔伯特空间 ≤10000 的系统，用 Lanczos 求精确基态能量，与模型能量比较。

### `experiment_4x4.py` — 4×4 实验（v2 全改进）

运行 `HubbardNQS` 在 4×4 Hubbard 上的 Dense vs NSA 对比实验，集成了全部 5 项改进：

| 改进 | 位置 | 效果 |
|------|------|------|
| MetropolisExchange | sampler 创建时传 hamiltonian | 接受率 5%→30-50% |
| Stats 诊断 | 每 200 步输出 R_hat + ESS | 监控链混合质量 |
| 动态样本调整 | accept_rate 驱动 n_between, eloc std 驱动 n_samples | 自动补偿低接受率 |
| U 渐进训练 | U_schedule=[0, 1, 2, 4] | |ψ|² 平缓集中 |
| amp_reg 衰减 | 1e-4 → 1e-6 线性衰减 | 推迟 |ψ|² 过早集中 |

### `run_4x4.py` — 4×4 实验（DirectNet 版）

与 experiment_4x4.py 功能相同，但使用 `DirectNet`（model.py 中的双向 Transformer）而非 `HubbardNQS`。同样集成了所有 5 项改进。

### `run_experiments.py` — 2×2 精确对比

在 2×2 Hubbard 上用 `train_exact()` 做 Dense vs NSA 对比，然后用 `verify_model()` 与 Lanczos 精确结果比较。

---

## 算法原理

### Neural Quantum States (NQS)

用神经网络参数化量子多体波函数：

```
ψ_θ(x) = sign(x) · exp(log_amp_θ(x))
```

其中 `log_amp_θ` 由 Transformer 网络输出，`sign(x)` 由 Marshall 符号规则确定。

### Variational Monte Carlo (VMC)

1. 从 |ψ_θ|² 分布采样组态 {x_1, ..., x_N}（MCMC）
2. 计算局部能量 `e_loc(x) = Σ_x' ⟨x|H|x'⟩ ψ(x')/ψ(x)`
3. 梯度 `∇_θ E = 2⟨(e_loc - ⟨e_loc⟩) ∇_θ log ψ⟩`
4. 用 Adam 优化器更新参数

### Metropolis-Hastings MCMC

- 提议 x → x'（电子从占据轨道跳到空轨道）
- 接受率 = min(1, |ψ(x')|²/|ψ(x)|²)
- 从 |ψ|² 分布采样

### 为什么训练越久接受率越低（v2 解决的问题）

训练后期 |ψ|² 集中在少数低能组态上，随机提议几乎必然跳到高能组态 → 接受率 → 0。这不是 NSA 特有的问题，而是所有 NQS+VMC 的通用挑战。

**v2 解决方案**：
- **MetropolisExchange**：只提议邻居跳跃（恰好是哈密顿量连接的组态），接受率大幅提升
- **U 渐进训练**：从 U=0（|ψ|² 较均匀）逐步增大到 U=4
- **amp_reg 衰减**：训练初期强正则化防止 |ψ|² 过早集中

---

## 运行方式

### 环境要求

```bash
pip install torch numpy scipy
```

### 运行实验

```bash
# 2×2 精确对比（Dense vs NSA，含精确验证）
python run_experiments.py

# 4×4 HubbardNQS 实验（Dense vs NSA，全部改进）
# 默认 1200 步/模型，使用更细的 U schedule: 0,0.5,1,1.5,2,3,4
python experiment_4x4.py

# 快速流程检查，只跑 Dense、280 步
python experiment_4x4.py --quick --dense-only

# 中等长度 Dense 调试
python experiment_4x4.py --steps 800 --dense-only

# 更长训练
python experiment_4x4.py --steps 2000

# 自定义学习率和 U schedule
python experiment_4x4.py --steps 1200 --lr 2e-5 --u-schedule 0,0.5,1,1.5,2,3,4

# 更保守的 VMC 保护阈值（避免异常局部能量被保存为 best）
python experiment_4x4.py --steps 1200 --min-accept-update 0.03 --energy-floor-per-site -1.05 --max-eloc-std 80

# 调整大 U 阶段采样混合：提高 spin exchange 可改善低接受率
python experiment_4x4.py --steps 1200 --spin-exchange-prob 0.6

# 4×4 DirectNet 实验（Dense vs NSA，全部改进）
python run_4x4.py
```

### 关键超参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `nx, ny` | 4, 4 | 格点尺寸 |
| `U, t` | 4.0, 1.0 | Hubbard 参数 |
| `d_model` | 64 | Transformer 隐藏维度 |
| `n_head` | 4 | 注意力头数 |
| `n_layer` | 2 | Transformer 层数 |
| `d_ffn` | 128 | FFN 隐藏维度 |
| `lr` | 5e-5 | 学习率 |
| `n_steps` | 2000 | 训练步数 |
| `batch_size / n_samples` | 256 | 每步采样数 |
| `max_log_amp` | 5.0 | log_amp 的 tanh 钳位上限 |
| `U_schedule` | [0, 1, 2, 4] | U 渐进训练序列 |
| `amp_reg_init` | 1e-4 | 初始振幅正则化系数 |
| `amp_reg_final` | 1e-6 | 最终振幅正则化系数 |

### 切换 NSA / Dense

```python
# NSA 模式
model = HubbardNQS(nx, ny, use_nsa=True, nsa_config={
    'window_size': 4, 'compress_block_size': 8,
    'selection_block_size': 8, 'num_selected_blocks': 2
})

# Dense 模式（对照组）
model = HubbardNQS(nx, ny, use_nsa=False)
```

### 切换 MetropolisExchange / 随机提议

```python
# MetropolisExchange 模式（传 hamiltonian）
sampler = RobustMCMC(64, n_orbitals, n_electrons, hamiltonian=ham)

# 随机提议模式（不传 hamiltonian）
sampler = RobustMCMC(64, n_orbitals, n_electrons)
```

---

## v2 改进总结（2026-05）

| 改进 | 文件 | 代码位置 | 类型 | 对 NSA 的影响 |
|------|------|---------|------|-------------|
| MetropolisExchange | hamiltonian.py, vmc_train.py | `_hop_clusters` + `_step()` | 采样层 | 无（采样器与模型解耦） |
| Stats 诊断 | vmc_train.py | `compute_rhat()`, `compute_ess()` | 诊断层 | 无 |
| 动态样本调整 | experiment_4x4.py, run_4x4.py | L165-174 | 训练层 | 无 |
| U 渐进训练 | experiment_4x4.py, run_4x4.py | `U_schedule` 参数 | 训练层 | 无 |
| amp_reg 衰减 | experiment_4x4.py, run_4x4.py | L135-137 | 训练层 | 无 |

**所有改进都不触碰模型架构**：NSA/Dense 注意力、NQSNet、HubbardNQS、DirectNet 完全不变。

---

## 相关文档

| 文档 | 路径 | 内容 |
|------|------|------|
| Code Wiki | [CODE_WIKI.md](file:///d:/Desktop/nsanqs/CODE_WIKI.md) | 旧版详细 Code Wiki |
| 架构对比 Spec | `.trae/specs/nqs-architecture-analysis/spec.md` | NSA-NQS vs NetKet 五层架构对比 |
| QiankunNet 分析 Spec | `.trae/specs/qiankunnet-deep-analysis/spec.md` | QiankunNet 论文架构深度分析 |
| QiankunNet 论文 | 请通过原始出版渠道获取 | 参考文献 PDF 不随本仓库分发 |

---

## 注意事项

1. **依赖环境**：建议使用 Python 3.10/3.11，并安装 `requirements.txt` 中的 PyTorch、NumPy、SciPy。
2. **快速检查**：运行 `python smoke_check.py` 可以做 2x2 Dense/NSA 前向和局部能量 smoke check。
3. **结果输出**：4x4 脚本结果默认保存到本目录下的 `results_4x4/`。
3. **4×4 精确对角化不可行**：6 亿维的希尔伯特空间无法精确对角化，需使用文献参考值验证。
4. **NSA 不是接受率降低的原因**：训练后期接受率降低是 VMC 的通用现象，与注意力机制无关。MetropolisExchange 从采样端解决，U 渐进 + amp_reg 衰减从训练端解决。
