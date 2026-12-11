# NSA-NQS 项目 Code Wiki

## 1. 项目概述

**项目名称**: NSA-NQS (Native Sparse Attention — Neural Quantum States)

**核心目标**: 将 **Native Sparse Attention (NSA)** 稀疏注意力机制应用于 **Neural Quantum States (NQS)**，用于求解 **Hubbard 模型**的基态能量。Hubbard 模型是凝聚态物理中描述强关联电子系统的基本模型。

**关键技术栈**: Python 3.10, PyTorch, NumPy, SciPy (sparse linear algebra)

---

## 2. 项目整体架构

```
nsanqs/                         # 主包
├── __init__.py                 # 包入口，导出公共 API
├── config.py                   # 配置类（超参数管理）
├── hamiltonian.py              # 物理层：Hubbard 哈密顿量构建、精确对角化
├── model.py                    # 神经网络层：两类 Transformer 变体
│                               #   - QiankunNet (因果注意力, 自回归)
│                               #   - DirectNet (双向注意力, 直接输出)
├── nqs_model.py                # 备选网络层：含 NSA 自定义注意力模块
│                               #   - SlidingWindow / Compressed / Selected Attention
│                               #   - NSparseAttention, DenseAttention
│                               #   - NQSNet / HubbardNQS
├── sampler.py                  # 采样层：自回归采样、Metropolis 采样
├── vmc_train.py                # 训练层：RobustMCMC 采样器、局部能量计算
├── train.py                    # 训练层：精确训练 与 VMC 训练循环
├── verify.py                   # 验证层：与精确对角化比较
├── experiment_4x4.py           # 实验脚本：4×4 格点 Dense vs NSA 对比
├── run_4x4.py                  # 实验脚本：4×4 格点 (含 PersistentMCMC)
└── run_experiments.py          # 综合实验：2×2 格点精确对比
```

### 2.1 架构分层图

```
┌─────────────────────────────────────────────────────────┐
│                    实验层 (Experiments)                    │
│   experiment_4x4.py   run_4x4.py   run_experiments.py     │
├─────────────────────────────────────────────────────────┤
│                    训练层 (Training)                       │
│   train.py           vmc_train.py                         │
│   ├── train_exact()  ├── RobustMCMC                       │
│   ├── train_vmc()    ├── compute_eloc()                   │
│   └── vmc_loss()     └── fermion_sign()                   │
├─────────────────────────────────────────────────────────┤
│                    模型层 (Models)                         │
│   model.py                    nqs_model.py                │
│   ├── QiankunNet (自回归)       ├── NSparseAttention       │
│   ├── DirectNet (双向)          ├── SlidingWindowAttention │
│   ├── CausalTransformer        ├── CompressedAttention    │
│   ├── BidirectionalTransformer ├── SelectedAttention      │
│   └── Causal/Bidir Attention   ├── NQSNet                 │
│                                  └── HubbardNQS            │
├─────────────────────────────────────────────────────────┤
│                    采样层 (Sampling)                       │
│   sampler.py                                             │
│   ├── autoregressive_sample()  自回归采样                 │
│   ├── metropolis_sample()      Metropolis-Hastings 采样   │
│   └── validate_samples()       样本验证                    │
├─────────────────────────────────────────────────────────┤
│                    物理层 (Hamiltonian)                    │
│   hamiltonian.py                                         │
│   ├── HubbardHamiltonian       Hubbard 哈密顿量类          │
│   ├── build_hubbard_lattice()  构建二维格点拓扑            │
│   ├── build_hubbard_hamiltonian_sparse()  稀疏矩阵构建     │
│   └── exact_diagonalization()  精确对角化求基态             │
├─────────────────────────────────────────────────────────┤
│                    配置层 (Config)                         │
│   config.py: Config, NSAConfig (dataclass)                │
├─────────────────────────────────────────────────────────┤
│                    验证层 (Verification)                   │
│   verify.py: verify_model()   与精确对角化结果对比         │
└─────────────────────────────────────────────────────────┘
```

---

## 3. 核心算法详解

### 3.1 物理背景：Hubbard 模型

Hubbard 模型描述电子在晶格上的跳跃和相互作用：

$$H = -t \sum_{\langle i,j \rangle,\sigma} (c_{i\sigma}^{\dagger}c_{j\sigma} + h.c.) + U \sum_i n_{i\uparrow}n_{i\downarrow}$$

- **t**: 电子在相邻格点之间的跳跃振幅
- **U**: 同一格点上两个自旋相反电子间的库仑排斥能
- **格点**: 二维 nx × ny 方格子，每个格点有 ↑ 和 ↓ 两个轨道
- **电子数守恒**: 系统具有固定的电子数，half-filling 时电子数 = 格点数

在占有数表象下，每个轨道的状态是 0（空）或 1（占据），一个 n×n 格点有 2n² 个轨道，希尔伯特空间维度 = 2^(2n²)。

### 3.2 Neural Quantum States (NQS) 核心思想

**NQS 用一个神经网络来表示量子多体波函数**：

$$\psi_{\theta}(x) = \langle x | \psi_{\theta} \rangle$$

其中 $x$ 是一个基底配置（如电子占据数比特串），$\psi_{\theta}(x)$ 是神经网络输出的波函数值。

变分原理断言：任何试探波函数的能量期望值都大于等于真实基态能量：

$$E[\psi_{\theta}] = \frac{\langle \psi_{\theta} | H | \psi_{\theta} \rangle}{\langle \psi_{\theta} | \psi_{\theta} \rangle} \geq E_0$$

因此可以通过梯度下降最小化 $E[\psi_{\theta}]$ 来逼近基态。

### 3.3 训练策略

本项目支持两种训练模式：

#### 3.3.1 精确训练 (train_exact / compute_energy_exact)

适用于小系统（如 2×2），枚举希尔伯特空间中所有合法的电子组态：

```
train.py::generate_all_configs(n_orbitals, n_electrons)
    ↓ 生成所有 C(n_orbitals, n_electrons) 个组态
train.py::compute_energy_exact(model, hamiltonian, all_configs)
    ↓ 遍历每个组态 x，计算 ⟨x|H|ψ⟩ 和 ⟨ψ|ψ⟩
    ↓ 通过自动求导反向传播，直接最小化变分能量
```

#### 3.3.2 变分蒙特卡罗训练 (VMC)

适用于较大系统（如 4×4），通过随机采样近似计算期望值：

```
VMC 训练循环 (train_vmc 或 experiment_4x4.py):
  for step in range(n_steps):
    1. 采样: autoregressive_sample() / PersistentMCMC.sample()
       从 |ψ(x)|² 分布中采样配置 {x₁, ..., xₙ}
    2. 计算局部能量: compute_eloc() / compute_eloc_fast()
       e_loc(x) = Σ_{x'} ⟨x|H|x'⟩ · ψ(x') / ψ(x)
    3. 计算损失 (VMC loss):
       loss = 2 * Re[(e_loc - baseline) · log ψ(x)]
    4. 反向传播 + 参数更新 (Adam)
```

### 3.4 核心创新：Native Sparse Attention (NSA)

NSA 是本项目的核心创新，用于替代 Transformer 中的全注意力 (Dense Attention)，以降低计算复杂度。NSA 由三个并行的注意力分支组成（见 [nqs_model.py](file:///d:/Desktop/nsanqs/nqs_model.py)）：

```
NSparseAttention (nqs_model.py:145-156)
  │
  ├── SlidingWindowAttention (SWA)    — 局部窗口注意力
  │     每个位置只关注其窗口内的邻居
  │     复杂度: O(N × W)，W = 窗口大小
  │
  ├── CompressedAttention (CSA)       — 压缩块注意力
  │     将序列分成块，每块取平均 → 压缩表示
  │     Query 与压缩的 KV 交互，捕获全局粗粒度信息
  │     复杂度: O(N × N/B)，B = 块大小
  │
  └── SelectedAttention (HCA)         — 选择块注意力
      通过可学习的 gate 给每个块打分
      只选择 Top-K 个最重要的块参与注意力计算
      复杂度: O(N × K × B)，K = 选中块数

  最终输出 = g₁*SWA + g₂*CSA + g₃*HCA  （可学习的软门控融合）
```

### 3.5 两种网络架构

#### QiankunNet (自回归波函数)

- 使用 **Causal Attention**（因果掩码），每个位置只能看到之前的轨道
- 输出每个轨道上的概率分布 p(occupied|previous_orbitals)
- 通过条件概率链式法则得到波函数: ψ(x) = ∏ᵢ p(xᵢ | x_{<i})
- 天然支持自回归采样 (autoregressive_sample)
- 输出包含复数相位: ψ(x) = |ψ| · e^{iθ}（通过 phase_mlp 学习相位 + Marshall 符号规则）

#### DirectNet (直接波函数)

- 使用 **Bidirectional Attention**（双向注意力），所有位置互相关注
- 直接输出 log-振幅: log|ψ(x)|
- 输出为实数波函数（通过 Marshall 符号规则保证费米子反对称性）
- 不能自回归采样，需要 MCMC 采样 → 适用于精确训练

### 3.6 采样方法

| 方法 | 文件 | 适用网络 | 特点 |
|------|------|----------|------|
| `autoregressive_sample` | [sampler.py:6-32](file:///d:/Desktop/nsanqs/sampler.py#L6-L32) | QiankunNet | 逐轨道依概率采样，保证每个样本满足电子数约束 |
| `metropolis_sample` | [sampler.py:36-56](file:///d:/Desktop/nsanqs/sampler.py#L36-L56) | DirectNet/HubbardNQS | Metropolis-Hastings 算法，接受率 = |ψ(x')/ψ(x)|² |
| `RobustMCMC` | [vmc_train.py:4-101](file:///d:/Desktop/nsanqs/vmc_train.py#L4-L101) | HubbardNQS | 支持多翻转步 + 低接受率自动重置 |
| `PersistentMCMC` | [run_4x4.py:19-93](file:///d:/Desktop/nsanqs/run_4x4.py#L19-L93) | DirectNet | 持久化 Markov 链，跨训练步保持状态 |

---

## 4. 关键类与函数详解

### 4.1 配置层

#### `Config` [config.py:12-45](file:///d:/Desktop/nsanqs/config.py#L12-L45)

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `nx`, `ny` | int | 4 | 格点大小 |
| `U` | float | 4.0 | 同格点相互作用强度 |
| `t` | float | 1.0 | 跳跃振幅 |
| `n_electrons` | int | -1 | 电子数 (-1 = half-filling) |
| `d_model` | int | 128 | Transformer 隐藏维度 |
| `n_head` | int | 4 | 注意力头数 |
| `n_layer` | int | 4 | Transformer 层数 |
| `d_ffn` | int | 512 | FFN 中间维度 |
| `use_nsa` | bool | False | 是否启用 NSA 稀疏注意力 |
| `nsa` | NSAConfig | default | NSA 具体参数 |
| `batch_size` | int | 512 | 训练批次大小 |
| `learning_rate` | float | 1e-3 | 学习率 |
| `n_steps` | int | 5000 | 训练步数 |
| `grad_clip` | float | 1.0 | 梯度裁剪阈值 |

`__post_init__` 自动计算 `n_sites`, `n_orbitals`, `n_electrons`, `n_up`, `n_down`。

#### `NSAConfig` [config.py:4-10](file:///d:/Desktop/nsanqs/config.py#L4-L10)

| 字段 | 默认值 | 说明 |
|------|--------|------|
| `sliding_window_size` | 2 | SWA 窗口大小 |
| `compress_block_size` | 4 | CSA 压缩块大小 |
| `selection_block_size` | 4 | HCA 选择块大小 |
| `num_selected_blocks` | 2 | HCA 选中块数量 |

### 4.2 物理层 (hamiltonian.py)

#### `HubbardHamiltonian` [hamiltonian.py:77-185](file:///d:/Desktop/nsanqs/hamiltonian.py#L77-L185)

Hubbard 哈密顿量的高效表示类。不构建完整的 2^N 矩阵，而是维护格点的邻居关系和耦合配置列表。

**关键方法**:

- **`get_coupled_configs(x)`** [L93-L122](file:///d:/Desktop/nsanqs/hamiltonian.py#L93-L122)：给定一个电子组态 x，返回所有通过 H 作用的耦合组态 x' 及矩阵元 ⟨x'|H|x⟩。这是训练中计算局部能量的核心。

  工作原理：
  1. 遍历所有格点计算 in-site 能 (U 项)：同一格点同时被 ↑ 和 ↓ 占据时贡献 U
  2. 遍历所有邻居对计算跳跃能 (t 项)：电子从占据轨道跳到空轨道

- **`compute_eloc(x, model)`** [L124-L148](file:///d:/Desktop/nsanqs/hamiltonian.py#L124-L148)：计算单个配置的局部能量 e_loc(x) = Σ_{x'} ⟨x|H|x'⟩ · ψ(x')/ψ(x)

#### 辅助函数

- **`build_hubbard_lattice(nx, ny)`** [L7-L19](file:///d:/Desktop/nsanqs/hamiltonian.py#L7-L19)：构建二维周期性边界方格子，返回每个格点的邻居列表
- **`build_hubbard_hamiltonian_sparse(nx, ny, U, t)`** [L26-L58](file:///d:/Desktop/nsanqs/hamiltonian.py#L26-L58)：构建稀疏哈密顿量矩阵（精确对角化用，仅适用于小系统）
- **`exact_diagonalization(nx, ny, U, t)`** [L71-L74](file:///d:/Desktop/nsanqs/hamiltonian.py#L71-L74)：Lanczos 方法精确对角化求基态能量
- **`_fermion_sign(config, orb_from, orb_to)`** [L61-L68](file:///d:/Desktop/nsanqs/hamiltonian.py#L61-L68)：计算费米子反对称性带来的 (-1)^P 符号

### 4.3 模型层

#### model.py — 第一套网络实现

**`QiankunNet`** [model.py:154-246](file:///d:/Desktop/nsanqs/model.py#L154-L246)
- 自回归波函数网络
- 使用因果 Transformer（CausalSelfAttention）
- 输出：每个轨道的概率分布 + 复数相位
- 包含 Marshall 符号规则以强制费米子反对称性

**`DirectNet`** [model.py:249-321](file:///d:/Desktop/nsanqs/model.py#L249-L321)
- 直接输出 log-振幅的波函数网络
- 使用双向 Transformer（BidirectionalSelfAttention）
- 适用于精确训练（枚举所有组态）

**Transformer 模块**:
- `CausalSelfAttention` [model.py:25-53](file:///d:/Desktop/nsanqs/model.py#L25-L53)：标准因果多头注意力
- `BidirectionalSelfAttention` [model.py:56-78](file:///d:/Desktop/nsanqs/model.py#L56-L78)：标准双向多头注意力
- `CausalTransformerBlock` [model.py:94-121](file:///d:/Desktop/nsanqs/model.py#L94-L121)：Pre-LN 因果 Transformer 块
- `BidirectionalTransformerBlock` [model.py:124-151](file:///d:/Desktop/nsanqs/model.py#L124-L151)：Pre-LN 双向 Transformer 块

#### nqs_model.py — 第二套网络实现（含 NSA）

**NSA 注意力组件**:

| 类 | 位置 | 功能 |
|----|------|------|
| `SlidingWindowAttention` | [L7-L47](file:///d:/Desktop/nsanqs/nqs_model.py#L7-L47) | 滑动窗口局部注意力，窗口内 + 相邻窗口交互 |
| `CompressedAttention` | [L50-L89](file:///d:/Desktop/nsanqs/nqs_model.py#L50-L89) | 压缩块注意力，块内平均 → MLP 压缩 → 作为全局 KV |
| `SelectedAttention` | [L92-L142](file:///d:/Desktop/nsanqs/nqs_model.py#L92-L142) | 选择块注意力，learnable gate → Top-K 选择 |
| `NSparseAttention` | [L145-L156](file:///d:/Desktop/nsanqs/nqs_model.py#L145-L156) | **融合 SWA + CSA + HCA，可学习门控** |
| `DenseAttention` | [L159-L175](file:///d:/Desktop/nsanqs/nqs_model.py#L159-L175) | 标准全注意力（baseline） |

**`NSparseAttention.forward()` 核心逻辑**:
```python
g = F.softmax(self.gate, dim=0)  # 可学习的 3 维门控权重
return g[0]*SWA(x) + g[1]*CSA(x) + g[2]*HCA(x)  # 三者加权融合
```

**`NQSNet`** [nqs_model.py:196-246](file:///d:/Desktop/nsanqs/nqs_model.py#L196-L246)：基础 Transformer 网络，可选 NSA/Dense 注意力
- Token Embedding (2 类：0/1) + Position Embedding
- N 层 TransformerBlock（NSA 或 Dense）
- log_amp_head：输出每轨道的 log-振幅，tanh 限制在 [-max_log_amp, max_log_amp]

**`HubbardNQS`** [nqs_model.py:249-289](file:///d:/Desktop/nsanqs/nqs_model.py#L249-L289)：包装 NQSNet，添加 Marshal 符号规则和子格标记

### 4.4 采样层 (sampler.py)

**`autoregressive_sample(model, n_samples, n_orbitals, n_electrons)`** [sampler.py:6-32](file:///d:/Desktop/nsanqs/sampler.py#L6-L32)
- 逐轨道自回归生成样本
- 每一步根据模型输出概率采样当前轨道
- 约束：已满电子 → 后续必须填 0；剩余空位 = 还需电子数 → 必须填 1
- 保证输出样本恰好有 n_electrons 个电子

**`metropolis_sample(model, n_samples, n_orbitals, n_electrons)`** [sampler.py:36-56](file:///d:/Desktop/nsanqs/sampler.py#L36-L56)
- Metropolis-Hastings MCMC 采样
- 提议分布：随机选择一个占据轨道和一个空轨道，交换
- 接受概率：min(1, |ψ(x')/ψ(x)|²)
- thermalization + sample with n_between

**`validate_samples(samples, n_electrons)`** [sampler.py:98-102](file:///d:/Desktop/nsanqs/sampler.py#L98-L102)
- 验证样本合法性（电子数是否正确）
- 返回有效样本数和唯一样本数

### 4.5 训练层

#### train.py

**`generate_all_configs(n_orbitals, n_electrons)`** [train.py:15-22](file:///d:/Desktop/nsanqs/train.py#L15-L22)
- 枚举所有 C(n_orbitals, n_electrons) 种电子组态

**`compute_energy_exact(model, hamiltonian, x_batch)`** [train.py:48-71](file:///d:/Desktop/nsanqs/train.py#L48-L71)
- 精确计算变分能量 E = ⟨ψ|H|ψ⟩/⟨ψ|ψ⟩
- 对每个组态 x，找出所有耦合组态 x'，计算 Σ_x,x' ψ*(x)H_{x,x'}ψ(x')

**`compute_eloc(model, hamiltonian, x_batch)`** [train.py:74-93](file:///d:/Desktop/nsanqs/train.py#L74-L93)
- 批量计算局部能量 e_loc(x) = Σ_{x'} H_{x,x'} ψ(x')/ψ(x)

**`vmc_loss(model, eloc, x_batch)`** [train.py:96-109](file:///d:/Desktop/nsanqs/train.py#L96-L109)
- VMC 损失函数：loss = 2·Re[(e_loc - baseline) · log ψ]
- baseline 为 e_loc 的均值（控制方差）

**`train_exact(config)`** [train.py:112-174](file:///d:/Desktop/nsanqs/train.py#L112-L174)
- 精确训练循环：枚举所有配置 → 计算精确能量 → 反向传播 → Adam 更新

**`train_vmc(config)`** [train.py:177-248](file:///d:/Desktop/nsanqs/train.py#L177-L248)
- VMC 训练循环：自回归采样 → 计算局部能量 → VMC loss → 更新

#### vmc_train.py

**`RobustMCMC`** [vmc_train.py:4-101](file:///d:/Desktop/nsanqs/vmc_train.py#L4-L101)
- 增强版 MCMC 采样器
- 支持多翻转步 (n_flips) 提高混合效率
- 自动检测低接受率 → 重置链
- 连续 3 次低接受率 → 强制重置

**`compute_eloc(model, ham, x_batch)`** [vmc_train.py:112-171](file:///d:/Desktop/nsanqs/vmc_train.py#L112-L171)
- 高性能局部能量计算（向量化批量操作）

### 4.6 验证层 (verify.py)

**`verify_model(model, config)`** [verify.py:9-44](file:///d:/Desktop/nsanqs/verify.py#L9-L44)
- 使用精确对角化计算 Hubbard 模型的真实基态能量
- 用 NQS 模型计算变分能量
- 计算相对误差：（仅适用于希尔伯特空间 ≤ 10000 的小系统）

---

## 5. 模块依赖关系

```
实验脚本 (experiment_4x4.py, run_4x4.py, run_experiments.py)
    ├── config.py
    │     └── NSAConfig
    ├── model.py
    │     ├── QiankunNet
    │     └── DirectNet
    ├── nqs_model.py               # experiment_4x4.py 专用
    │     └── HubbardNQS
    ├── hamiltonian.py
    │     ├── HubbardHamiltonian
    │     ├── build_hubbard_hamiltonian_sparse
    │     └── exact_diagonalization
    ├── train.py
    │     ├── train_exact
    │     ├── train_vmc
    │     ├── compute_energy_exact
    │     └── generate_all_configs
    ├── vmc_train.py               # experiment_4x4.py 专用
    │     ├── RobustMCMC
    │     └── compute_eloc
    ├── sampler.py
    │     ├── autoregressive_sample
    │     └── validate_samples
    └── verify.py
          └── verify_model
```

**外部依赖**: PyTorch, NumPy, SciPy (scipy.sparse, scipy.sparse.linalg), itertools, dataclasses

---

## 6. 项目运行方式

### 6.1 运行实验

```bash
# 2×2 精确训练对比 (Dense vs NSA)
python run_experiments.py

# 4×4 格点 VMC 训练 (Dense vs NSA)
python experiment_4x4.py
# 或
python run_4x4.py
```

### 6.2 快速使用示例

```python
from nsanqs.config import Config, NSAConfig
from nsanqs.model import DirectNet
from nsanqs.train import train_exact
from nsanqs.verify import verify_model

# 配置
cfg = Config(nx=2, ny=2, U=4.0, t=1.0,
             d_model=128, n_head=4, n_layer=4,
             use_nsa=True,
             nsa=NSAConfig(sliding_window_size=2, compress_block_size=4,
                           selection_block_size=4, num_selected_blocks=2),
             n_steps=1000)

# 训练
model, history, best_energy = train_exact(cfg, use_direct=True)

# 验证
result = verify_model(model, cfg)
print(f"Best energy: {best_energy:.6f}")
```

### 6.3 输出说明

- **训练日志**: 每 log_every 步输出能量、标准差、接受率、唯一样本数
- **结果 JSON**: 保存在 `results_4x4/4x4_comparison.json`，包含 Dense 和 NSA 的最佳能量对比

---

## 7. 文件清单

| 文件 | 大小估算 | 职责 |
|------|----------|------|
| `__init__.py` | 35 行 | 包入口，统一导出 |
| `config.py` | 44 行 | 配置 dataclass |
| `hamiltonian.py` | 194 行 | Hubbard 哈密顿量 |
| `model.py` | 321 行 | QiankunNet / DirectNet |
| `nqs_model.py` | 289 行 | NSA 注意力 + NQSNet / HubbardNQS |
| `sampler.py` | 102 行 | 自回归 + Metropolis 采样 |
| `train.py` | 248 行 | 精确训练 + VMC 训练 |
| `vmc_train.py` | 171 行 | RobustMCMC + eloc 计算 |
| `verify.py` | 44 行 | 精确对角化验证 |
| `experiment_4x4.py` | 194 行 | 4×4 对比实验 |
| `run_4x4.py` | 323 行 | 4×4 对比实验 (v2) |
| `run_experiments.py` | 76 行 | 2×2 精确对比实验 |

---

## 8. 核心算法流程图

```
                        ┌─────────────────────┐
                        │    初始化 Config     │
                        │  (nx, ny, U, t, ...) │
                        └──────────┬──────────┘
                                   │
                  ┌────────────────┼────────────────┐
                  │                                 │
        ┌─────────▼─────────┐           ┌───────────▼───────────┐
        │   精确训练 (小系统)  │           │   VMC 训练 (大系统)     │
        │   enumerate all    │           │   随机采样 + 重要性采样   │
        └─────────┬─────────┘           └───────────┬───────────┘
                  │                                 │
   ┌──────────────▼──────────────┐    ┌─────────────▼─────────────┐
   │ generate_all_configs()      │    │  autoregressive_sample()   │
   │ 枚举所有 C(N, n_e) 种组态    │    │  或 PersistentMCMC.sample()│
   └──────────────┬──────────────┘    │  从 |ψ(x)|² 分布采样        │
                  │                    └─────────────┬─────────────┘
   ┌──────────────▼──────────────┐                  │
   │ compute_energy_exact()      │    ┌─────────────▼─────────────┐
   │ E = ⟨ψ|H|ψ⟩ / ⟨ψ|ψ⟩        │    │ compute_eloc()             │
   │ 遍历所有 x, x' 耦合对        │    │ e_loc(x) = ΣHψ(x')/ψ(x)   │
   └──────────────┬──────────────┘    └─────────────┬─────────────┘
                  │                                 │
   ┌──────────────▼──────────────┐    ┌─────────────▼─────────────┐
   │ Model (DirectNet /          │    │ Model (QiankunNet /       │
   │  HubbardNQS)                │    │  HubbardNQS)              │
   │ 双向/NSA Transformer        │    │ 因果/NSA Transformer      │
   │       ↓                     │    │       ↓                   │
   │  log_amp = log|ψ(x)|        │    │  probs, phase = f(x)     │
   │  ψ = sign * exp(log_amp)    │    │  ψ = |ψ| * e^{iθ}        │
   └──────────────┬──────────────┘    └─────────────┬─────────────┘
                  │                                 │
   ┌──────────────▼──────────────┐    ┌─────────────▼─────────────┐
   │ energy.backward()           │    │ loss = 2*Re[(e_loc - b)·  │
   │ ∇E → 参数更新               │    │        logψ]               │
   │                             │    │ loss.backward()           │
   └──────────────┬──────────────┘    └─────────────┬─────────────┘
                  │                                 │
                  └────────────────┬────────────────┘
                                   │
                        ┌──────────▼──────────┐
                        │   Adam optimizer     │
                        │   grad_clip          │
                        │   lr_scheduler       │
                        └──────────┬──────────┘
                                   │
                        ┌──────────▼──────────┐
                        │  verify_model()      │
                        │  对比精确对角化结果    │
                        └─────────────────────┘
```

---

## 9. 技术要点总结

1. **NQS 方法**: 使用神经网络参数化量子多体波函数，通过变分原理求解基态
2. **NSA 稀疏注意力**: 三路并行注意力 (SWA + CSA + HCA) + 可学习门控融合，降低计算复杂度
3. **双训练模式**: 精确训练用于小系统验证，VMC 采样用于较大系统
4. **费米子符号处理**: 通过 Marshall 符号规则 + 可学习 phase_mlp 处理费米子反对称性
5. **鲁棒采样**: RobustMCMC 实现多翻转步 + 自动重置机制，保证采样质量
6. **精确验证**: 通过 SciPy 稀疏对角化 (Lanczos) 验证模型精度
