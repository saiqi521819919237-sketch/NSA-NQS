# NSA-NQS sampler-aware v7.3 修改与运行判据

## 1. 本次修改针对什么

v7.2 的四个 4×4、U=4 训练结果不能证明“NSA 一定无效”，也不能作为正式
物理结果。它们共同暴露了三个验收漏洞和一个实验辨识问题：

1. 训练中用于 gate recovery 的轨迹为完整 sweep 长链，而终态资格却又退回
   4-sweep 短探针；所以训练中一度健康、终态 R-hat 再度恶化并不矛盾。
2. 收敛恢复最多运行 128 sweeps，但要求连续 3 次健康；若第 128 sweep 首次
   健康，算法没有机会完成后两次检查。seed 789 正是此类保守阻塞。
3. Stage 2 最晚在 step 1400 通过时，旧循环也在 1400 结束，导致 seed 42
   只得到 1 个 Stage-3 更新，无法检验联合微调阶段。
4. 训练同时包含 NSA 表达、MCMC 混合与 residual 项抽样噪声。只看最终能量
   无法知道问题来自 NSA 本身，还是采样/梯度噪声。

## 2. v7.3 已实施的改动

### 2.1 终态资格使用收敛式固定目标长链

正常结束不再用短探针发资格。终态先在冻结参数下运行单温收敛恢复；失败时
才进入有界并行回火。只有恢复报告达到原有 ESS、R-hat、逐链接受率阈值，且
满足连续健康次数，`fixed_target_convergence_verified` 才为 true。阈值没有
放宽。

若 gate recovery 阻塞训练，也会写出
`final_fixed_target_diagnostics.json`。此时明确记录没有测量终态能量/物理方差，
并强制健康状态为 false；不会再出现“sampler_blocked 但 final health 看起来为
true”的语义冲突。

### 2.2 有界的连续健康 grace

基础最大恢复窗口仍是 128 sweeps。只为证明末端刚出现的健康是否能持续，硬
上限改为：

```text
hard_max = base_max + (patience - 1) * check_interval
```

默认是 `128 + (3-1)*16 = 160` sweeps。ESS/R-hat 阈值、连续通过次数和 PT
规则都没有降低；因此这不是“放水”，只是消除了窗口边界的逻辑偏差。

### 2.3 Stage 3 从实际切换时刻取得完整预算

`--max-steps` 现在表示 Stage-2 gate 的最后期限。循环绝对上限为
`max_steps + stage3_min_steps`，但只有已经进入 Stage 3 才会使用额外预算；始终
过不了 gate 的运行仍在 `max_steps` 停止。训练完成条件仍要求至少运行完整的
`stage3_min_steps` 个 Stage-3 更新。

阶段切换同时原子写入：

- `checkpoint_stage1_complete.pt`：Stage 2 已就绪、尚未做首个 Stage-2 更新；
- `checkpoint_stage2_complete.pt`：Stage 3 已就绪、尚未做首个 Stage-3 更新。

恢复这些文件不会重复 gate 切换或重新建立阶段参考窗口。

### 2.4 失败结果的 full NSA / 局域目标成对诊断

冻结评估增加 `--diagnostic-only` 与 `--ablate-nsa-residual`。消融派生目标保持
local backbone 和 Slater reference 不变，只关闭 NSA 的低秩更新与标量相关
残差。实现使用显式局域目标路径；不能只把 NSA 头置零后仍经 low-rank
determinant 路径，否则病态 complex64 构型可能产生纯数值伪差异。

诊断模式具有三条硬约束：

- 可读取 optimization-unqualified 或旧 release checkpoint；
- 报告明确标记 `diagnostic_only=true` 和目标派生过程；
- 无条件令 `production_qualified=false`，不能补发生产资格。

冻结评估在正式 retained draws 前也执行同样的固定目标收敛恢复，并继承训练
manifest 中的提案混合、回火温度与混合参数，不再偷偷退回 SamplerConfig 默认
值。

### 2.5 4×4 控制运行默认使用精确局域能

4090 四 seed 脚本默认 `EXACT_LOCAL_ENERGY=1`，目的是先排除 residual 项抽样
对梯度审计和 gate 统计的干扰。这是 4×4 的诊断/基线决策，不是要求未来大
体系也永远精确枚举 connected terms；大体系可显式设为 0，并重新依赖无偏
residual 与 stochastic-gradient audit。

## 3. 本次刻意没有做的事

以下修改会改变算法或物理比较口径，本版没有偷偷加入：

- 没有降低 3σ improvement gate、ESS、R-hat 或接受率阈值；
- 没有改变 Hubbard Hamiltonian、边界条件、粒子数或 NSA 数学形式；
- 没有把 parallel tempering 设为永久生产采样器；
- 没有引入 SR/自然梯度、重写 ansatz 或扩大网络；
- 没有因为 4×4 失败就直接扩到更大晶格。

这些都是下一轮可能的科学决策，但必须由 v7.3 的成对控制证据触发。

## 4. 推荐实验顺序

### A. 先解释 v7.2 失败 checkpoint

对同一训练 seed、同一组 evaluation seeds，分别运行 full NSA 与 ablated target：

```bash
DIAGNOSTIC_ONLY=1 ABLATE_NSA_RESIDUAL=0 \
  sbatch nsanqs/scripts/evaluate_sampler_aware_4090_array.sbatch
DIAGNOSTIC_ONLY=1 ABLATE_NSA_RESIDUAL=1 \
  sbatch nsanqs/scripts/evaluate_sampler_aware_4090_array.sbatch
```

比较能量差时必须连同独立 seed 离散和 MCMC 标准误，不允许只比较两个点估计。

### B. 再做 v7.3 的 4×4 精确局域能训练

```bash
export EXPERIMENT_ID=4x4-u4-stagewise-v73-exact-001
sbatch nsanqs/scripts/run_sampler_aware_4090_array.sbatch
```

先检查 CUDA preflight 的 release/source hash，再观察四个训练 seed 是否都能获得
终态连续收敛、是否真正完成 Stage 3，以及能量/方差是否跨 seed 可重复。

### C. 只有优化合格才做正式冻结评估

正式模式拒绝 `optimization_qualified=false` checkpoint。只有正式冻结评估中的
`qualification.production_qualified=true` 才能作为物理结果引用。

## 5. 结果如何决定下一步

- **full NSA 明显优于 ablated，且 v7.3 混合健康**：NSA 有可辨识贡献，再考虑
  更大体系；先做小幅尺寸扫描，不直接跳到昂贵最大体系。
- **full 与 ablated 在误差内相同**：当前 4×4 对 NSA 没有统计可辨识优势；应先
  做容量/优化对照，不把“无显著差异”写成“NSA 被证明无效”。
- **full 明显差于 ablated**：优先检查 Stage-2 NSA 优化、正则与参数化，不扩
  体系掩盖问题。
- **两者都混合失败**：这是采样器/目标分布问题；先评估持久 PT、交换核或
  NetKet 式成熟采样基础设施，再讨论更大晶格。
- **4×4 健康但优势只在更大体系才有理论预期**：才进入尺寸效应实验；每个尺寸
  都保留同预算、同 seed 规则和 local/full 对照。

v7.3 的目标不是保证得到更低能量，而是让下一次失败也能被正确解释，并保证
任何“合格”结论都有足够的固定目标 MCMC 证据。

## 6. 交付前验证覆盖

本地交付检查覆盖以下可失败条件，而不只是语法编译：

- 完整 `verify_sampler_aware` 数值/物理回归；
- CPU production preflight（含 smoke、数值验证、正式 CLI smoke）；
- 普通训练冒烟后严格 JSON、终态 fail-closed 健康状态与 Stage-1 边界状态；
- Stage 2 在最后期限才切换时，实际执行完整 Stage-3 最低步数；
- 从 `checkpoint_stage2_complete.pt` 恢复，不重复切换且得到相同阶段计数；
- 在 Stage-2 截止步收到信号后恢复，不增加截止线外的 gate 尝试或优化步；
- diagnostic-only NSA 消融 CLI 输出严格局域目标，并被强制判为非生产；
- formal evaluator 对 optimization-unqualified checkpoint 非零退出；
- 四份 Slurm 脚本通过 `bash -n`。

GPU complex128 determinant 路径仍必须在目标集群重新运行 CUDA preflight；
本地 CPU PASS 不能代替目标 4090 的 CUDA/cuSOLVER 验证。
