# NSA-NQS sampler-aware v7.3.1：成对证据门控与明日 Demo 说明

## 1. 结论先行

v7.3 seed-42 的冻结诊断表明：对于这个固定 checkpoint，清零已训练的 NSA
residual 会产生可辨识能量回退。两份 canonical 报告给出：

```text
E(full)                   = -11.1174161812
E(ablated)                = -11.0845630376
Delta E(full - ablated)   = -0.0328531437
独立 MC 近似 z            = 4.636154
未知协方差最坏界 z_lower = 3.279257
3/3 evaluation streams   = 同方向
方差点估计变化            = -6.48%
```

因此不能再把 v7.3 的 `improvement_ok` 未通过解释成“NSA 没有贡献”。在线 gate
最后 20 个 row 来自持续变化的参数，并不是同一冻结分布；而且它在 Stage 2
后期逐步重复查看 `max(energy_z, variance_z) >= 3`，既对小效应功效不足，又没有
序贯检验的 alpha-spending。单纯增大窗口或降低 3σ 都不能从统计定义上解决问题。

## 2. 本版改动边界

本版没有改变 Hubbard Hamiltonian、边界条件、粒子数、NSA 数学形式、模型
容量、优化器、学习率或 MCMC proposal。只改以下验收与运行协议：

1. 增加 fail-closed 的 full/ablated 成对证据裁决器；
2. 新冻结报告绑定 checkpoint 文件 SHA-256 与完成步数；
3. 训练恢复时可使用与 checkpoint 完全绑定的证据进入 Stage 3；
4. 虚部能量资格改成误差感知的零相容性检查；
5. 提供脱敏、离线、五分钟内可重放的 demo；
6. 统一 CUDA preflight 与训练脚本的 `PYTHON_BIN`/Conda 识别。

## 3. 为什么选择离线证据证书

实现前比较了四种方法：

- 把 full/ablated 长链嵌入训练循环：物理定义直接，但一次约需数小时，重复 gate
  会重复触发、污染训练 RNG 与墙时控制；拒绝。
- 降低 `stage_gate_sigma` 或扩大非平稳窗口：无法修正估计对象错误，还会产生
  针对已观察数据调门槛的风险；拒绝。
- 使用 `--allow-ungated-stage3`：适合状态机 smoke，但必然 unqualified，不能
  作为物理结论；拒绝。
- 独立冻结评估，生成 checkpoint-bound 证据，恢复时只替换唯一的
  `improvement_ok`：评估与训练解耦、可恢复、可审计；采用。

逃生条件是：证据不能达到预注册 3σ、checkpoint/source/config 任一身份不匹配，
或在线 gate 还存在 route/audit/sampler/support/exact-window 阻塞时，训练器必须
拒绝 Stage-3 promotion。

## 4. 成对证据的统计规则

裁决器命令为：

```bash
python -m nsanqs.tools.compare_nsa_ablation \
  diagnostic_frozen_evaluation_full_nsa.json \
  diagnostic_frozen_evaluation_nsa_residual_ablated.json \
  --output paired_nsa_evidence.json \
  --require-demonstrated
```

裁决器逐项检查：

- full/ablated target variant 与 ablation parent parameter version；
- training seed、evaluation seeds、chains、warmup、draws、sweeps；
- exact local energy；
- checkpoint SHA-256、完成步数、源码/physics/experiment contract；
- 固定参数与目标波函数未变化；
- 逐 seed 固定目标恢复、ESS、R-hat、接受率和活链合法性；
- 能量、标准误与物理方差均有限；
- 至少 2/3 evaluation streams 的能量差方向为 full 更低；
- full 的方差点估计不高于 ablated。

主能量差同时报告三个统计量：

1. `pooled_independent_mc_z`：把两个作业视为独立的名义值；
2. `matched_evaluation_seed_t, df=2`：仅作为三个 stream 异质性的敏感性检查；
3. `covariance_robust_improvement_z_lower_bound`：由于两个作业复用了名义 RNG
   seeds 但没有保存跨作业 covariance，使用 Cauchy-Schwarz 最坏界
   `SE_delta <= SE_full + SE_ablated`。正式 promotion 使用这个最保守下界。

这里输入的 MC SE 本身也是估计值，因此 `3.279` 是 plug-in 保守 z 指标，不是
已知精确方差下的严格数学下界。当前指标仍高于预注册阈值 3。方差报告没有
方差差的标准误，因此只能说“点估计下降 6.48%”，不宣称方差下降统计显著。

## 5. Checkpoint 绑定与 Stage-3 promotion

v7.3.1 冻结报告新增：

```text
checkpoint_sha256
checkpoint_completed_steps
```

证据只有在以下全部成立时才写
`stage2_transition_authorized=true`：

- full/ablated 两份报告绑定同一 checkpoint 字节；
- checkpoint、evaluator、comparison tool 的源码哈希一致；
- 训练 seed、parameter version、completed steps 一致；
- plug-in 保守 z 指标达到 release 硬阈值 3；至少 3 个实际独立 RNG streams，
  每链至少 256 retained draws；
- 方差点估计不回退，逐 seed 与 pooled 采样质量通过；energy-imag 同时满足
  零相容性、`MC_SE<=0.005` 与链形状一致性。
- ESS fraction 不低于 0.30、R-hat 不高于 1.05、逐链接受率保持
  0.05--0.95；这些 release floors/ceilings 不能由任一 CLI 调松。

训练恢复命令增加：

```text
--stage2-paired-evidence paired_nsa_evidence.json
--stage2-full-report diagnostic_frozen_evaluation_full_nsa.json
--stage2-ablated-report diagnostic_frozen_evaluation_nsa_residual_ablated.json
```

三项必须同时提供，而且只允许和 `--resume` 一起使用。证书本身不是一张可以
手改的通行证：恢复时训练器读取两份原始报告、逐字节重算其 SHA-256，并用当前
源码和证书中登记的完整阈值现场重建证书；任何一个字段不能精确复现都会拒绝。
随后再核对 checkpoint 文件 SHA-256、源码、seed、parameter version 和
completed steps。即使证据通过，只要保存的在线 gate 阻塞项不是严格的
`['improvement_ok']`，训练器仍拒绝 promotion。成功时原在线 gate 被完整保留在
`online_gate_evidence`，Stage-2 边界 checkpoint 在首个 Stage-3 更新前原子写出，
之后从实际切换时刻执行完整 200 步 Stage 3。

在线 gate 在 optimizer update 前计算，因此不能拿它给 update 后的普通
`checkpoint.pt` 背书。v7.3.1 在“唯一 blocker 是 improvement”时额外原子保存
`checkpoint_stage2_evidence_candidate.pt`，并在 gate 内记录当时的 parameter
version 与 completed steps。冻结成对评估和正式恢复必须针对这个 candidate；
恢复时两项时间戳必须与证据完全一致，否则拒绝。这样最后一次 Stage-2 update
不可能把新 route/audit/sampler 问题藏在旧 gate 后面。

正式输入的身份绑定不再采用“先加载、数小时后再读路径算 hash”的两次读取。
checkpoint 以及 certificate/full/ablated 三份 JSON 都只读取一次稳定字节快照，
解析结果与 SHA-256 由同一份 bytes 产生；读取期间发生原地改写会立即拒绝。
主能量 MC SE 还必须等于 `sqrt(estimator_variance / ESS)`，物理方差的
available/finite/raw/estimate/sample-count 字段也必须自洽，不能用单字段损坏的
报告虚增显著性。

PyTorch CPU generator 会让某些相差 `2**32` 的整数 seed 产生相同随机流。
v7.3.1 因此把 frozen-evaluation base seed 限制在所有派生 offset 仍位于唯一
32-bit 域的范围，并在 CLI、最终 qualification、paired builder 三层重复验证。
文字不同但随机流相同的 seed 不再被计作独立证据。

正式 resume 必须提供当前 runtime 新生成的 preflight report；旧 checkpoint 中
保存的历史 preflight 不能替代本次 CUDA/PyTorch/device 校验。Slurm 自动 requeue
或手工续跑若发现同一输出目录已有 Stage-3 checkpoint，会继续该 checkpoint，
不会重新回到外部 Stage-2 candidate。若确实要从 candidate 重新做一项新实验，
必须使用新的 `EXPERIMENT_ID`。

旧 v7.3 报告没有 checkpoint SHA-256，而且 evaluator/checkpoint 源码身份属于
v7.3、不是当前 v7.3.1。裁决器仍可判定诊断贡献，但会明确写：

```text
stage2_transition_authorized = false
checkpoint_binding = legacy_path_only
end_to_end_source_identity = false
```

因此旧 seed-42 结果可以用于明日 demo，不能偷偷升级成 v7.3.1 正式资格。

## 6. 虚部能量误判修复

Hermitian Hamiltonian 的精确期望能量为实数；有限 MCMC 中局域能量虚部均值会
在零附近涨落。旧规则直接要求 `|mean Im(E)| <= 1e-4`，忽略标准误。canonical
full/ablated 六个 stream 的虚部均值实际只偏离零约 `0.21--1.00 SE`，全部与零
相容。

新报告显式保存：

```text
imaginary_energy_estimator_variance
imaginary_energy_ess
imaginary_energy_mc_standard_error
```

新资格规则逐 seed 并对 pooled trace 再检查：

```text
|mean Im(E)| <= absolute_tolerance + 3 * MC_SE
```

该式是“是否检出系统性非零虚部”的 bias test，不声称把虚部绝对值证明到
`1e-4`。为避免噪声越大越容易通过，另强制
`MC_SE <= 5e-3` 的精度上限；两项必须同时成立。并强制 energy-imag 的 ESS
fraction、split-R-hat、方差和 SE 可用。缺字段、
NaN/Inf、负方差、ESS<=0、显著非零虚部、逐 seed 正负抵消后的 pooled 异常都会
fail-closed。常数轨迹还必须具有足够 chains/draws，且其有限绝对值本身不超过
tolerance。

这套检查不仅用于最终 production frozen qualification，也在 Stage-2 paired
证据生成时独立重算；因此显著非零虚部或虚部精度不足的 diagnostic-only 报告
不能授权 Stage 3。

正式 evaluator 会在采样前验证 release policy：3 个 evaluation seeds、每链
至少 256 draws、ESS fraction 至少 0.30、R-hat 至多 1.05、接受率 0.05--0.95、
3σ bias test 与 `MC_SE<=0.005` 均不能通过 CLI 调松。只有明确的
`--diagnostic-only` 运行允许探索其他阈值，而且其 `production_qualified` 永远为
false。

## 7. 明日 Demo

离线演示不依赖集群排队，也不重算 3 小时长链：

```bash
python3 demo/run_demo.py FULL_REPORT.json ABLATED_REPORT.json \
  --output-dir demo_output
```

脚本先核对 canonical 输入 SHA-256，随后生成：

- `demo_output/paired_nsa_evidence.json`：严格、脱敏证据；
- `demo_output/DEMO_RESULT_CN.md`：可直接投屏的中文结果。

输出不包含用户名、节点、Job ID 或远程绝对路径。完整五分钟讲述顺序见
`demo/README_DEMO_CN.md`。

## 8. Demo 后正式运行顺序

1. 在目标 CUDA 节点跑 v7.3.1 schema-v6 preflight；
2. 只跑新训练 seed 123（数组 `--array=1`），不要先跑四 seed；
3. 若终态唯一 blocker 为 `improvement_ok`，提交同 checkpoint 的 full 与 ablated
   冻结评估；
4. 生成 `paired_nsa_evidence.json`；只有
   `stage2_transition_authorized=true` 才恢复该 checkpoint；
5. 完整运行 200 步 Stage 3，再做正式冻结长链资格；
6. seed 123 全部通过后，并行 seed 456/789；至少 2/3 独立训练 seed 重复正贡献
   后，再进入单 seed 6x6 pilot。

Slurm 恢复可使用：

```bash
export EXPERIMENT_ID=4x4-u4-stagewise-v731-pilot123
export CHECKPOINT_PATH=/absolute/path/to/checkpoint_stage2_evidence_candidate.pt
export DIAGNOSTIC_ONLY=1
export EXACT_LOCAL_ENERGY=1

# 两个冻结目标可以各占一张卡并行运行；输出文件名互不覆盖。
export ABLATE_NSA_RESIDUAL=0
sbatch --account="$SLURM_ACCOUNT" --array=1 nsanqs/scripts/evaluate_sampler_aware_4090_array.sbatch
export ABLATE_NSA_RESIDUAL=1
sbatch --account="$SLURM_ACCOUNT" --array=1 nsanqs/scripts/evaluate_sampler_aware_4090_array.sbatch

# 两份作业都完成后，在完全相同的 v7.3.1 源码目录生成证书。
python -m nsanqs.tools.compare_nsa_ablation \
  /absolute/path/to/diagnostic_frozen_evaluation_full_nsa.json \
  /absolute/path/to/diagnostic_frozen_evaluation_nsa_residual_ablated.json \
  --output /absolute/path/to/paired_nsa_evidence.json \
  --require-demonstrated

export STAGE2_PAIRED_EVIDENCE=/absolute/path/to/paired_nsa_evidence.json
export STAGE2_FULL_REPORT=/absolute/path/to/diagnostic_frozen_evaluation_full_nsa.json
export STAGE2_ABLATED_REPORT=/absolute/path/to/diagnostic_frozen_evaluation_nsa_residual_ablated.json
export RESUME_CHECKPOINT=/absolute/path/to/checkpoint_stage2_evidence_candidate.pt
sbatch --account="$SLURM_ACCOUNT" --array=1 nsanqs/scripts/run_sampler_aware_4090_array.sbatch
```

不要在生成 frozen reports 或证据以后继续编辑 v7.3.1 源码；任何 `.py/.md/.txt`
或 `.sbatch` 改动都会改变 source hash，并使证据按设计失效。
