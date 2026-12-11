# 采样感知 NSA-NQS：算力平台运行说明

本目录可直接上传到 USTC 本科生算力平台。新实现入口为
`run_sampler_aware.py`。旧版实验入口仅用于历史复现，默认会拒绝执行；正式
物理结果不要设置 `NSANQS_ALLOW_LEGACY=1`。

本次正式交付的唯一版本号是
`NSA-NQS-SA-2026.07.23-stagewise-v7.3.1`。解压后必须能看到
`RELEASE_ID.txt`；正式 4090 脚本会同时检查 Python 内置版本号和这个文件，
任一不一致都拒绝启动，避免再次把旧压缩包误当成新代码。

## 1. 建立环境

```bash
conda create -n nsanqs python=3.10 -y
conda activate nsanqs
pip config set global.index-url https://mirrors.ustc.edu.cn/pypi/web/simple
pip install -r requirements.txt
```

## 2. 提交前验证

```bash
mkdir -p .runtime
python preflight_sampler_aware.py --device cpu --output .runtime/preflight.json
python benchmark_sampler_aware_2x2.py --U 4
python benchmark_sampler_aware_performance.py
```

preflight 会在独立子进程中执行底层 smoke、完整数值验证和正式 CLI 训练
smoke，并把 PASS/FAIL、源码 SHA-256、运行时信息写入严格 JSON。正式训练
必须传入匹配当前源码哈希且状态
为 PASS 的报告；修改任何 `.py` 或正式文档后旧报告都会失效。只有明确的
诊断运行才能使用 `--allow-unverified-run`，它永远不能得到生产资格。
若改用 GPU，preflight 与训练都应使用同一个 `--device cuda`（或同一显式
设备）；运行时指纹不兼容时训练器会拒绝报告。
schema-v6 preflight 还绑定 release ID 与 schema-v9 checkpoint；只有源码哈希
相同但版本契约不同也不能混用。

v7.3.1 把 preflight 报告升级为 schema-v6，并增加两项统计验收修复。冻结评估
显式保存 checkpoint 文件 SHA-256、完成步数和虚部能量 MC 标准误；full NSA 与
NSA residual ablated 报告通过独立裁决器生成成对证据。只有证据与 checkpoint
字节、源码哈希、训练 seed、参数版本和完成步数完全一致，且在线 gate 的唯一
阻塞项确实是 `improvement_ok`，恢复训练才允许进入 Stage 3。外部证据不能覆盖
route、audit、sampler health、support 或 exact-window 安全项。

虚部能量不再用忽略抽样误差的固定 `1e-4` 点估计硬切。新规则逐 evaluation
seed 并对 pooled trace 再检查一次：`|mean Im(E)| <= 1e-4 + 3*SE`，同时要求
energy-imag 的 ESS 与 R-hat 合格。缺字段、非有限统计或显著非零虚部仍然
fail-closed。

v7.1 根据目标 RTX 4090 上的 CPU/GPU 对照诊断，修复了病态 Slater 矩阵的
determinant 数值路径：健康构型继续使用 complex64 low-rank determinant
lemma；只有已触发 direct fallback 的高条件数构型，才把同一批已生成矩阵
上转换为 complex128 后批量执行 `torch.linalg.slogdet`。这不改变波函数、
Hamiltonian 或 NSA 修正形式，只消除 complex64 CUDA 线性代数在近奇异矩阵
上的振幅/相位误差。preflight 使用独立 complex128 direct oracle，分别检查
振幅和相位；不要通过放宽容差绕过失败。

v7.1.1 修复了由上述 determinant 测试通过后继续暴露的 CUDA 验证器设备
边界：ED 求解器保留为独立 CPU complex128 oracle，跟随模型设备构造的
Hamiltonian 只在比较边界 `detach` 并转换到 CPU complex128。生产模型、
训练和 VMC 梯度路径均不因此搬到 CPU。

v7.2 加入固定波函数下的收敛式链恢复、有界并行回火后备、Stage 3 最低有效
预算、实际参数更新范数，以及独立冻结长链的正式生产资格证书。v7.3 修复了
终态仍使用短探针、恢复窗口末端来不及累计连续健康次数、以及 Stage 2 在硬上限
才通过时 Stage 3 只运行一步这三个验收漏洞。`--max-steps` 现在是 Stage 2 gate
的最后期限；一旦进入 Stage 3，另有从实际切换时刻开始的完整
`--stage3-min-steps` 预算。若始终未进入 Stage 3，仍在 `--max-steps` 停止。
阶段切换时分别写出 `checkpoint_stage1_complete.pt` 与
`checkpoint_stage2_complete.pt`，二者已经处于下一阶段控制状态、但尚未做该
阶段第一步更新。

上传 v7.3.1 后，先在 `test` 分区做一次目标 CUDA 环境的正式 preflight：

```bash
sbatch nsanqs/scripts/verify_sampler_aware_cuda_test.sbatch
```

作业成功时末行必须包含 `CUDA_PREFLIGHT_PASS`、v7.3.1 release ID 和源码哈希。
任何非零退出、`AssertionError` 或 release mismatch 都应停止正式训练；不应
删除 preflight、改小 fixture 或放宽 `3e-5` 振幅/相位阈值。

本版本默认要求 Stage 2 的能量/方差改善、在线 exact residual 审计、真实
昂贵调用率和路由健康指标通过 gate 后才进入 Stage 3。
如果在线 gate 的唯一阻塞项是 `improvement_ok`，可对同一冻结 checkpoint
分别运行 full NSA 与 residual-ablated 长链诊断，再生成成对证据。正式恢复时
必须同时提供证书、full 报告和 ablated 报告；训练器会重算报告哈希和全部统计，
只替换这一项统计功效不足的 blocker，绝不会覆盖采样、审计或路由失败。具体
命令与判据见 `MODIFICATION_REPORT_V731_CN.md`。这里的“同一 checkpoint”必须
是 gate 计算前、optimizer 尚未更新的
`checkpoint_stage2_evidence_candidate.pt`，不能用随后参数版本已经改变的普通
`checkpoint.pt`。
`--allow-ungated-stage3` 只用于调试 gate 本身，不应用于正式物理结果。
Stage 1 现在也有独立 gate；`--stage1-fraction` 只定义最短 Stage 1，不再
保证到点自动进入 Stage 2。`--allow-ungated-stage2` 同样只供状态机 smoke。

## 3. 在 4090 节点先提交一个独立 pilot seed

从解压后的外层目录提交。当前成对实验已表明 128 chains / 128 batch 没有
墙钟收益，因此明日前的快速闭环保持 64/64，先让 seed 123 完成训练、成对诊断、
Stage 3 和正式冻结资格全链路。这个 pilot 用于找工程/状态机问题，不能单独作为
跨 seed 算法结论。

```bash
export EXPERIMENT_ID=4x4-u4-stagewise-v731-exact-001
sbatch --account="$SLURM_ACCOUNT" --array=1 nsanqs/scripts/run_sampler_aware_4090_array.sbatch
```

脚本不加覆盖参数时会提交 seed `42/123/456/789` 四个数组任务；上面的
`--array=1` 只启动 seed 123，每个任务一张 4090。
`steps=1200, chains=64, batch=64, residual_samples=32`。每个任务独立执行 CUDA
preflight，结果写到
`results_sampler_aware_v731/$EXPERIMENT_ID/seed-<seed>/`，不会相互覆盖。
本 4×4 脚本默认 `EXACT_LOCAL_ENERGY=1`，先排除 residual 项抽样造成的梯度噪声；
这会增加计算量，但能把本轮结论集中在波函数、优化和 MCMC 混合本身。以后做
大体系扩展时可显式设为 0，再依赖已实现的 stochastic-gradient audit。
墙时前 180 秒 Python 在安全步边界写 schema-v9 checkpoint 并返回 99；脚本
默认自动 requeue，同一个数组元素会从原目录续跑。集群禁用 requeue 时可在
提交前设置 `AUTO_REQUEUE=0`，之后再次提交相同 `EXPERIMENT_ID` 即可恢复。
pilot 全链路通过后，再用 `--array=2-3` 扩展 seed 456/789；至少 2/3 新训练
seed 重复正贡献后，才把结论升级为跨 seed 证据。

如解压目录不是提交目录，显式指定：

```bash
sbatch --export=ALL,PROJECT_DIR=/absolute/path/to/extracted-package \
  nsanqs/scripts/run_sampler_aware_4090_array.sbatch
```

## 4. 提交 16 核 CPU 任务

脚本默认使用 `qos_stu_cpu_long`、16 CPU、64G 内存和 48 小时：

```bash
mkdir -p logs
sbatch nsanqs/scripts/run_sampler_aware_16cpu.sbatch
```

若审核通过的 QOS 或内存额度不同，提交前只修改脚本顶部对应的
`#SBATCH --qos` / `#SBATCH --mem`，不要修改 Python 命令。

```bash
squeue -u "$USER"
tail -f slurm-nsa-sampler-aware-*.out
```

脚本使用带 Slurm job ID 的新目录 `results_sampler_aware_${SLURM_JOB_ID}/`，
避免覆盖或混合两次实验。目录包括：

- `run_manifest.json`：完整物理、模型、采样和训练配置；
- `history.json`：逐步能量、方差、接受率和计算量；
- `checkpoint.pt`：完整可恢复状态；
- `final_fixed_target_diagnostics.json`：最后一次参数更新后的固定目标链诊断；
- `run_summary.json`：最终资格、阻塞原因和完成状态。

`checkpoint.pt` 现在是原子替换写入的 schema-v9 完整检查点，除模型外还
保存 Adam 状态、参数版本、持久链构型与 RNG、采样/局域能计数、两个自适应
控制器、固定 surrogate 校准集、阶段门状态、每条活链的 local/full/surrogate
缓存值、混合提案与初始化来源以及 Python/NumPy/Torch RNG。
可用 `--checkpoint-every N` 在训练中每 N 步刷新同一个可恢复检查点。
恢复时 `--steps` 表示名义总目标而不是追加步数；`--max-steps` 是 Stage 2 gate
最后期限，而 `--max-steps + --stage3-min-steps` 必须大于已完成步数：

```bash
python run_sampler_aware.py --resume results_sampler_aware/checkpoint.pt \
  --steps 2000 --max-steps 2200 --stage3-min-steps 200 \
  --output-dir results_sampler_aware
```

恢复会采用检查点中的 Hamiltonian、模型、采样和物理训练配置；命令行只
更新总步数、输出目录、日志间隔、线程和设备。完整 2+2 步与不间断 4 步的
模型张量、Adam、链构型/活链缓存、全部 RNG、计数和逐步物理量已做逐位
一致回归。墙钟和故意不保存的 connected-move 性能缓存统计不要求相同。
旧 schema-v2 仍可载入并保持正确目标分布，但因缺少活链浮点缓存会报警，
不能承诺逐位续跑；正式长任务应从 schema-v9 检查点开始。恢复必须使用
checkpoint 所在的同一输出目录，避免把两次实验的 manifest 和 history 混在一起。

Slurm 脚本会在墙时前 180 秒发送 `SIGUSR1`。训练器只在安全步边界原子写入
history、checkpoint 和 `run_summary.json`，然后以状态 99 退出；这表示已
安全保存、仍需从原检查点续跑，不表示训练完成。

“逐位恢复”指同一个 manifest/阶段计划的作业被中断后继续。首次启动时
`--steps` 会参与生成阶段最短窗口；若先有意完成一个更短的独立作业，再把
总目标改长，恢复会保留短作业原计划，这是明确的续训实验，不等同于原本就
按长预算启动的作业。用于墙时中断时，应一开始就填写正式总步数并依靠
`--checkpoint-every` 留下中间检查点。

`history.json` 中的 `mcmc_diagnostics` 是固定参数期间的逐链探针。默认每
20 个 optimizer step 执行 4 个 sweep，并在每个 proposal round 后记录一次，
因此 4×4 上每次得到 64 draws/chain。探针报告 `log_probability`、
`doublon_count` 和 `staggered_spin` 的 Geyer IACT/ESS、rank-normalized
split-R-hat，以及逐链接受率。`estimate_available=true` 只表示统计量可以
计算，不表示混合已经合格；仍需检查 ESS 和 R-hat 的数值。

采样器默认根据上述固定目标探针自动调整训练样本之间的 sweep 数，范围为
1 到 8。ESS 在控制器内从 proposal-round 单位换算到 sweep 单位，R-hat
仍用于识别链间分离。每次 optimizer update 后，日志中的
`post_update_rejuvenation.parameter_drift` 会报告当前持久构型上、新旧
`log|psi|^2` 的中位数中心化变化和重要性重加权 ESS；共同的波函数归一化
偏移不会触发额外预热。若某条链在新参数下落到零振幅支撑外，只重置该链，
并对全体链执行完整 warmup。连续三次达到最大 sweep 而诊断仍不合格时，
`saturated_unresolved=true` 明确表示采样尚未解决，不能把它当作收敛。

采样器默认使用容量 256 的 connected-move 紧凑 LRU 缓存。缓存只保存
对角项和 `(value, spin, source, target, hop_type)`，候选构型命中时重新
构造，不会为每个缓存项长期保存全部 `new_config`。日志报告容量、存储的
move 数、命中/缺失/淘汰及命中率。Stage 1、Stage 2 和训练 `logψ` 的重复
构型按唯一构型前向后用 inverse mapping 还原，因此样本重数和 VMC 梯度
不变；随机 residual 项仍逐样本独立抽取，不跨样本复用。

默认提案是固定权重混合：Hamiltonian hop 0.75、无 doublon 中间态的
spin exchange 0.15、doublon-hole pair 0.05、周期平移 0.05。接受率使用
整个混合分布的精确正反向概率，不把单个分支误当成对称提案；日志中的
`proposal_kernels` 分别报告各分支的 self-loop 和两阶段接受率。持久链从
随机、最小/最大 doublon、Néel/反 Néel 及其平移版本过分散初始化。

若需针对目标 CPU/GPU 做消融，可运行四路基准：

```bash
python benchmark_sampler_aware_performance.py --repeats 5 --device cpu
# 在实际 GPU 节点另跑：
python benchmark_sampler_aware_performance.py --repeats 5 --device cuda
```

输出分别比较无优化、仅缓存、仅去重、缓存+去重，并验证同 seed 最终链
构型逐元素一致。可用 `--connected-move-cache-size 0`、
`--disable-proposal-deduplication` 和
`--disable-training-config-deduplication` 做目标硬件对照。缓存内容是纯性能
状态，不写入 checkpoint；恢复后缓存冷启动不改变马尔可夫链或 RNG。
当前修改报告中的 `1.25×/1.62×` 仅为本机单线程 CPU 数字，不外推到 GPU；
CUDA 路径会在计时前后同步，正式节点应依据自己的四路结果决定是否关闭
某个优化开关。

局域能候选默认按批次计算，同时保留逐项 oracle 回归；可用
`--disable-batched-local-energy` 只做消融。每步 `cost_ledger` 分解采样、local
stage、NSA stage、局域能各部分、反向和优化器时间，并在 CUDA 上用 event
计时而不在每个小区间强制同步。

## 5. 关键参数

```bash
python run_sampler_aware.py --help
```

建议先跑 4×4。更大体系应逐级验证：

```text
4×4 -> 6×6 -> 8×8 -> 12×12 -> 16×16
```

放大尺寸时优先降低 `--chains` 和 `--batch-size` 做短测试，确认内存、
接受率和日志正常后再增加。`--exact-local-energy` 是完整求和审计模式，
只建议用于小体系；生产运行默认使用无偏的控制变量残差抽样。

随机 residual 的 K 默认在 8–128 内根据最近 exact audit 的附加噪声自适应；
高噪声增加 K，连续低噪声才减小。若估算所需 K 已接近典型全连通项成本，
控制器改用 exact 计算而不是继续伪装成便宜随机估计。达到上限仍不合格会
写入 `saturated_unresolved` 并阻止生产资格。

正式 4×4 训练前，先运行一个 exact 审计窗口：

```bash
python run_sampler_aware.py --lx 4 --ly 4 --steps 50 \
  --chains 32 --batch-size 64 --exact-local-energy \
  --preflight-report .runtime/preflight.json \
  --output-dir results_sampler_aware_exact_audit
```

确认虚部能量、exact fallback、在线 audit 误差、梯度裁剪比例和多 seed
结果正常后，再运行随机 residual 版本。随机版本默认以 1% 概率计算 exact
局域能审计；可用 `--audit-full-probability` 调整。不要用
`--chains 4 --batch-size 4 --residual-samples 4` 的调试配置评价收敛能量。

2×2 sampler-aware ED 使用固定 `N_up=N_down=2` 的 36 维扇区，并直接从
训练器同一个 `connected_moves` 约定构造矩阵。对 PBC 的 2×2 小格点，
`+x/-x`（以及 `+y/-y`）是两条不同晶格键，即使端点相同也要相加；旧版
去重邻居脚本对应另一个 Hamiltonian，不能作本实现的 oracle。默认
`t=1,U=4` 的结果应为：

```text
E0 = -5.656854249492384
E0/site = -1.414213562373096
sector dimension = 36
```

2×2 训练会自动把 ED 基态能量和初始化模型的完整扇区变分能写入 manifest，
逐步日志也给出采样均值相对 ED 的差。有限 batch 的采样均值偶尔低于 E0
不等于违反变分原理；只有完整扇区归一化期望才应严格满足变分上界。
在简并点（如 `U=0`），能量和基态子空间仍可精确报告，但未指定子空间内
具体态时 doublon/交错自旋不是唯一值，因此工具返回 `null` 而不伪造数字。

参考 Slater 轨道在费米能级简并时不再直接取 `eigh` 返回的任意第一根向量；
代码在部分占据的简并子空间内做由 `reference_seed` 控制、与 ED 答案无关
的正交/酉旋转，上下自旋使用不同派生种子。原先 2×2、U=4 默认初始化
与唯一基态的 overlap 约为 `2e-17`，修正后的默认基准约为 `0.32`，同时
U=0 仍严格位于基态子空间。正式多 seed 运行应同时改变 `--seed`；若只想
隔离参考轨道初始化，可单独指定 `--reference-seed`。

训练期链诊断参数为：

```text
--mcmc-diagnostic-sweeps 4
--mcmc-diagnostic-every 20
--mcmc-diagnostic-min-draws 32
```

自适应采样的主要参数为：

```text
--sweeps-between 1
--max-sweeps-between 8
--target-probe-ess-fraction 0.30
--target-probe-rhat 1.05
--post-update-drift-tolerance 0.5
--post-update-reweighting-ess-threshold 0.8
--post-update-rethermalization-sweeps 2
--max-post-update-rethermalization-sweeps 10
--mixing-recovery-window-sweeps 64
--mixing-recovery-max-sweeps 128
--mixing-recovery-check-interval-sweeps 16
--mixing-recovery-patience 3
--parallel-tempering-betas 1.0,0.75,0.5,0.25
```

`--disable-adaptive-sampling` 只应用于固定 sweep 的性能/消融对照；此时仍会
重建参数版本缓存并执行配置的固定 rejuvenation。参数漂移只在当前有限组
持久构型上测量，是风险触发器而非两个完整概率分布相等的数学证明。

阶段门控的默认附加条件为：Stage 1 最近 20 步的前后半窗口能量无显著
漂移、方差不显著上升且每格方差不超过 1.0，同一参数版本的逐链探针满足
ESS/R-hat 和 5%–95% 接受率范围，并且没有 support reset。进入 Stage 2
时会断言 NSA 输出头仍为零、V 因子非零，防止低秩分支首步梯度死亡。
Stage 2 开头默认 10 步强制 exact full local energy；之后才恢复随机 residual
并积累在线 exact audit。Stage 3 除“能量或方差至少一项显著改善”外，还
要求另一项没有超过 2 sigma 的显著恶化，并继续检查采样、reset、路由和
昂贵调用率。每一项未通过的原因写入 `blocking_criteria`。

相关参数包括：

```text
--stage1-stability-sigma 2.0
--stage1-max-variance-per-site 1.0
--stage2-no-regression-sigma 2.0
--stage2-exact-steps 10
--min-chain-acceptance 0.05
--max-chain-acceptance 0.95
```

门控使用的 MCMC probe 必须与待切换模型具有完全相同的
`parameter_version`；上一步参数更新前的旧 probe 会明确标成 stale，不能
作为通行证。如果计划诊断步的门控包含采样健康阻塞，代码先冻结波函数并以
完整 sweep 边界轨迹做收敛式恢复；普通恢复在有界预算内仍失败时，才启用并行回火。
温度副本只负责跨越概率谷，只有 beta=1 的冷副本进入诊断和后续梯度；非对称
提议的 Hastings 校正不乘 beta。两级恢复仍失败时写出可续跑 checkpoint，
状态为 `sampler_blocked`，不会继续用不可信样本优化。

`--steps` 是名义最小总步数，`--stage3-min-steps` 是 Stage 3 至少必须实际完成
的联合优化步数，`--max-steps` 是 Stage-2 gate 的最后期限，不是整个循环的硬
上限。默认 4090 脚本使用 `1200/200/1400`；若始终未进入 Stage 3，运行在
1400 停止；若最晚在 1400 获准进入 Stage 3，绝对循环上限为
`1400+200=1600`，从实际切换时刻给足 200 个 Stage-3 更新。

VMC 稳定化不裁剪局域能样本，也不删除能量尾部。训练 loss 使用同一批次
内同时中心化的 `(E_loc-mean)` 与 `(logψ-mean)`；共同复数归一化偏移被
消去，但梯度估计量不变。原有全局梯度裁剪继续保留，但“大梯度”本身不再
自动降学习率：只有连续裁剪与中度参数分布漂移同时出现，或者发生严重/
非有限漂移、support reset，才在下一步乘 0.5，最多退火 4 次。每个物理阶段
有独立控制器状态；Stage 1 的梯度尺度不会预先压低刚解冻的 NSA 参数，
Stage 3 的 0.25 基础缩放仍单独生效。最后一次可用退火先执行，若之后真实
漂移触发仍未解除才写入
`optimizer_stability_saturated=true`，此时应增加独立链/批量或评估
SR/自然梯度，不应把饱和当成收敛。

```text
--grad-clip 1.0
--lr-backoff-factor 0.5
--lr-backoff-patience 10
--max-lr-backoffs 4
--optimizer-stability-window 20
```

日志中的 `lr_*` 是本步实际使用值，`next_lr_*` 是下一步值；此外新增
`gradient_groups`（local/NSA/reference 的裁剪前范数）、`parameter_update`
（Adam 实际施加的总/分组相对参数改变量）、滚动
`gradient_estimator_variance_log_correlation`、逐步 exact fallback fraction、
局域参考退化标志、能量 5/50/95% 分位数、
naive 标准误和按持久链聚类的标准误。链聚类误差只用于训练期发现噪声和
伪独立样本，不能替代冻结参数长链的最终 MCMC 误差条。

训练结束后必须另起独立链做冻结评估，例如：

```bash
python evaluate_frozen_sampler_aware.py results_sampler_aware/checkpoint.pt \
  --seeds 101,202,303 --chains 64 --warmup-sweeps 100 \
  --draws 512 --sweeps-between 2 \
  --output results_sampler_aware/frozen_evaluation.json
```

四个 4090 训练数组任务都结束后，可用同一实验 ID 提交正式冻结评估数组：

```bash
export EXPERIMENT_ID=4x4-u4-stagewise-v731-exact-001
sbatch --account="$SLURM_ACCOUNT" nsanqs/scripts/evaluate_sampler_aware_4090_array.sbatch
```

训练结束时只可能得到 `optimization_qualified=true`，不会在短训练探针后直接
宣称生产合格。冻结评估默认拒绝 `optimization_qualified=false` 的检查点，并
核对 checkpoint 与评估器的源码哈希。仅用于调查失败运行时必须显式传
`--diagnostic-only`；此模式可读取未优化合格或旧 release 的 checkpoint，
但会强制 `production_qualified=false`。旧参数
`--allow-unqualified-checkpoint` / `--allow-code-hash-mismatch` 仍作为诊断别名
保留，不再代表可以放宽正式验收。

对 v7.2 的失败 checkpoint，先用同一组冻结链做成对控制（两个命令必须保持
seed/chains/warmup/draws 完全一致）：

```bash
DIAGNOSTIC_ONLY=1 ABLATE_NSA_RESIDUAL=0 \
  sbatch --account="$SLURM_ACCOUNT" nsanqs/scripts/evaluate_sampler_aware_4090_array.sbatch
DIAGNOSTIC_ONLY=1 ABLATE_NSA_RESIDUAL=1 \
  sbatch --account="$SLURM_ACCOUNT" nsanqs/scripts/evaluate_sampler_aware_4090_array.sbatch
```

第二组不是重新训练：它冻结 local backbone/reference，只把 NSA 的低秩更新和
标量相关残差严格切换为零，并显式走局域目标路径，避免“零残差仍经过低秩
determinant 数值路径”带来的伪差异。两份报告只能回答 NSA 残差在同一已训练
模型上改善还是损害能量、方差与混合，不能补发生产资格。

2×2/很小体系建议加 `--exact-local-energy`；大体系默认使用无偏 residual，
但会明确标记附加的项抽样噪声。报告分别给出每个独立评估 seed 和合并后的
energy IACT/ESS、rank-normalized split-R-hat、MC 标准误、seed 间离散与
ESS/s。正式判定要求每个 seed 以及合并轨迹对能量、log 概率、doublon 和交错
自旋都通过 ESS/R-hat，并同时通过逐链接受率、物理方差、虚部能量和冻结不变性；
只有报告中的 `qualification.production_qualified=true` 才能引用为正式结果。

至少三个独立训练 seed 可顺序启动：

```bash
python run_sampler_aware_multiseed.py \
  --seeds 42,43,44 --output-root results_sampler_aware_multiseed -- \
  --lx 4 --ly 4 --steps 1200 --chains 64 --batch-size 64 \
  --preflight-report .runtime/preflight.json
```

该工具同时改变训练 seed 与参考简并轨道 seed，并汇总每个 run；训练 seed
离散衡量优化/初始化可复现性，冻结评估 seed 衡量给定模型的 MCMC 误差，
两者不能互相替代。

设置 `--mcmc-diagnostic-sweeps 0` 可关闭探针，仅建议用于性能对照。轨迹
短于 `min-draws`、含非有限值、所有链为常量，或不同链分别卡在不同常量
时，诊断会返回明确的 unavailable 状态，而不会伪造 ESS 或 R-hat。训练期
探针不跨参数更新拼接能量序列；最终能量误差仍须由冻结参数独立长链评估。

## 6. 实现边界

当前版本是可以开始正式长运行的“正确性优先”基线：实现四态 site、复数
Local Backflow、共享投影二维 Geo-NSA、低秩 determinant lemma（含奇异
local determinant 的直接回退）、严格 delayed acceptance、持久链、参数
版本检查和分层无偏局域能。local/full 前向已严格拆分，只有第一阶段
通过或 residual 抽中的候选才运行 Geo-NSA；完整重算路径始终保留为 oracle。

精确混合提案、多样化初始化、批量局域能、成本分解、自适应 K、源码绑定
preflight 和生产资格判定已经实现。SMW 局部 inverse 更新、plaquette 专用
提案和稀疏 fused CUDA/Triton kernel 仍未实现；这些是后续性能扩展，不是
本次 4×4 正式运行的正确性前置条件，也不能把当前版本宣称为最终大体系
性能上限。
