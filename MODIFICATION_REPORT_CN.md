# NSA-NQS 采样感知实现：历史修改报告（截至 v7.2）

> 本文件保留旧版本审计记录，不是 v7.3.1 的运行说明。当前版本请阅读
> `nsanqs/MODIFICATION_REPORT_V731_CN.md` 和 `demo/README_DEMO_CN.md`。

## 修改目标

本轮不改变 Hubbard Hamiltonian、费米符号约定、Local Backflow/Geo-NSA
波函数形式或 VMC 梯度公式。修改集中在以下四个已确认问题：

1. `log_psi_local` 意外执行完整 Geo-NSA，导致 delayed acceptance 与
   residual sampling 没有真正减少昂贵调用；
2. complex64 下过宽的 determinant condition threshold 会造成百分比级
   low-rank determinant 误差；
3. Stage 3 按固定步数无条件进入，且没有降低学习率；
4. 缺少在线 exact residual 审计、虚部能量、真实调用量和 reset 诊断。

v7.1 追加处理了目标 RTX 4090 上确认的数值兼容问题：2×2 病态构型中，
GPU complex64 direct/low-rank `slogdet` 相对 CPU complex128 oracle 的误差
达到 `10^-3`，而 GPU complex128 与 CPU complex128 一致到 `10^-12`。
原始逐构型诊断显示全部超出 `3e-5` 的振幅/相位误差均被现有 determinant
fallback 捕获；4×4 的 128 个生产尺度样本无 fallback，最大合并误差为
`8.1e-6`。因此本轮仅修复病态 fallback，不改变健康生产路径。

v7.1.1 进一步修复 GPU preflight 暴露的验证器设备边界：独立 ED 解在 CPU
complex128 上，而按模型构型构造的 Hamiltonian 位于 CUDA；旧比较直接调用
`torch.allclose` 会因 device mismatch 中止。现在仅在独立 oracle 比较边界
将两者 `detach` 并规范化到 CPU complex128。`exact_hamiltonian_matrix` 本身
仍跟随输入设备，以免破坏后续 GPU VMC 梯度有限差分验证。

v7.2 针对实际 4×4 日志中“短探针混合不合格、Stage 3 长期裁剪、阶段延迟
吞掉最终联合优化预算”的系统性风险做了闭环修复。若计划诊断步的阶段门明确
包含采样健康阻塞，训练冻结当前波函数，先以 sweep 边界轨迹执行带连续通过耐心值的有界恢复，
必要时再启用保持严格 Hastings 校正的并行回火；仍失败就保全 checkpoint 并
以 `sampler_blocked` 停止。名义总步数、硬上限和 Stage 3 最少步数现在彼此
独立。训练只能签发 `optimization_qualified`，正式 `production_qualified`
必须由三个独立冷启动冻结长链共同通过物理量 ESS/R-hat、逐链接受率、方差、
虚部能量、参数不变性和源码身份检查后签发。

## 已完成修改

- 新增 `LocalForwardState`，严格拆分 `forward_local` 与
  `complete_with_nsa`；Stage 1 reject 不再运行 Geo-NSA。
- 局域能 baseline 对全部 connected terms 只计算 local ratio；仅对抽中的
  unique residual terms 运行 full NSA。
- `full_nsa_evals`、`local_ratio_evals`、`full_ratio_evals` 与 audit full
  ratios 分别计数。
- low-rank determinant lemma 使用 dtype-aware condition threshold；v7.1 将
  complex64 的高条件数样本统一批量构造完整矩阵，并在 complex128 中批量
  执行 direct `slogdet`，再回到生产输出 dtype。网络前向不重新执行，梯度
  仍可通过精度转换回传。
- surrogate calibration 记录 local reference 的可靠性与中位幅度；local
  denominator 不安全时精确回退。
- 参数更新导致链落到零振幅支持外时，记录 chain reset 并执行完整 warmup。
- OBC 邻域使用显式 mask，避免重复低编号邻居造成边界偏置。
- Stage 3 默认要求 Stage 2 gate：改善显著性、在线 exact audit、真实昂贵
  调用率、route entropy 与 selected-block coverage 全部合格。
- Stage 3 默认将 local/NSA/reference 三组学习率同时缩放到 0.25 倍；参考
  轨道使用独立学习率。
- 新增虚部能量、梯度实际缩放、determinant fallback fraction、route 与
  audit 诊断。

## 逐链采样诊断补充

- 新增 chain-aware sample batch，训练样本现在携带明确的 chain ID，并记录
  每条链在 batch 中贡献的样本数。
- sampler 为每条链分别累计 proposal、self-loop、Stage 1 pass、Stage 2
  accept 和 full NSA 调用量；日志报告逐链接受率及最差链。
- 默认每 20 步在参数完全固定期间运行 4 个诊断 sweep；在每个 proposal
  round 后记录 `log_probability`、doublon 数与 staggered spin。4×4 上对应
  64 draws/chain。
- IACT/ESS 使用包含链间方差的 Geyer 初始正、单调序列；分离的链不会再
  得到虚假的高 ESS。R-hat 使用 rank-normalized split 与 folded 版本。
- 短链、非有限轨迹、全常量轨迹以及不同链分别卡死的轨迹均返回明确的
  unavailable 状态；所有字段保持严格 JSON 可序列化。
- 训练期间不跨 optimizer update 合并轨迹，因为参数变化会破坏平稳目标
  分布假设。最终能量 IACT/ESS/R-hat 仍留给后续冻结模型独立长链评估。

## 自适应采样与持久链恢复补充

- 训练样本间 sweep 数由固定目标逐链探针反馈控制，并设置 1–8 的硬边界与
  连续良好两次才下调的滞回，避免一步好坏造成来回振荡。
- 探针原始轨迹以 proposal round 计时；控制器显式换算为 sweep 尺度 ESS，
  避免量纲不一致把 sweep 永久推到上限。跨链 split-R-hat 仍单独约束。
- 参数更新前后在同一批持久构型上测量中位数中心化的 `log|psi|^2` 变化，
  同时报告稳定计算的重要性重加权 ESS fraction；共同归一化偏移被消去。
- 轻微漂移保留链并按当前 sweep rejuvenate，中等漂移至少执行两个 sweep，
  严重/非有限漂移或真实支撑 reset 执行完整 warmup。
- 当 `batch_size < num_chains` 时，链 ID 采用循环公平选择，不再永久只取前
  几条链；reset 也新增逐链累计计数。
- 控制器连续三次在最大 sweep 仍不合格时记录 `saturated_unresolved`，不会
  将“已经尽力”写成“已经收敛”。

## 物理阶段控制器补充

- 固定阶段步数改为最短检查下限；Stage 1 未通过稳定性、方差、逐链采样
  健康和零 reset 条件时不会进入 Stage 2。
- 门控探针必须与当前模型 `parameter_version` 一致，参数更新前的旧诊断
  即使数值好看也不能用于切换。
- Stage 1→2 时验证 NSA 输出头为零、所有相关参数有限且两个低秩 V 因子
  非零，避免零乘零造成首步梯度死亡。
- Stage 2 开头增加可配置的 exact full-local-energy 正确性窗口；窗口结束
  后才使用随机 residual 并积累在线 exact audit。
- NSA 门新增 no-regression 约束：能量/方差至少一项显著改善时，另一项也
  不得显著恶化；采样健康、support reset、路由和昂贵调用率持续参与门控。
- 所有门控均输出 `blocking_criteria`、证据版本、阶段年龄和实际转换记录；
  预算耗尽时保持原阶段并报警，不会悄悄放宽标准。

## VMC 优化稳定性与可观测性补充

- VMC surrogate 同时中心化局域能与 `logψ`；这消除共同复数归一化偏移的
  数值抖动，同时保持样本梯度不变。没有裁剪局域能或删除尾部样本。
- 保留全局梯度裁剪，但修正了“连续裁剪就必然退火”的错误工程假设。成对
  64/128 实验显示梯度范数与估计量方差强相关，而参数漂移仍可温和；现在
  只有连续裁剪与中度目标分布漂移共同出现，或严重/非有限漂移、support
  reset 出现时才执行 0.5 倍退火。
- Stage 1/2/3 分别保存独立稳定状态。Stage 1 的大梯度不再把 Stage 2 刚
  解冻的 NSA 分支预先压到极低学习率；恢复检查点时完整保存各阶段窗口。
- 最后一次允许的退火不会立刻误报饱和；只有用尽退火后下一次真实漂移触发
  仍存在才记录 `optimizer_stability_saturated`。
- 新增 local/NSA/reference 三个参数组的裁剪前梯度范数、滚动梯度中位数、
  梯度突增倍数与 log(梯度范数)-log(估计量方差) 相关系数。全部仅诊断，
  不裁剪局域能、不删除长尾样本。
- 新增逐步（非累计）connected/local/full ratio、exact fallback、audit
  计数和 fallback fraction，能直接识别控制变量何时退化为 exact 路径。
- 新增局域能有限性前置失败、尾部分位数、naive 标准误和按持久链聚类的
  标准误；后者防止把同一链的重复样本全部视为独立。
- `lr_*` 与 `next_lr_*` 分开记录，避免退火发生时日志把下一步学习率误写成
  本步实际学习率。

## 2×2 精确对角化物理基准补充

- 新增 sampler-aware 固定自旋扇区 ED，不再调用旧版会去重 2×2 周期重复
  键的 Hamiltonian；ED、局域能和训练共享同一 `H[current,new]` 约定。
- 36×36 复 Hermitian 矩阵报告 Hermiticity residual、基态残差、简并度、
  基态多重态上方 gap、doublon 和交错自旋平方。
- 加入独立解析极限：2×2 PBC、U=0 的 E0=-8；t=0 时 U=+4 的 E0=0、
  U=-4 的 E0=-8，以识别小格点键计数或相互作用符号错误。
- 完整枚举模型波函数并验证变分上界、能量虚部、方差、局域能恒等式和
  基态子空间 overlap；2×2 训练 manifest 自动嵌入此基准。
- 简并基态不报告依赖任意本征向量基选择的观测量，相关字段显式为 null。
- ED 进一步发现原 `eigh` 简并基选择使 2×2、U=4 初始化态与唯一基态近乎
  正交；现对部分占据费米面简并子空间做 seed 控制、答案无关的正交/酉
  旋转，并为上下自旋使用不同派生种子。U=0 仍保持精确基态，U=4 overlap
  从约 `2e-17` 恢复为有限值。

## 检查点、冻结长链与多 seed 补充

- schema-v8 检查点原子保存模型/Adam、参数版本、完整持久链与 sampler RNG、
  estimator RNG/计数、阶段门、LR/sweep 控制器、固定校准集和全局 RNG。
- 审计发现仅保存链构型不足以保证逐位续跑：重新批量计算 live-chain
  `logψ_local/full/surrogate` 可产生不同舍入并改变临界接受判据。v3 因此
  原样保存这些缓存及参数版本；旧 v2 保持物理目标正确但明确不承诺 bitwise。
- `--resume` 恢复所有上述状态；阶段最短窗口沿用原计划，`--steps` 解释为
  新的总目标。在相同阶段计划下，中断 2 步再恢复到 4 步与不间断 4 步的
  物理/优化/链/RNG 状态逐位一致；墙钟与冷启动性能缓存统计明确排除。
- 新增冻结参数独立长链工具：每个 seed 从新链 warmup，在单一参数版本下
  保留逐链 energy/doublon/staggered-spin/log-probability 轨迹。
- 每 seed 和合并链均报告 IACT/ESS、rank split-R-hat、MC 标准误、seed 间
  标准误与 ESS/s；不会把训练期跨参数能量序列拿来计算最终误差条。
- 冻结检查同时验证所有参数张量指纹和固定合法构型上的 full `logψ`；允许
  重新校准只影响效率的 surrogate buffer，但目标波函数变化会立即失败。
- 新增独立训练多 seed 启动/汇总工具；训练 seed 离散与 MCMC 评估 seed
  离散分别报告，避免混为同一种误差。

## 等价性能优化补充

- 新增容量有界的 connected-move LRU；键是完整四态构型，值只保存对角项
  和紧凑跃迁元数据，命中时重新构造候选。默认容量从初稿 4096 收紧到
  256，避免大体系保存 `cache × connected × sites` 个整构型张量。
- Stage 1 local、Stage 2 full 和训练 `logψ` 均可先按构型精确去重，再用
  inverse mapping 恢复原样本顺序与重数；数值、接受判据与 VMC 梯度已有
  oracle 等价回归。随机 residual 抽样没有被错误共享。
- `full_nsa_requests` 记录逻辑请求，`full_nsa_evals` 记录去重后的实际 NSA
  构型数；local/full unique fraction、cache 命中率/淘汰/存储 move 数进入
  训练与冻结评估报告。
- 四路 CPU 基准把缓存和去重分离。4×4、16 链、单线程的 5 次中位数中，
  仅缓存相对无优化为约 `1.25×`，缓存+去重约 `1.24×`；此工作负载没有
  重复候选，去重边际约 `0.995×`。2×2 重复候选负载中，缓存+去重相对
  无优化约 `1.62×`、相对仅缓存约 `1.07×`。四组最终链均逐元素一致。
- 没有冒险加入 SMW：Local Backflow 的局部层会传播受影响行；在建立并
  验证完整 affected-row/inverse oracle 前，直接套 determinant inverse
  更新可能改变波函数。当前完整重算仍是正确性 oracle。

## 正式运行安全与可追溯性补充

- 正式入口要求源码哈希绑定的 preflight PASS 报告；preflight 在子进程中
  执行 smoke 和完整数值验证，改动源码后旧报告自动失效。
- 新任务拒绝复用非空输出目录；manifest 记录代码、物理、实验配置和运行时
  指纹，所有 JSON 使用严格格式，非有限诊断转成 `null` 而不是 NaN token。
- schema-v8 原子检查点加入运行状态、自适应残差控制器、混合提案和初始化
  来源。SIGUSR1/SIGTERM/SIGINT 只在安全步边界保存并以状态 99 退出。
- `run_summary.json` 明确列出优化资格和阻塞原因；未验证、Stage 3 预算不足、
  门控未通过、非有限值或控制器饱和都不能得到
  `optimization_qualified=true`。冻结评估默认拒绝不合格检查点；训练过程本身
  永远不直接签发 `production_qualified=true`。
- 历史入口默认拒绝直接执行；只有显式设置 `NSANQS_ALLOW_LEGACY=1` 才能
  用于旧结果复现，并会打印非生产警告。
- 交付版本固定为 `NSA-NQS-SA-2026.07.21-stagewise-v7.2`；manifest、provenance、
  schema-v4 preflight 与 4090 Slurm 数组脚本共同校验版本。脚本拒绝缺少
  `RELEASE_ID.txt` 的源码树，避免再次运行旧压缩包。

## 自适应局域能与成本核算补充

- residual K 根据 exact audit 估计的附加噪声在 8–128 内带滞回调整；当所需
  K 接近典型全连通项成本时自动切换 exact，达到上限仍不合格则阻止资格。
- 候选局域能使用批量 local/full 前向，保留逐项实现作 oracle；随机抽样顺序、
  estimator/audit RNG、计数和 audit 记录已有逐位等价测试。
- `StepCostLedger` 分解采样、local stage、NSA stage、局域能各部分、反向、
  优化器和缓存重建；CUDA 使用 event，在汇总点统一同步。

## 强混合提案与过分散初始化补充

- 默认固定混合 Hamiltonian hop、spin exchange、doublon-hole pair 和周期平移；
  每次接受校正使用完整混合分布的精确 `q(x→x')/q(x'→x)`。
- 无合法分支作为显式 self-loop；逐核记录 proposal、self-loop、Stage 1 通过
  和 Stage 2 接受率，避免总接受率掩盖某个提案分支失效。
- 初始持久链覆盖随机、最小/最大 doublon、Néel/反 Néel 及周期平移，且在
  不平衡自旋、过半填充和 OBC 扇区逐一验证粒子数与可行 doublon 极值。
- 提案概率先用枚举 oracle 验证，再换成闭式概率和紧凑 move descriptor；
  8×8、含 t' 的本机 CPU 微基准由约 14.4 ms/提案降至约 0.86 ms/提案。

## 已执行验证

```text
Python syntax compilation                         PASS
sampler-aware smoke tests                        PASS
2x2 numerical verification                      PASS
split low-rank vs direct full determinant        PASS
ill-conditioned c64 fallback vs c128 oracle      PASS
complex128 fallback finite-gradient regression  PASS
CPU-ED/CUDA-Hamiltonian comparison boundary      PASS
delayed-acceptance detailed-balance residual     PASS
mixed-proposal finite-state stationarity         PASS
proposal row-normalization/reversibility         PASS
diverse-init sector/extreme-doublon checks       PASS
stochastic residual unbiasedness                 PASS
residual variance 1/K integration regression     PASS
adaptive residual-K/exact-cost fallback          PASS
VMC gradient vs exact-enumeration finite diff    PASS
actual Geo-NSA call counter vs sampler counter   PASS
IID / AR(1) IACT-ESS calibration                 PASS
separated / constant / short-chain rejection    PASS
rank-R-hat translation-invariance regression    PASS
chain-ID mapping and fixed-version probe         PASS
strict JSON diagnostics serialization           PASS
parameter-drift normalization invariance         PASS
adaptive increase/decrease/saturation tests      PASS
partial-batch fair chain rotation                PASS
post-update cache rebuild/rejuvenation test      PASS
Stage-1 stable/trending/stale-probe gate tests   PASS
Stage-2 no-regression/exact-window gate tests    PASS
gated state-machine transition integration      PASS
centered VMC loss shift/gradient invariance      PASS
stage-local drift-conditioned optimizer backoff PASS
per-step fallback and chain-cluster diagnostics PASS
2x2 U=0/atomic analytic ED limits              PASS
Hermiticity/residual/variational/local-E checks PASS
2x2 training-manifest ED integration             PASS
schema-v8 exact physical checkpoint determinism  PASS
tempered delayed-acceptance ratio identity       PASS
bounded fixed-target/PT recovery invariants      PASS
gate-aware Stage-3 budget qualification          PASS
formal frozen production certificate +/- tests  PASS
applied optimizer update-norm diagnostics        PASS
independent frozen-chain multi-seed diagnostics  PASS
frozen parameter/target-wavefunction invariant  PASS
independent training multi-seed runner           PASS
compact connected-move cache oracle equivalence PASS
compact move-descriptor vs tensor oracle         PASS
proposal/training dedup value and gradient match PASS
batched/sequential local-energy bitwise oracle   PASS
strict JSON/preflight/source-hash guards         PASS
4-way 4x4/2x2 performance equivalence benchmark PASS
20-step diagnostic overhead microbenchmark      10.8%
4x4 exact-local-energy smoke run                 PASS
4x4 stochastic residual + online exact audit     PASS
```

短 4x4、K=4、100% audit 运行中，在 NSA 非零后观察到的累计 residual 误差为：

```text
real mean error = 2.67e-4, standard error = 3.88e-4
imag mean error = -1.19e-4, standard error = 3.84e-4
```

这只验证短程无偏审计通道，不是收敛能量或最终物理结论。

## 正式运行顺序

```bash
python preflight_sampler_aware.py --device cpu --output .runtime/preflight.json

python run_sampler_aware.py --lx 4 --ly 4 --steps 50 \
  --chains 32 --batch-size 64 --exact-local-energy \
  --preflight-report .runtime/preflight.json \
  --output-dir results_sampler_aware_exact_audit

python run_sampler_aware.py --lx 4 --ly 4 --steps 1200 \
  --max-steps 1400 --stage3-min-steps 200 \
  --chains 64 --batch-size 64 --residual-samples 32 \
  --preflight-report .runtime/preflight.json \
  --output-dir results_sampler_aware_production_001
```

正式物理结果不要使用 `--allow-unverified-run`、`--allow-ungated-stage2` 或
`--allow-ungated-stage3`。训练结束先检查 `run_summary.json` 中
`optimization_qualified=true`，再运行冻结评估；最终必须检查
`frozen_evaluation.json` 中 `qualification.production_qualified=true`。

## 明确保留的边界

以下项目尚未实现，因此本版本仍是正确性优先基线，而不是大体系最终性能版：

- determinant inverse / SMW 局部行更新；
- plaquette 专用 proposal；doublon-hole、spin exchange 和周期平移混合已实现；
- 批量 connected-move kernel 与 fused sparse CUDA/Triton；
- 更大体系上实际执行足够长的冻结链与至少三个生产训练 seed（工具已实现，
  当前交付只完成短程功能验证）。

Stage 2 gate 对逐步能量窗口做了自相关时间修正，但它仍是训练期安全筛选，
不能替代冻结参数、独立长链得到的论文级误差条。

在进入 6x6 前，应先完成 4x4 exact audit 与至少三个 seed 的冻结模型评估；
之后按 `4x4 -> 6x6 -> 8x8` 逐级扩展。
