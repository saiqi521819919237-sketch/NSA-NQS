# NSANQS 训练历史与证据边界

## 冻结身份

- release：`NSA-NQS-SA-2026.07.29-stagewise-v7.3.1-multigpu-dev5`
- source SHA-256：
  `70cf5920518e0ebfc10e400fff08421bee72990e0b649f8b75ddb49ee35b67ce`
- 当前 107 竞赛包保留这一源码身份；新增文件均位于 `nsanqs/` 外。

## 已固化的工程证据

- Job 196114：2×GPU 全局中心化梯度契约通过；两 rank 参数一致。
- Job 196115：6×6 短对照观察到 1.7297× 双卡加速，工程基准而非正式训练。
- Jobs 196194/196195：CPU/Gloo 与 2×RTX 4090/NCCL 的 rank-complete
  checkpoint/resume 最终复验通过。
- Jobs 196184/196185：6×6 核心训练步从 14.7756 s 降至 7.5326 s，观察到
  1.9616× 加速和 98.1% 并行效率；这是 10 步随机初始化性能实验。
- Job 196212：8×8、4×RTX 4090、12 步三阶段接线短测完成；四 rank 参数
  最大差异为 0，未出现非有限数。它是工程验收，不是物理收敛。

上述 196xxx 原始 README/JSON/Slurm 日志保存在同一项目线的
`NSA-NQS-multigpu-v74-work/` 中。

## 8×8 科学结果（历史运行记录）

已完成的 dev5 8×8、半填充、`U/t=4` 训练记录为：

- training seed：42；
- 完成步数：1419；
- Stage 3：200 步；
- `optimization_qualified=true`；
- 冻结评估：3 个 evaluation seed、192 条链、98,304 个保留样本；
- full NSA：`E=-49.04023 ± 0.00894`，
  `E/N=-0.766254 ± 0.000140`；
- ablated：`E=-48.84739 ± 0.00945`；
- `ΔE=E_full-E_ablated≈-0.19284`，每格点约 `-0.00301`；
- 保守显著性约 `10.49σ`，3/3 evaluation seeds 同方向；
- 物理方差从约 8.2914 降至 7.4807，点估计改善约 9.78%；
- full NSA 冻结采样代价约为 ablated 的 2.04×。

严格边界：旧 full 报告部分 shard 的预采样恢复检查未达到当时的连续确认
协议，因此 `production_qualified=false`。最终 retained traces 的 R-hat/ESS
健康不能事后覆盖 fail-closed 证书规则。上述结论可以作为强消融证据，不可
写成“无 blocker 的 production certificate”。

本地竞赛包目前没有附带这批 8×8 checkpoint、12 个 full shards、12 个
ablated shards 和最终报告的完整字节闭包。因此在最终提交材料中：

1. 可以如实写为“历史外部大规模结果”；
2. 不得声称本包已对 8×8 原始文件重新做 SHA-256 验证；
3. 若能从原集群取回文件，应把原始报告、Slurm 日志和哈希清单作为附件；
4. 107 新运行报告必须独立保存，不能与物理所日志混为同一平台证据。

## 为什么仍适合参加 107 杯

比赛算力平台赛道允许学科应用和 AI for Science 自选题。主作品在 107 上完成
fresh 端到端运行后，平台使用是实质性的；物理所的 8×8 计算只是说明方法在
更大资源上的扩展上限。报告中明确区分两个平台，就不会把外部算力冒充为 107
算力。

