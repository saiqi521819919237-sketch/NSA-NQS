# NSA-NQS v7.3 固定 checkpoint 成对诊断 Demo

> 这是诊断证据，不是 production qualification，也不是跨训练 seed 的算法胜负结论。

## 完整性与裁决

- full 报告 SHA-256：`93f0c47862ffd706a06ef9cd569ca1d9a07d763d4b8008e71f178184461c7667`
- ablated 报告 SHA-256：`b7ca56ea0470b946687236d502e94e46198a8c03dc9647e88a54396a3c3e9a32`
- 裁决：`nsa_contribution_demonstrated`
- 推断范围：`frozen_checkpoint_residual_ablation_within_one_training_run`
- 分析协议有效：`true`
- 两份原报告内部源码一致：`true`
- 与 v7.3.1 裁决器端到端源码一致：`false`
- 旧报告仅路径绑定：`true`
- 可直接驱动正式 Stage 3：`false`

旧 v7.3 报告没有 checkpoint 文件 SHA-256，报告与当前裁决器也不是同一源码身份；因此它只能支持诊断结论，不能被 v7.3.1 自动提升为正式资格。

## 主要物理结果

- full NSA：`E=-11.117416`
- ablated：`E=-11.084563`
- `ΔE=E_full−E_ablated=-0.032853`
- 独立 MC 近似：`z=4.636`
- 估计标准误下、未知跨作业协方差的 Cauchy plug-in 保守指标：`z_lower=3.279`
- evaluation-stream 敏感性检查：`t=3.955, df=2`
- 方差点估计相对变化：`-6.48%`（没有方差差误差条，不宣称显著）

| evaluation seed | full energy | ablated energy | full−ablated |
|---:|---:|---:|---:|
| 101 | -11.129791 | -11.081245 | -0.048546 |
| 202 | -11.111313 | -11.091032 | -0.020281 |
| 303 | -11.111144 | -11.081411 | -0.029733 |

## 采样质量与代价

- full energy R-hat：`1.000378`，ESS：`92819`
- ablated energy R-hat：`1.000278`，ESS：`94461`
- full NSA 的运行代价约为 ablated 的 `4.59×`
- full 固定目标恢复模式：`{'parallel_tempering': 2, 'single_temperature': 1}`
- ablated 固定目标恢复模式：`{'single_temperature': 3}`

## 可以与不可以说什么

可以说：在 seed-42 训练得到的这个固定 checkpoint 上，NSA residual 对变分能量有可辨识的正贡献，且 retained traces 混合健康。

不可以说：结果已经 production-qualified、NSA 已跨训练 seed 可重复、NSA 已战胜同算力重新训练的普通 NQS，或方差降低已经统计显著。
