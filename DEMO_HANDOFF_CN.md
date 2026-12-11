# NSA-NQS v7.3.1 明日 Demo 交付说明

## 一句话结论

明天可以先做一个诚实、可复现的“机制证据 Demo”：现有 v7.3 seed-42 固定
checkpoint 上，full NSA 比 residual-ablated 的能量低 `0.032853`。把两边估计
得到的 MC 标准误代入 Cauchy 最坏协方差界后，保守 z 指标为
`3.279 > 3`。这表明清零已训练 NSA residual 会在这个固定目标上显著抬高能量，
但不等于 production-qualified，也还不是跨训练 seed 的最终结论。

## 已经修好的关键问题

1. 不再用非平稳的短训练窗口作为 NSA 贡献的唯一判断；增加冻结 full/ablated
   成对裁决。
2. 新冻结报告记录 checkpoint 文件 SHA-256 和完成步数。
3. Stage-3 恢复要求“证书 + full 原始报告 + ablated 原始报告”三项齐全，训练器
   现场重算证书；只允许替换唯一的 `improvement_ok` blocker。
4. Stage-3 从实际切换时刻得到完整预算，首个更新前写 Stage-2 边界 checkpoint。
5. 虚部能量改为逐 seed 与 pooled trace 的 `|mean| <= 1e-4 + 3*MC_SE`，同时
   强制 `MC_SE <= 0.005` 及 ESS/R-hat 合格；现有八项检查均在约
   `0.20--1.00 SE` 内，与零相容且达到精度上限。
6. 训练、评估和 CUDA 验证脚本统一了 Python/Conda 环境选择。
7. checkpoint 与三份外部证据 JSON 都从同一份不可变字节快照完成“解析 +
   SHA-256”，避免长作业期间路径被替换后出现内容与身份错绑。
8. Stage-3 正式证据硬性保持 `3σ / 3 seeds / 256 draws / ESS 0.30 /
   R-hat 1.05 / acceptance 0.05--0.95`，不能靠训练或比较 CLI 调松。
9. evaluation seed 限制在不会发生 PyTorch CPU RNG 别名的范围；相差
   `2**32` 的伪独立 streams 会被三层校验拒绝。
10. 每次正式 resume 都重新绑定当前机器的 preflight；requeue 或手动续跑会
    优先已有 Stage-3 checkpoint，不会回退到最初的 Stage-2 candidate。

Hamiltonian、波函数参数化、NSA residual、MCMC proposal、优化器和学习率均未
改变。本版修的是证据与状态机，不是为了让结果“看起来通过”而放宽物理门槛。

## 明天现场最稳的演示

直接打开：

```text
demo/generated/DEMO_RESULT_CN.md
```

若要现场重放，从项目根目录运行：

```bash
python3 demo/run_demo.py \
  /path/to/diagnostic_frozen_evaluation_full_nsa.json \
  /path/to/diagnostic_frozen_evaluation_nsa_residual_ablated.json \
  --output-dir demo_output
```

必须看到 `DEMO_EVIDENCE_PASS`。演示时按 `demo/README_DEMO_CN.md` 的五分钟顺序
讲，不直接投屏原始 JSON（其中有集群路径和运行 provenance）。

## 今晚若继续上集群

先只做目标 CUDA 环境 preflight；本机 CPU PASS 不能替代集群 CUDA PASS：

```bash
sbatch --account="$SLURM_ACCOUNT" nsanqs/scripts/verify_sampler_aware_cuda_test.sbatch
```

只有出现 release `NSA-NQS-SA-2026.07.23-stagewise-v7.3.1`、源码哈希
`96fde99388b41b558fa89fd22e482b72179053f75b72e88485078036352f81a5` 和
`CUDA_PREFLIGHT_PASS`，才提交一个新训练 seed 123：

```bash
export EXPERIMENT_ID=4x4-u4-stagewise-v731-pilot123
export PYTHON_BIN=/absolute/path/to/verified/conda/env/bin/python
sbatch --account="$SLURM_ACCOUNT" --array=1 nsanqs/scripts/run_sampler_aware_4090_array.sbatch
```

不要先跑四个 seed，也不要今晚直接上 6x6。若 seed 123 在 Stage-2 deadline 的
唯一 blocker 是 `improvement_ok`，再对其自动保存的
`checkpoint_stage2_evidence_candidate.pt` 做 full/ablated 冻结长链、生成证据并
恢复完整 Stage 3。详细命令见 `nsanqs/MODIFICATION_REPORT_V731_CN.md`。

## 本地验证记录

- Python 全包编译：PASS
- sampler-aware numerical verification：PASS
- CPU production preflight（schema v6）：PASS
- 外部证据真实 CLI 续跑：PASS（2 步边界 + 1 步完整 Stage-3 测试预算）
- 证书/原始报告现场重建与篡改拒绝：PASS
- checkpoint/JSON 同字节快照哈希绑定、RNG 别名与弱门槛负测：PASS
- Demo 正向证据：PASS
- 错误报告 SHA-256 负向测试：按预期拒绝
- 四个 Slurm 脚本 `bash -n`：PASS

## 仍然存在、不能隐去的边界

1. v7.3 旧报告没有 checkpoint 文件 SHA-256，因此只能用于明日诊断 Demo，不能
   直接推动旧 checkpoint 获得 v7.3.1 Stage 3 或 production 资格。
2. 当前贡献证据只来自一个训练 seed；需至少在新的 seed 123、456/789 中重复。
3. v7.3.1 尚未在目标 4090 CUDA 环境跑 preflight；正式提交前必须补做。
4. full NSA 的 ESS/秒成本约为 ablated 的 4.59 倍，且更常触发 PT。这是当前
   算法代价，后续要优化，但不影响明天展示“NSA residual 是否有贡献”的结论。
5. 还没有 6x6/8x8 尺寸结论；应先让 4x4 的新证据链完整闭环。
6. 报告哈希与现场重算用于防止错文件、旧版本和意外修改；它们不是带私钥的
   数字签名。正式科研归档仍应依赖集群权限、只读归档和独立 MANIFEST，不能把
   任意可写 JSON 当成对抗恶意篡改的密码学证明。
