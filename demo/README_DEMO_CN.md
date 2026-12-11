# 明日 Demo：五分钟演示顺序

本 Demo 只展示已经完成的 v7.3 固定 checkpoint 成对诊断。它不连接集群、不重新
训练、不读取 checkpoint 权重，也不会显示用户名、节点名、Slurm Job ID 或远程
绝对路径。

## 1. 准备两份原始报告

需要以下两个文件，文件名可以改变，但字节内容和 SHA-256 必须一致：

```text
full NSA  93f0c47862ffd706a06ef9cd569ca1d9a07d763d4b8008e71f178184461c7667
ablated   b7ca56ea0470b946687236d502e94e46198a8c03dc9647e88a54396a3c3e9a32
```

## 2. 一条命令生成脱敏证据

从解压后的项目根目录运行：

```bash
python3 demo/run_demo.py \
  /path/to/diagnostic_frozen_evaluation_full_nsa.json \
  /path/to/diagnostic_frozen_evaluation_nsa_residual_ablated.json \
  --output-dir demo_output
```

终端必须出现：

```text
DEMO_EVIDENCE_PASS
classification=nsa_contribution_demonstrated
```

然后打开 `demo_output/DEMO_RESULT_CN.md`。该文件是脱敏的，可直接投屏。

## 3. 推荐讲述顺序

1. 两份输入先做 SHA-256 身份验证，任意一字节改变都会拒绝。
2. full 与 ablated 来自同一固定模型、同一组三个 evaluation seeds、相同链数、
   draws、warmup 和 exact local energy；唯一物理差异是 NSA residual 是否清零。
3. `ΔE=−0.032853`；独立 MC plug-in 指标为 `4.636`。即使不假设两个作业
   独立，把估计得到的标准误代入未知协方差的 Cauchy 最坏上界，保守 z 指标仍为
   `3.279 > 3`。它不是已知精确方差下的数学定理式下界。
4. 三个 evaluation streams 的差值方向一致；方差点估计下降 6.48%，但没有
   方差差误差条，所以不宣称方差下降显著。
5. 两边 retained traces 的 R-hat 约为 1.000、ESS 很高；full NSA 代价约为
   ablated 的 4.59 倍，且更常需要 PT 恢复。
6. 最后明确边界：这是一个训练 seed、一个固定 checkpoint 的机制证据，不是
   production qualification，也不是跨训练 seed 的最终算法结论。

## 4. 明天不要现场做的事

- 不要现场排队跑 10 小时训练；
- 不要用 64 draws 的短回放重新计算 3σ；
- 不要直接展示原始 JSON，其中包含远程路径和运行时 provenance；
- 不要把 `production_qualified=false` 隐去；应解释旧报告没有 checkpoint 文件
  SHA-256，且报告源码属于 v7.3、当前裁决器属于 v7.3.1，所以端到端身份检查
  有意拒绝把它自动升级为正式 Stage-3 证书。

## 5. Demo 后的正式运行

v7.3.1 新训练生成的冻结报告会记录 checkpoint SHA-256。只有 full/ablated
报告、源码、训练 seed、参数版本、完成步数和全部采样质量检查一致，成对证据
才会得到 `stage2_transition_authorized=true`，并且只能替换在线 gate 唯一失败的
`improvement_ok`，不能覆盖 route、audit、sampler health、support 等安全项。
