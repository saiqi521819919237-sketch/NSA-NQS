# NSA-NQS 一〇七杯算力平台 Demo

本目录把冻结的 NSANQS dev5 科学代码迁移为一条可在中国科大本科生算力
平台复现的比赛工作流。核心数值算法未修改；原始 dev5 冻结包的历史源码 SHA-256 为：

```text
70cf5920518e0ebfc10e400fff08421bee72990e0b649f8b75ddb49ee35b67ce
```

公开候选版本因去除个人集群配置及调整参考文献说明，源码树哈希为：

```text
1c0d156c3049db3072e633f1aa08bd2fd2675bbcbc7df29a379388b175c3a5b8
```
旧版证据仍绑定历史哈希，不冒充公开版复现实验。

## 推荐展示方案

主 Demo 使用 `quick`：在 107 的一张 GPU 上从随机初始化开始，依次完成：

1. CUDA、数值正确性和正式 CLI preflight；
2. 2×2 Hubbard 精确对角化基准；
3. 4×4、半填充、`U/t=4` 的 48 步三阶段 VMC 训练；
4. 固定目标终态诊断、checkpoint、严格 JSON、能量曲线和中文报告。

`quick` 为比赛现场的端到端运行证据。它为了在有限时间内覆盖 Stage 1/2/3，
显式允许短程 ungated transition，因此报告必须标记为
`demonstration_only`，不能称为物理收敛或 production qualification。

历史 8×8 结果单独作为“外部大规模扩展”展示，不能冒充 107 运行。详细边界见
`HISTORICAL_EVIDENCE_CN.md`。

比赛截止日期、公开提交入口的边界和本包尚未完成的真实平台步骤见
`SUBMISSION_STATUS_CN.md`。

## 1. 平台环境

在 107 平台 Shell 中解压项目后执行：

```bash
cd /path/to/NSA-NQS-107-Cup-demo-v1-20260823
conda create -p "$PWD/.env" python=3.10 -y
conda activate "$PWD/.env"
python -m pip install --upgrade pip
```

先根据 107 当前 CUDA/驱动安装匹配的 PyTorch，再安装项目依赖。不要照搬旧
4090 集群的 CUDA wheel。安装后检查：

```bash
python -m pip install -r nsanqs/requirements.txt
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
```

正式作业必须在计算节点运行，不能在登录节点直接训练。

## 2. 提交顺序

先提交最小 smoke：

```bash
PYTHON_BIN="$PWD/.env/bin/python" \
  bash competition_107/submit_107.sh smoke 5090
```

smoke 通过后提交主 Demo：

```bash
PYTHON_BIN="$PWD/.env/bin/python" \
  bash competition_107/submit_107.sh quick 5090
```

如果 5090 紧张，也可使用官方允许的 A100 分区：

```bash
PYTHON_BIN="$PWD/.env/bin/python" \
  bash competition_107/submit_107.sh quick A100
```

可选的双 GPU 工程展示：

```bash
PYTHON_BIN="$PWD/.env/bin/python" \
  bash competition_107/submit_107.sh distributed 5090
```

它运行 6×6、两 GPU、20 步三阶段短验收，重点展示全局样本中心化、参数同步
和 rank-complete checkpoint，不授予物理资格。

完整 4×4 正式门控训练：

```bash
PYTHON_BIN="$PWD/.env/bin/python" \
  NSANQS_RUN_ID=107-evidence-seed42 \
  bash competition_107/submit_107.sh evidence 5090
```

`evidence` 使用 1200 步名义预算、Stage-2 最后期限 1400 步和至少 200 步
Stage 3。若墙时到达但已安全写出 checkpoint，用相同 `NSANQS_RUN_ID` 再次
提交即可恢复。它是否获得 optimization/production 资格只由输出报告决定，
不能预先承诺。

## 3. 资源字段

提交脚本只使用比赛官方公布的两个分区：

- `P107-RTX5090`，GPU 资源 `gpu:5090:N`；
- `P107-A100`，GPU 资源 `gpu:A100:N`。

官方 FAQ 说明目前未给出固定资源上限，只要申请合理即可；实际 GPU、内存、
QOS 和配额可能变化。若平台拒绝内存或时限参数，只调整
`NSANQS_MEMORY`、`NSANQS_CPUS_PER_GPU`、`NSANQS_TIME_LIMIT`，不要修改物理参数
来绕过验收。

## 4. 输出与比赛材料

每个作业写入：

```text
results_107/<run-id>/
  preflight-<job-id>.json
  benchmark_2x2-<job-id>.log
  training/
    history.json
    run_summary.json
    checkpoint.pt
    final_fixed_target_diagnostics.json
    numerical_events.json
  report/
    107_RUN_REPORT_CN.md
    107_RUN_EVIDENCE.json
    energy_curve.svg
```

只有报告中同时出现下面两行，才能把该次作业当作 107 平台运行证据：

```text
platform_execution_passed=true
source_identity_verified=true
```

`competition_evidence_passed` 是更严格的科学资格字段。`quick` 和
`distributed` 按设计为 `false`，不能为了比赛好看而改成 `true`。

## 5. 查询与归档

```bash
squeue -u "$USER"
tail -f logs_107/nsanqs-107-*.out
tar -czf nsanqs-107-run-$(date +%Y%m%d).tar.gz results_107 logs_107 competition_107
```

网页关闭或本地电脑关机不会终止通过 `sbatch` 提交的作业。

## 官方依据

- 比赛 FAQ：<https://www.teach.ustc.edu.cn/notice/notice-info/20384.html>
- 比赛通知：<https://www.teach.ustc.edu.cn/notice/notice-info/20247.html>
- 107 深度学习作业指南：
  <https://107.ustc.edu.cn/docs/guides/ai/deep-learning-homework/>
