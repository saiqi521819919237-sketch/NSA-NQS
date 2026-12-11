# NSA-NQS 多 GPU 实验分支说明

本目录的新增多 GPU 路径是基于 v7.3.1 的**隔离验证候选**。正式
`train_sampler_aware` 已接入：

1. 各 rank 保有独立 Markov 链，样本证据按 rank 顺序组成全局样本池；
2. VMC 能量中心、梯度归一化、方差与链聚类误差使用全局样本；
3. ESS/R-hat、阶段门控、普通恢复及并行温度回退使用同一个全局决定；
4. checkpoint 同时保存共享模型/控制器和每个 rank 的链、估计器及 RNG；
5. 多 rank resume 强制绑定 checkpoint SHA-256 和固定拓扑。

dev4 相对 dev3 只额外修复一个单进程 CUDA 身份比较问题：生产 preflight
中的普通单 GPU CLI smoke 会把设备分别表示成 `cuda` 与 `cuda:0`；两者现在
被视为同一张默认 GPU，而显式不同的 `cuda:N` 仍然 fail-closed。

dev5 进一步修复多 rank 正式 preflight 绑定：`cuda:0…N` 是各训练进程的
本地 ordinal，不再被误判成运行环境变化；但 Python、平台、PyTorch、NumPy、
CUDA、cuDNN 与 GPU 型号仍逐项严格一致，CPU/CUDA 类型不一致仍拒绝。

仍然不声称：

- 未通过 CUDA 验收时可用于正式生产；
- 短 6×6/8×8 测试可替代完整物理训练与冻结评估；
- 多 GPU 会降低单个 determinant/局域能量连通项的算法复杂度；
- 可以读取旧单卡 checkpoint 后改变 world size 继续跑。

旧的 `benchmark_sampler_aware_multigpu_training.py` 仍只是性能原型。新的
CUDA 验收必须运行正式训练入口，并检查 rank-complete checkpoint、全局诊断、
模型逐参数一致性和单进程零回归。

## 唯一允许的首轮入口

正式入口首轮只允许运行：

`scripts/verify_sampler_aware_formal_multigpu_test.sbatch`

提交时必须从外部传入经过本地审查的 `EXPECTED_SOURCE_SHA256`，并把项目放在
全新的开发目录。输出只允许位于该开发目录的
`.runtime/multigpu-dev-tests/<job-id>/` 下。

只有两 GPU 正式入口、全局恢复和保存/续跑全部通过并完成日志审查后，才运行
`run_sampler_aware_formal_6x6_multigpu_acceptance.sbatch`。6×6 的 20 步
验收通过后，才允许运行四 GPU 的
`run_sampler_aware_formal_8x8_multigpu_pilot.sbatch`。

## 6×6 benchmark 的边界

`scripts/benchmark_sampler_aware_6x6_multigpu.sbatch` 只是后续的短性能实验。
它当前从随机模型开始，首步也计入时间，所以不能代表已训练 6×6 波函数的
NSA 接受率、fallback 比例或正式加速倍数。该脚本不得在首轮自动提交。
