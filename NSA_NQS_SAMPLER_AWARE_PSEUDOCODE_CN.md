# NSA-NQS 大体系采样感知架构：详细伪代码与实现规格

版本：v1.0-design-freeze  
状态：设计定档，尚未实现  
目标体系：二维 spinful Hubbard，优先支持 8×8、12×12、16×16，并为 16×32/32×32 保留扩展路径  
核心方案：Local Backflow + Low-Rank Geo-NSA Residual + Delayed-Acceptance VMC + Control-Variate Stochastic Local Energy

---

## 0. 文档用途

本文档是后续编码的直接蓝图，规定：

1. 第一版必须实现的模块、接口和数学不变量；
2. 波函数、Geo-NSA、缓存、采样器、局域能和训练器如何连接；
3. 每个关键算法的详细伪代码；
4. 哪些步骤必须保持严格无偏和详细平衡；
5. 编码前后的单元测试、数值测试和性能门；
6. 第一版明确不实现哪些高风险扩展。

本文档不直接修改当前 `nsanqs` 源代码。编码阶段必须按“先正确、后缓存、再稀疏内核”的顺序推进。

---

## 1. 冻结后的总体决定

### 1.1 主波函数

对每个自旋扇区 `sigma in {UP, DOWN}`，定义完整轨道矩阵：

```text
F_full_sigma(config)
    = F_local_sigma(config)
    + U_nsa_sigma(config) @ transpose(V_sigma)
```

维度约定：

```text
F_local_sigma : [n_sites, n_sigma]
U_nsa_sigma   : [n_sites, rank]
V_sigma       : [n_sigma, rank]
```

从当前组态中取出该自旋的占据位置：

```text
occ_sigma = sorted occupied sites of spin sigma
M_full_sigma = F_full_sigma[occ_sigma, :]   # [n_sigma, n_sigma]
```

完整波函数：

```text
log_psi_full(config)
    = C_local(config)
    + C_nsa(config)
    + logdet(M_full_up)
    + logdet(M_full_down)
    + complex_log_unit_phase(basis_reorder_phase(config))
```

其中：

```text
C_local = J_local + i * phase_local
C_nsa   = delta_J_nsa + i * delta_phase_nsa
```

实际计算始终使用复数 `log_psi`，不直接计算可能上溢或下溢的 `psi`。

### 1.2 便宜代理波函数

两阶段采样和局域能控制变量使用：

```text
log_psi_local(config)
    = C_local(config)
    + logdet(M_local_up)
    + logdet(M_local_down)
    + complex_log_unit_phase(basis_reorder_phase(config))
```

它不是另一个物理答案，而是完整波函数中可快速局部更新的骨架。

注意：`psi_local` 可能有 determinant 零点，而完整低秩修正后的 `psi_full` 在同一组态上可能非零。因此 delayed acceptance 不得直接把 `|psi_local|^2` 当作可能为零的初审分布，必须构造严格正的辅助密度：

```text
log_pi_surrogate(config)
    = logaddexp(
        2 * Re(log_psi_local(config)),
        log_surrogate_floor
      )
```

`log_surrogate_floor` 在每个参数版本开始时校准一次，并在该参数版本的全部 MCMC 转移中固定。它只影响筛选效率，不改变最终目标 `|psi_full|^2`。

### 1.3 NSA 的角色

NSA 不负责每个 proposal 的全部波函数计算。它只负责：

1. 生成低秩全局轨道修正 `U_nsa`；
2. 生成轻量全局复相关修正 `C_nsa`；
3. 在两阶段采样通过便宜初审后才被调用；
4. 在局域能中只对抽中的残差 hopping 项被调用；
5. 后续可选地作为 AR 全局 proposal 网络，但不属于 v1 必须项。

### 1.4 第一版成本模型

记：

```text
N       = site 数
N_e     = 单个自旋扇区的粒子数，通常与 N 同阶
a       = 一次局部 proposal 影响的 Slater 行数，v1 中应为 O(1)
r       = NSA 低秩 rank，固定小数
B       = plaquette block 数
K       = 每个样本抽取的 full-NSA residual hopping 数
P1      = delayed acceptance 第一阶段通过率
M_conn  = 一个组态的 Hamiltonian connected hopping 数，通常为 O(N)
```

关键路径的量级：

```text
直接重算 determinant             O(N_e^3)
cached local row update          O(a * N_e^2 + a^3)
low-rank determinant lemma       O(N_e^2 * r + r^3)
Geo-NSA local branch             O(N * z_local * d)
Geo-NSA compressed block branch  O(B^2 * d)
Geo-NSA selected branch          O(N * selected_sites * d)
Q/K/V 与 FFN投影                 O(N * d^2)
```

其中 `selected_sites = selected_blocks * block_area`，由 `max_block_side` 限制；不能让 block side 随体系无限增大，否则 selected branch 会重新滑向二次复杂度。compressed branch 的 `B^2` 在 16×16/16×32 仍很小；若未来它成为 32×32 以上的实测瓶颈，再升级为两级 block hierarchy，不在 v1 提前增加复杂度。

单个优化步骤的近似成本结构：

```text
sampling_cost
    ~= num_proposals * [T_local_stage + P1 * T_full_NSA_stage]

local_energy_cost
    ~= num_samples * [M_conn * T_local_ratio + K * T_full_NSA_ratio]

total_step
    ~= sampling_cost + local_energy_cost + T_logpsi_backward + T_optimizer
```

所以本方案不预设 attention 一定是最大瓶颈。NSA 的稀疏化只降低 `T_full_NSA_stage`；delayed acceptance 降低它被调用的次数；局域能残差抽样把 full ratio 次数从 `M_conn` 降为 `K`；proposal mixture/可选 AR 则改善产生一个有效独立样本所需的 sweep 数。最终按 profiler 的真实占比决定优化顺序。

### 1.5 参数量控制原则

```text
共享三分支 Q/K/V，而不是三套投影；
GQA 让多个 query heads 共享少量 K/V heads；
NSA 只输出 U_nsa[N, r]，不输出完整修正[N, N_e]；
V_sigma[N_e, r] 是小型全局方向矩阵；
compressed branch 直接汇聚已投影 K/V，不增加独立压缩网络；
v1 不引入 MoE，也不靠堆深度获得效果。
```

低秩 `r` 是明确的表达力旋钮：先用 `4/8/16` 做消融；只有能量、方差与 ESS/s 都证明 rank 不足时才增加，不能先把 rank 做大再讨论效率。

---

## 2. 范围边界

### 2.1 v1 必须实现

```text
[MUST] 四态 site token：EMPTY / UP / DOWN / DOUBLE
[MUST] 固定 N_up、N_down 的合法组态与 proposal
[MUST] 二维晶格 geometry、PBC/OBC、NN/NNN hopping
[MUST] 正确 Fock ordering 和 fermionic hopping sign
[MUST] Local Backflow 骨架
[MUST] 共享 Q/K/V 的二维 Geo-NSA residual
[MUST] 低秩 U @ V^T 轨道修正
[MUST] complex logdet 和 determinant lemma
[MUST] 每条链的局部缓存和 determinant inverse
[MUST] Sherman-Morrison-Woodbury 局部 ratio
[MUST] 两阶段 delayed-acceptance MCMC
[MUST] 多 proposal kernel 的混合框架
[MUST] local-energy 控制变量 + NSA 残差抽样
[MUST] persistent chains
[MUST] 参数版本化和缓存失效机制
[MUST] 完整 profiler / CostLedger
[MUST] 小体系 exact tests
```

### 2.2 v1.5 可选，但接口要预留

```text
[OPTIONAL] causal Geo-NSA AR 全局 proposal
[OPTIONAL] parallel tempering
[OPTIONAL] K=2 多 determinant
[OPTIONAL] Pfaffian-backflow 独立确认器
[OPTIONAL] FiLM Hamiltonian conditioning
[OPTIONAL] 真正 fused sparse CUDA/Triton kernel
[OPTIONAL] MARCH / MinSR 高级优化器适配
```

### 2.3 第一版明确不做

```text
[OUT] MoE
[OUT] foundation model / 跨尺寸统一训练
[OUT] NSA 输出完整 n_sites × n_electrons 轨道矩阵
[OUT] 每个 MCMC proposal 都运行完整 NSA
[OUT] 未经验证的异步 stale-parameter sampler
[OUT] 近似接受规则或破坏详细平衡的并行链内更新
[OUT] 将 d-wave、s-wave、stripe 直接编码进主波函数
[OUT] 同时改变 sampler、optimizer、ansatz 后宣称单因素收益
```

---

## 3. 物理与记号约定

### 3.1 基本量

```text
Lx, Ly        : 晶格尺寸
N             : n_sites = Lx * Ly
N_up, N_down  : 固定自旋粒子数
config        : [N]，每个元素是四态 site state
lambda_H      : Hamiltonian 参数，如 U/t, t'/t, twist, boundary
rank          : NSA 低秩修正的秩，v1 默认 8
```

### 3.2 四态编码

```text
EMPTY  = 0  -> (n_up=0, n_down=0)
UP     = 1  -> (n_up=1, n_down=0)
DOWN   = 2  -> (n_up=0, n_down=1)
DOUBLE = 3  -> (n_up=1, n_down=1)
```

必须提供无歧义的双向转换：

```text
site_state_to_bits(state) -> (n_up, n_down)
bits_to_site_state(n_up, n_down) -> state
config_to_spin_occupations(config) -> occ_up, occ_down
spin_occupations_to_config(occ_up, occ_down) -> config
```

### 3.3 Fock 基顺序

全项目冻结一种 canonical ordering，例如：

```text
(site0, up), (site0, down), (site1, up), (site1, down), ...
```

所有模块必须共享这个顺序：

```text
Hamiltonian hopping sign
spin-separated determinant sign
symmetry operation sign
ED basis ordering
ratio tests
```

若使用上下自旋分开的 determinant，必须显式乘回 grouped-spin determinant 与 interleaved Fock basis 之间的重排相位：

```text
basis_reorder_phase(config) in {+1, -1}      # 纯粹来自基底重排，与 twist 分开
```

若 determinant 乘积约定的创建算符顺序是“所有 up，随后所有 down”，而 canonical Fock 顺序采用上面的 site-interleaved 顺序，则：

```python
function basis_reorder_phase(config):
    occ_up, occ_down = config_to_spin_occupations(config)

    grouped_orbital_indices = (
        [2 * site     for site in sorted(occ_up)]
        + [2 * site + 1 for site in sorted(occ_down)]
    )

    parity = inversion_count(grouped_orbital_indices) mod 2
    return +1 if parity == 0 else -1
```

如果代码最终选择不同的 determinant 乘积顺序，只能修改这一处规范函数并重跑全部 sign 测试，不能在 Hamiltonian、波函数和 symmetry 模块里各自补符号。

### 3.4 不变量

```text
INVARIANT-1: 每个合法 config 恰有 N_up 和 N_down。
INVARIANT-2: 所有接受规则以 |psi_full|^2 为最终目标分布。
INVARIANT-3: 任何 surrogate 只能加速，不能改变目标分布。
INVARIANT-4: term sampling 必须对 full local energy 无偏。
INVARIANT-5: cache 与当前 config、参数版本完全一致。
INVARIANT-6: complex phase 不能在 ratio 中被丢弃。
INVARIANT-7: 所有 fast ratio 必须能退化到 full recomputation 验证。
INVARIANT-8: delayed-acceptance surrogate 在 full target 的全部支持上严格为正。
INVARIANT-9: local determinant 奇异时必须走 direct-full 回退，不能套 determinant lemma。
```

### 3.5 对称性策略与明确限制

v1 硬编码的先验只有：粒子数扇区、费米符号、二维局域几何、边界/twist 和 Hamiltonian connected structure。v1 **不**对完整波函数强制做 translation、point-group、spin-SU(2) 或某个配对 irrep 的投影。

需要区分三件事：

```text
Geo-NSA 几何层平移等变
    != 可训练 reference orbitals 必然平移等变
    != 完整 psi 必然是某个平移/点群本征态
```

symmetry proposal 只改善 Markov 链在对称相关构型之间的移动，也不强制波函数对称。这样保留了自发有序/近简并态的表达空间，但代价是必须测量完整波函数的对称性偏差，不能只检查 attention 路由。

```python
function audit_full_wavefunction_symmetry(model, configs, exact_symmetry_group):
    for symmetry g in exact_symmetry_group:
        for config n in configs:
            n_g, fock_phase_g = apply_symmetry_in_canonical_fock_basis(g, n)
            delta_logabs = real(log_psi_full(n_g) - log_psi_full(n))
            phase_ratio = unit_phase(
                exp(log_psi_full(n_g) - log_psi_full(n)) / fock_phase_g
            )
            record delta_logabs and phase_ratio

    report symmetry-orbit magnitude spread
    report whether phase ratios fit one consistent irrep character
    compare independent seeds and symmetry-related initializations
```

若有限尺寸、非简并基态本应属于已知 irrep，而完整波函数的 orbit spread 超过统计/数值阈值，则先报告为 ansatz/optimization 偏差；把 symmetry projection 作为独立实验臂加入，不能悄悄投影后仍与未投影模型当作同一方法比较。

---

## 4. 推荐模块树

```text
nsanqs/
    geometry.py
        LatticeGeometry
        SymmetryOperation

    site_state.py
        SiteStateCodec
        SectorValidator

    local_backflow.py
        LocalBackflowBackbone
        SparseLocalOrbitalMixer

    geo_nsa.py
        SharedGQAProjection
        GeoLocalAttention
        PlaquetteCompressor
        QueryBlockSelector
        GeoNSAResidual

    wavefunction.py
        SamplerAwareNSANQS
        LocalWavefunctionView
        FullWavefunctionView
        ComplexLogDet

    cache.py
        SpinDetCache
        ChainCache
        CandidateDelta
        CacheManager

    proposals.py
        ProposalKernel
        NearestNeighborHopKernel
        DoublonHolonKernel
        PlaquetteLoopKernel
        SymmetryKernel
        ProposalMixture

    sampler_da.py
        DelayedAcceptanceSampler
        PersistentChainPool

    local_energy_cv.py
        ConnectedMoveBuilder
        ControlVariateLocalEnergy
        ResidualTermSampler

    trainer.py
        VMCTrainer
        TrainingStageController
        ParameterVersion

    profiler.py
        CostLedger
        SamplingDiagnostics

    tests/
        test_site_state.py
        test_fermion_sign.py
        test_geometry.py
        test_logdet.py
        test_low_rank_ratio.py
        test_cache.py
        test_delayed_acceptance.py
        test_local_energy_unbiased.py
        test_vmc_gradient.py
        test_geo_nsa.py
```

第一轮实现可以暂时放进较少文件，但接口边界必须保持一致。

---

## 5. 配置对象伪代码

```python
enum BoundaryType:
    OPEN
    PERIODIC
    TWISTED


dataclass HamiltonianConfig:
    Lx: int
    Ly: int
    t: float = 1.0
    t_prime: float = 0.0
    U: float = 8.0
    boundary: BoundaryType = PERIODIC
    twist_x: float = 0.0
    twist_y: float = 0.0
    N_up: int
    N_down: int


dataclass LocalBackflowConfig:
    embed_dim: int = 128
    local_hidden_dim: int = 128
    local_radius: int = 1
    num_local_layers: int = 1
    site_mlp_hidden: int = 256
    use_complex_local_corr: bool = True


dataclass GeoNSAConfig:
    enabled: bool = True
    model_dim: int = 128
    num_query_heads: int = 8
    num_kv_heads: int = 2
    num_layers: int = 2
    ffn_dim: int = 256
    rank: int = 8
    selected_blocks: int = 2
    target_blocks_per_axis: int = 4
    max_block_side: int = 4
    block_side_override: optional tuple[int, int] = NONE
    dynamic_branch_gate: bool = True
    zero_init_residual: bool = True
    mode: str = "bidirectional"       # v1 固定


dataclass SamplerConfig:
    num_chains: int = 512
    warmup_sweeps_initial: int = 20
    rejuvenation_sweeps_after_update: int = 1
    proposals_per_sweep: int = N
    delayed_acceptance: bool = True
    support_safe_surrogate: bool = True
    surrogate_floor_relative_log: float = -40.0
    smw_condition_limit: float = 1e10
    inverse_residual_tolerance: float = 1e-6
    inverse_refresh_accepted_moves: int = 100
    stage1_target_acceptance: tuple = (0.3, 0.8)
    proposal_weights:
        nn_hop: 0.70
        doublon_holon: 0.15
        plaquette_loop: 0.10
        symmetry: 0.05
        ar_global: 0.00              # v1 关闭


dataclass LocalEnergyConfig:
    residual_term_sampling: bool = True
    residual_samples_K: int = 64
    audit_full_probability: float = 0.01
    probability_floor: float = 1e-4
    stratify_by_spin_and_hop_type: bool = True
    max_allowed_residual_variance_ratio: float = 0.5
    local_reference_min_logabs_margin: float = 20.0
    local_ratio_safety_bound: float = 1e6


dataclass TrainingConfig:
    stage0_validate_only: bool = True
    stage1_local_steps: int
    stage2_nsa_only_steps: int
    stage3_joint_steps: int
    local_learning_rate: float
    nsa_learning_rate: float
    grad_clip: float
    optimizer: str = "existing_baseline"
    batch_size: int = 4096
    complex_dtype_small_tests: complex128
    complex_dtype_large_runs: complex64
```

所有默认超参数只是编码起点，不是最终物理结论。
尤其 `warmup_sweeps_initial=20` 只是最小 smoke-test 值；生产运行必须根据多初态链的一致性、关键观测漂移和 IACT 自动延长，不能把 20 sweeps 当作已经热化的证明。

---

## 6. 核心数据结构

### 6.1 晶格几何

```python
class LatticeGeometry:
    Lx: int
    Ly: int
    boundary: BoundaryType
    twist_x: float
    twist_y: float

    site_xy: Tensor[N, 2]
    nn_edges: list[DirectedEdge]
    nnn_edges: list[DirectedEdge]
    local_neighbors[radius][site]: list[site]
    plaquette_blocks: list[list[site]]
    site_to_block: Tensor[N]
    relative_geometry_features: Tensor[N, N, feature_dim]

    function build():
        assign canonical site index = x + Lx * y
        construct NN and NNN directed hopping edges
        attach boundary/twist complex phase to every directed edge
        construct physical local neighborhoods
        resolve block_side_x/y as divisors of Lx/Ly nearest to
            min(Lx/target_blocks_per_axis, max_block_side) and
            min(Ly/target_blocks_per_axis, max_block_side)
            unless block_side_override is provided
        construct non-overlapping 2D plaquette blocks that cover every site exactly once
        precompute symmetry maps and their fermionic permutation metadata
        validate every reverse edge and phase conjugation
```

### 6.2 移动对象

```python
dataclass HopMove:
    spin: UP or DOWN
    source_site: int
    target_site: int
    hop_type: NN or NNN
    matrix_element: complex
    fermion_sign: int


dataclass Proposal:
    new_config: Tensor[N]
    changed_sites: list[int]
    primitive_moves: list[HopMove]
    log_q_forward: float
    log_q_reverse: float
    kernel_name: str
```

### 6.3 determinant 缓存

```python
dataclass SpinDetCache:
    spin: UP or DOWN
    mode: LEMMA_FAST or DIRECT_FALLBACK
    occ_sites_sorted: Tensor[N_sigma]

    # Local Slater matrix and inverse
    M_local: ComplexTensor[N_sigma, N_sigma]
    M_local_inv: optional ComplexTensor[N_sigma, N_sigma]
    logdet_local: complex

    # NSA low-rank correction on occupied rows
    U_occ: ComplexTensor[N_sigma, rank]
    V: ComplexTensor[N_sigma, rank]

    # A = I + V^T M_local^{-1} U_occ
    small_A: optional ComplexTensor[rank, rank]
    small_A_inv: optional ComplexTensor[rank, rank]
    logdet_small_A: optional complex

    # local 矩阵不可逆时使用；fast mode 可不保存
    M_full_direct: optional ComplexTensor[N_sigma, N_sigma]
    M_full_factorization: optional

    logdet_full: complex


dataclass RowUpdateFactors:
    # 约定：M_new_aligned = P_new_to_aligned @ M_new_canonical
    P_new_to_aligned: PermutationMatrix[N_sigma, N_sigma]
    permutation_phase: complex              # det(P)，通常为 +1/-1
    U_row: ComplexTensor[N_sigma, r_row]
    V_row_T: ComplexTensor[r_row, N_sigma]


dataclass ChainCache:
    config: Tensor[N]
    parameter_version: int

    local_site_features: Tensor[N, local_hidden]
    local_orbital_rows_up: ComplexTensor[N, N_up]
    local_orbital_rows_down: ComplexTensor[N, N_down]
    local_corr_per_site: ComplexTensor[N]
    C_local: complex

    nsa_hidden: Tensor[N, model_dim]
    U_nsa_up: ComplexTensor[N, rank]
    U_nsa_down: ComplexTensor[N, rank]
    C_nsa: complex

    spin_cache_up: SpinDetCache
    spin_cache_down: SpinDetCache

    log_psi_local: complex
    log_psi_full: complex
    log_pi_surrogate: float

    function spin_cache(spin):
        return spin_cache_up if spin == UP else spin_cache_down


dataclass CandidateSpinUpdate:
    spin: UP or DOWN
    occ_sites_sorted_new: Tensor[N_sigma]
    local_update_mode: SMW_FAST or FULL_LOCAL_RECOMPUTE
    row_update_factors: optional RowUpdateFactors
    logdet_local_new: complex
    mode_new: optional LEMMA_FAST or DIRECT_FALLBACK

    # 仅在需要完整 NSA 候选或真正 commit 时物化
    M_local_new: optional ComplexTensor[N_sigma, N_sigma]
    M_local_inv_new: optional ComplexTensor[N_sigma, N_sigma]
    U_occ_new: optional ComplexTensor[N_sigma, rank]
    small_A_new: optional ComplexTensor[rank, rank]
    small_A_inv_new: optional ComplexTensor[rank, rank]
    logdet_small_A_new: optional complex
    logdet_full_new: optional complex
    M_full_direct_new: optional ComplexTensor[N_sigma, N_sigma]
    M_full_factorization_new: optional


dataclass CandidateDelta:
    proposal: Proposal
    new_parameter_version: int

    affected_local_sites: list[int]
    new_local_features_for_affected_sites
    new_local_orbital_rows_for_affected_sites
    new_local_corr_for_affected_sites

    spin_update: dict[Spin, CandidateSpinUpdate]
    C_local_new: complex
    basis_phase_new: complex
    candidate_log_psi_local: complex
    candidate_log_pi_surrogate: float

    # Stage 2 通过时才填充
    candidate_nsa_hidden: optional
    candidate_U_nsa_up: optional
    candidate_U_nsa_down: optional
    candidate_C_nsa: optional
    candidate_log_psi_full: optional

    function discard():
        release temporary tensors

    function commit_into(chain_cache):
        assert chain_cache.parameter_version == new_parameter_version
        assert both spin_update entries have materialized inverses and full small matrices
        atomically:
            overlay affected local features/orbital rows/corr rows
            copy C_local_new and basis-dependent log values
            replace both SpinDetCache objects from spin_update
            copy NSA hidden, U_nsa, C_nsa and candidate_log_psi_full
            copy proposal.new_config and candidate_log_pi_surrogate
        preserve chain_cache.parameter_version
```

---

## 7. Site codec 和合法性检查

```python
class SiteStateCodec:
    function decode_site(state):
        if state == EMPTY:  return (0, 0)
        if state == UP:     return (1, 0)
        if state == DOWN:   return (0, 1)
        if state == DOUBLE: return (1, 1)
        raise InvalidSiteState

    function encode_site(n_up, n_down):
        assert n_up in {0, 1}
        assert n_down in {0, 1}
        return lookup[(n_up, n_down)]

    function move_spin(config, spin, source, target):
        source_bits = decode_site(config[source])
        target_bits = decode_site(config[target])

        assert source has spin
        assert target does not have spin

        remove spin bit at source
        add spin bit at target

        new_config = config with two site states replaced
        return new_config


class SectorValidator:
    function validate(config, N_up, N_down):
        count decoded up bits and down bits
        assert count_up == N_up
        assert count_down == N_down
        assert every site state is valid
```

任何 proposal 在进入模型前必须通过 sector validation。生产运行可把全量检查降为抽查，但小体系和 debug 模式必须每次检查。

---

## 8. Local Backflow 骨架

### 8.1 目的

Local Backflow 必须同时满足：

1. 局域 occupation 变化只影响有限邻域的中间特征；
2. 受影响输出行数量不随 N 增长；
3. 能生成组态依赖的局部轨道；
4. 能生成便宜的 `C_local`；
5. 可以独立形成有效波函数 `psi_local`。

### 8.2 前向伪代码

```python
function initialize_reference_orbitals(hamiltonian_cfg, geometry, spin):
    H_one_body = build_hopping_matrix(
        t=hamiltonian_cfg.t,
        t_prime=hamiltonian_cfg.t_prime,
        boundary=hamiltonian_cfg.boundary,
        twist=hamiltonian_cfg.twist
    )
    eigenvalues, eigenvectors = hermitian_eigh(H_one_body)
    Phi = select_lowest_N_sigma_columns(eigenvectors)

    if Fermi-level shell is degenerate:
        choose subspace basis with saved deterministic seed
        record degeneracy and chosen basis in run manifest

    Phi = qr_orthonormalize(Phi)
    return trainable_complex_parameter(Phi)


class LocalBackflowBackbone:
    parameters:
        site_embedding[4, embed_dim]
        local_message_kernel
        site_mlp
        local_orbital_mixing_head
        local_corr_head
        reference_orbitals_up[N, N_up]
        reference_orbitals_down[N, N_down]

    function full_forward(config, geometry):
        h0[site] = site_embedding[config[site]]

        h = h0
        for layer in local_layers:
            h_new = empty_like(h)
            for site in all_sites:
                neighbors = geometry.local_neighbors[radius][site]
                messages = gather h[neighbors]
                h_new[site] = residual_local_update(h[site], messages)
            h = h_new

        local_mix_coeff[site, displacement_or_channel] =
            local_orbital_mixing_head(h[site])

        F_local_up = apply_sparse_local_orbital_mix(
            reference_orbitals_up,
            local_mix_coeff,
            geometry
        )

        F_local_down = apply_sparse_local_orbital_mix(
            reference_orbitals_down,
            local_mix_coeff,
            geometry
        )

        corr_per_site[site] = complex(local_corr_head(h[site]))
        C_local = sum(corr_per_site) / sqrt(N)

        return LocalForwardOutput(
            features=h,
            F_local_up=F_local_up,
            F_local_down=F_local_down,
            corr_per_site=corr_per_site,
            C_local=C_local
        )
```

自由费米轨道这里只是可训练起点，不是冻结节点。弱 UHF/条纹轨道可以作为单独初始化消融，但不能成为唯一生产初始化；最终必须比较多个不带同一有序偏置的初态。

### 8.3 局部更新范围

```python
function affected_output_sites(changed_sites, num_local_layers, radius, geometry):
    affected = set(changed_sites)
    frontier = set(changed_sites)

    repeat num_local_layers times:
        next_frontier = union of local_neighbors(frontier, radius)
        affected |= next_frontier
        frontier = next_frontier

    return sorted(affected)
```

### 8.4 候选局部更新

```python
function propose_local_update(chain_cache, proposal):
    assert chain_cache.parameter_version == model.parameter_version

    affected = affected_output_sites(proposal.changed_sites, ...)

    # 只重算依赖 changed sites 的局部特征
    new_features = recompute_local_features_on_subgraph(
        old_features=chain_cache.local_site_features,
        new_config=proposal.new_config,
        affected_sites=affected,
        geometry=geometry
    )

    new_orbital_rows_up = recompute_local_orbital_rows(
        spin=UP,
        affected_sites=affected,
        new_features=new_features
    )

    new_orbital_rows_down = recompute_local_orbital_rows(...)
    new_corr = local_corr_head(new_features[affected])

    candidate_C_local =
        chain_cache.C_local
        + (
            sum(new corr on affected)
            - sum(old corr on affected)
          ) / sqrt(geometry.N)

    spin_update_up = evaluate_candidate_local_spin(
        old_cache=chain_cache.spin_cache_up,
        new_config=proposal.new_config,
        updated_full_orbital_rows=overlay_old_rows_with_new_rows(
            chain_cache.local_orbital_rows_up,
            new_orbital_rows_up
        ),
        spin=UP
    )

    spin_update_down = evaluate_candidate_local_spin(
        old_cache=chain_cache.spin_cache_down,
        new_config=proposal.new_config,
        updated_full_orbital_rows=overlay_old_rows_with_new_rows(
            chain_cache.local_orbital_rows_down,
            new_orbital_rows_down
        ),
        spin=DOWN
    )

    candidate_logdet_local_up = spin_update_up.logdet_local_new
    candidate_logdet_local_down = spin_update_down.logdet_local_new

    candidate_basis_phase = basis_reorder_phase(proposal.new_config)

    candidate_log_psi_local =
        candidate_C_local
        + candidate_logdet_local_up
        + candidate_logdet_local_down
        + complex_log_unit_phase(candidate_basis_phase)

    candidate_log_pi_surrogate = support_safe_surrogate_density(
        candidate_log_psi_local,
        model.fixed_surrogate_log_floor
    )

    return CandidateDelta(
        proposal=proposal,
        new_parameter_version=model.parameter_version,
        affected_local_sites=affected,
        ...,
        spin_update={
            UP: spin_update_up,
            DOWN: spin_update_down
        },
        C_local_new=candidate_C_local,
        basis_phase_new=candidate_basis_phase,
        candidate_log_psi_local=candidate_log_psi_local,
        candidate_log_pi_surrogate=candidate_log_pi_surrogate
    )


function evaluate_candidate_local_spin(
    old_cache,
    new_config,
    updated_full_orbital_rows,
    spin
):
    new_occ = canonical_occ_sites(new_config, spin)
    factors = build_spin_row_update_factors(
        old_cache,
        new_occ,
        updated_full_orbital_rows
    )

    if old_cache.mode == LEMMA_FAST and smw_small_matrix_is_safe(old_cache, factors):
        return CandidateSpinUpdate(
            spin=spin,
            occ_sites_sorted_new=new_occ,
            local_update_mode=SMW_FAST,
            row_update_factors=factors,
            logdet_local_new=fast_logdet_after_row_updates(old_cache, factors)
        )

    # 当前 local inverse 不存在，或 SMW 小矩阵不安全；精确重建而不是拒绝 proposal
    M_local_new = updated_full_orbital_rows[new_occ, :]
    return CandidateSpinUpdate(
        spin=spin,
        occ_sites_sorted_new=new_occ,
        local_update_mode=FULL_LOCAL_RECOMPUTE,
        row_update_factors=NONE,
        M_local_new=M_local_new,
        M_local_inv_new=inverse_if_safely_invertible(M_local_new),
        logdet_local_new=stable_logdet(M_local_new)
    )
```

---

## 9. determinant 行顺序与费米符号

这是最容易产生静默错误的地方，不能依赖“排序后大概正确”。

### 9.1 canonical occupied row

```python
function canonical_occ_sites(config, spin):
    return sorted(site for site if config has spin at site)
```

### 9.2 候选矩阵与旧矩阵对齐

当一个粒子从 `source` 移动到 `target` 后，占据行的 canonical 顺序可能变化。为了使用低秩行更新：

```python
function align_candidate_slater_rows(old_occ, new_occ, candidate_rows):
    # candidate_rows 按 new_occ canonical order 构造
    # 找一个 permutation P，把 new_occ rows 对齐到低秩更新接口使用的行槽
    permutation = compute_row_alignment_permutation(old_occ, new_occ)
    aligned_candidate_matrix = P @ candidate_matrix
    permutation_phase = det(P) in {+1, -1}

    # aligned_candidate_matrix - old_matrix 只在有限行上非零
    changed_row_slots = rows_where_difference_is_nonzero(...)
    U_row, V_row_T = factor_row_difference(changed_row_slots, row_values)

    return RowAlignment(
        P_new_to_aligned=P,
        U_row=U_row,
        V_row_T=V_row_T,
        permutation_phase=permutation_phase
    )
```

### 9.3 SMW 更新

若：

```text
M_new_aligned = M_old + U_row @ V_row^T
```

则：

```python
small_B = I + transpose(V_row) @ M_old_inv @ U_row
logdet_ratio_aligned = logdet(small_B)

logdet_new_canonical =
    logdet_old
    + logdet_ratio_aligned
    - complex_log_unit_phase(canonical_permutation_phase)
```

对应的统一实现必须把“aligned 行槽”和“下一步要使用的 canonical 行序”分开：

```python
function fast_logdet_after_row_updates(old_spin_cache, factors):
    B = I + factors.V_row_T @ old_spin_cache.M_local_inv @ factors.U_row
    if condition_number(B) > sampler_cfg.smw_condition_limit:
        return full_recompute_candidate_local_logdet_with_fallback_marker()
    return (
        old_spin_cache.logdet_local
        + stable_logdet(B)
        - complex_log_unit_phase(factors.permutation_phase)
    )


function materialize_canonical_row_update(old_spin_cache, factors):
    # 先在旧行槽中做低秩更新
    M_aligned = (
        old_spin_cache.M_local
        + factors.U_row @ factors.V_row_T
    )
    B = I + factors.V_row_T @ old_spin_cache.M_local_inv @ factors.U_row
    if condition_number(B) > sampler_cfg.smw_condition_limit:
        return full_recompute_candidate_local_matrix_and_inverse_in_canonical_order()
    M_aligned_inv = (
        old_spin_cache.M_local_inv
        - old_spin_cache.M_local_inv @ factors.U_row
          @ inverse(B)
          @ factors.V_row_T @ old_spin_cache.M_local_inv
    )

    # M_aligned = P @ M_canonical，所以：
    M_canonical = transpose(factors.P_new_to_aligned) @ M_aligned
    M_canonical_inv = M_aligned_inv @ factors.P_new_to_aligned

    return M_canonical, M_canonical_inv
```

逆矩阵只在 proposal 真正接受后提交：

```python
M_new_inv =
    M_old_inv
    - M_old_inv @ U_row
      @ inverse(small_B)
      @ transpose(V_row) @ M_old_inv
```

上面最后一式只是 aligned 行槽中的 SMW 核心；生产代码必须通过 `materialize_canonical_row_update` 转回 canonical 行序后才能写入 `SpinDetCache`。否则单步 ratio 可能正确，但第二步 proposal 会在错误的“占据位置—矩阵行”对应上继续更新。

数值安全规则：每累计接受 `inverse_refresh_accepted_moves` 次，或

```text
norm(I - M_local @ M_local_inv) / N_sigma > inverse_residual_tolerance
```

时，从当前 config 完整重建该链的 determinant cache。`B` 条件数超阈值时走完整重算候选路径，不能把 proposal 当作拒绝；“数值困难就拒绝”会悄悄改变 Markov 转移核。

所有公式必须在 complex128 小体系中与完整 `slogdet` 对比。

---

## 10. 二维共享投影 Geo-NSA

### 10.1 总体流程

```python
class GeoNSAResidual:
    function forward(config, local_features, geometry, hamiltonian_context=None):
        h = input_projection(local_features, config)

        for layer in nsa_layers:
            h = geo_nsa_block(h, geometry)

        U_up   = complex(low_rank_head_up(h))     # [N, rank]
        U_down = complex(low_rank_head_down(h))   # [N, rank]

        pooled = invariant_pool(h)
        C_nsa = complex(global_corr_head(pooled))

        return NSAOutput(U_up, U_down, C_nsa, hidden=h)
```

### 10.2 共享 GQA 投影

```python
function shared_gqa_project(h):
    Q = W_Q(h)   # [batch, Hq, N, d_head]
    K = W_K(h)   # [batch, Hkv, N, d_head]
    V = W_V(h)   # [batch, Hkv, N, d_head]

    broadcast K/V groups to associated query heads without materialized copies
    return Q, K, V
```

三分支必须复用同一个 `Q/K/V`，禁止分别建立三套 projection。

### 10.3 真实二维 local branch

```python
function geo_local_context(Q, K, V, geometry):
    for query_site i in all_sites:
        key_sites = geometry.local_neighbors[local_radius][i]
        logits = dot(Q[i], K[key_sites]) / sqrt(d_head)
        logits += relative_bias(i, key_sites)
        weights = softmax(logits)
        context_local[i] = weighted_sum(weights, V[key_sites])

    return context_local
```

### 10.4 plaquette compressed branch

```python
function compress_projected_kv(K, V, geometry):
    for block b in geometry.plaquette_blocks:
        K_block[b] = masked_mean(K[sites in b])
        V_block[b] = masked_mean(V[sites in b])
    return K_block, V_block


function coarse_global_context(Q, K_block, V_block, geometry):
    for query block qb:
        Q_block[qb] = mean(Q[sites in qb])

        for key block kb:
            coarse_score[qb, kb] =
                dot(Q_block[qb], K_block[kb]) / sqrt(d_head)
                + block_relative_bias(qb, kb)

        coarse_weights = softmax(coarse_score[qb, :])
        coarse_context_for_block[qb] = sum(coarse_weights * V_block)

    broadcast block context back to member sites
    return context_compressed, coarse_score
```

compressed branch 不允许再用独立的 `k_comp`、`v_comp` MLP。

### 10.5 selected remote branch

```python
function selected_remote_context(Q, K, V, coarse_score, geometry, top_k):
    # 每个 query plaquette 共同选择远程 blocks，降低路由抖动和开销
    selected_context = zeros_like(Q)

    for query_block qb:
        allowed_blocks = all blocks excluding mandatory local blocks if desired
        selected_blocks = deterministic_topk(
            stop_gradient(coarse_score[qb, allowed_blocks]),
            k=top_k,
            tie_break_key=query_relative_periodic_block_displacement(qb, key_block)
        )

        selected_sites = concatenate sites from selected_blocks

        for query_site i in qb:
            logits = dot(Q[i], K[selected_sites]) / sqrt(d_head)
            logits += relative_bias(i, selected_sites)
            weights = softmax(logits)
            selected_context[i] = weighted_sum(weights, V[selected_sites])

    return selected_context, selected_blocks
```

要求：

```text
top-k 路由必须 deterministic；
并列分数的 tie-break 只能使用 query-relative 几何顺序，不能使用绝对 block id；
训练和评估不能使用随机 router；
路由索引 stop-gradient；
所有未选 block 仍通过 compressed branch 提供粗信息；
```

### 10.6 动态三分支门

```python
function mix_branches(h, C_local, C_compressed, C_selected):
    gate_logits = W_gate(RMSNorm(h))       # [N, 3]
    gate = softmax(gate_logits, axis=-1)

    C =
        gate[:, LOCAL]      * C_local
        + gate[:, COMPRESS] * C_compressed
        + gate[:, SELECT]   * C_selected

    return W_out(C), gate
```

不能使用全模型共享的三个固定标量作为最终方案。

### 10.7 GeoNSA block

```python
function geo_nsa_block(h, geometry):
    x = RMSNorm(h)
    Q, K, V = shared_gqa_project(x)

    C_local = geo_local_context(Q, K, V, geometry)
    K_block, V_block = compress_projected_kv(K, V, geometry)
    C_comp, coarse_score = coarse_global_context(Q, K_block, V_block, geometry)
    C_sel, routes = selected_remote_context(Q, K, V, coarse_score, geometry, top_k)

    attention_update, gate = mix_branches(x, C_local, C_comp, C_sel)
    h = h + residual_scale_attn * attention_update

    h = h + residual_scale_ffn * compact_ffn(RMSNorm(h))

    record route entropy, coverage, gate statistics
    return h
```

---

## 11. 低秩完整波函数计算

### 11.0 复数 logdet 约定

```python
function complex_log_unit_phase(z):
    assert abs(abs(z) - 1) < tolerance
    return 1j * angle(z)


function stable_logdet(M):
    phase, log_abs = complex_slogdet(M)
    if phase == 0 or log_abs is not finite:
        return COMPLEX_NEGATIVE_INFINITY
    return log_abs + complex_log_unit_phase(phase)
```

不得对 `-1` 直接调用实数 `log`；所有符号和 twist phase 都必须走复数单位相位接口。

### 11.1 从 local determinant 得到 full determinant

对某个自旋：

```text
M_full = M_local + U_occ @ V^T
```

使用矩阵 determinant lemma：

```text
det(M_full)
    = det(M_local)
      * det(I_rank + V^T @ inverse(M_local) @ U_occ)
```

### 11.2 构造缓存

```python
function build_spin_det_cache(F_local, U_nsa, V, occ_sites):
    M_local = F_local[occ_sites, :]
    U_occ = U_nsa[occ_sites, :]

    logdet_local = stable_logdet(M_local)   # 允许返回 -infinity

    if matrix_is_safely_invertible(M_local, sampler_cfg):
        M_local_inv = stable_inverse(M_local)
        small_A = I_rank + transpose(V) @ M_local_inv @ U_occ
        logdet_small_A = stable_logdet(small_A)
        small_A_inv = inverse_if_safely_invertible(small_A)
        logdet_full = logdet_local + logdet_small_A

        return SpinDetCache(
            mode=LEMMA_FAST,
            M_local=M_local,
            M_local_inv=M_local_inv,
            logdet_local=logdet_local,
            U_occ=U_occ,
            V=V,
            small_A=small_A,
            small_A_inv=small_A_inv,
            logdet_small_A=logdet_small_A,
            logdet_full=logdet_full,
            M_full_direct=NONE,
            M_full_factorization=NONE,
            ...
        )

    # determinant lemma 不能跨越奇异 M_local；直接构造 full matrix 才是精确答案
    M_full = M_local + U_occ @ transpose(V)
    logdet_full, full_factorization = stable_logdet_and_factorize(M_full)

    return SpinDetCache(
        mode=DIRECT_FALLBACK,
        M_local=M_local,
        M_local_inv=NONE,
        logdet_local=logdet_local,
        U_occ=U_occ,
        V=V,
        small_A=NONE,
        small_A_inv=NONE,
        logdet_small_A=NONE,
        logdet_full=logdet_full,
        M_full_direct=M_full,
        M_full_factorization=full_factorization,
        ...
    )
```

### 11.3 完整缓存初始化

```python
function build_chain_cache(config, model, parameter_version):
    validate sector

    local = model.local_backflow.full_forward(config, geometry)
    nsa = model.geo_nsa.forward(config, local.features, geometry)

    occ_up, occ_down = config_to_spin_occupations(config)

    up_cache = build_spin_det_cache(
        local.F_local_up, nsa.U_up, model.V_up, occ_up
    )
    down_cache = build_spin_det_cache(...)

    basis_phase = basis_reorder_phase(config)

    log_psi_local =
        local.C_local
        + up_cache.logdet_local
        + down_cache.logdet_local
        + complex_log_unit_phase(basis_phase)

    log_psi_full =
        local.C_local
        + nsa.C_nsa
        + up_cache.logdet_full
        + down_cache.logdet_full
        + complex_log_unit_phase(basis_phase)

    if not isfinite(real(log_psi_full)):
        raise ZeroTargetSupportConfig(
            "current MCMC state must have nonzero finite full amplitude; "
            "resample only during chain initialization"
        )

    log_pi_surrogate = support_safe_surrogate_density(
        log_psi_local,
        model.fixed_surrogate_log_floor
    )

    return ChainCache(..., log_pi_surrogate=log_pi_surrogate)
```

`ZeroTargetSupportConfig` 只允许在首次链初始化，或参数更新后为“新目标分布”重建缓存时，通过换一个非零振幅的合法初态处理；后者必须记录 chain reset 并重新执行规定的 warmup。运行中的候选若 `psi_full=0`，按正常 stage-2 接受率得到拒绝；不得捕获异常后随意换状态。

### 11.4 Stage-2 完整候选计算

```python
function complete_candidate_with_nsa(chain_cache, candidate_delta, model):
    candidate_config = candidate_delta.proposal.new_config

    # NSA 是昂贵路径；只有 delayed acceptance stage 1 通过后执行
    candidate_local_features_full_view =
        overlay_old_features_with_candidate_delta(chain_cache, candidate_delta)

    nsa_new = model.geo_nsa.forward(
        candidate_config,
        candidate_local_features_full_view,
        geometry
    )

    for spin in {UP, DOWN}:
        spin_delta = candidate_delta.spin_update[spin]
        candidate_occ = spin_delta.occ_sites_sorted_new
        old_spin_cache = chain_cache.spin_cache(spin)

        if spin_delta.local_update_mode == SMW_FAST:
            # SMW 后必须转回 new-occ canonical 行序
            M_local_new, M_local_inv_new = materialize_canonical_row_update(
                old_spin_cache,
                spin_delta.row_update_factors
            )
        else:
            M_local_new = spin_delta.M_local_new
            M_local_inv_new = spin_delta.M_local_inv_new

        U_occ_new = nsa_new.U[spin][candidate_occ, :]
        spin_delta.M_local_new = M_local_new
        spin_delta.U_occ_new = U_occ_new

        if M_local_inv_new is not NONE and matrix_is_safely_invertible(M_local_new):
            small_A_new = I + transpose(model.V[spin]) @ M_local_inv_new @ U_occ_new
            logdet_small_A_new = stable_logdet(small_A_new)
            small_A_inv_new = inverse_if_safely_invertible(small_A_new)

            logdet_full_new[spin] = (
                spin_delta.logdet_local_new + logdet_small_A_new
            )
            spin_delta.mode_new = LEMMA_FAST
            spin_delta.M_local_inv_new = M_local_inv_new
            spin_delta.small_A_new = small_A_new
            spin_delta.small_A_inv_new = small_A_inv_new
            spin_delta.logdet_small_A_new = logdet_small_A_new
            spin_delta.M_full_direct_new = NONE
            spin_delta.M_full_factorization_new = NONE
        else:
            M_full_new = M_local_new + U_occ_new @ transpose(model.V[spin])
            logdet_full_new[spin], full_factorization_new = (
                stable_logdet_and_factorize(M_full_new)
            )
            spin_delta.mode_new = DIRECT_FALLBACK
            spin_delta.M_local_inv_new = NONE
            spin_delta.small_A_new = NONE
            spin_delta.small_A_inv_new = NONE
            spin_delta.logdet_small_A_new = NONE
            spin_delta.M_full_direct_new = M_full_new
            spin_delta.M_full_factorization_new = full_factorization_new

        spin_delta.logdet_full_new = logdet_full_new[spin]

    candidate_log_psi_full =
        candidate_delta.C_local_new
        + nsa_new.C_nsa
        + logdet_full_new[UP]
        + logdet_full_new[DOWN]
        + complex_log_unit_phase(candidate_delta.basis_phase_new)

    candidate_delta.candidate_nsa_hidden = nsa_new.hidden
    candidate_delta.candidate_U_nsa_up = nsa_new.U[UP]
    candidate_delta.candidate_U_nsa_down = nsa_new.U[DOWN]
    candidate_delta.candidate_C_nsa = nsa_new.C_nsa
    candidate_delta.candidate_log_psi_full = candidate_log_psi_full
    return candidate_delta
```

---

## 12. Proposal kernels

### 12.1 统一接口

```python
abstract class ProposalKernel:
    function propose(config, geometry, rng) -> Proposal
    function log_probability(from_config, to_config) -> float
    function name() -> str
```

### 12.2 最近邻/次近邻 hopping

```python
class NearestNeighborHopKernel:
    function propose(config, geometry, rng):
        legal_moves = enumerate_legal_hamiltonian_hops(config)
        if len(legal_moves) == 0:
            return explicit_self_loop_proposal(
                config,
                kernel_name="nn_hop",
                log_q_forward=0,
                log_q_reverse=0
            )
        move = uniform_choice(legal_moves)
        new_config = apply(move)

        reverse_legal_moves = enumerate_legal_hamiltonian_hops(new_config)

        log_q_forward = -log(len(legal_moves))
        log_q_reverse = -log(len(reverse_legal_moves))

        return Proposal(...)
```

不能在合法 move 数变化时假设 proposal 一定对称。
显式 self-loop 不进入波函数候选计算，直接计入 sampler 统计；所有其他 kernel 的“无合法移动”情况采用同一接口。

### 12.3 doublon-holon proposal

```python
class DoublonHolonKernel:
    function propose(config):
        enumerate moves that preserve N_up and N_down and either:
            move one spin out of a doublon toward a hole
            or perform the exact reversible inverse operation

        choose move with explicitly computable probability
        return Proposal with forward/reverse log_q
```

### 12.4 plaquette loop

```python
class PlaquetteLoopKernel:
    function propose(config):
        choose plaquette
        choose clockwise or counterclockwise
        construct a legal spin-preserving loop move
        if illegal: return self-loop proposal or resample by documented rule
        compute reverse probability exactly
```

### 12.5 symmetry proposal

```python
class SymmetryKernel:
    function propose(config):
        choose from enabled exact Hamiltonian symmetries:
            lattice translation under PBC
            point-group operation when boundary permits
            spin inversion only if N_up == N_down and Hamiltonian permits

        new_config, fermionic_symmetry_phase = apply_symmetry(config)
        proposal probability is explicitly symmetric unless configured otherwise
```

### 12.6 mixture

```python
class ProposalMixture:
    function propose(config):
        kernel_id ~ categorical(normalized_kernel_weights)
        proposal = kernels[kernel_id].propose(config)

        # mixture proposal ratio must include all kernels capable of proposing the same transition
        proposal.log_q_forward = logsumexp_over_kernels(
            log(weight[k]) + kernels[k].log_probability(config, proposal.new_config)
        )
        proposal.log_q_reverse = logsumexp_over_kernels(
            log(weight[k]) + kernels[k].log_probability(proposal.new_config, config)
        )

        return proposal
```

若为了简化 v1，要求不同 kernel 的 transition support 不重叠，必须在代码和测试中显式断言；否则必须使用 mixture 的完整 `logsumexp`。
每个 kernel 自身若有多个 primitive move 会得到同一个 `to_config`，其 `log_probability` 也必须先把这些路径的概率求和；不能只返回这次随机抽中的那条内部路径概率。

proposal weights 只能在明确的 warmup/adaptation 窗口更新，随后在一个参数版本的正式采样批次内冻结。若实现持续自适应 MCMC，必须另给收敛证明与测试；v1 不做。

---

## 13. 两阶段 Delayed-Acceptance MCMC

### 13.1 数学定义

```text
pi_full(config)      = |psi_full(config)|^2
pi_surrogate(config) = |psi_local(config)|^2 + positive_floor
```

`pi_surrogate` 只用于第一阶段筛选。加入严格正的 floor，是为了防止 local determinant 的零点把 full target 的合法组态永久挡在采样空间之外。

第一阶段：

```text
log_alpha1 = min(
    0,
    log pi_surrogate(new) - log pi_surrogate(old)
    + log q(old | new) - log q(new | old)
)
```

第二阶段：

```text
log_alpha2 = min(
    0,
    [log pi_full(new) - log pi_full(old)]
    - [log pi_surrogate(new) - log pi_surrogate(old)]
)
```

为什么它仍以 `pi_full` 为目标：令

```text
r1 = [pi_surrogate(new) q(old|new)] / [pi_surrogate(old) q(new|old)]
r2 = [pi_full(new) pi_surrogate(old)] / [pi_full(old) pi_surrogate(new)]
```

利用 `min(1,r) / min(1,1/r) = r`，正向与反向两阶段接受概率之比为 `r1*r2`，surrogate 完全约掉，剩下恰好是 full-target 的 Metropolis-Hastings 比值。严格正 floor 保证这个比值在 `pi_full` 的支持上始终有定义。

辅助 floor 的校准：

```python
function calibrate_surrogate_floor(model, fixed_calibration_configs, relative_log_floor):
    # 每个 parameter_version 只运行一次；后续全部转移中冻结
    logabs_values = real(model.log_psi_local(fixed_calibration_configs))
    finite_local_values = filter_finite(logabs_values)

    if len(finite_local_values) >= minimum_reliable_calibration_count:
        median_logabs = stop_gradient(median(finite_local_values))
        local_reference_reliable = True
    else:
        # floor 只需为有限正数；用 full 振幅确定数值尺度，不改变 full target
        full_logabs = filter_finite(real(model.log_psi_full(fixed_calibration_configs)))
        assert len(full_logabs) > 0
        median_logabs = stop_gradient(median(full_logabs))
        local_reference_reliable = False

    model.surrogate_calibration_stats = {
        parameter_version: model.parameter_version,
        median_logabs_local: median_logabs,
        local_reference_reliable: local_reference_reliable
    }
    model.fixed_surrogate_log_floor = 2 * median_logabs + relative_log_floor
    assert isfinite(model.fixed_surrogate_log_floor)


function support_safe_surrogate_density(log_psi_local, fixed_log_floor):
    return logaddexp(2 * real(log_psi_local), fixed_log_floor)
```

精确分布测试中必须固定 calibration set 和 floor，禁止在每条 proposal 上重新调整 floor。

`fixed_calibration_configs` 是训练开始时一次生成并保存的合法组态集合；其内容、顺序和随机种子在整个 run 中不变。参数更新后可以用新参数在这组固定组态上重新计算 floor，但不能换组态。这样 surrogate 的定义在每个 `parameter_version` 内固定，缓存和两阶段接受率都有明确含义。

### 13.2 单链一步

```python
function delayed_acceptance_step(chain_cache, proposal_mixture, model, rng):
    assert cache valid for current parameter version

    proposal = proposal_mixture.propose(chain_cache.config)
    if proposal.new_config == chain_cache.config:
        stats.self_loop += 1
        return chain_cache

    candidate = model.propose_local_update(chain_cache, proposal)

    delta_log_pi_surrogate =
        candidate.candidate_log_pi_surrogate - chain_cache.log_pi_surrogate

    log_alpha1 = min(
        0,
        delta_log_pi_surrogate
        + proposal.log_q_reverse
        - proposal.log_q_forward
    )

    if log_uniform(rng) >= log_alpha1:
        candidate.discard()
        stats.stage1_reject += 1
        return chain_cache

    stats.stage1_pass += 1

    candidate = complete_candidate_with_nsa(chain_cache, candidate, model)

    delta_log_pi_full =
        2 * real(candidate.log_psi_full - chain_cache.log_psi_full)

    log_alpha2 = min(
        0,
        delta_log_pi_full - delta_log_pi_surrogate
    )

    if log_uniform(rng) < log_alpha2:
        candidate.commit_into(chain_cache)
        stats.stage2_accept += 1
    else:
        candidate.discard()
        stats.stage2_reject += 1

    return chain_cache
```

### 13.3 并行链池

```python
class PersistentChainPool:
    caches: list[ChainCache]

    function sweep(model):
        # 链间并行；同一条链内 proposal 保持顺序
        repeat proposals_per_sweep times:
            proposals = vectorized_propose_one_per_chain(caches)
            local_candidates = batched_local_stage(caches, proposals)
            stage1_mask = vectorized_stage1_accept(local_candidates)

            # 只对 stage1 通过的链组成紧凑 batch，运行 NSA
            expensive_batch = compact(stage1_mask)
            full_candidates = batched_nsa_stage(expensive_batch)
            stage2_mask = vectorized_stage2_accept(full_candidates)

            commit accepted candidates independently

    function collect_training_batch(num_samples, local_energy_estimator):
        sample_configs = []
        sample_local_energies = []

        while collected < num_samples:
            sweep(model)

            # 这里的 live cache 与当前链 config 完全一致。
            # 必须在链继续移动前完成该组态的局域能计算。
            active_caches = choose_current_chain_caches_up_to_remaining_batch()
            E_batch = local_energy_estimator.estimate_from_live_caches(
                active_caches,
                model
            )

            append clone(cache.config) for active_caches to sample_configs
            append detached E_batch to sample_local_energies

        return sample_configs, sample_local_energies
```

链内不得同时接受多个未经条件化的移动；determinant 的全局耦合使这种并行通常不满足详细平衡。

不能只保存 `chain_id` 后继续移动链，再拿链的最新 cache 计算旧样本的局域能。若不使用上面的流式计算，就必须复制该样本所需的不可变 cache snapshot，或者从 config 完整重建 cache。

---

## 14. 局域能：local 控制变量 + NSA 残差抽样

### 14.1 connected moves

```python
class ConnectedMoveBuilder:
    function build(config, hamiltonian, geometry):
        diagonal_energy = U * count_doublons(config)
        connected_terms = []

        for directed hopping edge and spin:
            if source occupied by spin and target empty for spin:
                new_config = move_spin(...)
                fermion_sign = exact_fock_hopping_sign(config, source_orb, target_orb)
                H_value = -t_or_tprime * boundary_phase * fermion_sign
                connected_terms.append(HamiltonianTerm(new_config, H_value, metadata))

        return diagonal_energy, connected_terms
```

完整回退路径是定义真值的实现，后续所有近似或抽样版本都与它比较：

```python
function exact_full_local_energy_by_all_full_ratios(
    chain_cache,
    diagonal_energy,
    connected_terms,
    model
):
    if len(connected_terms) == 0:
        return LocalEnergyEstimate(value=diagonal_energy, mode=DIAGONAL_ONLY)

    local_candidates = batched_propose_local_updates(chain_cache, connected_terms)
    full_candidates = batched_complete_candidates_with_nsa(local_candidates)

    E_full = diagonal_energy
    for term, candidate in zip(connected_terms, full_candidates):
        ratio_full = exp(candidate.log_psi_full - chain_cache.log_psi_full)
        E_full += term.H_value * ratio_full

    return LocalEnergyEstimate(
        value=E_full,
        baseline=NONE,
        residual=NONE,
        num_connected=len(connected_terms),
        num_full_ratios=len(connected_terms),
        mode=EXACT_FULL
    )


function control_variate_denominator_is_safe(log_psi_local, calibration_stats, cfg):
    if not calibration_stats.local_reference_reliable:
        return False
    if not isfinite(real(log_psi_local)) or not isfinite(imag(log_psi_local)):
        return False

    # 只用于决定是否走“精确 full 回退”，不修改目标分布或样本权重。
    return (
        real(log_psi_local)
        >= calibration_stats.median_logabs_local
           - cfg.local_reference_min_logabs_margin
    )
```

### 14.2 完整 local baseline

```python
function exact_local_baseline_energy(
    chain_cache,
    diagonal_energy,
    connected_terms,
    model
):
    E0 = diagonal_energy
    baseline_ratios = []

    for term in connected_terms:
        proposal = proposal_from_hamiltonian_term(term)
        candidate_local = model.propose_local_update(chain_cache, proposal)

        ratio0 = exp(
            candidate_local.log_psi_local
            - chain_cache.log_psi_local
        )

        E0 += term.H_value * ratio0
        baseline_ratios.append(ratio0)
        keep lightweight candidate_local metadata for possible residual evaluation

    return E0, baseline_ratios, candidate_local_metadata
```

### 14.3 残差抽样概率

第一版使用便宜、严格正的概率：

```python
function build_residual_sampling_plan(terms, ratio0, K, config):
    cheap_score[term] =
        abs(term.H_value * ratio0[term])
        + small_structure_bonus(term.hop_type, term.spin)

    if config.stratify_by_spin_and_hop_type:
        strata = split terms by:
            spin
            NN vs NNN
            hopping direction
    else:
        strata = {ALL_TERMS: every term}

    assert K >= number_of_nonempty_strata
    K_s = allocate_integer_draw_counts(
        total=K,
        minimum_one_per_nonempty_stratum=True,
        weight_by=sum cheap_score within each stratum
    )

    for stratum s:
        p_conditional[s] = normalize(cheap_score on terms in s)
        p_conditional[s] = (
            (1 - epsilon) * p_conditional[s]
            + epsilon / number_of_terms_in_s
        )
        stop_gradient(p_conditional[s])

    return ResidualSamplingPlan(strata, K_s, p_conditional)
```

任何合法 term 的条件概率都不能为零。这里不能“先定义一个全局 `p`，再强制每层至少抽一次，却仍用全局 `1/p` 权重”；那会引入偏差。下面按每个 stratum 分别估计该层的残差总和。

### 14.4 无偏残差估计

```python
function estimate_full_local_energy(chain_cache, model, hamiltonian, cfg, rng):
    diagonal, terms = ConnectedMoveBuilder.build(chain_cache.config, ...)

    if len(terms) == 0:
        return LocalEnergyEstimate(
            value=diagonal,
            baseline=diagonal,
            residual=0,
            num_connected=0,
            num_full_ratios=0,
            mode=DIAGONAL_ONLY
        )

    # 控制变量使用 psi_local 的复 ratio，因此 psi_local 在当前样本上必须数值安全。
    # delayed acceptance 的 probability floor 不能替代复波函数分母。
    if not control_variate_denominator_is_safe(
        chain_cache.log_psi_local,
        model.surrogate_calibration_stats,
        cfg
    ):
        return exact_full_local_energy_by_all_full_ratios(
            chain_cache, diagonal, terms, model
        )

    E0, ratio0, local_candidates = exact_local_baseline_energy(
        chain_cache,
        diagonal,
        terms,
        model
    )

    if any ratio0 is nonfinite or exceeds configured safety bound:
        return exact_full_local_energy_by_all_full_ratios(
            chain_cache, diagonal, terms, model
        )

    if residual_term_sampling is disabled:
        selected_draws = [ExactDraw(term_index) for every term]
        estimator_mode = EXACT_FULL
        sampling_plan = NONE
    else:
        sampling_plan = build_residual_sampling_plan(terms, ratio0, K, cfg)
        selected_draws = []
        for stratum s:
            repeat sampling_plan.K_s[s] times:
                ell = sample_with_replacement(sampling_plan.p_conditional[s])
                selected_draws.append(
                    StratifiedDraw(
                        stratum=s,
                        term_index=ell,
                        conditional_probability=sampling_plan.p_conditional[s][ell]
                    )
                )
        estimator_mode = STOCHASTIC_RESIDUAL

    # 将所有选中的候选组态跨样本合并成一个 batch，只运行必要的 NSA
    selected_indices = [draw.term_index for draw in selected_draws]
    unique_indices, inverse_draw_map = unique_with_inverse(selected_indices)
    unique_candidates = gather(local_candidates[unique_indices])
    unique_candidates = batched_complete_candidates_with_nsa(unique_candidates)

    delta_for_draw = []
    for draw_index k, draw in enumerate(selected_draws):
        ell = draw.term_index
        candidate_for_draw = unique_candidates[inverse_draw_map[k]]
        ratio_full = exp(candidate_for_draw.log_psi_full - chain_cache.log_psi_full)
        delta_for_draw[k] = terms[ell].H_value * (ratio_full - ratio0[ell])

    if estimator_mode == EXACT_FULL:
        residual_sum = sum(delta_for_draw)
    else:
        residual_sum = 0
        for stratum s:
            draws_s = draws belonging to s
            stratum_total_hat = mean(
                delta_for_draw[draw]
                / draw.conditional_probability
                for draw in draws_s
            )
            residual_sum += stratum_total_hat

    E_hat = E0 + residual_sum

    return LocalEnergyEstimate(
        value=E_hat,
        baseline=E0,
        residual=residual_sum,
        num_draws=len(selected_draws),
        num_full_ratios=len(unique_indices),
        num_connected=len(terms),
        sampling_plan=sampling_plan,
        mode=estimator_mode
    )
```

无偏性来自对每个层 `s` 分别有：

```text
E[ (1/K_s) sum_k delta_{ell_k} / p_s(ell_k) ]
    = sum_{ell in s} delta_ell
```

再对所有 strata 求和，就得到全部 connected terms 的完整 NSA 残差。抽样概率必须 `stop_gradient`，且这套 term sampling 只估计局域能数值，不作为对波函数参数的可微随机路径。

### 14.5 审计模式

```python
with probability audit_full_probability:
    compute exact full local energy by evaluating every full ratio

    record:
        stochastic estimate - exact value
        residual variance
        effective residual sample size
        required K prediction
```

调节 `K`：

```python
if residual_noise_variance > allowed_fraction * total_local_energy_variance:
    K = min(2 * K, num_connected_terms)

if residual_noise far below target for sustained window:
    K = max(K / 2, K_min)
```

禁止为了稳定图线而对局域能做未经记录的硬截断；若使用 clipping，必须单独报告其偏差影响。

---

## 15. VMC 梯度与训练步骤

### 15.1 复波函数梯度

定义：

```text
O_theta(config) = derivative log_psi(config) / derivative theta
```

对实参数，能量梯度：

```text
grad E = 2 * Re mean[(E_local - E_mean) * conjugate(O_theta)]
```

可用 surrogate loss：

```python
centered_E = stop_gradient(E_local - mean(E_local))
loss_surrogate = 2 * real(mean(centered_E * conjugate(log_psi)))
```

必须在小体系中与 exact enumeration/autograd finite difference 对照，不能只凭 loss 下降判断正确。

### 15.2 单个优化步骤

```python
function vmc_optimization_step(trainer_state):
    model = trainer_state.model
    chains = trainer_state.chain_pool

    assert all caches valid for model.parameter_version

    with profiler.section("sampling_and_local_energy"):
        samples, E_local = chains.collect_training_batch(
            num_samples=batch_size,
            local_energy_estimator=trainer_state.local_energy_estimator
        )

    with profiler.section("logpsi_and_backward"):
        log_psi = model.log_psi_full(samples)     # exact current full model
        E_mean = mean(E_local)
        centered_E = stop_gradient(E_local - E_mean)
        loss = 2 * real(mean(centered_E * conjugate(log_psi)))

        optimizer.zero_grad()
        loss.backward()
        clip_grad_norm_if_enabled()

    with profiler.section("optimizer"):
        optimizer.step()
        model.parameter_version += 1

    # 参数变化后所有数值缓存都失效，但 config 本身仍保留
    chains.invalidate_all_numeric_caches()

    # surrogate floor 属于当前参数版本的冻结采样辅助量；必须先校准再建 cache
    calibrate_surrogate_floor(
        model,
        trainer_state.fixed_calibration_configs,
        trainer_state.sampler_cfg.surrogate_floor_relative_log
    )

    with profiler.section("cache_rebuild"):
        num_reset = chains.rebuild_caches_for_current_configs(
            model,
            on_zero_target_support=REINITIALIZE_LEGAL_NONZERO_AND_RECORD
        )

    # 使用新参数做少量 rejuvenation，降低 persistent-chain stale distribution
    required_rejuvenation = (
        warmup_sweeps_initial
        if num_reset > 0
        else rejuvenation_sweeps_after_update
    )
    repeat required_rejuvenation:
        chains.sweep(model)

    diagnostics.update(
        energy=E_mean,
        local_energy_variance=variance(E_local),
        sampler_stats=chains.stats,
        profiler=profiler
    )

    return trainer_state
```

### 15.3 参数版本化

```python
class ParameterVersion:
    value: int = 0


function assert_cache_valid(cache, model):
    if cache.parameter_version != model.parameter_version:
        raise StaleCacheError
```

禁止在参数更新后继续使用旧的 inverse、NSA hidden、`U_nsa` 或 `log_psi`。

---

## 16. 分阶段训练

### Stage 0：只做正确性验证

```python
local energy uses exact full sum
complex128
systems = 2-site, 2x2, 4x2

fixture A:
    NSA residual scale = 0
    verify psi_full == psi_local and initialization continuity

fixture B:
    inject deterministic small nonzero U_nsa, V, C_nsa
    verify full NSA ratios, determinant lemma, direct fallback and delayed acceptance

run all kernel/sign/ratio/cache tests on isolated model clones
assert production-model parameter hash is unchanged by tests
if any failure:
    STOP
```

### Stage 1：训练 Local Backflow

```python
freeze GeoNSA parameters
set U_nsa = 0
set C_nsa = 0
train psi_local only

sampling:
    ordinary MH or delayed acceptance degenerating to one stage

local energy:
    exact local baseline equals full model at this stage

gate to Stage 2:
    stable energy
    acceptable local-energy variance
    sampler ESS and acceptance healthy
    no support/sign failure
```

### Stage 2：只训练 NSA 残差

```python
freeze Local Backflow temporarily
unfreeze GeoNSA and V matrices
zero-initialize final U heads and C_nsa head
initialize each V_sigma with small nonzero orthogonal columns
assert not (U_head == 0 and V_sigma == 0), otherwise low-rank分支首步梯度会死亡

enable delayed acceptance
enable exact full local energy first

after correctness window:
    enable residual term sampling with K = min(64, num_connected)

gate to Stage 3:
    NSA produces statistically significant energy/variance improvement
    delayed-acceptance expensive-call rate remains useful
    route does not collapse
```

### Stage 3：联合微调

```python
unfreeze all parameters
use smaller learning rates
keep separate LR groups:
    local LR
    NSA LR
    reference-orbital LR

retain zero-bias safeguards:
    no pairing label in loss
    no target observable in routing
    no fixed stripe pinning in final production run
```

---

## 17. 可选 AR 全局 proposal 接口（v1.5）

该模块只产生独立 proposal，不改变主波函数。

```python
class ARGlobalProposal:
    function log_prob(config):
        enforce exact N_up, N_down conditional masks
        return sum_site log q(site_state_i | prefix)

    function sample(num_samples):
        use causal GeoNSA with strict future masks
        use KV cache and prefix plaquette cache
        preserve full support by probability floor
        return configs, log_q
```

独立 MH 接受：

```python
proposal = q.sample()

log_accept = min(
    0,
    log_pi_full(new) - log_pi_full(old)
    + log_q(old) - log_q(new)
)
```

训练 proposal：

```python
loss_AR = -mean_over_full_target_samples(log q(config))
```

停止条件：全局 proposal 接受率长期低于 10%，或成本修正后的 ESS/s 不优于局部 mixture。

---

## 18. Profiler 与指标

### 18.1 CostLedger

```python
dataclass CostLedger:
    t_proposal_generation
    t_local_stage
    t_nsa_stage
    t_det_update
    t_sampling_total
    t_connected_move_build
    t_local_energy_baseline
    t_local_energy_residual
    t_logpsi_batch
    t_backward
    t_optimizer
    t_cache_rebuild
    t_measurement
    peak_memory

    num_local_ratio_evals
    num_full_nsa_ratio_evals
    num_stage1_reject
    num_stage1_pass
    num_stage2_accept
    num_stage2_reject
```

### 18.2 采样健康

```python
dataclass SamplingDiagnostics:
    acceptance_stage1
    acceptance_stage2_given_stage1
    overall_acceptance
    expensive_stage_call_rate
    IACT_energy
    IACT_doublon
    IACT_spin_structure_proxy
    ESS_per_second
    chain_between_variance
    route_entropy
    selected_block_coverage
    route_jaccard_for_neighboring_configs
```

### 18.3 最终效率指标

禁止只报告 forward/s。必须报告：

```text
time per optimization step
time per 1000 effective samples
time to fixed E/N threshold
time to fixed local-energy variance threshold
ESS/s
full NSA calls per ESS
connected full ratios per optimization step
peak memory
```

### 18.4 Amdahl 决策

```python
attention_fraction = t_nsa_attention / t_step_total

if attention_fraction < 0.20:
    do not prioritize custom sparse attention kernel
elif attention_fraction < 0.40:
    optimize shared projection, GQA, batching only
else:
    consider fused sparse kernel
```

---

## 19. 必须通过的测试

### 19.1 site state 与 sector

```text
所有 4 个 state encode/decode round-trip
随机合法 config 保持 N_up、N_down
每种 proposal 的正反操作恢复原 config
```

### 19.2 fermionic sign

```text
2-site、2x2、4x2
逐个 hopping 与显式创建/湮灭算符矩阵比较
PBC 跨边界 hopping
非零 twist complex phase
grouped-spin determinant 到 interleaved Fock basis 的重排符号
```

目标精度：

```text
complex128 well-conditioned cases: <= 1e-10
```

### 19.3 low-rank determinant lemma

```python
for random well-conditioned M, U, V:
    lhs = logdet(M + U @ V^T)
    rhs = logdet(M) + logdet(I + V^T @ inverse(M) @ U)
    assert phase_aligned_error(lhs, rhs) < tolerance
```

覆盖：

```text
real / complex
rank 1 / 2 / 4 / 8
near-singular but finite matrices
exactly singular M_local but nonsingular M_full：必须走 DIRECT_FALLBACK
```

### 19.4 local fast ratio

```python
for random legal configs and every legal hop:
    ratio_fast = cached_local_ratio(config -> new_config)
    ratio_full = exp(full_recompute_logpsi_local(new) - full_recompute_logpsi_local(old))
    assert relative_complex_error < tolerance
```

### 19.5 full NSA ratio

同上，但比较完整低秩 NSA 波函数。

### 19.6 cache commit/reject

```text
候选拒绝后 cache 每个字段完全不变
候选接受后 cache 等于从新 config 完整重建的 cache
连续 1000 次随机 accept/reject 后仍一致
参数版本变化后旧 cache 必须抛 StaleCacheError
LEMMA_FAST -> DIRECT_FALLBACK -> LEMMA_FAST 的连续候选转换均与完整重建一致
强制 inverse refresh 前后 log_psi 与 ratio 连续一致
```

### 19.7 delayed acceptance stationary distribution

在可枚举小体系：

```text
计算完整 pi_full(config)
运行 delayed-acceptance chains
比较经验分布与精确分布
比较 energy、doublon、关键 config probability
检查 transition detailed balance residual
```

不得只比较平均能量。

另外必须构造一个压力测试：某个组态满足 `psi_local = 0` 或数值上极小、但 `psi_full != 0`。确认正 floor 使该组态仍可到达，且经验分布仍收敛到 `pi_full`，而不是收敛到 surrogate。再固定参数版本重复运行，确认 calibration floor 在 proposal 之间没有漂移。

### 19.8 stochastic local energy 无偏性

固定一个 config：

```python
E_exact = full local energy over every connected term

repeat many independent term-sampling estimates:
    E_hat[r] = stochastic residual estimator

assert E_exact lies inside confidence interval of mean(E_hat)
assert observed variance follows ~1/K trend over K = 8,16,32,64
```

### 19.9 VMC gradient

小体系 exact enumeration：

```text
exact energy gradient
full local-energy VMC gradient
stochastic-residual VMC gradient mean
finite-difference gradient
```

四者必须在误差范围内一致。

### 19.10 Geo-NSA 路由

```text
2D translation of config leads to correspondingly translated local/route output
PBC 邻域正确
每个 query block 可选择不同 remote blocks
compressed branch 覆盖所有 blocks
selected branch 没有 Python per-sample list loop进入生产路径
route entropy 和 coverage 可观测
```

### 19.11 完整波函数对称性审计

```text
Geo-NSA layer 的平移等变测试，与 full psi 的 symmetry-orbit 测试分别报告
U=0、已知有限尺寸非简并基态：核对预期动量/point-group character
对称相关 config 的 |psi| orbit spread
至少两个独立 seed 与对称相关初始化
symmetry proposal 开/关不应改变收敛后的目标分布，只应改变混合效率
```

该项是物理诊断，不预设所有强关联参数区的有限训练态都必须表现为完全对称；偏差必须被量化和解释，不能隐藏。

### 19.12 可选 causal 模式

如果实现 AR proposal：

```text
改变未来 token 不能改变任何过去 conditional probability
compressed token 不得聚合未来 site
selected route 不得使用未来 occupation
缓存版与完整 causal forward 一致
```

---

## 20. 初始实验矩阵

### 20.1 正确性尺寸

```text
2-site
2x2
4x2
4x4
```

参数：

```text
U/t = 0, +4, +8, -4
t'/t = 0, -0.2
OBC, PBC, nonzero twist
```

### 20.2 性能尺寸

```text
6x6
8x8
12x12
16x16
16x32  # 只有前面通过才进入
```

### 20.3 单因素架构臂

```text
A: Local Backflow，普通 MH，完整局域能
B: Local Backflow，cached SMW，完整局域能
C: B + Low-rank GeoNSA，普通 full MH
D: C + delayed acceptance
E: D + control-variate stochastic local energy
F: E + optional AR global proposal
```

每次只增加一项，不能跳过中间臂。

### 20.4 rank 和 K 消融

```text
rank in {4, 8, 16}
residual term K in {32, 64, 128, FULL}
selected remote blocks in {1, 2, 4}
```

---

## 21. 实施顺序

```python
PHASE 1: Physics kernel
    implement four-state codec
    implement canonical Fock ordering
    implement exact hopping sign and twist
    implement connected move builder
    pass E0 tests

PHASE 2: Reference full-recompute model
    implement Local Backflow full forward
    implement GeoNSA full forward
    implement full complex logpsi by direct slogdet
    no cache, no fast ratio
    use as correctness oracle

PHASE 3: Local cache and SMW
    implement ChainCache
    implement affected-site recomputation
    implement row alignment and local determinant update
    implement singular-local direct recomputation fallback
    compare every fast ratio against oracle

PHASE 4: Low-rank NSA determinant lemma
    implement U @ V^T residual
    implement small_A cache
    implement DIRECT_FALLBACK full matrix path
    implement candidate full ratio
    compare against full slogdet oracle

PHASE 5: Delayed acceptance
    implement proposal interface and mixture
    implement two-stage sampler
    verify stationary distribution on enumerated systems

PHASE 6: Control-variate local energy
    implement exact local baseline
    implement correctly weighted stratified residual term sampler
    verify unbiasedness and 1/K variance scaling

PHASE 7: VMC trainer
    implement parameter versioning
    persistent chains
    cache rebuild after optimizer step
    full diagnostics and profiler

PHASE 8: Performance optimization
    vectorize selected block gather
    compact stage1-pass batch
    batch connected residual candidates
    only now consider compile/fused sparse kernels

PHASE 9: Scale-up
    6x6 -> 8x8 -> 12x12 -> 16x16
    fit empirical scaling with confidence intervals
```

---

## 22. 关键停止条件

### 22.1 NSA 是否值得保留

```text
如果在 12x12 和 16x16：
NSA 对 energy / local-energy variance / time-to-target
没有超过 3 sigma 的改善，
则大体系生产模型移除 NSA，只保留 Local Backflow。
```

### 22.2 delayed acceptance 是否有效

```text
如果 expensive-stage call rate > 70%
且 ESS/s 提升 < 1.3x，
则关闭 delayed acceptance。
```

### 22.3 residual term sampling 是否有效

```text
如果需要 K > 0.5 * num_connected_terms
才能把额外方差控制到阈值内，
则该参数区回退到完整局域能。
```

### 22.4 低秩是否足够

```text
如果 rank 8 -> 16 在相同预算下仍带来 > 3 sigma 改善，
说明 rank 尚未饱和；不得宣布 rank 8 足够。
```

### 22.5 sampler 是否混合

```text
如果关键观测 IACT 持续 > 100 sweeps，
或不同初态链在预算内不一致，
则先增加 global/symmetry/tempering proposal，
不能继续靠增加样本掩盖不遍历。
```

### 22.6 attention 是否还是瓶颈

```text
attention_fraction < 20%:
    停止 NSA kernel 优化

attention_fraction 20%-40%:
    只做共享投影、GQA、批处理

attention_fraction > 40%:
    才启动 fused sparse kernel
```

---

## 23. 主程序总伪代码

```python
function main(config):
    set_global_seed(config.seed)

    geometry = LatticeGeometry.build(config.hamiltonian)
    hamiltonian = HubbardHamiltonian(config.hamiltonian, geometry)

    model = SamplerAwareNSANQS(
        local_cfg=config.local_backflow,
        nsa_cfg=config.geo_nsa,
        geometry=geometry,
        N_up=config.hamiltonian.N_up,
        N_down=config.hamiltonian.N_down
    )

    initial_configs = initialize_diverse_legal_chains(
        sources=[
            random_sector_configs,
            free_fermi_samples,
            weak_UHF_samples,
            translated_variants
        ],
        num_chains=config.sampler.num_chains
    )

    fixed_calibration_configs = build_fixed_surrogate_calibration_set(
        legal_configs=initial_configs,
        extra_deterministic_sector_configs=True,
        seed=config.seed
    )
    save fixed_calibration_configs in run manifest

    calibrate_surrogate_floor(
        model,
        fixed_calibration_configs,
        config.sampler.surrogate_floor_relative_log
    )

    run_stage0_mandatory_tests(model, hamiltonian, geometry)
    if tests fail:
        abort all training

    chain_pool = PersistentChainPool.build(
        initial_configs,
        model,
        proposal_mixture,
        sampler_cfg
    )

    trainer = VMCTrainer(
        model=model,
        hamiltonian=hamiltonian,
        chain_pool=chain_pool,
        local_energy=ControlVariateLocalEnergy(...),
        profiler=CostLedger(),
        diagnostics=SamplingDiagnostics(),
        fixed_calibration_configs=fixed_calibration_configs,
        training_cfg=config.training
    )

    # Stage 1
    trainer.freeze_geo_nsa()
    trainer.set_nsa_residual_scale(0)
    trainer.train(config.training.stage1_local_steps)
    assert stage1_gate_passes()

    # Stage 2
    trainer.freeze_local_backflow()
    trainer.unfreeze_geo_nsa()
    trainer.zero_initialize_nsa_output_heads()
    trainer.enable_delayed_acceptance()
    trainer.begin_with_exact_full_local_energy()
    trainer.train(stage2_exact_window)
    trainer.enable_residual_term_sampling(K=initial_K)
    trainer.train(remaining_stage2_steps)
    assert or record stage2_gate_result()

    # Stage 3
    if NSA gate passed:
        trainer.unfreeze_all()
        trainer.set_joint_small_learning_rates()
        trainer.train(config.training.stage3_joint_steps)

    save:
        model parameters
        configuration
        physics hash
        code hash
        all profiler records
        sampler diagnostics
        failure manifest
        exact-test report
        final observables with MC error and IACT
```

---

## 24. 编码阶段的最小接口契约

任何波函数实现必须提供：

```python
interface Wavefunction:
    log_psi_full(config_batch) -> ComplexTensor[batch]
    log_psi_local(config_batch) -> ComplexTensor[batch]

    build_chain_cache(config) -> ChainCache
    propose_local_update(chain_cache, proposal) -> CandidateDelta
    complete_candidate_with_nsa(chain_cache, candidate) -> CandidateDelta
    commit_candidate(chain_cache, candidate)

    parameter_version -> int
```

任何采样器必须提供：

```python
interface Sampler:
    warmup(num_sweeps)
    sweep()
    collect_training_batch(num_samples, local_energy_estimator)
    diagnostics()
```

任何局域能实现必须提供：

```python
interface LocalEnergyEstimator:
    estimate_from_live_caches(chain_caches, model) -> ComplexTensor[batch]
    exact_from_live_cache(chain_cache, model) -> LocalEnergyEstimate
    audit_against_exact(probability)
    variance_report()
```

这里的 `chain_caches` 只在调用期间借用，不得保存可变引用；返回后链可以继续移动。训练批次保存的是克隆后的 config 与已计算完成、已 `detach` 的局域能。

任何 fast path 都必须同时保留 oracle 接口：

```python
full_recompute_logpsi_local(config)
full_recompute_logpsi_full(config)
full_recompute_local_energy(config)
```

生产模式可关闭 oracle 调用，但测试和审计模式不能删除。

---

## 25. 通俗术语表

```text
Local Backflow
    只根据附近格点状态改变电子轨道的网络，是便宜骨架。

Geo-NSA Residual
    根据整个晶格给出少量重要的长程修正，不承担全部计算。

Low Rank
    只允许少数几个全局变化方向，减少输出和矩阵计算。

Ratio
    一个电子移动前后波函数之比，是采样和局域能最常计算的量。

Cache
    保存当前链已经算好的局部特征、矩阵逆和 NSA 输出，避免重复计算。

Delayed Acceptance
    先用便宜模型初审，通过后再用完整 NSA 复审；最终分布仍然严格正确。

Control Variate
    先把便宜模型的全部贡献算准，只随机估计完整模型与便宜模型之间的小差异。

Persistent Chain
    优化步骤之间保留 MCMC 链的位置，不每次从随机组态重新热化。

IACT
    样本相关性的尺度；越大表示需要更多 MCMC 步才能得到近独立样本。

ESS/s
    每秒得到多少有效独立样本，比原始 samples/s 更可信。
```

---

## 26. 最终定档摘要

第一版 NSA-NQS 的核心不是“把 dense attention 换成稀疏 attention”，而是：

```text
1. Local Backflow 负责绝大多数局部物理和快速 ratio；
2. Geo-NSA 只生成低秩长程轨道与复相关残差；
3. Delayed Acceptance 避免每个 proposal 都调用 NSA；
4. Local-energy Control Variate 避免每个 hopping term 都调用 NSA；
5. determinant inverse cache + SMW 避免每次 O(N^3) 重算；
6. 先局部、后 NSA、再联合训练；
7. 用 ESS/s、time-to-target 和 local-energy variance 判断是否成功。
```

编码实现必须始终保留完整重算 oracle，并以小体系 exact tests 作为所有优化路径的裁判。
