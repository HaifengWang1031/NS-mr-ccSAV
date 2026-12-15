# 空间模型与线性求解

[返回架构导航](architecture.md) · [时间推进](architecture-stepping.md) · [对应的设备后端](architecture-cuda.md)

先确认场的表示和边界，再看模型如何组装右端、解移位系统和检查原方程。
[ColumnChecks](../solver/column_checks.py) 在使用该布局的谱求解器中保留每列残差、约束与通过标志。
需要单独返回物理散度的耦合系统还保存第四列。每列先按自己的尺度判定，阶段摘要再汇总。

## 状态、压力与移位缓存

- `Model` 隐藏空间布局。MAC 的交错面、Channel 的重复周期末列、Fourier 的实数输出/
  内部复系数和 FEM 的完整 P2 分量系数不能互相当作相同数组使用。
- 移位 Stokes 缓存使用精确系数键。改变网格需要新建模型。直接、张量、recycled、PETSc
  等后端按各空间离散的约定实现，不能用近似步长或较弱的残差检查冒充等价加速。
  MAC 的张量后端用 `TensorStokes(grid, ...)` 创建不预组装稀疏矩阵的 MAC 算子。
  [MACNavierStokes](../solver/mac_ns.py) 在构造时注入该后端并共享算子对象，以使阶段和诊断
  走同一套 `apply_K/D/G` stencils。现有 `TensorStokes(operators)` 保留传入的算子。
  显式访问 `ops.K/D/G` 仍会组装相应稀疏矩阵。`wall_pair` 与固定 $\beta=1$ 的 `wall_cross`
  共享[壁面预条件与最近移位缓存](../solver/mac/_wall_preconditioner.py)。只有 `wall_cross`
  在同一移位内保留顶点谱权重，用于应用一阶垂直壁耦合。两条 MAC 张量路径和壁面预条件
  共享 `scipy.fft` 变换入口。DCT/DST 保持正交归一化，workers 仅作用于各次调用。
  可显式注入 [`WallReducedStokes(grid, ...)`](../solver/mac/wall_stokes.py)：复用同一套 MAC
  算子与壁面谱块，在切向壁面自由度上求解完整修正，不在 CG 中调用全域变换。
  最近精确移位可跨阶段复用。默认后端及既有预条件选项不变。
  Legendre `tensor` 的 96 模态粗压力初值只用于大规模线性响应，粗 LU 归属同一精确
  移位缓存，未改变时间格式、控制器、状态表示或续算上下文。细 Schur 方程和检查仍执行。
  见[优化说明](legendre-optimization.md#第六轮低模态压力初值)。
  大模态速度逆的单轴变换、三对角分解及单精度 Schur 融合归属
  [`_velocity_bands.py`](../solver/spectral/_velocity_bands.py)，数值接受仍归属 `TensorStokes`。
- MAC 直接法、张量法、壁面法和 Channel 直接法共用 [ColumnNorms](../solver/mac/stokes.py)。
  [TensorStokes](../solver/mac/tensor_stokes.py) 将移位对应的压力算子和预条件器交给逐列 CG。
  主流程用返回的零均值压力重建速度，复核原始动量方程和所有单元的散度。
  整批验收保留原归一化与阈值，分列时分别按本列载荷归一化动量残差，返回本列全散度。
  Channel FFT 直接返回逐列检查结果。只提供批次检查的外部后端沿用批次诊断。
  Legendre 有固定边界提升时，首列计入提升场的物理散度，齐次校正列只计算自身的物理散度。
- 弱不可压约束残差与物理散度分别保存和检查。压力零均值按物理积分定义。自然流出压力
  不沿用封闭域规范。具体矩阵、缓存、残差及可选依赖见各模型文档。

## 矩形 MAC 与热输运

[MACBoussinesq](../solver/mac_boussinesq.py) 复用矩形 MAC 和共享时间格式。模型负责打包
自由面速度与格心温度、联合加权做功、伴随浮力与分层反馈、物理外源以及两类能量诊断。
[温度算子](../solver/mac/temperature.py) 负责热输运、Dirichlet 扩散和带完整残差检查的
批量 DST 移位求解。每列场响应由独立速度 Stokes 与温度 Helmholtz 拼接，默认速度后端用
WallReducedStokes。温度的 `solve_with_residuals` 保留逐列残差，原有 `solve_columns` 返回
批次最大残差。模型按列取热方程和动量方程残差的较大值，散度只检查速度。
接受态与内存快照保留温度，原速度
HDF5 记录契约不作为本模型的温度记录接口。见 [Boussinesq 说明](boussinesq.md)。

## 全非周期 Legendre

- `solver/spectral/solenoidal.py` 拥有夹持基、完整散度和移位正定系统。
  默认 `direct` 按需组装约化稀疏矩阵并复用 LU。`solenoidal_woodbury.py` 拥有
  一维奇偶特征基和 CPU 边界小系统。`SolenoidalStokes.close()` 统一释放移位分解，
  保留累计计数。空批和分解失败不增加已求解批数。两端的 `woodbury` 只保存最近一次精确移位，
  使用原速度算子复核并做一次线性残差校正。详见 [ADR 0004](adr/0004-curl-woodbury.md)。
  CPU 按列连续存储短批量，用原速度质量和刚度矩阵复算缺陷。
  `solenoidal_pressure.py` 在 CPU 和 CUDA 上按同一套矩差分恢复阶段乘子。
  CPU 的 NS 和 MHD 共用 `recover_checked`，逐列用完整散度矩阵的转置复核动量。
  FP64 的 Numba 扫描先求两列锚点，禁用 JIT 时使用数组实现。
  `solenoidal_lifting.py` 提供静态无散顶盖。两种 CPU 谱模型共用速度表示、求积和诊断。
  `solenoidal_model.py` 用无散速度组装通量，缓存顶盖自对流与提升功的投影因子。
  混合空间保留 `model.py` 的一般反对称形式。默认完整动量检查，显式关闭压力恢复时仅检查投影方程。
  矩形 MHD 的 `_mhd_fields.py` 共享无迹应力和感应载荷的投影，`mhd_lid.py` 负责竖直磁场的顶盖牵引功。

## 周期方向的两种通道离散

[`FourierLegendreMHD`](../solver/fourier_legendre/model.py) 的能量坐标按
`(2, 2*K+1, n)` 展平，场序为速度、磁扰动，流向序为平均、余弦、正弦。
[空间](../solver/fourier_legendre/space.py)定义壁基与解析调和场，
[模态](../solver/fourier_legendre/modes.py)拥有广义特征基、移位和双场全散度，
[变换](../solver/fourier_legendre/fields.py)拥有公共求积、总场和能量配对。
换 $Q$ 用 `transfer` 保留物理场。CUDA 从同一个 CPU 模型上传基，
[阶段适配器](../solver/fourier_legendre/cuda/_stage.py)使用 `gpu-fem` 的 cuBLAS 绑定，
支持直接执行与图重放，时间公式仍在共享三阶 SAV 内。只比较同一基下的谱系数。
启动和双向扫描的普通 SDIRK3 记录与 CUDA 三阶 SAV 记录分开，
分窗重放每窗从 CPU 状态开始，不能替代连续轨迹的比较。覆盖
[算子](../tests/core/test_fourier_legendre.py)、[精度](../tests/core/test_fourier_legendre_accuracy.py)、
[实卡](../tests/gpu/test_fourier_legendre.py)与[记录检查](../tests/checks/test_fourier_legendre_workflow.py)。

<a id="compact-tearing"></a>
**磁撕裂的紧凑存储**适用于偶数 $n\ge128$，默认仍用原稠密布局。
[本征基](../solver/fourier_legendre/_compact_modes.py)按场与非负波数逐块构造，保存奇偶两个
半阶矩阵和稳定排序的逆置换。正弦、余弦以及同一阶段的多个右端共享这对矩阵。
[紧凑对角求解](../solver/fourier_legendre/_compact_diagonal.py)保留原有能量坐标、
移位分母、逐列残差和双场散度判据。流向和法向导数分别在系数空间计算，再检查整个求积网格。
[场变换](../solver/fourier_legendre/_compact_fields.py)将旋转后的 Shen 系数映射到同一组
求积点，载荷沿相反顺序应用有权转置。六张法向表在所有波数间共用。
平均轴向速度单独采用 Dirichlet 基。检查点包含紧凑基的块、排列及谱值的联合指纹，
完整基矩阵只需重新构造。测试覆盖[投影、散度故障](../tests/core/test_compact_fields.py)、
[变步长](../tests/core/test_tearing_compact.py)和[实卡图回放](../tests/gpu/test_tearing_compact.py)。

[`ChannelMHD`](../solver/channel/mhd.py) 是流向周期、静止无滑移壁的独立二维电阻 MHD 模型。
速度复用 Channel MAC 与流向 FFT Stokes（一次组装几何带，不同移位精确分解）。
SAV 的同移位双右端批量推进速度与磁扩散，诊断仍逐列检查。磁场以顶点磁通函数的齐次扰动推进，
在构造时将非零壁面法向磁通移入离散调和背景。磁平流与洛伦兹力采用同一面–顶点算子
及其伴随。磁扩散使用独立标量移位求解。固定步 SDIRK3 及 mr-ccSAV 复用共同阶段循环，
分别核对两个场的全格点散度及两块阶段残差。SAV 用联合能量配对，压降不乘耦合因子。
不开放自适应 Bandaru 实验入口。
`ChannelMHD(..., workers=N)` / `ChannelModel(..., backend='fft', workers=N)` 显式选择
SciPy FFT/DST。非零 Fourier 模态分块并行，线程各自持有带状右端，不共享写入位置。
零模压力规范、移位缓存键、逐右端完整残差及两个场的散度检查不变。省略 `workers`
保留原单线程 PyFFTW/SciPy 路径。显式 `workers=1` 是并行路径的同后端串行对照。
墙面撕裂 pilot 的 `--workers` 记录到有效配置并在同源续算时沿用。基准应限制 BLAS 为单线程。
见 [Channel FFT 测试](../tests/core/test_channel_fft.py)及[双场制造解](../tests/core/test_channel_mhd.py)。

## 双周期 Fourier

[双周期 NS 与 MHD](fourier.md) 共用 [FourierSpace](../solver/fourier/space.py) 的网格、
严格频带和实 FFT。[SolenoidalBasis](../solver/fourier/solenoidal.py) 负责无散状态的
`compress`、分量谱重构 `expand` 和一般向量载荷分解 `split_load`。令 `nk = nx//2+1`，
`model.vector(state)` 在 NS 返回 `(1, ny, nk)`，在 MHD 返回 `(2, 1, ny, nk)`，场序为速度、磁场。
每场零模以实部和虚部分别保存水平、竖直均值。调用实逆 FFT 前先展开为分量谱。
CPU 的 `state` 也接受经无散检查的完整分量谱。CUDA 的 `state` 接受设备坐标，
`upload_state` 与 `download_state` 负责实数格点场的传输。

[NS 模型](../solver/fourier/model.py) 的 `nonlinear(z)` 接受横向坐标，
将两张实速度表生成的三个通量变换回谱空间，按严格频带求散度。
`cartesian_nonlinear(full)` 可用于检验一般向量场上的反对称对流。两者均返回完整分量载荷。
[移位 Stokes](../solver/fourier/stokes.py) 用横向分量求速度，用纵向分量恢复零均值压力。
CPU 与 CUDA 的 `model.solve`、`model.solve_columns` 都返回横向速度坐标，CPU 的
`model.stage_momentum().solve` 和 `model.backend.solve_coordinates` 也沿用这一布局。
需要完整速度分量谱时调用 CPU 的 `model.backend.solve` 或 `model.backend.solve_columns`。
各接口均接收完整右端，逐列检查定常零均值相容性、完整动量残差与物理散度。

[FourierMHD](../solver/fourier/mhd.py) 在乘积内积下推进两场，分别使用黏性与磁扩散率。
非线性和移位响应均使用横向坐标。感应方程用反对称通量，阶段检查覆盖约化方程和两场全部格点的散度。
`solve_vector_columns` 单独检查完整分量右端，保留纵向误差供诊断。消去的压力以空数组表示，
公开范数为零。六种注册格式的零解回归只验证接口，非零算例的精度与稳定性另行验证。

[ForcedFourierMHD](../solver/fourier/forced_mhd.py) 是独立受迫扩展：两场共用正乘子
`nu_plus*|k|^4+nu_minus*|k|^-4+drag`，零模的逆幂取零、常数摩擦保留。共同格式仍
以 `model.nu=nu_plus` 乘 `apply_K`。默认 `drag=0`，仅启用时增加摩擦收支列。
加性外源不乘 SAV 耦合因子。同文件拥有零均值磁通重建及原 PDE 非线性通量／壳层谱诊断，
面积平均与 rFFT 权重一致。

[`_mhd_kernels.py`](../solver/fourier/_mhd_kernels.py) 拥有 MHD 的通量、横向收缩、内积与
双右端求解的融合遍历。移位对角及倒数只在 `(mass, viscosity)` 精确匹配时复用。
动量通量的各向同性部分只产生梯度，因此非线性仅变换对角差、非对角项和感应通量。
通量样本直接写入 FFTW 对齐缓冲。前向 FFT 后同一次谱遍历完成归一化、去混叠和横向收缩。
双右端共用移位乘子。求解时按列生成完整谱残差和散度，在批量逆变换后单独检查速度和
磁场的全格点无穷范数。组合阶段仍独立检查。连续 `complex128` 右端在求解遍历中同时
核验有限性和严格频带，自共轭列仍单独验对称。异常数据或布局走完整校验。
FFT 可覆盖已用完且对齐的私有散度谱，不改写公开接口传入的数组。
MHD 阶段线性组合按给定项顺序在一个谱遍历内累加。不合适的数组布局沿用 NumPy。

受迫模型接收两场完整分量谱 `(2, 2, ny, nk)`，先检查无散再压缩。定常外力只编码一次，
时间回调每次校验。CPU 的 `force(t)`、`transfer_spectra` 与 `flux_potential` 使用压缩后的场坐标。
三阶 SDIRK 通过动量 adapter 提供右端外力项：显式定常 MHD 谱载荷把阶段权重合并为一个
标量，再直接进入右端组装，不生成单独的全场组合。时间回调仍按各阶段值逐项组合。
SDIRK3-mr-ccSAV 的动量 adapter 成对计算两个响应的 SAV 内积。MHD 共享同一遍谱载荷，
各内积仍按原行顺序独立归约。组合阶段也在同一遍历计算线性扩散、全部谱模的原方程缺陷
及两个载荷范数。只为前三阶段保留供后续右端使用的线性载荷。非常规残差布局或浮点
范围沿用原范数路径。其他模型保持原动量表示和归约，全物理格点散度检查不变。
显式设置 `NUMBA_NUM_THREADS>1` 且 rFFT 平面至少有 65,536 个元素时，Fourier MHD 的大谱
线性组合、组合残差、移位响应核、内积、物理通量乘积和横向收缩可用线程。默认及小网格
走串行核。物理散度逆变换后，并行版在同一遍历取绝对值和每场全格点最大值。NaN 仍导致
检查失败。块/行并行计算，内积按原分量与行顺序归约。频带、有限性与完整残差检查不省略。
FFT workers 独立设置，R1 自适应来源同时记录 Numba 线程数与显式线程后端设置。
周期 Fourier 和默认 Channel 带状求解的实 FFT 由必需依赖 pyFFTW 执行。无滑移 MAC 张量／壁面
求解的实变换使用 `scipy.fft`。`FourierSpace` 按变换形状与精度复用本空间的对齐计划。
多维逆变换在私有缓冲区上执行，不破坏调用者谱数组。新运行来源统一记录 pyFFTW 和 FFTW 版本。
R1 配置只选择 FFT workers，不再选择 FFT 库。历史数据和冻结源码不改。

### 两层准地转模型

[FourierQG](../solver/fourier/qg.py) 复用 Fourier 空间及共同 Euler、SDIRK2/3-mr-ccSAV 阶段，自身拥有两层流函数、
位涡和移位谱块，无压力乘子。状态固定共同均值，保留斜压零模。`Momentum` adapter 用
普通积分 $L^2$ 配对做功，`model.inner` 用质量算子给出的能量配对。线性响应与合成阶段
分别检查完整谱方程及全格点两层散度。
可选连续谱阻尼由 QG 模型拥有：固定物理波数的 PV 阻尼进入同一隐式谱块和阶段残差，
不修改时间格式或步长控制器。启用时单列滤波的能量和扰动位涡方差耗散率。
接受态从规范谱系数按需恢复只读 `psi1/psi2/q1/q2`。
公共 `integrate` 可返回此状态，但公共速度字段记录器不是 QG 持久化接口。

## FEM 物理装配与表示转换

每种 FEM 物理模型通过 `_convection_load_with_lifting` 集中计算对流弱载荷与 SAV 功。

| 归属 | 职责 |
| --- | --- |
| [FEMModel](../solver/fem/model.py) | 默认齐次封闭装配。共同 Riesz 质量逆、有限性检查与计时。共同弱载荷返回入口 |
| [ClosedCavityModel](../solver/fem/cavity.py) | 固定顶盖迹和同一体积求积下的 lifting 配对，保留封闭压力规范 |
| [OpenFlowModel](../solver/fem/open_flow.py) | 同一体积对流、边界 transport、对流边界能量通量与 SAV 边界功 |
| [HeleShawModel](../solver/fem/hele_shaw.py) | MWR 系数、反应项、压力入口和可选入口动能修正。沿用开放流动装配 |
| [FEMMomentum](../solver/fem/momentum.py) | 弱动量表示、载荷配对与求解。物理状态仍为同一速度系数 |

固定边界模型在设置边界值后调用 `_cache_boundary_terms`，保存弱载荷、Riesz 系数和连续性贡献。
`FEMModel._stokes_rhs` 只给首列加上相应表示的边界载荷，`_stokes_responses` 逐列重建完整场，
仅单列求解缓存求积场。[线性求解](../solver/fem/stokes.py) 中的 `_Checks` 分别记录弱动量残差、
连续性残差、压力规范和一致质量逆下的系数残差。

修改物理装配时，让 Riesz 与弱载荷共用同一公式。`_nonlinear_load_with_lifting` 是弱载荷
表示的缩放扩展点。Hele–Shaw 的 beta 在弱载荷路径中先缩放载荷，Riesz 路径保持质量逆后
再缩放的既有运算顺序。不要因复用装配而重复缩放或改变顺序。

一致质量、固定迹、SAV边界功和完整残差检查保持原义。标量校正采用[ADR0002](adr/0002-fixed-sav-corrections.md)。多右端 Stokes 的第一列携带已知
边界/连续性载荷，SAV 修正列为齐次响应。物理散度检查覆盖完整场。弱载荷残差仍使用一致
质量逆，较保守的归一化不能替代原方程检查。开放流动配对与压力约定见
[ADR0001](adr/0001-open-flow-sav-boundary-work.md)。性能配置见
[FEM 优化](fem-optimization.md)及[多重网格对照](fem-multigrid.md)。

### FEM 的移位系统和回退顺序

[FEMStokes](../solver/fem/stokes.py) 的两个入口分别接受速度系数和弱载荷。
`_System` 保存原移位、混合矩阵、完整右端、原始弱载荷和给定的散度。
`_Candidate` 把解和逐列检查结果一起传递，避免复用另一批次的诊断。

1. 选择 PETSc 时，`_try_multigrid` 最多用原混合方程的缺陷修正两次。迭代失败或检查未通过则转直接法。
2. 其他后端先查精确移位缓存。仅在未命中且指定 `recycled` 时，用邻近的 LU 做缺陷修正或预条件 GMRES。回收结果须满足更紧的阈值。
3. `_direct` 使用精确移位的分解。快速求解抛错或原方程检查失败时，允许改用带选主元的 COLAMD 分解。稳健分解仍失败就向上报告。
4. 返回每列前，统一检查弱动量残差、所有连续性行、压力规范和一致质量逆下的系数残差。保留原边界条件决定的压力规范。

[回退测试](../tests/core/test_fem_recycled_stokes.py) 覆盖停滞、异常、因子失准和多列制造解。
[PETSc 实库测试](../tests/core/test_fem_multigrid.py) 还检查修正和混合边界。
