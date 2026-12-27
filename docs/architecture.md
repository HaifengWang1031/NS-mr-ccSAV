# 当前架构与修改导航

从一次试步追踪到一个可恢复的接受节点。修改某个模块前，先查下表中的职责和对应测试。
调整接口、依赖、记录格式或兼容规则时，同步更新对应章节。

| 在哪里改 | 从哪里读 | 需要保留的行为 |
| --- | --- | --- |
| 时间推进、自适应、标量校正 | [时间与状态](architecture-stepping.md) | 拒步保留上个接受态和 PI 历史，观察器按约定顺序执行 |
| 空间表示、压力与边界 | [空间模型](architecture-spatial.md) | 保持每种离散的数组布局、压力规范、逐列原方程和完整散度检查 |
| 设备驻留与计算图 | [CUDA 实现](architecture-cuda.md) | 显式传输全场，跨流复用工作区前等待上次使用结束 |
| 记录、续算和只读分析 | [运行与分析](architecture-records.md) | 校验来源和模型专属表示，分析按显式编号读已有结果 |
| 测试和仓库边界 | [验证与维护](architecture-testing.md) | 核心检出可独立运行，可选依赖和本地任务单列验证 |
| 研究任务与历史入口 | [本地研究](architecture-local.md) | 研究脚本可以缺席，核心模块不依赖它们 |

项目范围见 [CONTEXT](../CONTEXT.md) 和 [规格](spec.md)，术语见 [GLOSSARY](../GLOSSARY.md)。
[验证记录](validation.md) 说明哪些工况已实测，以及结果适用的网格和时间范围。

磁撕裂的 [紧凑存储](architecture-spatial.md#compact-tearing) 由 `TearingModel(compact=True)`
选择，CUDA 端跟随 CPU 布局。配置、源码清单和[基指纹](../run_support/tearing.py)
共同约束续算。更换布局时从初值重算，比较时读取普通 Legendre 系数和物理诊断。

[新建 CPU 任务](sdirk-defaults.md)由 [registry](../solver/schemes/registry.py) 按阶选择具体名称。
[新表](../solver/schemes/sdirk_coefficients.py)从精确分数构造，和原四阶表共用
[CPU 阶段循环](../solver/schemes/_sdirk_step.py)。新任务、重放和 CUDA 的选择范围见[时间推进](architecture-stepping.md)。

[原 SDIRK(7,4) 的两个 CPU 入口](../solver/schemes/sdirk74.py) 共用原七阶段增量表。
注册名为 `sdirk74` 和 `sdirk74_mrsav`。后者每阶段复用两列响应，记录三次标量更新。
[记录层](../run_support/records.py) 为七阶段分配三列校正值，旧格式的布局保持不变。
本地周期 MHD 验证 `experiments/sdirk74_mhd/` 保存两场，分析从指定批次独立读取。

自适应标量控制各自拥有步长律使用的 `estimator_order`。
`ScalarErrorControl` 保留二阶局部缺陷语义，`ScalarAmplitudeControl` 默认也取 2
以兼容已有轨迹，并允许调用方显式选择其他正整数幂次。评估器复用场控制器的
I/PI 类型和倍率参数，阶数及误差定义仍归标量控制对象所有。

## 跟读一次三阶 SAV 试步

1. 从 [integrate_adaptive](../solver/adaptivity/controller.py) 进入 `_advance` 主循环。试步失败时
   只改下一次提议，接受时才提交场、标量与 PI 历史。固定步可直接从下一项读起。
2. [SDIRK3MRSAV._step](../solver/schemes/sdirk3_mrsav.py) 依次形成四个阶段。
   CPU 进入 [solve_sav_stage](../solver/schemes/_sav_stage.py)，CUDA 进入
   [\_solve_device](../solver/schemes/sdirk3_mrsav.py)，两条路径共用时间系数和标量校正规则。
   [DeviceStage](../solver/schemes/device_stage.py) 定义各 CUDA 模型必须提供的操作。
3. 以逐点无散 Legendre 为例，CPU 的 [SolenoidalStokes](../solver/spectral/solenoidal.py)
   和 CUDA 的 [CurlStokes](../solver/spectral/cuda/_solenoidal.py) 选择直接法或低秩法。
   [数学说明](solenoidal.md#woodbury) 对应一维特征基、边界系统和一次线性残差校正。
   检查原方程后，设备端仅回传[阶段摘要](../solver/cuda/stage_summary.py)。
4. 跟踪拒步用 `on_attempt`，保存可续算节点用 `on_advance`。
   [MAC 示例](../tools/mac_restart.py) 在接受回调中写块，
   [离线报告](../tools/mac_restart_report.py) 独立核对时间序列和检查点。

求解器不导入运行记录、研究入口或报告。`solver/cuda/` 与各空间方法下的 `cuda/` 属于可选设备代码，
仅 CUDA 运行将它们计入源码指纹。CUDA 后端可复用 CPU 数值代码，反向依赖由
[导入检查](../tests/checks/test_solver_dependencies.py) 拦截。该检查覆盖普通 Python
导入语句，动态加载和设备执行仍由集成测试验证。

五类空间方法各自导出 `create_model`。只有各方法的 `factory.py` 负责在选定 CUDA 后
加载本方法的设备类，数值模块不负责选择设备。构造器返回原生模型，显式上传、下载和
释放资源的约定不变。直接使用设备类时，从 `solver.<方法>.cuda` 导入。
具体边界见 [ADR 0005](adr/0005-cuda-ownership.md)。只读后处理仅导入 MAC 网格时不会加载工厂。

## 时间推进、状态与线性求解

[时间格式](architecture-stepping.md) 给出从试步到提交的调用顺序。
[空间模型](architecture-spatial.md) 对应每个移位系统和边界条件。
[CUDA 阶段](architecture-cuda.md) 将两列响应和阶段方程的检查结果传回主机。

## 保存布局与分析约定

[运行记录](architecture-records.md#保存布局与分析约定) 解释运行身份、数据布局和只读分析。
[自然节点续算](architecture-records.md#mac-自然节点检查点) 还需要下一步长、接受历史和计数。

### 自由磁撕裂

1. [TearingModel](../solver/fourier_legendre/tearing.py) 负责静壁、零驱动、初始磁势投影和物理量换算。
   半高 $h=4$。内部坐标为 $(x/h,y/h)$，速度和磁场乘 $h$，时间和磁势不变。
   [CUDA 模型](../solver/fourier_legendre/cuda/model.py) 复用 CPU 的系数和基。
2. 通道共用的 [Modes.build](../solver/fourier_legendre/modes.py) 在法向模态数 $n<128$ 时整块分解，
   $n\ge 128$ 时分别白化奇偶两块，按扩散特征值合并，保留两支和平均模态。
   [CUDA 图](../solver/fourier_legendre/cuda/_diagonal.py) 的同一模态多列右端共用变换表，逐列检查完整散度。
   高阶法向分量在 Shen 差基中合成和求导，普通 Legendre 势系数仍用于离网求值与帧归档。
   两种表都计入续算基指纹。更换基后从初值重新计算。
3. [运行入口](../tools/tearing.py) 管理步长、HDF5 分块和清单。[检查点](../run_support/tearing.py)
   绑定实际模态基和运行身份，保存自然接受态、控制器历史和快照游标。
   [快照归档](../tools/tearing_frames.py) 将模态转为普通 Legendre 系数，按归档策略保留全场。
4. [单帧诊断](../postprocess/tearing.py) 区分半深度磁岛全宽与电流片半高全宽。
   [时序分析](../postprocess/tearing_history.py) 和[报告](../tools/report_tearing.py) 只读指定的
   `full` 或 `validation` 档案，核对清单、分块和检查点。按实际时刻统计，分块交界的同一
   接受节点只计一次。见[实验设置](tearing.md)与[验证记录](validation.md)。

## 修改从哪里开始

| 修改对象 | 归属与阅读入口 | 修改时保留的约定 |
| --- | --- | --- |
| 时间格式、阶段和标量校正 | [schemes](../solver/schemes/registry.py)、[Model 协议](../solver/model.py)、[数值说明](numerics.md) | 八对格式共用空间模型接口，不在格式中复制 FEM/MAC 专属公式 |
| 动量表示或 FEM 对流/SAV 功 | [共同动量 adapter](../solver/momentum.py)、[FEM 弱载荷 adapter](../solver/fem/momentum.py)、[FEM 章节](architecture-spatial.md#fem-物理装配与表示转换) | 物理装配和表示转换分别维护。完整残差与约束检查保留 |
| MAC 移位 Stokes 后端与线程配置 | [MACOperators](../solver/mac/operators.py)、[TensorStokes](../solver/mac/tensor_stokes.py)、[数值说明](numerics.md#空间算子与-stokes-求解) | 稀疏直接仍是模型默认。预条件与线程不改变真实 Schur 算子或完整约束 |
| CUDA 驻留 MAC | [CudaMAC](../solver/mac/cuda/model.py)、[ADR 0003](adr/0003-gpu-resident-mac.md) | 可选 CUDA 依赖、显式全场传输、仅三阶 SAV 设备接口。不改变 CPU 默认路径 |
| CUDA 驻留 Legendre | [CudaSpectral](../solver/spectral/cuda/model.py)、[谱离散](spectral.md#cuda-legendre) | 复用 CPU 基、求积和时间格式。保留压力规范、完整弱方程及物理散度 |
| Legendre 逐点无散 | [CPU 模型](../solver/spectral/solenoidal_model.py)、[CUDA 解算](../solver/spectral/cuda/_solenoidal.py)、[接口](solenoidal.md) | 独立旋度空间，完整散度系数，恢复压力后检查原动量方程 |
| 矩形双强无散 MHD | [CPU 模型](../solver/spectral/mhd.py)、[磁场解算](../solver/spectral/magnetic.py)、[接口](legendre-mhd.md) | 速度与磁势按 [x,y] 存储，共用求积与弱载荷，联合能量控制两场误差 |
| 双强无散通道 MHD | [CPU 模型](../solver/fourier_legendre/model.py)、[CUDA 模型](../solver/fourier_legendre/cuda/model.py)、[方法](fourier-legendre-mhd.md) | 流向周期，法向 Legendre。平均流独立，两场共用能量坐标和分模态缩放 |
| 通道 MHD 实验 | [对照](../tools/compare_channel_mhd.py)、[计时和 PI](../tools/fourier_legendre.py)、[启动](../tools/channel_flux.py)、[扫描](../tools/channel_branch.py) | 显式运行编号。只读[启动报告](../tools/report_channel_flux.py)和[分支报告](../tools/report_channel_branch.py)检查来源、时间和校验和 |
| 光滑顶盖 MHD | [CPU 提升模型](../solver/spectral/mhd_lid.py)、[CUDA 提升模型](../solver/spectral/cuda/mhd_lid.py) | 共享总场与提升功表达式。保存齐次速度与磁势，实验室系零切向电场。固定黏性项进入阶段载荷，SAV 校正与残差均计入提升功 |
| 顶盖 MHD 加密实验 | [计算](../tools/legendre_mhd_lid.py)、[只读重构](../postprocess/legendre_mhd_lid.py)、[绘图](../postprocess/legendre_mhd_lid_plot.py)、[报告](../tools/report_legendre_mhd_lid.py) | 独立运行编号和来源，按步记录能量及残差，显式选择同阶段同源运行，以总场正交系数比较共同时刻。末段状态仅供核验 |
| CUDA 矩形 MHD | [设备模型](../solver/spectral/cuda/mhd.py)、[磁场块](../solver/spectral/cuda/_magnetic.py)、[阶段操作](../solver/spectral/cuda/_mhd_stage.py) | 共享三阶 SAV，磁场双列图重放与移位原位更新，使用 gpu-fem 环境 |
| 矩形 MHD 断点 | [运行层](../run_support/legendre_mhd_checkpoint.py) | 独立 HDF5 格式，静壁 CPU 自然接受节点，三张系数表、标量与完整控制器历史 |
| 双周期无散 Fourier | [横向基](../solver/fourier/solenoidal.py)、[NS](../solver/fourier/model.py)、[MHD](../solver/fourier/mhd.py)、[CUDA](../solver/fourier/cuda/model.py) | 每场单复系数，零模保留两个均值。NS 保留压力，MHD 检查两场散度 |
| 双周期固定步对照 | [计算](../tools/benchmark_fourier.py)、[只读报告](../tools/report_fourier.py)、[验证](validation.md#fourier-single) | 显式配对旧、新运行编号。先检查工况、来源、物理场、节点和阶段，再比较计时与内存 |
| 强无散对流对照 | [计算](../tools/benchmark_spectral_flux.py)、[只读报告](../tools/report_spectral_flux.py)、[验证](validation.md#spectral-flux) | 分开计时单次非线性与含诊断的完整步，核对初值、载荷、提升功、物理场和阶段压力 |
| CUDA 驻留 FEM | [CudaFEM](../solver/fem/cuda/model.py)、[使用与边界](fem.md#cuda-fem) | CPU 建立空间和稀疏图，GPU 处理求积、双右端 Stokes 及原方程检查 |
| I/PI 配置与序列化 | [公共控制器](../solver/adaptivity/__init__.py)。`experiments/controllers.py` 负责转换本地配置 | 实验默认值与启用策略留在本地实验配置中 |
| 运行身份、保存、复用、完成状态 | [run_support/records.py](../run_support/records.py)、[source.py](../run_support/source.py)、[记录章节](architecture-records.md) | 显式来源范围。旧可选键、失败前缀、专属表示校验保留 |
| 网格、布局、压力标签、读取重建 | 各实验 `records.py` / `representation.py` / `reconstruct.py` | 读取实际保存网格。区分阶段乘子与瞬时半离散压力 |
| 绘图与结果分析 | [postprocess](../postprocess/README.md) 拥有公共 MAC 读取/报告/图/样式。专属 `analyze.py` / `animate.py` 留在实验 | 只接受显式记录，输出到 `reports/`，不启动计算。每个模型自行解释专属字段 |
| 实验参数、物理观测或计算调度 | 各实验 `config.py` / `problems.py` / `run.py`，见实验导航（本地材料：`../experiments/README.md`） | 共用已有推进与记录机制。实验特有物理内容留在实验内 |
| 核心验证、数学参照与任务测试 | [tests/core](../tests/core/)、[references](../tests/references/)、本地 `tasks/`，见[测试导航](../tests/README.md) | 按机制分层。核心不导入实验/工具或另一个测试文件，任务工作流不伪装成核心验证 |
| CI 与操作前身份检查 | [.github/workflows/core.yml](../.github/workflows/core.yml)、[tools/worktree_check.py](../tools/worktree_check.py)、tests/checks | 用标准库和 Git 读取，不导入数值/研究，不执行后续写入，不混入运行记录或后处理 |

这些文件名是常见归属，不要求每个实验机械地复制整套文件。周期与 Channel 配置目前
仍在各自 `run.py`。封闭 FEM、圆柱和 Hele–Shaw 有独立 `config.py`。楔腔还保存逐帧
阶段压力，计算循环有专属实现。


## 静壁 Legendre MHD 的固定步 DF-BDF-4

[DFBDF4](../solver/schemes/df_bdf4.py) 接收四个等距的接受态，适用于 CPU 静壁
LegendreMHD。已有单步注册表与嵌入估计器的接口保持不变。BDFHistory.start 用普通
SDIRK3 生成前三个时间层，from_states 从时间递增的四个状态重建历史。续算先核对模型、
步长、外场和代码版本。历史在内部按新到旧排列，Picard 收敛后才返回下一组历史。
调用方将历史向量视为只读，失败时保留原历史。

[空间载荷](../solver/spectral/mhd_picard.py) 负责外推场、交错对流和电磁耦合。
按 Qin、Li、Yang（2026）表 1 和式 (3.12)–(3.14)，从外推场出发，两条方程的右端
均使用前一轮的迭代值。沿用 LegendreMHD.solve 的两套解耦线性系统和完整检查。
动量方程使用对流形式；速度为零的壁面使分部积分的通量边界项消失。磁场保留扰动磁势和
自然电流条件，均匀背景仅在总场及其范数中加入一次。两场各自以新迭代的物理场
$L^2$ 范数平方归一化相邻更新量的平方，取较大值与容差比较。分母为零时，同为零的
分子对应零比值，否则继续迭代。线性残差与 Picard 更新量独立记录。

本地算例入口为 `experiments/dipole_wall/qin_bdf4/run_qin.py`。入口负责物理参数、
进度和单份滚动恢复点。求解器不读写运行目录。测试见
[时间阶与独立求积](../tests/core/test_df_bdf4.py)。
