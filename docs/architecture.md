# 当前架构与修改导航

本文件描述当前实现，是修改模块归属、依赖、控制器配置、存储和分析时的阅读入口。
改变这些约定时，在同一提交中更新相应章节及测试入口。数值范围与用户确认事项见
[CONTEXT](../CONTEXT.md)、[规格](spec.md)；术语见 [GLOSSARY](../GLOSSARY.md)；
已验证结果、跳过项和未覆盖场景见[验证记录](validation.md)。历史说明中的首期限制
应结合后续扩展阅读，不能用旧范围推断当前能力。

## 跟读一次三阶 SAV 试步

1. 从 [integrate_adaptive](../solver/adaptivity/controller.py) 的主循环进入。试步失败时
   只改下一次提议，接受时才提交场、标量与 PI 历史。固定步可直接从下一项读起。
2. [SDIRK3MRSAV._step](../solver/schemes/sdirk3_mrsav.py) 依次形成四个阶段。
   CPU 进入 [solve_sav_stage](../solver/schemes/_sav_stage.py)，CUDA 进入
   [\_solve_device](../solver/schemes/sdirk3_mrsav.py)，两条路径共用时间系数和标量校正规则。
3. 以逐点无散 Legendre 为例，CPU 的 [SolenoidalStokes](../solver/spectral/solenoidal.py)
   和 CUDA 的 [CurlStokes](../solver_gpu/spectral/_solenoidal.py) 选择直接法或低秩法。
   [数学说明](solenoidal.md#woodbury) 对应一维特征基、边界系统和一次线性残差校正。
   检查原方程后，设备端仅回传[阶段摘要](../solver_gpu/_stage_summary.py)。
4. 跟踪拒步用 `on_attempt`，保存可续算节点用 `on_advance`。
   [MAC 示例](../tools/mac_restart.py) 在接受回调中写块，
   [离线报告](../tools/mac_restart_report.py) 独立核对时间序列和检查点。

求解器不导入运行记录、研究入口或报告。CUDA 后端可复用 CPU 数值代码，反向依赖由
[导入检查](../tests/checks/test_solver_dependencies.py) 拦截。该检查覆盖普通 Python
导入语句，动态加载和设备执行仍由集成测试验证。

## 核心检出与完整本地工作区

当前 Git 文件树保留 solver/solver_gpu/run_support/postprocess、核心及可选 CUDA 回归、
参照、公共 CLI 和文档，另有 CI、tests/checks 及只读预检。experiments、tests/tasks、五个计算工具和五份研究资料按获批清单保持本机
原路径、仅退出 Git 跟踪；本文件下文的专属研究归属仍有效，但均为可选本地 module，
不保证干净检出存在。研究路径/报告以“本地材料”标注，不作为公共 interface 的依赖。

默认 pytest 继续收集 tests 下全部实际文件，本地任务测试存在时仍执行。默认 mypy
显式选择公共库、公共工具、测试参照、隔离入口与必需机制校验。公共工具包括 MAC 续算与
核验、CUDA FEM 基准、Legendre 基准与离线报告，本地研究脚本仍由显式检查覆盖。
完整本地 mypy 显式包含 experiments/tools。无研究的实际索引副本与完整本地回归分别验收，
不能用核心通过代替任务通过。见[备份与保留范围](core-localization-plan.md)。

只改变跟踪状态不改变源码的来源范围；legacy 扫描仍看磁盘，显式任务清单不漏掉被忽略
文件。pyproject 配置变化真实进入新来源哈希，旧记录/冻结源码/链/retarget 不回填或放宽。
忽略不等于备份或文件保护，分支切换/reset/clean 可能覆盖本地文件；保持独立 worktree。

## 修改从哪里开始

| 修改对象 | 归属与阅读入口 | 修改时保留的约定 |
| --- | --- | --- |
| 时间格式、阶段和标量校正 | [schemes](../solver/schemes/registry.py)、[Model 协议](../solver/model.py)、[数值说明](numerics.md) | 六种格式共用空间离散模型接缝，不在格式中复制 FEM/MAC 专属公式 |
| 动量表示或 FEM 对流/SAV 功 | [共同动量 adapter](../solver/momentum.py)、[FEM 弱载荷 adapter](../solver/fem/momentum.py)、下文 FEM 章节 | 物理装配和表示转换分别维护；完整残差与约束检查保留 |
| MAC 移位 Stokes 后端与线程配置 | [MACOperators](../solver/mac/operators.py)、[TensorStokes](../solver/mac/tensor_stokes.py)、[数值说明](numerics.md#空间算子与-stokes-求解) | 稀疏直接仍是模型默认；预条件与线程不改变真实 Schur 算子或完整约束 |
| CUDA 驻留 MAC | [CudaMAC](../solver_gpu/mac/model.py)、[ADR 0003](adr/0003-gpu-resident-mac.md) | 可选 CUDA 依赖、显式全场传输、仅三阶 SAV 设备接口；不改变 CPU 默认路径 |
| CUDA 驻留 Legendre | [CudaSpectral](../solver_gpu/spectral/model.py)、[谱离散](spectral.md#cuda-legendre) | 复用 CPU 基、求积和时间格式；保留压力规范、完整弱方程及物理散度 |
| Legendre 逐点无散 | [CPU 模型](../solver/spectral/solenoidal_model.py)、[CUDA 解算](../solver_gpu/spectral/_solenoidal.py)、[接口](solenoidal.md) | 独立旋度空间，完整散度系数，恢复压力后检查原动量方程 |
| 矩形双强无散 MHD | [CPU 模型](../solver/spectral/mhd.py)、[磁场解算](../solver/spectral/magnetic.py)、[接口](legendre-mhd.md) | 速度与磁势按 [x,y] 存储，共用求积与弱载荷，联合能量控制两场误差 |
| 双强无散通道 MHD | [CPU 模型](../solver/fourier_legendre/model.py)、[CUDA 模型](../solver_gpu/fourier_legendre/model.py)、[方法](fourier-legendre-mhd.md) | 流向周期，法向 Legendre。平均流独立，两场共用能量坐标和分模态缩放 |
| 通道 MHD 实验 | [对照](../tools/compare_channel_mhd.py)、[计时和 PI](../tools/fourier_legendre.py)、[启动](../tools/channel_flux.py)、[扫描](../tools/channel_branch.py) | 显式运行编号。只读[启动报告](../tools/report_channel_flux.py)和[分支报告](../tools/report_channel_branch.py)检查来源、时间和校验和 |
| 光滑顶盖 MHD | [CPU 提升模型](../solver/spectral/mhd_lid.py)、[CUDA 提升模型](../solver_gpu/spectral/mhd_lid.py) | 共享总场与提升功表达式。保存齐次速度与磁势，实验室系零切向电场。固定黏性项进入阶段载荷，SAV 校正与残差均计入提升功 |
| 顶盖 MHD 加密实验 | [计算](../tools/legendre_mhd_lid.py)、[只读重构](../postprocess/legendre_mhd_lid.py)、[绘图](../postprocess/legendre_mhd_lid_plot.py)、[报告](../tools/report_legendre_mhd_lid.py) | 独立运行编号和来源，按步记录能量及残差，显式选择同阶段同源运行，以总场正交系数比较共同时刻。末段状态仅供核验 |
| CUDA 矩形 MHD | [设备模型](../solver_gpu/spectral/mhd.py)、[磁场块](../solver_gpu/spectral/_magnetic.py)、[阶段操作](../solver_gpu/spectral/_mhd_stage.py) | 共享三阶 SAV，磁场双列图重放与移位原位更新，使用 gpu-fem 环境 |
| 矩形 MHD 断点 | [运行层](../run_support/legendre_mhd_checkpoint.py) | 独立 HDF5 格式，静壁 CPU 自然接受节点，三张系数表、标量与完整控制器历史 |
| 双周期无散 Fourier | [横向基](../solver/fourier/solenoidal.py)、[NS](../solver/fourier/model.py)、[MHD](../solver/fourier/mhd.py)、[CUDA](../solver_gpu/fourier/model.py) | 每场单复系数，零模保留两个均值。NS 保留压力，MHD 检查两场散度 |
| 双周期固定步对照 | [计算](../tools/benchmark_fourier.py)、[只读报告](../tools/report_fourier.py)、[验证](validation.md#fourier-single) | 显式配对旧、新运行编号。先检查工况、来源、物理场、节点和阶段，再比较计时与内存 |
| 强无散对流对照 | [计算](../tools/benchmark_spectral_flux.py)、[只读报告](../tools/report_spectral_flux.py)、[验证](validation.md#spectral-flux) | 分开计时单次非线性与含诊断的完整步，核对初值、载荷、提升功、物理场和阶段压力 |
| CUDA 驻留 FEM | [CudaFEM](../solver_gpu/fem/model.py)、[使用与边界](fem.md#cuda-fem) | CPU 建立空间和稀疏图，GPU 处理求积、双右端 Stokes 及原方程检查 |
| I/PI 配置与序列化 | [公共控制器](../solver/adaptivity/__init__.py)；`experiments/controllers.py` 为本地配置 adapter | 实验默认值与启用策略留在本地实验配置中 |
| 运行身份、保存、复用、完成状态 | [run_support/records.py](../run_support/records.py)、[source.py](../run_support/source.py)、下文记录章节 | 显式来源范围；旧可选键、失败前缀、专属表示校验保留 |
| 网格、布局、压力标签、读取重建 | 各实验 `records.py` / `representation.py` / `reconstruct.py` | 读取实际保存网格；区分阶段乘子与瞬时半离散压力 |
| 绘图与结果分析 | [postprocess](../postprocess/README.md) 拥有公共 MAC 读取/报告/图/样式；专属 `analyze.py` / `animate.py` 留在实验 | 只接受显式记录，输出到 `reports/`，不启动计算；不做万能 reader |
| 实验参数、物理观测或计算调度 | 各实验 `config.py` / `problems.py` / `run.py`，见实验导航（本地材料：`../experiments/README.md`） | 共用已有推进与记录机制；实验特有物理内容留在实验内 |
| 核心验证、数学参照与任务测试 | [tests/core](../tests/core/)、[references](../tests/references/)、本地 `tasks/`，见[测试导航](../tests/README.md) | 按机制分层；核心不导入实验/工具或另一个测试文件，任务工作流不伪装成核心验证 |
| CI与操作前身份检查 | [.github/workflows/core.yml](../.github/workflows/core.yml)、[tools/worktree_check.py](../tools/worktree_check.py)、tests/checks | 开发侧stdlib/Git读取，不导入数值/研究，不执行后续写入，不混入运行记录或后处理 |

这些文件名是常见归属，不要求每个实验机械地复制整套文件。周期与 Channel 配置目前
仍在各自 `run.py`；封闭 FEM、圆柱和 Hele–Shaw 有独立 `config.py`。楔腔还保存逐帧
阶段压力，计算循环有专属实现。

## 力矩转变：预检、参数搜索与生产

torque_transition（本地材料：`../experiments/torque_transition/README.md`） 的 `preflight.py` 仅拥有
X0–X12 无滑移问题的短时物理配置、观测和进程/线程基准；共享空间模型、SDIRK3-mr-ccSAV、
控制器工厂及旧保存契约不改。旧谱预检128指非线性Gauss点数，对应84个去混叠速度模态。
新显式 `discretization=mac` 路径由 `mac_model.py` 拥有面外力、面积平均观测及顶点涡量；
复用MACNavierStokes与既有tensor/direct后端。256指每方向单元数，保存原MAC自由面布局。
种子携带表示标签并拒绝跨MAC/谱误用，旧无标签种子仅按谱兼容解释，数值旧记录不回填。
专属NPZ/JSON保留测试场、自然节点、最近采样和来源，不伪装成公共生产HDF5。
`analyze_preflight.py`仅读取显式预检目录，独立重构保存系数及核对已记录的校验和，
不导入计算入口或构造动力模型。`analyze_mac.py`另行校验MAC记录、独立全格心通量散度、
面积归一化与2:1面通量限制的短时网格差，不把离散散度零解释为空间/长期统计收敛。
`latest.npz`仅是测试进度态，缺PI历史，不提供严格续算。
`tune.py`拥有显式种子的自适应参数矩阵和单次不超过2时间单位的搜索；参考为独立普通
SDIRK3固定细步/半步，每条参考最多20000步，试算保留速度/标量误差分量与G/全散度检查。
`tuning_report.py`只读计划、成员配置/结果哈希与保存面场，校验同种子/网格/窗口/源码，
参考粗细差和物理门槛通过后才排名；不通过放宽科学门槛选择最快。最终候选配置另存
`configs/recommended_adaptivity.json`，明确短窗资格、生产未批准、生产流式与步数预算未就绪。
共同控制器公式、旧预检默认及既有数值记录不改；仅新增显式选择。
预检入口仍禁止单probe超过100，不把预检通过解释为生产科学资格。

2026-11-11用户明确批准直接正式运行、无需再试算，仅保留后台进程日志。
`production.py`拥有独立production_v1计划、6个单线程子进程生命周期及30分钟进程摘要日志；
固定MAC256、13相位从零到T100000，候选文件的历史未批准标记不回写，实际授权单独写入生产plan。
共享`integrate_adaptive`新增可选retain_history=False、on_attempt/on_advance observer及
AdaptiveContinuation；默认保留原全历史，阶段/误差公式和检查不改。显式流式模式只保留末次记录，
用accepted_steps/attempted_steps计数，continuation保留双分量PI历史、下一建议步长与累计计数。
2026-11-12主分支审查修复将接受态的建议步长/continuation提交移到on_accept之前；
on_accept及on_advance异常返回的状态与上下文属于同一接受节点。on_attempt仍在提交前通知，
其中断的未提交试算不进入上一个接受节点的快照。自然节点恢复不支持strict_snapshots分割边界；生产不采用这种分割。
`production.Recorder`最多持有两个接受态，标量每1/场每10只按前后接受节点选最近者、等距取早，
不插值或截断步长。逐试步attempts.csv、接受阶段摘要stages.csv、scalars.csv和fields.jsonl
独立追加；只读消费者必须以manifest为准，不能扫描所有NPZ假定它们都已提交。
checkpoint原子发布当前面场/SAV、PI上下文、采样下标及已fsync的日志字节偏移；恢复校验plan/源码、
状态SHA256，截断未提交的日志尾部；字段NPZ逐项带SHA256，未提交旧字段可被原子重写。
每物理10或900墙钟秒checkpoint；磁盘低于20GiB在checkpoint后停算，启动要求220GiB空闲。
失败不强制接受、不自动重跑或篡改终点；只对完整到T100000的成员标complete。
首次启动时按用户要求未运行新增回归/重启等价性验证，只作静态类型检查；这项历史缺口
必须保留，不能声称该次生产持久化已通过端到端测试。后续主分支审查修复将纯求解器的
bounded-history/联合PI续算回归移到tests/core/test_adaptive_continuation.py，新增失败回调覆盖；
Recorder/retarget回归仍在本地tests/tasks/test_torque_production.py，两者不相互授予资格。

随后用户将终点缩短为**T10000（包含从零启动段，不额外加过渡时间）**，覆盖原T100000目标。
当前production.py的FINAL_T及标量/场输出上界均为10000。显式retarget入口只接受已停止的较长
父计划，校验父源码完整哈希、除production操作入口外全部数值/依赖源码逐字节一致、父checkpoint
身份/状态哈希、提交日志偏移及场文件哈希；复制前缀到新冻结目录，保存parent-plan.json及其哈希。
允许一次绑定的父plan checkpoint进入新计划，不重写旧场的plan标签；后续checkpoint/新场绑定新plan。
恢复仍保留原双PI/建议h/计数和采样相位，不从零重跑；父计划和原目录保留，不得恢复旧T100000批次。
当前目录`/home/hfwang/torque-production-T10000-20261111T144708Z/`，supervisor PID164396。
旧X0正常停止超时后只结束该进程，从最后持久checkpoint恢复；其未提交尾部按偏移丢弃，其他五个
成员在接受节点保存后停止。信号标记改为无锁幂等StopFlag、supervisor用RLock，避免信号重入锁风险。
此次同样不做额外数值试验；持久化和恢复等价性验证限制不变。

## 调用关系

下图表示职责间的调用方向。新代码沿已有接缝扩展，不通过分析入口反向调用计算入口。

```mermaid
flowchart TD
    Run[实验计算入口] --> Config[实验配置与物理设置]
    Config --> Controls[experiments/controllers.py]
    Run --> Driver[固定或自适应共同推进器]
    Driver --> Schemes[六种时间格式]
    Schemes --> Momentum[阶段动量 adapter]
    Momentum --> Model[空间离散模型 Model]
    Model --> Linear[具体线性求解后端]
    Run --> Records[run_support/records.py]
    Run --> Source[run_support/source.py]
    Legacy[experiments/records.py兼容导出] --> Records
    Run --> Extra[实验专属表示与附加数据写入]
    Analysis[只读分析和绘图] --> Reader[实验专属 reader]
    Reader --> Records
    Reader --> Reconstruct[表示校验与保存网格重建]
    Snapshot[postprocess/snapshots.py] --> MACReader[postprocess/mac.py]
    MACReader --> Records
    Snapshot --> Figures[postprocess/plotting.py]
    Snapshot --> Source
    Diagnostics[postprocess/diagnostics.py] --> Records
    Diagnostics --> Source
```

模型、阶段推进、持久化和绘图分别拥有自己的职责。MAC、Legendre 谱、Fourier、Channel
和 FEM 是真实的空间离散选择；Riesz 与弱载荷也是实际存在的表示差异，保留相应 adapter。

## 时间推进、状态与线性求解

当前实现六种格式：`imex_euler/imex_euler_mrsav`、`sdirk2/sdirk2_mrsav`、
`sdirk3/sdirk3_mrsav`，分别为一/二/三阶、单/两/四阶段。五类空间离散为 MAC、
Legendre、Fourier、Channel 和 FEM；完整能力表见[项目总览](../README.md#当前算法与支持范围)。
六格式均支持固定/给定步长，四种 SDIRK 格式支持嵌入式 I/PI；Euler 尚无自适应估计器。
`DEFAULT_SCHEMES` 的四种研究默认值不是全部格式清单。共同推进能力与实验入口允许的
配置分别描述：例如通用 MAC 固定步 runner 使用 direct；楔腔入口可选六格式固定步，
默认 SDIRK2-mr-ccSAV，未开放自适应或给定步长序列。
FEM 的 Brinkman/Hele–Shaw 是物理模型扩展，Darcy 是独立标量参照；Riesz/弱载荷是动量
表示选择，均不另计为空间离散或时间格式。可选后端的实测资格见各后端文档。
[MACBoussinesq](../solver/mac_boussinesq.py) 复用矩形 MAC 和共享时间格式。模型负责打包
自由面速度与格心温度、联合加权做功、伴随浮力与分层反馈、物理外源以及两类能量诊断。
[温度算子](../solver/mac/temperature.py) 负责热输运、Dirichlet 扩散和带完整残差检查的
批量 DST 移位求解。每列场响应由独立速度 Stokes 与温度 Helmholtz 拼接，默认速度后端用
WallReducedStokes。温度的 `solve_with_residuals` 保留逐列残差，原有 `solve_columns` 返回
批次最大残差。模型按列取热方程和动量方程残差的较大值，散度只检查速度。
接受态与内存快照保留温度，原速度
HDF5 记录契约不作为本模型的温度记录接口。见 [Boussinesq 说明](boussinesq.md)。
[FourierQG](../solver/fourier/qg.py) 复用 Fourier 空间及共同 Euler、SDIRK2/3-mr-ccSAV 阶段，自身拥有两层流函数、
位涡和移位谱块，无压力乘子。状态固定共同均值，保留斜压零模。`Momentum` adapter 用
普通积分 \(L^2\) 配对做功，`model.inner` 用质量算子给出的能量配对。线性响应与合成阶段
分别检查完整谱方程及全格点两层散度。
可选连续谱阻尼由 QG 模型拥有：固定物理波数的 PV 阻尼进入同一隐式谱块和阶段残差，
不修改时间格式或步长控制器。启用时单列滤波的能量和扰动位涡方差耗散率。
接受态从规范谱系数按需恢复只读 `psi1/psi2/q1/q2`；
公共 `integrate` 可返回此状态，但公共速度字段记录器不是 QG 持久化接口。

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

[`FourierLegendreMHD`](../solver/fourier_legendre/model.py) 的能量坐标按
`(2, 2*K+1, n)` 展平，场序为速度、磁扰动，流向序为平均、余弦、正弦。
[空间](../solver/fourier_legendre/space.py)定义壁基与解析调和场，
[模态](../solver/fourier_legendre/modes.py)拥有广义特征基、移位和双场全散度，
[变换](../solver/fourier_legendre/fields.py)拥有公共求积、总场和能量配对。
换 $Q$ 用 `transfer` 保留物理场。CUDA 从同一个 CPU 模型上传基，
[阶段适配器](../solver_gpu/fourier_legendre/_stage.py)使用 `gpu-fem` 的 cuBLAS 绑定，
支持直接执行与图重放，时间公式仍在共享三阶 SAV 内。只比较同一基下的谱系数。
启动和双向扫描的普通 SDIRK3 记录与 CUDA 三阶 SAV 记录分开，
分窗重放每窗从 CPU 状态开始，不能替代连续轨迹的比较。覆盖
[算子](../tests/core/test_fourier_legendre.py)、[精度](../tests/core/test_fourier_legendre_accuracy.py)、
[实卡](../tests/gpu/test_fourier_legendre.py)与[记录检查](../tests/checks/test_fourier_legendre_workflow.py)。

[`ChannelMHD`](../solver/channel/mhd.py) 是流向周期、静止无滑移壁的独立二维电阻 MHD 模型。
速度复用 Channel MAC 与流向 FFT Stokes（一次组装几何带，不同移位精确分解）；
SAV 的同移位双右端批量推进速度与磁扩散，诊断仍逐列检查。磁场以顶点磁通函数的齐次扰动推进，
在构造时将非零壁面法向磁通移入离散调和背景。磁平流与洛伦兹力采用同一面–顶点算子
及其伴随；磁扩散使用独立标量移位求解。固定步 SDIRK3 及 mr-ccSAV 复用共同阶段循环，
分别核对两个场的全格点散度及两块阶段残差。SAV 用联合能量配对，压降不乘耦合因子；
不开放自适应 Bandaru 实验入口。
`ChannelMHD(..., workers=N)` / `ChannelModel(..., backend='fft', workers=N)` 显式选择
SciPy FFT/DST；非零 Fourier 模态分块并行，线程各自持有带状右端，不共享写入位置。
零模压力规范、移位缓存键、逐右端完整残差及两个场的散度检查不变。省略 `workers`
保留原单线程 PyFFTW/SciPy 路径；显式 `workers=1` 是并行路径的同后端串行对照。
墙面撕裂 pilot 的 `--workers` 记录到有效配置并在同源续算时沿用；基准应限制 BLAS 为单线程。
见 [Channel FFT 测试](../tests/core/test_channel_fft.py)及[双场制造解](../tests/core/test_channel_mhd.py)。
本地墙面撕裂长跑入口 `.scratch/wall-tearing/checkpointed_tearing.py` 使用同一绝对终点、
自然接受节点分块及同一自适应续算上下文。单块保留最近节点采样，先发布 HDF5 再以
校验和侧车提交；未提交文件不用于恢复。恢复要求源、运行配置和节点链一致。
结束后逐帧合并为原 `channel_tearing_flux_v1` 文件；只有合并和结果校验和完成才标记 `complete`。
[ForcedFourierMHD](../solver/fourier/forced_mhd.py) 是独立受迫扩展：两场共用正乘子
`nu_plus*|k|^4+nu_minus*|k|^-4+drag`，零模的逆幂取零、常数摩擦保留。共同格式仍
以 `model.nu=nu_plus` 乘 `apply_K`。默认 `drag=0`，仅启用时增加摩擦收支列。
加性外源不乘 SAV 耦合因子。同文件拥有零均值磁通重建及原 PDE 非线性通量／壳层谱诊断，
面积平均与 rFFT 权重一致。
[`_mhd_kernels.py`](../solver/fourier/_mhd_kernels.py) 拥有 MHD 的通量、横向收缩、内积与
双右端求解的融合遍历。移位对角及倒数只在 `(mass, viscosity)` 精确匹配时复用。
动量通量的各向同性部分只产生梯度，因此非线性仅变换对角差、非对角项和感应通量。
通量样本直接写入 FFTW 对齐缓冲。前向 FFT 后同一次谱遍历完成归一化、去混叠和横向收缩。
双右端共用移位乘子；求解时按列生成完整谱残差和散度，在批量逆变换后单独检查速度和
磁场的全格点无穷范数。组合阶段仍独立检查。连续 `complex128` 右端在求解遍历中同时
核验有限性和严格频带，自共轭列仍单独验对称；异常数据或布局走完整校验。
FFT 可覆盖已用完且对齐的私有散度谱，不改写公开接口传入的数组。
MHD 阶段线性组合按给定项顺序在一个谱遍历内累加；不合适的数组布局沿用 NumPy。
R1 的只读回调显式启用打包入口及接受节点谱复用：同一份旧谱用于试步和误差估计，新谱
用于误差估计与诊断。默认推进仍调用公开 `step` 和 `diagnostics`；R1 拒步不替换缓存，
续算从物理态重建缓存，保留物理场往返和终点对齐后的原诊断路径。
受迫模型接收两场完整分量谱 `(2, 2, ny, nk)`，先检查无散再压缩。定常外力只编码一次，
时间回调每次校验。CPU 的 `force(t)`、`transfer_spectra` 与 `flux_potential` 使用压缩后的场坐标。
三阶 SDIRK 通过动量 adapter 提供右端外力项：显式定常 MHD 谱载荷把阶段权重合并为一个
标量，再直接进入右端组装，不生成单独的全场组合。时间回调仍按各阶段值逐项组合。
SDIRK3-mr-ccSAV 的动量 adapter 成对计算两个响应的 SAV 内积。MHD 共享同一遍谱载荷，
各内积仍按原行顺序独立归约；组合阶段也在同一遍历计算线性扩散、全部谱模的原方程缺陷
及两个载荷范数。只为前三阶段保留供后续右端使用的线性载荷。非常规残差布局或浮点
范围沿用原范数路径；其他模型保持原动量表示和归约，全物理格点散度检查不变。
显式设置 `NUMBA_NUM_THREADS>1` 且 rFFT 平面至少有 65,536 个元素时，Fourier MHD 的大谱
线性组合、组合残差、移位响应核、内积、物理通量乘积和横向收缩可用线程。默认及小网格
走串行核。物理散度逆变换后，并行版在同一遍历取绝对值和每场全格点最大值；NaN 仍导致
检查失败。块/行并行计算，内积按原分量与行顺序归约；频带、有限性与完整残差检查不省略。
FFT workers 独立设置，R1 自适应来源同时记录 Numba 线程数与显式线程后端设置。
周期 Fourier 和默认 Channel 带状求解的实 FFT 由必需依赖 pyFFTW 执行；无滑移 MAC 张量／壁面
求解的实变换使用 `scipy.fft`。`FourierSpace` 按变换形状与精度复用本空间的对齐计划；
多维逆变换在私有缓冲区上执行，不破坏调用者谱数组。新运行来源统一记录 pyFFTW 和 FFTW 版本。
R1 配置只选择 FFT workers，不再选择 FFT 库；历史数据和冻结源码不改。

Banerjee–Pandit R1（本地 `experiments/mhd_r1`）由 `run.py` 拥有论文参数、初值、定步长推进与
接受节点谱抽样；`records.py` 验证 R1 表示及抽样与接受节点的对应；`analyze.py` 只读显式
完整记录，按指定起点生成能量与谱报告，不导入 runner。见[运行命令](fourier.md#banerjeepandit-r1)。
独立 `experiments/mhd_r1/adaptive_run.py` 复用同一初值和物理参数，运行 SDIRK3-mr-ccSAV + I；
`adaptive_physics.py` 扩展逐节点诊断，`adaptive_records.py` 拥有追加记录、原子检查点与只读校验。
自适应 CLI 不改变 v1 的表示或入口。
R1 新开自适应 CLI 默认初始步长 \(10^{-5}\)，固定步长上限可省略；配置用 JSON `null`
表示无固定上限，仅传给 I 控制器时解释为正无穷。R1 从已计算的端点诊断为共享驱动提供
`cfl_control`：CFL 超限在接受前拒绝并缩步，下一步用接受节点特征速率限制 I 建议值。
R1 新开运行使用 \(\gamma=1000\) 和共享 `ScalarAmplitudeControl(atol=1e-4)`，按试步终点
的 \(|r|\) 拒步；配置保存 `scalar_control.mode=amplitude`，试步保存 `trial_r` 和归一化幅值。
旧标量缺陷模式的语义不变。SAV 耦合偏差仍是独立的终止门槛；续算要求数值配置和冻结源码一致。
`branch` 不等同于 `resume`：从已核验父检查点保留物理态和绝对采样表，新的运行身份绑定
`parent_checkpoint`，控制器重新起步，步数按段计。父检查点必须满足新 \(|r|\) 界，不将它重置为零。
新段只记录尚未由父段负责的采样目标；因此检查点可以合法持有零行谱/全场映射，直到第一个目标被新节点夹住。

独立的 `experiments/mhd_k100.py` 定义圆壳 \(|k|=100\) 的双场定常外力、可复现无散初场
和正／逆四阶耗散；不改 R1 物理参数。它以显式物理构造器复用 R1 自适应执行与记录格式，
使用独立运行目录及 `problem.case=mhd_k100`；续算要求同一算例、有效配置、源码和环境。
可选 `--small-box` 将边长从 \(2\pi\) 改为 \(\pi/2\)，以盒模 25 注入同一物理波数 100；
外力限制到四分之一盒的整数格，保留全部 \(k=100\) 外力方向和相位；初场取与小盒兼容的
物理波数 \(80\le|k|\le96\) 模态并重归一化。配置及续算校验绑定实际盒长，谱统计用物理波数。

逆级联实验（本地材料：`../experiments/inverse_cascade/README.md`） 的 config/problem 拥有论文单位、
定常双场外源和可复现扰动初值；run 通过接受态 observer 抽样谱，不在分析时重新计算流动。
同目录另有四个只读或执行辅助模块，职责不得混用：

| 模块 | 归属 | 契约 |
| --- | --- | --- |
| `experiments/inverse_cascade/stats.py`（本地） | 相关系数与有限窗筛查 | 只接受均匀采样的标量序列；常量、样本不足返回明确状态，不造有限误差 |
| `experiments/inverse_cascade/segments.py`（本地） | 分段执行与 checkpoint | 每段调用同一 `integrate`；只在段边界原子发布；未达计划终点不标完成 |
| `experiments/inverse_cascade/chain.py`（本地） | chain 的只读组装 | 拒绝缺段、重叠时间、重复采样、校验和变化与未完成段；不构造模型 |
| `experiments/inverse_cascade/inventory.py` / `plan.py`（本地） | 探索性库存与部分候选预算 | inventory 只读扫描；plan 默认 dry run，显式本地 execute 须配置/代码/证据绑定的人工审批；无远程提交 |

分段 chain 是独立记录家族（`runs/inverse_cascade_chains/<id>/`）：
`chain.json` 拥有段索引、累积步数、样本数与分段校验和，`manifest.json` 仍走
公共开始/完成流程；schema 2 的 `results_sha256` 为段及 checkpoint 元数据校验和的有序摘要。
新记录绑定父 checkpoint、配置/来源身份、全局采样相位及完整接受态连续性；failed 不可续算。
所有提交段在重启前逐个校验，`load_chain(assemble=False)` 不累计全历史；空谱采样段合法。
单写者锁、孤儿文件及不一致提交一律 fail closed，需人工检查；不承诺断电事务恢复。
max_wall_seconds 仅在段边界检查。旧 schema 1 可只读，但不能用当前实现续算历史来源。
分析入口用 `--chain` 转成与单次运行相同的数组接口；分析仍组装完整历史，非流式分析。
分析 schema 3 修正 IPS、注入尺度漂移、双非重叠窗筛查、完整块区间中心；不改阶段算法。
执行审批检查具名人工审阅及文件完整性，不证明科学判断；37 条候选矩阵不是完整研究规范。
详见[审计及兼容限制](inverse-cascade-toolchain-audit.md)。

图 2 的 A2 自适应复现入口独立于上述历史工具链（本地
`experiments/inverse_cascade_fig2`）。`config/problem` 持有强迫、初值、单位及
三阶 mr-ccSAV（`gamma=1000`）与 I 控制；`sampling` 只选最近接受节点（等距取早），
窗口边界保留独立积分辅助点。`scheme` 检查 mr-ccSAV 每个试步的阶段耦合偏差，
超限作为阶段失败缩步重试；`run` 在 I 控制同时约束场误差及 SAV 局部缺陷，并在
接受节点提交采样游标、标量和 `AdaptiveContinuation`，不因采样截步。
`records` 按不可变块写诊断，清单原子选择检查点和已提交块。续算核验配置、源码、
环境和块完整性；旧普通 SDIRK3 与历史逆级联记录不能续接到此格式。
`analyze` 只读显式完整运行，按实际节点时刻裁切积分、计算通量和动/磁能谱
及收支，图表与运行目录分开。`python -m experiments.inverse_cascade_fig2.run plan`
只打印配置；计算需显式 `run --mu ...`，续算需显式 `resume --run-id ...`，
分析入口 `python -m experiments.inverse_cascade_fig2.analyze --run-id ...` 不启动计算。

### 如何跟读一个时间步

从 [固定步推进](../solver/integrate.py) 或 [自适应推进](../solver/adaptivity/controller.py) 的
`scheme.step` 进入具体格式。先看 [普通 SDIRK3](../solver/schemes/sdirk3.py) 中的增量系数与已知项，
再看 [三阶 SAV](../solver/schemes/sdirk3_mrsav.py) 中的标量预测与双右端。
核对单阶段恢复公式时进入 [公共 SAV 阶段](../solver/schemes/_sav_stage.py)。
查空间表示时沿 [Momentum](../solver/momentum.py) 到对应模型的 `solve_columns`。

- [core.py](../solver/core.py) 定义 `State`、`Trial`、`Stage` 与格式协议。
  格式只读上个接受态并返回试算结果。固定步与自适应共同使用 `Result.final` 保存当前接受态，
  `_record_accepted` 更新阶段与诊断记录。`History` 保留供旧调用方导入。
- [registry.py](../solver/schemes/registry.py) 是格式名称、工厂、阶数、估计器阶数、阶段数
  和根容量的归属。增加格式时修改注册信息，调用方从中取得存储容量，不按名称猜阶数。
- [固定步日程](../solver/schedule.py) 累计给定步长并选择最近快照节点。
  [自适应日程](../solver/adaptivity/_schedule.py) 处理终点与严格输出分步。拒步取消当前分步，
  只有接受节点进入快照候选。
- [自适应推进器](../solver/adaptivity/controller.py) 中的 `_TrialEvaluator` 计算速度与可选标量误差、
  CFL 和建议步长。`_Attempt` 只保存一次试步的数据。拒步使用当前 I 估计并保持上个节点的 PI 历史。
  `_commit` 先提交接受态、下一步长和累计计数，然后依次通知 `on_accept`、`progress`、`on_advance`。
  其中任一回调失败都返回与最新接受节点一致的失败结果。`on_attempt` 仍在提交前触发。
- `Model` 隐藏空间布局。MAC 的交错面、Channel 的重复周期末列、Fourier 的实数输出/
  内部复系数和 FEM 的完整 P2 分量系数不能互相当作相同数组使用。
- 移位 Stokes 缓存使用精确系数键；改变网格需要新建模型。直接、张量、recycled、PETSc
  等后端按各空间离散的约定实现，不能用近似步长或较弱的残差检查冒充等价加速。
  MAC 的张量后端用 `TensorStokes(grid, ...)` 创建不预组装稀疏矩阵的 MAC 算子；
  [MACNavierStokes](../solver/mac_ns.py) 在构造时注入该后端并共享算子对象，以使阶段和诊断
  走同一套 `apply_K/D/G` stencils。现有 `TensorStokes(operators)` 保留传入的算子；
  显式访问 `ops.K/D/G` 仍会组装相应稀疏矩阵。`wall_pair` 与固定 $\beta=1$ 的 `wall_cross`
  共享[壁面预条件与最近移位缓存](../solver/mac/_wall_preconditioner.py)；只有 `wall_cross`
  在同一移位内保留顶点谱权重，用于应用一阶垂直壁耦合。两条 MAC 张量路径和壁面预条件
  共享 `scipy.fft` 变换入口；DCT/DST 保持正交归一化，workers 仅作用于各次调用。
  可显式注入 [`WallReducedStokes(grid, ...)`](../solver/mac/wall_stokes.py)：复用同一套 MAC
  算子与壁面谱块，在切向壁面自由度上求解完整修正，不在 CG 中调用全域变换。
  最近精确移位可跨阶段复用；默认后端及既有预条件选项不变。
  Legendre `tensor` 的 96 模态粗压力初值只用于大规模线性响应，粗 LU 归属同一精确
  移位缓存，未改变时间格式、控制器、状态表示或续算上下文。细 Schur 方程和检查仍执行；
  见[优化说明](legendre-optimization.md#第六轮低模态压力初值)。
  大模态速度逆的单轴变换、三对角分解及单精度 Schur 融合归属
  [`_velocity_bands.py`](../solver/spectral/_velocity_bands.py)，数值接受仍归属 `TensorStokes`。
- MAC 直接法、张量法、壁面法和 Channel 直接法共用 [ColumnNorms](../solver/mac/stokes.py)。
  [TensorStokes](../solver/mac/tensor_stokes.py) 将移位对应的压力算子和预条件器交给逐列 CG。
  主流程用返回的零均值压力重建速度，复核原始动量方程和所有单元的散度。
  整批验收保留原归一化与阈值，分列时分别按本列载荷归一化动量残差，返回本列全散度。
  Channel FFT 直接返回逐列检查结果。只提供批次检查的外部后端沿用批次诊断。
  Legendre 有固定边界提升时，首列计入提升场的物理散度，齐次校正列只计算自身的物理散度。
- 弱不可压约束残差与物理散度分别保存和检查；压力零均值按物理积分定义。自然流出压力
  不沿用封闭域规范。具体矩阵、缓存、残差及可选依赖见各模型文档。
- `solver_gpu/mac/` 只依赖共享求解器，不被其反向导入。`CudaMAC` 拥有设备状态、
  定常面外力和显式导入/导出；`_stage_ops.py` 执行双右端、驻留标量、检查与试步摘要。
  `SDIRK3MRSAV` 拥有唯一阶段循环，设备嵌入解沿用共享权重。各 GPU 模型用
  [StageSummary](../solver_gpu/_stage_summary.py) 打包具名检查量。MAC、FEM、Legendre 和
  Fourier 在各自设备端判断线性响应及合成阶段是否满足约束。每次试步只回传一次阶段摘要，
  由 `checked_stage_records` 顺序检查两个标志并生成记录，错误标明阶段序号和方程。
  MAC 的连续性残差等于物理散度，其余后端分开传递两者。Fourier 保留逐场物理散度。
  阶段场、嵌入场和 SAV
  校正留在设备；CPU 运行共享 I 或 PI 控制器。`EvolutionModel` 只描述推进器用到的状态/场操作，
  CPU `Model` 的空间运算接口不变。GPU 基准显式纳入 `solver_gpu/` 到来源；CPU 来源目录
  不新增它。历史记录不回写；新 `pyproject.toml` 和 `uv.lock` 仍正常进入各自的新来源。
  CUDA Stokes 保留最近一次精确移位并原位填充谱权重；壁面右端直接按反射奇偶收缩，
  不生成全场旋度中间量。DCT/DST 分块限制单次 FFT 操作数大小，正/逆变换共用
  打包速度结果；阶段合成用完双右端响应即释放，接受态与各阶段压力仍独立保留。
  第四阶段的打包右端完成后释放早期 Laplacian 和对流场；嵌入组合按共享系数与
  原累加顺序复用第一阶段速度。压力恢复从两个一维轴谱算 Poisson 倒数，不保留二维表。
  设备接受态仅缓存规约后的诊断量，不保留全场 Laplacian。初值和终点需要重新诊断时，
  不构造占位压力和右端；SAV 和自适应点积使用 cuBLAS FP64，结果留在设备，
  不构造全场乘积；CuPy 绑定当前 CUDA 流，共享句柄的指针模式在调用后恢复。
  `solver_gpu.mac.HostHistory` 是可选 `on_advance` 观察器：
  最新接受步的阶段压力转为 NumPy，每隔指定接受步保存一份主机速度快照，环形缓冲
  按容量淘汰旧帧。使用时以 `retain_history=False` 限定标量历史，并不传 GPU `snapshots`；
  求解状态仍在设备，拒步不进入快照。观察器不落盘，不负责进程退出后的续算。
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
- `solver_gpu/spectral/` 初始化从 `solver/spectral/` 复用基、Gauss 点和一维因子。
  原混合模型不装配二维稀疏系统。逐点无散模型上传旋度矩阵和散度矩阵及各自的转置，
  沿原 CSR 行逐项计算。Woodbury 双右端图覆盖投影、精化、压力恢复与逐列复核。
  变步长时同步更新因子和用于原方程检查的两个设备移位系数。
  `_solenoidal.py` 的默认分支另上传约化算子并管理固定图 cuDSS 分解。
  [低秩算法](../solver_gpu/spectral/_woodbury.py) 复用 CPU 一维基，负责奇偶布局、
  移位权重、边界系统与变换回代。[CUDA 执行层](../solver_gpu/spectral/_woodbury_cuda.py)
  负责 cuBLAS 句柄、批量乘法与三角求解、跨流事件和双右端图捕获。
  同一执行层的 `FluxExecution` 为稠密无散 NS 和矩形 MHD 的非线性各自持有固定形状的图。
  矩形 MHD 另用两个实例分别复核双列响应和组合阶段。图内独立展开磁场两分量并求导，
  对速度和磁场都检查全部模态和求积点。材料参数、固定边界或容差改变时重新构造模型。
  每次只更新输入，载荷和提升功从私有区域一起复制出来。模型切换流时由事件排序，
  不支持同一实例并发执行。关闭模型时释放图和私有 cuBLAS 资源。
  CUDA Graph 保留私有工作区，图外原址更新移位因子，图输出按次独立保存。
  两条 CUDA 路径都只缓存最近一次移位，使用后调用 `close()`。
  `model.py` 拥有设备系数、
  外力、固定顶盖和显式传输；`_quadrature.py` 拥有对流、去混叠、lifting 功和诊断；
  `_stokes.py` 拥有移位因子、压力求解和原弱方程检查。GPU 共用 `_stage_arrays.py`
  的 FP64 数组、点积和 SAV 校正原语；时间系数及阶段循环仍只在 `SDIRK3MRSAV`。
  Legendre 的 `_stage_ops.py` 执行质量配对及 lifting 功，分开记录连续性残差与物理散度。
  NS 的系数检查把刚度与压力梯度的质量逆放入同一批，物理散度仍由求积模块独立计算。
  `StageFields` 统一 NS 与 MHD 阶段图的输入布局，每次重传本阶段的场、载荷、压力及时间系数。
  大模态 Helmholtz 的奇偶块、带状扫掠和打包工作区归 `_helmholtz.py`；`_folded.py`
  复用 Gauss 反射给对流和物理散度，不减少原始采样点。两条路径都保留原空间方程检查。
  CPU 控制器读取标量；非恒定外力由调用者提供，返回 NumPy 时才将该外力向量上传。
  新模型不改变现有记录格式、重启协议或 CPU 默认后端。
- `solver_gpu/fourier/` 是可选的双周期 NS、电阻 MHD 与受迫 MHD 后端。
  初始化复用 `FourierSpace` 的网格和频带；`model.py` 拥有设备状态、外力和显式传输；
  `_operators.py` 拥有横向坐标编解码、双精度 FFT 和批量移位响应。只有可销毁的临时半谱允许 cuFFT 覆盖。
  `_reductions.py` 对连续数组计算 Parseval、SAV、双右端与 MHD 阶段动量缺陷、
  全物理网格散度极值和受迫 MHD 诊断。
  `_nonlinear.py` 拥有去混叠通量；大网格 MHD 按物理行分块，沿 y 轴只变换保留的 x 频带，
  不减少乘积采样点。NS 保留梯度；MHD 使用消去压力的无迹动量和反对称感应通量。
  `_stage_ops.py` 接入同一四阶段 `SDIRK3MRSAV`，完整检查两个响应及组合后的阶段方程。
  大网格 MHD 只在严格频带内保留跨阶段载荷，由 `_stage_band.py` 按原顺序
  拼回完整双右端；复用组合阶段的双场散度 FFT 形状逐个检查两个响应。
  `_reductions.py` 写入组合阶段的散度半谱时同时规约连续性最大值，不生成全谱模长数组。
  CPU 控制器读取规约标量。

共同推进器保留当前状态、每步标量诊断、最后接受步的阶段压力及指定快照，不默认保存
每一步全场。诊断、阶段和根历史随步数增长。快照保存请求与实际时刻；最近节点同距时
取较早节点。失败试算不成为接受结果；已接受状态及允许保存的前缀保留。自适应终点可
用短于最小步长的对齐步，但仍执行原有误差和阶段检查。显式 `min_step_policy=force`
另有允许有限超容差下限步的规则，见[规格](spec.md)，不据此声明原容差已满足。

## 共享固定次数标量校正与记录

各 SAV 格式负责构造自己的阶段右端和预测值。[StageEquation](../solver/schemes/_sav_stage.py)
保存已知系数，并定义速度、压力和标量残差的恢复公式。CPU 三种格式共用 `solve_sav_stage`，
其中两列响应共享同一移位矩阵。动量表示负责质量与边界提升配对，三阶可选融合计算保持原有顺序。

[标量校正](../solver/schemes/scalar_correction.py) 定义公共标量商和各阶每阶段固定的 1、1、2 次校正。
速度、压力和残差使用倒数第二次迭代处的冻结因子与最终标量值。
试步中响应内积溢出会触发数值拒步，非法格式参数仍作为输入错误报告。
registry的n_corrections对普通格式为0、SAV为1/1/2；n_roots保留历史存储预留容量。

run_support/records.py的save_scalar_corrections共用写入附加标量诊断；公共save_result
与楔腔独立循环都调用它。Molenaar流式布局另有同接受步对齐的scalar_corrections数据集，
列为count/predictor/r1/r2/frozen_factor，保留原stage_records历史根槽。

Stage的corrections、correction_predictor、frozen_factor是当前标量诊断，
stage_diagnostics由固定与自适应推进器共用。当前candidates/root_residuals为空，
不再把校正值当成原自洽多项式的实根；普通格式的校正序列也为空。

公共HDF5保留schema_version=1并增添scalar_solver、stages/r和
corrections/count/values/predictor/frozen_factor。
scalar_solver为fixed_count_frozen_factor时，count必须按阶数为1/1/2，
values末值等于阶段r，冻结因子对应倒数第二次迭代值；unused位置填NaN。
普通格式scalar_solver为none、count为0。FEM及复用其校验的圆柱/Hele–Shaw读取器
验证次数、有限性、填充、末值及冻结因子一致性。

roots/*的历史预留形状不变；当前根计数为0，候选和根残差均为NaN。
roots/selected是stages/r的兼容别名，不能解释为原多项式的实根。
没有scalar_solver属性的旧记录继续执行历史实根候选校验；不回填校正字段或重写来源。
来源哈希区分新旧算法，旧冻结worker保留其原实现和导入路径。

## 控制器配置只在共同入口实现

experiments/controllers.py（本地材料：`../experiments/controllers.py`） 拥有：

- `make_controller`：I/PI 构建、嵌入估计器阶数匹配、`max_step=null` 到内部无穷的转换。
  `max_steps`、`max_rejections` 必须是整数，布尔值和浮点数不作为整数接受。
- `controller_settings`：将实际控制器转成可保存的配置，无穷最大步长写为 JSON `null`。

每个实验仍拥有默认容差、初始步长、快照规则及是否允许联合标量控制。新增当前源码调用方
直接导入共同模块，不依赖周期实验的 `run.py`。控制器的数值更新公式仍在 `solver/adaptivity`。

## FEM 物理装配与表示转换

每种 FEM 物理模型通过 `_convection_load_with_lifting` 集中计算对流弱载荷与 SAV 功。

| 归属 | 职责 |
| --- | --- |
| [FEMModel](../solver/fem/model.py) | 默认齐次封闭装配；共同 Riesz 质量逆、有限性检查与计时；共同弱载荷返回入口 |
| [ClosedCavityModel](../solver/fem/cavity.py) | 固定顶盖迹和同一体积求积下的 lifting 配对，保留封闭压力规范 |
| [OpenFlowModel](../solver/fem/open_flow.py) | 同一体积对流、边界 transport、对流边界能量通量与 SAV 边界功 |
| [HeleShawModel](../solver/fem/hele_shaw.py) | MWR 系数、反应项、压力入口和可选入口动能修正；沿用开放流动装配 |
| [FEMMomentum](../solver/fem/momentum.py) | 弱动量表示、载荷配对与求解；物理状态仍为同一速度系数 |

固定边界模型在设置边界值后调用 `_cache_boundary_terms`，保存弱载荷、Riesz 系数和连续性贡献。
`FEMModel._stokes_rhs` 只给首列加上相应表示的边界载荷，`_stokes_responses` 逐列重建完整场，
仅单列求解缓存求积场。[线性求解](../solver/fem/stokes.py) 中的 `_Checks` 分别记录弱动量残差、
连续性残差、压力规范和一致质量逆下的系数残差。

修改物理装配时，让 Riesz 与弱载荷共用同一公式。`_nonlinear_load_with_lifting` 是弱载荷
表示的缩放扩展点；Hele–Shaw 的 beta 在弱载荷路径中先缩放载荷，Riesz 路径保持质量逆后
再缩放的既有运算顺序。不要因复用装配而重复缩放或改变顺序。

一致质量、固定迹、SAV边界功和完整残差检查保持原义；标量校正采用[ADR0002](adr/0002-fixed-sav-corrections.md)。多右端 Stokes 的第一列携带已知
边界/连续性载荷，SAV 修正列为齐次响应；物理散度检查覆盖完整场。弱载荷残差仍使用一致
质量逆，较保守的归一化不能替代原方程检查。开放流动配对与压力约定见
[ADR0001](adr/0001-open-flow-sav-boundary-work.md)；性能配置见
[FEM 优化](fem-optimization.md)及[多重网格对照](fem-multigrid.md)。

### CUDA 有限元

[`CudaFEM`](../solver_gpu/fem/model.py) 在构造时复用 CPU 封闭域空间和装配，省去主机 LU。
[`_assembly.py`](../solver_gpu/fem/_assembly.py) 保留全分量与自由度映射，按质量与刚度
非零位置的并集构造 CSR 图，并对称缩放速度、压力和积分乘子。原 CPU 基函数表在初始化后可释放。
[`_quadrature.py`](../solver_gpu/fem/_quadrature.py) 使用实际求积点、P2 参考基函数和每个
三角形的逆雅可比，按自由度固定顺序汇总单元弱载荷。全部积分点都参与物理散度检查。

[`_stokes.py`](../solver_gpu/fem/_stokes.py) 管理 cuDSS 资源，两个速度分量共享一个标量
一致质量因子。一次阶段同时求解两个 Stokes 右端。移位变化时仅复用符号分析，重新数值分解，
相同移位则复用数值因子。恢复原坐标后逐列验证弱残差、完整连续性和积分规范。
[`_stage_ops.py`](../solver_gpu/fem/_stage_ops.py) 将弱载荷接到共享三阶循环，第一项速度
乘质量矩阵，已装配的对流、力和扩散直接组合。两次批量质量逆覆盖两列响应残差、对流
对偶范数与最终阶段残差。压力除以步长后重新消去常量舍入误差。
时间控制器只接收摘要。显式下载恢复原 P2 分量和 P1 阶段压力，时变 CPU 外力会按阶段上传。
未接入开放边界、非零壁面、其他时间格式或持久化。依赖仅随独立 `gpu-fem` 选项加载。

## 运行记录的共同流程与专属读取

[run_support/records.py](../run_support/records.py) 拥有共同机制，不导入实验或计算入口。
experiments/records.py（本地材料：`../experiments/records.py`） 仅保留旧名兼容导出，不维护第二份记录实现：

| 函数 | 职责 |
| --- | --- |
| `run_identity` / `source.provenance` | 有效配置与来源的身份编码；显式源码清单、依赖、平台、线程环境记录 |
| `write_json` / `save_result` | 临时文件写入并替换；公共 HDF5 结果布局 |
| `load_record` | 配置/结果校验和及完成状态的共同检查，不替代专属表示校验 |
| `reusable_run` | 经专属 reader 查找同配置、同来源、同身份的完整结果 |
| `begin_run` | 新建尝试，保存配置、配置摘要和 running manifest |
| `finish_run` / `fail_run` | 已发布结果的完成状态，或无法产生结果时的设置/存储失败记录 |

计算入口先解析有效配置、补齐计算所需的来源信息，再查找可复用记录或新建尝试；模型
构造和积分仍由计算入口负责。公共结果先写入 pending 文件，实验补齐网格、标签、物理
观测及 attempts 后发布 `results.h5`，再最终化 manifest。MAC 与楔腔保留各自原有写入/
复用流程中的专属策略，建立和完成记录使用共同函数。保留各家族 `started`、`created_utc`、
`finished_utc` 等原字段约定，不为统一外观重命名旧字段。

| 记录家族 | 当前读取入口 | 校验或重建扩展 |
| --- | --- | --- |
| 通用 MAC | [load_record](../run_support/records.py) | [postprocess/mac.py](../postprocess/mac.py) 的保存场解释；旧 experiments.plotting 仅导出该入口 |
| MAC 自然节点续算 | [mac_checkpoint](../run_support/mac_checkpoint.py) | 独立的 `mac-natural-node-v1` 面场、SAV 标量和 PI 续算状态。[报告工具](../tools/mac_restart_report.py) 只读显式运行编号 |
| 排版/外部工具 | [postprocess/plotting.py](../postprocess/plotting.py) 的 `latex_binary`、`usetex_available`、`latex_style` | 唯一工具定位入口：先查 `PATH`，再查 `/Library/TeX/texbin`、`/usr/local/texlive/*/bin/*` 等标准位置（MacTeX 常不在非登录 shell 的 `PATH`）。`latex_style` 有工具链时启用 `text.usetex`、否则回退 mathtext；需要 PDF 表的分析（no_slip 参考收敛等）经此判断是否编译，缺工具记 `pdf_status` 而不是数值失败 |
| 周期 Fourier | `experiments/periodic_ns/records.py:load_periodic`（本地） | Fourier 表示、布局与压力标签 |
| 双周期 Fourier 定步基准 | [只读对照](../tools/report_fourier.py) | 在 `runs/fourier_single` 读取显式配对的清单与 NPZ。核对旧版 `fourier_leray` 和新版 `fourier_solenoidal`、`transverse_complex_v1` 标签。报告输出到 `reports/fourier_single` |
| 周期 Fourier MHD | `experiments/periodic_mhd/records.py:load_mhd`（本地） | 独立记录家族，补充 `final/magnetic`、`snapshots/magnetic`，省略阶段压力，检查两次校正计数。Zhou 算例另外保存和校验 `snapshots/flux` 与 `snapshots/current`，由本地 `analyze_zhou` 读取两条显式运行记录 |
| 受迫 MHD 逆级联 | `experiments/inverse_cascade/records.py:load`（本地） | 独立记录家族，复用公共 HDF5 与来源机制；补充磁场及 `spectra/{times,K,Pi_E,Pi_Q,E_u,E_B}`，检查谱抽样与接受步对齐、双场形状及两次标量校正。低通收支列 `E_low/Q_low/power_*_low/diss_*_low` 为**可选**：新记录写入并校验形状，旧记录缺列不得报错、不回填。只读分析显式指定运行、完成扫描或 chain，burn-in/块长为分析参数，不自动扫描或求解 |
| 受迫 MHD R1 | `experiments/mhd_r1/records.py:load_r1`（本地） | 复用公共 HDF5，补充初末磁场与 `spectra/{step,times,K,E_u,E_B,Pi_E,Pi_Q}`；仅完整记录可复用并生成报告 |
| 受迫 MHD R1 自适应 | `experiments/mhd_r1/adaptive_records.py`（本地） | `fourier-mhd-r1-adaptive-v1` 的检查点仍保存物理场。JSONL 提交前缀及按接受步去重的 NPZ 样本由 manifest 绑定提交边界与两代续算状态。只读加载无需构造模型，历史记录保留原身份，同源续算仍须校验配置和来源 |
| Channel | `experiments/channel_ns/records.py:load_channel`（本地） | 周期面布局、壁面与阶段压力 |
| Bandaru 通道 MHD | `experiments/bandaru_mhd/records.py`（本地） | 普通与 mr-ccSAV 固定步 SDIRK3；保存面速度、顶点磁通、中心线和受力时序；SAV 另存各阶段标量、两次校正及冻结因子。可另存较密的动画节点。格式对比及动画只读显式完整运行，不启动积分 |
| Bandaru Fig. 13 | `experiments/bandaru_mhd/plot_figure13.py`（本地） | 分支记录独立于单次启动；保存各 \(Q\) 点的初末场、末段诊断、有限窗资格。只读绘图不续接、不积分 |
| 封闭 FEM | `experiments/fem_ns/records.py:load_fem`（本地） | 独立配置、网格/DOF、系数与阶段/根检查 |
| 圆柱 FEM | `experiments/cylinder_ns/records.py:load_cylinder`（本地） | 专属表示与物理观测；同文件还拥有 native benchmark 读取 |
| Hele–Shaw | `experiments/hele_shaw_airfoil/records.py:load`（本地） | 实际网格、MWR 压力/力与 Darcy 参照 |
| 楔腔 | `experiments/wedge_cavity/report.py:load`（本地） | 专属快照和逐帧阶段压力布局、旧配置约定 |

新只读代码直接导入专属 reader 与共同记录工具，不从计算入口取得读取函数。读取可按
保存网格重建基函数、插值和表示检查，不构造动力模型、重生成网格或启动积分。PETSc、
Gmsh 等计算依赖保持按需导入；已有保存网格的读取不要求这些依赖。

### MAC 自然节点检查点

[续算工具](../tools/mac_restart.py)持有零外力方腔的算例、联合 PI 参数和累计接受步目标。
共享 `integrate_adaptive` 处理所有试步和拒步，只在 `on_advance` 发布接受节点，
不为分段改变绝对终点。跨进程输入包括全量交错面速度、时间、SAV 标量、下一步长、
前次接受的联合/速度/标量误差和累计尝试、接受次数。求解缓存与阶段压力无需续接。
CUDA 通过 `_ResidentMAC` 协议的 `download_state` 和 `upload_state` 显式传输，
CPU 读者不导入 CuPy。`_BlockRecorder` 缓冲试步及已接受节点，仅在完整块发布后更新起点和父摘要。

一个运行编号只允许一个写进程，使用 POSIX 文件锁。在同一文件系统临时目录中写
HDF5、读回核验并附加逐次尝试和逐节点记录，以目录改名发布完整块。
检查点文件的无覆盖发布要求硬链接支持。续算和离线核验共享 `committed_blocks`，
验证每个已发布块的文件摘要、前块摘要和步数时间衔接。临时目录不参与读取。
恢复要求配置及来源一致，来源覆盖计算入口、检查点实现、求解器、环境锁文件和版本，
CUDA 另含 `solver_gpu`、设备和 MPS 参数。分块间隔与累计目标不参与身份。
报告复核各次试步所用步长和 PI 历史，支持与连续推进对照。历史 `results.h5` 与
`HostHistory` 保持原语义。[复现实例](../tools/README.md#mac-续算验证)列出提交与读取命令。

### 来源范围与分阶段迁移

[run_support/source.py](../run_support/source.py) 拥有来源发现和哈希，具体用法见
[运行支持说明](../run_support/README.md)。新的 `provenance(task_paths=...)` 默认仅包含
`solver/`、`run_support/` 的 Python 文件及 `pyproject.toml`、`uv.lock`、`.python-version`。
任务需显式列出实际依赖的文件或目录；目录仅收集 Python，显式文件也可记录任务数据。
缺文件、空源码目录或越出源码根目录的路径均拒绝；显式源码清单拒绝根内/根外符号链接，
也拒绝路径中的链接及嵌套目录链接，避免静默漏项和快照丢失导入名称。源码根本身可规范化。
路径排序、去重，
以相对路径和文件 SHA256 生成 `source_schema=2` 的来源；`source_files` 保存确切清单。
绝对位置不进入代码哈希；平台、Python、依赖和线程设置仍独立参与完整来源。
显式来源补录必需的 scikit-fem/pymetis 版本；可选后端版本仍由实际计算入口补齐。
这是新身份策略，不是旧来源的重命名；不得以新策略重算并覆盖旧 manifest。

MAC 续算、CUDA FEM 和 Legendre 共用 `benchmark_provenance`。计算入口只声明自身路径和
是否使用 CUDA。该函数以实际导入的求解器为根，允许相邻作业目录单独提供 `tools` 或
`run_support` 包，按可迁移的相对路径记录。CUDA 另含设备、MPS、驱动、运行时和库版本。
作业编号不参与跨作业续算身份。只读报告保存输入路径与摘要、分析来源、参数和状态。
Legendre 报告用 `source_fingerprint` 从新记录的清单复算摘要，对有异常拒步的 PI 运行检查
逐次求解及分解计数。缺少这些字段的历史记录保留原来源，只检查可由历史字段确定的范围。

首个迁移入口为 `periodic_mhd/run.py`，显式包含自身、专属 reader、初值定义和包初始化；
只读分析和其他任务不再改变其计算身份。任务调用方拥有清单完整性，当前不自动推断导入闭包，
只支持同一源码根目录下的任务。专属 reader 继续验证真实表示，不由共同 load_record 替代。

尚未迁移的 `experiments.records.provenance` 仍使用 `legacy_provenance` 的广泛发现策略：
按历史顺序遍历 solver/experiments/tools，再附加 run_support/postprocess，确保抽取后的真实实现也被哈希。
这类入口仍会受无关本地任务影响，不能据此宣称所有实验已解耦。源码捕获和校验共用
`legacy_source_files` 或显式 `source_files`；圆柱/翼型/跨规模快照、低高频脚本均包含
run_support/postprocess。逆级联数值身份包含共同记录实现，但不把只读 postprocess 加入
计算核心目录；旧 chain 不允许被悄悄续接到新来源。
旧冻结源码本身不修改；生产 retarget 继续拒绝本次公共依赖变化。

### 历史兼容与冻结源码

- `experiments/workflow.py` 保留 MAC 计算入口和公共工具旧名的兼容导出；各实验 `run.py`
  保留 `load_*` 旧名导出。新当前源码调用方使用新的归属，旧调用路径不承载另一份实现。
- 冻结源码可能没有 `experiments.records` 或 `experiments.controllers`。在指定旧源码中
  运行的 worker/脚本保留该源码支持的导入路径。已存在的兼容入口包括圆柱对比 `WORKER`、
  三个 Kolmogorov `--source-root` 入口，以及 FEM benchmark worker（本地材料：`../tools/benchmark_fem_adaptive.py`）。
  修改这类入口时检查其实际解释器、工作目录和选定源码，不能只验证当前源码导入。
- 新配置不自动给旧可选参数补默认键；读取旧记录使用记录自带的来源计算身份。修改代码
  会改变新运行的来源哈希，不把新代码标记成旧来源，也不重写旧配置或结果。
- 实验表示标签明确区分自然出口、回流耗散出口及压力入口修正；瞬时半离散物理压力与
  阶段增量乘子分别命名。旧楔腔缺少字段时保留真实的 `r0=1`、移动角点解释；当前默认
  `r0=0`、静止角点不回填到旧记录。

## 公共只读后处理与任务工具

[postprocess](../postprocess/README.md) 是独立的只读 module：`mac.py` 解释完整保存的
MAC 面数组，`plotting.py` 拥有字段/历史图及公共 TeX 样式，`snapshots.py` 拥有快照
统计/报告/CLI，`diagnostics.py` 拥有显式保存诊断分析。它们只依赖共同记录、数组/绘图库
及 MACGrid 几何工具，不导入实验、任务工具、动力模型、推进器或线性求解实现。
solver/run_support 不反向依赖后处理，读取、持久化与渲染仍分开维护。

保持 `read_run_fields` 五元组、速度格心平均取模、内部顶点旋度及原请求/实际时刻规则。
读取前校验输入完整性/完成状态，额外拒绝显式非 MAC 布局、快照数量/形状不符及非有限
时刻/字段；不靠广播或截短 zip 悄悄解释其他布局。历史无标签 MAC 记录继续读取。
零快照可以读取历史，但快照报告拒绝补算。诊断分析保留旧固定步 MAC 字段要求，可描述
显式 failed 接受前缀，CSV 仍标记失败；分析成功不等于输入运行成功或物理合格。

公共命令 `python -m postprocess.snapshots --run ...` 不要求 tools/experiments。
原 `tools/plot_speed_snapshots.py` 和 `report` 导入委托同一 `main/report`，不再拥有
另一份参数解析/报告逻辑。`experiments.plotting/analysis` 保留旧名 adapter；固定两种
格式/斜率二的 reference-error 图仍留在实验。当前实验分析直接导入公共 owner，任务特有
统计、表示与报告仍不合并。参见 [工具归属清单](../tools/README.md)：其余 benchmark、
probe、rerun/search 会计算，仍保留任务依赖和原源码选择路径，不冒充只读命令。

新公共报告来源显式选择 postprocess 加默认核心/环境，覆盖实际读取/渲染/参数解析/报告
代码，不扫描其他任务；输入计算来源不回填或重算。旧广泛来源/快照清单在原有顺序末尾
附加 postprocess，缺该目录的真实旧源码仍支持；新依赖/来源改变不被自动视为旧同源。
尚未迁移的广泛来源入口仍会受分析文件改动影响，本阶段不整体迁移所有任务身份。

抽取时修复公共渲染的两个边界：单面板历史的 Axes 标量索引；没有 TeX 时默认显式关闭
继承的 usetex=True。可用性上下文覆盖字段/历史图及诊断报告的实际创建和保存，而非只
要求调用者主动进入样式 helper；调用者原本关闭 TeX 时不会因发现外部工具而自动启用。
TeX 工具定位及样式/PATH 在异常时恢复，由实际公开渲染/报告测试覆盖，不改变数值公式。既有记录、冻结源码、默认计算参数、忽略规则和跟踪范围不改。

## 保存布局与分析约定

`runs/<实验名>/<运行编号>/` 保存有效 `config.json`、含来源/状态/校验和的 `manifest.json`、
公共工作流的 `results.h5` 和 `run.log`。专属研究也有 NPZ/JSON 命名空间，以对应家族说明为准。
公共 HDF5 保存时间/步长、诊断、最终状态、请求/实际快照节点、阶段残差、标量校正诊断和历史根槽。

低/高频制造解诊断由 `tools/rerun_low_high_stability_probe.py` 重跑当前格式，
沿用独立 `runs/low_high_stability_probe/<run-id>/` NPZ/JSON 命名空间。
它读取显式旧基准参数、创建新身份并保存当前源码；不将新固定校正冒充旧求根结果。
schema 2 的九列历史以 metadata/history_columns 为准，其中第六列记录实际耦合因子偏离1的最大值；
额外 `stage_records` 保存两次校正、预测值、冻结因子、实际耦合及完整残差，
以 `stage_times=history[1:,0]` 对齐，列名由 metadata/stage_columns 给出。
对应报告内的 `plot.py`、`verify.py` 仅读取显式运行目录，旧schema 1及旧报告保持原记录。
`tools/search_low_high_stability_steps.py`复用该计算入口，仅覆盖有效配置的dt，
在`step_search/<batch-id>/cases/`保存各步长两方法的新运行；搜索索引保留全部状态，
按全过程SAV误差、前期精度及原格式范数爆破条件筛选。并发进程数是执行控制，不改数值公式。
`tools`是可导入的辅助脚本包，命令行入口仍可直接执行；分析脚本仅读显式完成批次及已核验基准。
128²长算将当前数值源码冻结到`search_128/<job-id>/source`，从该副本导入并保存每档记录。
独立报告的state/completion标记计算、核验和绘图阶段；短窗定位与正式T=30表分开，
必要的T=40观察单列，不把线性化Ritz筛查或短窗成功当作完整非线性资格。

阶段数和候选容量由 registry 指定：Euler 为 1/1，SDIRK2 为 2/3，SDIRK3 为 4/5；当前所有格式
的实际根计数为零，不使用的候选位置填 NaN。`final/stage_pressure` 是最后接受步的阶段乘子。

FEM 保存实际网格、DOF 映射和完整 P2/P1 系数；压力规范及所需库版本随表示检查。快照中
是否存在物理压力以专属标签为准，不能从阶段乘子推定同阶端点压力。更具体的布局见
[FEM](fem.md)、[Channel](channel.md)、[Fourier](fourier.md)、[谱方法](spectral.md)、
[Hele–Shaw](hele-shaw.md)和[回流出口](backflow-outlet.md)。

`--rerun` 新建尝试，失败或损坏记录不当作完整结果复用。设置/存储失败可能只有 manifest
和日志，读取仍需具备完整性检查所要求的文件。强制结束可能留下 running 或临时文件；
没有 checkpoint 续算或持久化事务保证。

分析只消费显式运行/批次编号，输出到 `reports/<分析名>/<分析编号>/`，记录输入路径、
校验和、分析代码来源、参数与状态。项目内输入使用可迁移的项目相对路径。失败前缀可
作诊断，精度/收敛表要求完整且兼容的记录。参考细化差是敏感性证据，不是严格误差上界。

## 核心验证与任务测试的依赖边界

`tests/core/` 直接验证公开算子、Model/阶段、固定/自适应推进、公共运行记录及公共只读后处理。
`tests/references/` 是测试私有的数学参照 module：`ode.py` 拥有已知旋转 ODE 和可控
Trial 缺陷，多个格式/控制器测试共享它，不再从 `test_sdirk3` 或 `test_joint_adaptivity`
导入。`mac.py`、`fourier.py`、`channel.py` 只保留测试所需的显式数学构造，不导入任务配置、
campaign、runner 或任何被收集的测试文件。格式直接从 solver 的 registry 导入。
这些参照不是新增运行时 API，solver、run_support、实验及工具不反向导入 tests。

连续制造解的外力由解析导数给出；Channel 固定网格时间参照使用独立 NumPy stencil，
不以模型的 K/N 生成时间 MMS；FEM 已有指数半离散轨迹只声明时间验证，不冒充独立 PDE
空间参照。任务中的制造解/初值实现及其来源归属不变；测试侧显式写出数学问题，而不是
为避免实验依赖把全部任务构造包装成另一套生产工厂。不会自动同步两个侧的配置默认值。

`tests/tasks/` 保留任务配置、专属读写/分析、扫描、动画、物理观测、工具探针和历史材料测试。
同名文件可在两侧分别存在，但单个旧测试函数只归属一侧。例如 MHD 的解析通量/扩散在
core，研究运行/只读比较在 tasks；开放边界的已知功常数在 core，保存标签在 tasks；
FEM 求积/Model 在 core，实际 workflow 的 MMS 模态投影和默认求积资格在 tasks。
可选 PETSc、Gmsh 等**求解器**机制仍归 core，不能靠移到任务侧隐藏跳过项。

默认 `pytest -q` 继续运行全部现存测试；`pytest -q tests/core` 明确选择核心。
[tests/core_distribution.py](../tests/core_distribution.py)提供隔离分发seam：
`python -m tests.core_distribution`仅复制solver/run_support/postprocess、core/references、测试包初始化、
本入口、core_requirements校验/JSON及环境文件，在新进程中实际运行核心套件。`-I` 隔离原检出/PYTHONPATH，禁止
experiments、tools、tests.tasks 导入且禁用无关自动加载插件；不安装环境、不复制研究材料。
`test_core_distribution`只验证该边界下的收集，完整隔离执行须另外运行上述命令。
[core_requirements.json](../tests/core_requirements.json)是少量关键核心机制必需函数的唯一节点
来源；core_requirements.py仅校验声明/收集结果。隔离pytest插件在收集结束时强制校验，
收集模式与执行模式均拒绝缺失或移入tasks的登记函数。参数化按函数标识匹配，不固定总数，
也不证明未登记机制或参数组合完整；登记内容的变更由审查判断，导航表不复制这些节点。

`tests/checks`是随检出提供的仓库/运维测试：验证CI配置、实际隔离漏项拒绝及真实临时Git
仓库的只读预检。它可调用tools/Git，但不复制到solver-only隔离副本。默认pytest仍收集它与
现存tasks；mypy显式包括新公共预检及必需机制校验。CI复用默认mypy、全发现pytest与实际
core_distribution，不因为已有collect-only测试就省掉真实隔离执行。
`test_postprocess` 还在另一个无实验/工具/测试包副本实际执行快照 CLI，除 MACGrid 外
禁止所有数值模块导入，并逐字节检查输入不变。测试仍复用已安装的完整依赖，不是最小
依赖安装证明；真实 TeX 执行和专属家族后处理另有范围。随后本地化按获批清单仅取消研究跟踪，
不解除本地计算工具对实验的真实依赖，也不改变默认测试发现范围。

## CI与只读工作区预检

[core.yml](../.github/workflows/core.yml)在PR、main推送和手动触发时用Python 3.14与锁定dev
依赖运行既有三项检查，pytest以-ra列出skip。Actions固定提交、contents只读，不保留checkout
凭据，不设置容错继续或修改远端保护。配置采用合法YAML的JSON语法，便于stdlib做配置契约
测试而不增加依赖。当前本地只验证配置与同等命令；托管安装/执行及必需检查设置另行验收。

[worktree_check.py](../tools/worktree_check.py)拥有只读Worktree身份及CLI，不属于solver、
run_support持久化或postprocess。必需显式root/分支/完整HEAD/profile，可选解释器/upstream；
Git读取禁用可选索引刷新与fsmonitor hook，不接受环境覆盖实际仓库。不匹配、dirty、detached、
非仓库或mixed布局均退出2。full-local仅确认研究源码/任务测试存在，不证明完整本地依赖。
解释器按可执行路径而非基础Python的符号链接目标区分venv；upstream只读本地配置。
调用者用-B和成功连接、后续Git命令仍绑定-C目标；本入口不切目录/分支、不安装hook、不执行
后续写入，也不保证检查后状态不变。详见[工具使用](../tools/README.md#工作区身份预检)。

## 修改后的验证与文档维护

| 修改内容 | 优先运行的已有测试 |
| --- | --- |
| 双周期 Fourier 坐标与压力 | `tests/core/test_fourier_{solenoidal,model,stokes,integration,mhd}.py`，实卡对照见 `tests/gpu/test_fourier.py`。运行与报告的读写检查见 `tests/checks/test_fourier_workflow.py` |
| 受迫 MHD 高／负阶耗散、常数摩擦与通量 | `tests/core/test_forced_mhd.py`；本地 `tests/tasks/test_inverse_cascade_workflow.py` 保留逆级联记录验证，`tests/tasks/test_r1_adaptive.py` 验证 R1 自适应续算 |
| 共同控制器配置 | `tests/tasks/test_controller_config.py` 及受影响家族的 workflow 测试 |
| FEM 装配或动量表示 | `tests/core/test_fem_weak_load.py`；core 下 `test_backflow_outlet.py`、`test_wedge_cavity.py`、`test_hele_shaw_inlet.py` 保留独立功参照 |
| CUDA 有限元 | `tests/checks/test_cuda_fem_assembly.py` 验证主机图和映射，`tests/gpu/test_fem.py` 在实卡对照独立求积、解析压力和拒步轨迹 |
| 逐点无散 Legendre | `tests/core/test_solenoidal_*.py` 验证原方程、顶盖、压力和拒步，`tests/gpu/test_solenoidal.py` 在实卡对照，`tests/checks/test_solenoidal_benchmark.py` 检查计时记录 |
| 核心记录与来源范围 | `tests/core/test_run_support.py`、`tests/core/test_record_compatibility.py`；旧导入/冻结 worker/显式 MHD 来源见 `tests/tasks/test_record_compatibility.py` |
| CUDA 阶段摘要与异常 | `tests/checks/test_cuda_stage_summary.py` 用主机标量核对两类失败及连续性解释，`tests/gpu/` 在实卡验证打包、压力和完整推进 |
| CI、必需核心节点与只读操作预检 | tests/checks、core/test_core_requirements、core/test_core_distribution；发布仍实际运行core_distribution |
| 保存、复用、只读加载 | tasks 下各家族 workflow；`tests/tasks/test_fem_workflow.py` 含独立进程读取与 rerun/损坏检查 |
| 公共只读报告/CLI 与 TeX 样式 | `tests/core/test_postprocess.py`、`tests/core/test_plotting.py`；旧导入/冻结捕获另见 `tests/tasks/test_postprocess_compatibility.py`、`tests/tasks/test_record_compatibility.py` |
| MAC 检查点与进程间续算 | `tests/core/test_mac_checkpoint.py`、`tests/checks/test_mac_restart_*.py`，含独立启动和冻结源码布局 |
| 自适应接受、终点、失败观测与自然节点续算 | core 下 `test_adaptivity.py`、`test_min_step_policy.py`、`test_accepted_observers.py`、`test_adaptive_continuation.py`、`test_tensor_stokes_adaptive.py` |
| 线性后端或可选依赖 | 对应算子/求解器测试和完整阶段测试；单独报告跳过项的覆盖限制 |

每次数值修改后运行相关测试，持续运行 `uv run --locked mypy`；发布/合并代码前运行
`uv run --locked pytest -q` 及 `uv run --locked python -m tests.core_distribution`。
仅文档变动检查链接、描述与源码的一致性，不把上一次完整测试
写成本次重跑。验证结果与限制写入 [validation.md](validation.md)，不在本文件复制容易
过期的测试数量或性能排名。新增测试验证公开行为和独立参照，不复制内部函数的实现。

修改归属或接缝时更新本文件对应章节；用户确认范围改变时更新 [spec.md](spec.md) 与
[CONTEXT](../CONTEXT.md)；领域术语和有实质取舍的决定分别进入 GLOSSARY 与 ADR。
保留模型、推进、持久化和分析的分工，避免在新的计算入口或 reader 中重新复制共同机制。
