# CUDA 阶段、设备状态与工作区

[返回架构导航](architecture.md) · [时间格式](architecture-stepping.md) · [空间模型](architecture-spatial.md)

## 从三阶试步到一次摘要回传

[DeviceModel 和 DeviceStage](../solver/schemes/device_stage.py) 只定义阶段所需的操作和数据。
`solver` 可以在没有 CuPy 的机器上导入。六个后端的阶段工厂用同一个返回协议接受类型检查。
[三阶驱动](../solver/schemes/sdirk3_mrsav.py) 拥有时间系数、试步顺序、嵌入组合和冻结校正的调用顺序。

| 顺序 | 数据或方法 | 修改时应核对 |
| --- | --- | --- |
| 1 | `StageForcing.term` | 常量合并权重，时变外力按阶段采样。后续还要用的可变缓冲必须保留快照 |
| 2 | `pack_loads`、`solve_stage` | 同一移位求解已知项和对流项，`DeviceResponses` 携带两组速度、压力及 `DeviceLoads` |
| 3 | `correct`、`work` | 空间后端给出配对和边界功。[公共原语](../solver/cuda/stage_arrays.py) 返回 `DeviceCorrection` |
| 4 | `check` | 各后端按原方程分别检查线性响应和合成阶段，返回下一阶段需要的线性项和 `PendingStage` |
| 5 | `finish` | [阶段摘要](../solver/cuda/stage_summary.py) 一次回传各阶段标量，先检查线性解再检查对应阶段。压力和嵌入解仍在设备 |

[共用状态](../solver/cuda/state.py) 带模型所有权标识。MAC 扩展自己的节点诊断，Legendre 可缓存物理散度。
Fourier 的半谱和逐场散度有独立布局。MAC 中连续性残差等于物理散度，摘要只传一次。
每个阶段的 11 或 12 个标量按 `StageSummary` 的字段顺序由一次内核调用写入一行。
[设备打包测试](../tests/gpu/test_stage_summary.py) 逐项对照原有堆叠结果，包含两个独立的布尔判据和非有限值。
[主机布局测试](../tests/checks/test_cuda_stage_summary.py) 在无 CUDA 的环境中也能验证字段顺序。

## 图捕获、重放和释放

[GraphExecution](../solver/cuda/graph.py) 管理同一执行序列中的图和完成事件。
`ArrayGraph` 为单张图保留独立的临时内存池，检查输入的形状、类型和设备，每次把结果复制到独立数组。
[BatchBLAS](../solver/cuda/blas.py) 持有私有 cuBLAS 句柄与工作区。更换流时先绑定流，再绑定工作区。
[solver_stream](../solver/cuda/streams.py) 用双向事件在调用流与 cuDSS 所在流间交接。
FEM 在建模时分解质量矩阵，整次试步在该流上执行。矩形直接法在首次求解时确定所在流。

- [FieldGraphs](../solver/spectral/cuda/_field_graphs.py) 负责稠密强无散 NS 和矩形 MHD 的通量。
  同一矩形 MHD 实例的通量、双列检查与合成阶段检查使用三张图，共享一块 32 MiB cuBLAS 工作区。
  速度和磁扩散线性求解器各自管理因子和工作区。
- [缓冲布局](../solver/spectral/cuda/_layout.py) 规定 `StageFields`、`StokesBatch` 和 `MHDPair` 的排列。
  保存完整速度、磁扰动和各自所需的诊断。变步长时重传本阶段的载荷和系数，在图外原址更新因子。
- [通道对角求解](../solver/fourier_legendre/cuda/_diagonal.py) 在建模时捕获非线性与单列、双列检查。
  其他列数直接执行。所有使用同一工作区的检查都按完成事件排序，移位分母由当前试步决定。

同一模型可以按顺序切换 CUDA 流。调用者负责外部输入就绪，不支持对同一实例并发求解。
关闭模型时先等待最后一次操作完成，再释放图和 cuBLAS 资源。改变材料参数、边界或容差时重新建模。
实卡测试覆盖[矩形 MHD](../tests/gpu/test_legendre_mhd.py)和[通道 MHD](../tests/gpu/test_fourier_legendre.py)。

## MAC

建模时只等一次当前流，确保壁面算子表和常量载荷已就绪，允许随后在非阻塞流上开始推进。
这个等待不在试步循环内。不同流之间传递调用者自行构造的设备数组仍由调用者排序。

- `solver/mac/cuda/` 只依赖共享求解器，不被其反向导入。`CudaMAC` 拥有设备状态、
  定常面外力和显式导入/导出。`_stage_ops.py` 执行双右端、驻留标量、检查与试步摘要。
  CUDA Stokes 保留最近一次精确移位并原位填充谱权重。壁面右端直接按反射奇偶收缩，
  不生成全场旋度中间量。DCT/DST 分块限制单次 FFT 操作数大小，正/逆变换共用
  打包速度结果。阶段合成用完双右端响应即释放，接受态与各阶段压力仍独立保留。
  第四阶段的打包右端完成后释放早期 Laplacian 和对流场。嵌入组合按共享系数与
  原累加顺序复用第一阶段速度。压力恢复从两个一维轴谱算 Poisson 倒数，不保留二维表。
  设备接受态仅缓存规约后的诊断量，不保留全场 Laplacian。初值和终点需要重新诊断时，
  不构造占位压力和右端。SAV 和自适应点积使用 cuBLAS FP64，结果留在设备，
  不构造全场乘积。CuPy 绑定当前 CUDA 流，共享句柄的指针模式在调用后恢复。
  `solver.mac.cuda.HostHistory` 是可选 `on_advance` 观察器：
  最新接受步的阶段压力转为 NumPy，每隔指定接受步保存一份主机速度快照，环形缓冲
  按容量淘汰旧帧。使用时以 `retain_history=False` 限定标量历史，并不传 GPU `snapshots`。
  求解状态仍在设备，拒步不进入快照。观察器不落盘，不负责进程退出后的续算。

## 矩形 Legendre

- `solver/spectral/cuda/` 初始化从 `solver/spectral/` 复用基、Gauss 点和一维因子。
  原混合模型不装配二维稀疏系统。逐点无散模型上传旋度矩阵和散度矩阵及各自的转置，
  沿原 CSR 行逐项计算。Woodbury 双右端图覆盖投影、精化、压力恢复与逐列复核。
  变步长时同步更新因子和用于原方程检查的两个设备移位系数。
  `_solenoidal.py` 的默认分支另上传约化算子并管理固定图 cuDSS 分解。
  同一直接解实例在首次求解的 CUDA 流内更新移位、缩放右端并求解。
  调用方切换流时，以事件交接输入与结果，输出数组由调用方的流分配。
  [低秩算法](../solver/spectral/cuda/_woodbury.py) 复用 CPU 一维基，负责奇偶布局、
  移位权重、边界系统与变换回代。图内独立展开磁场两分量并求导，
  对速度和磁场检查全部模态和求积点。
  两条 CUDA 路径都只缓存最近一次移位，使用后调用 `close()`。
  `model.py` 拥有设备系数、
  外力、固定顶盖和显式传输。`_quadrature.py` 拥有对流、去混叠、lifting 功和诊断。
  `_stokes.py` 拥有移位因子、压力求解和原弱方程检查。GPU 共用 `stage_arrays.py`
  的 FP64 数组、点积和 SAV 校正原语。时间系数及阶段循环仍只在 `SDIRK3MRSAV`。
  Legendre 的 `_stage_ops.py` 执行质量配对及 lifting 功，分开记录连续性残差与物理散度。
  NS 的系数检查把刚度与压力梯度的质量逆放入同一批，物理散度仍由求积模块独立计算。
  `StageFields` 统一 NS 与 MHD 阶段图的输入布局，每次重传本阶段的场、载荷、压力及时间系数。
  大模态 Helmholtz 的奇偶块、带状扫掠和打包工作区归 `_helmholtz.py`。`_folded.py`
  复用 Gauss 反射给对流和物理散度，不减少原始采样点。两条路径都保留原空间方程检查。
  CPU 控制器读取标量。非恒定外力由调用者提供，返回 NumPy 时才将该外力向量上传。
  新模型不改变现有记录格式、重启协议或 CPU 默认后端。

混合压力求解器的 `_single_correction` 只提供单精度增量。每次用原双精度 Schur 作用核对真实缺陷，必要时从原右端重新执行双精度 PCG。执行条件和精化阈值见[压力求解](../solver/spectral/cuda/_stokes.py)。

## 双周期 Fourier

- `solver/fourier/cuda/` 是可选的双周期 NS、电阻 MHD 与受迫 MHD 后端。
  初始化复用 `FourierSpace` 的网格和频带。`model.py` 拥有设备状态、外力和显式传输。
  `_operators.py` 拥有横向坐标编解码、双精度 FFT 和批量移位响应。只有可销毁的临时半谱允许 cuFFT 覆盖。
  [规约接口](../solver/fourier/cuda/_reductions.py) 负责参数检查和内核启动，
  [CUDA 源码](../solver/fourier/cuda/_reduction_kernels.py) 对连续数组计算 Parseval、SAV、双右端与 MHD 阶段动量缺陷、
  全物理网格散度极值和受迫 MHD 诊断。
  `_nonlinear.py` 拥有去混叠通量。大网格 MHD 按物理行分块，沿 y 轴只变换保留的 x 频带，
  不减少乘积采样点。NS 保留梯度。MHD 使用消去压力的无迹动量和反对称感应通量。
  `_stage_ops.py` 接入同一四阶段 `SDIRK3MRSAV`，完整检查两个响应及组合后的阶段方程。
  大网格 MHD 只在严格频带内保留跨阶段载荷，由 `_stage_band.py` 按原顺序
  拼回完整双右端。复用组合阶段的双场散度 FFT 形状逐个检查两个响应。
  `_reductions.py` 写入组合阶段的散度半谱时同时规约连续性最大值，不生成全谱模长数组。
  CPU 控制器读取规约标量。

## 有限元

[`CudaFEM`](../solver/fem/cuda/model.py) 在构造时复用 CPU 封闭域空间和装配，省去主机 LU。
[`_assembly.py`](../solver/fem/cuda/_assembly.py) 保留全分量与自由度映射，按质量与刚度
非零位置的并集构造 CSR 图，并对称缩放速度、压力和积分乘子。原 CPU 基函数表在初始化后可释放。
[`_quadrature.py`](../solver/fem/cuda/_quadrature.py) 使用实际求积点、P2 参考基函数和每个
三角形的逆雅可比，按自由度固定顺序汇总单元弱载荷。全部积分点都参与物理散度检查。

[`_stokes.py`](../solver/fem/cuda/_stokes.py) 管理 cuDSS 资源，两个速度分量共享一个标量
一致质量因子。一次阶段同时求解两个 Stokes 右端。移位变化时仅复用符号分析，重新数值分解，
相同移位则复用数值因子。恢复原坐标后逐列验证弱残差、完整连续性和积分规范。
[`_stage_ops.py`](../solver/fem/cuda/_stage_ops.py) 将弱载荷接到共享三阶循环，第一项速度
乘质量矩阵，已装配的对流、力和扩散直接组合。两次批量质量逆覆盖两列响应残差、对流
对偶范数与最终阶段残差。压力除以步长后重新消去常量舍入误差。
时间控制器只接收摘要。显式下载恢复原 P2 分量和 P1 阶段压力，时变 CPU 外力会按阶段上传。
未接入开放边界、非零壁面、其他时间格式或持久化。依赖仅随独立 `gpu-fem` 选项加载。

设备基准计入 `solver/cuda/` 和各方法下的 `cuda/`。CPU 基准排除这些目录。详见[记录与来源](architecture-records.md#来源范围与分阶段迁移)。
