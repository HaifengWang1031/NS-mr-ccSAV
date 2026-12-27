# 运行身份、续算与只读分析

[返回架构导航](architecture.md)

## 调用关系

下图表示职责间的调用方向。新代码沿已有接缝扩展，不通过分析入口反向调用计算入口。

```mermaid
flowchart TD
    Run[实验计算入口] --> Config[实验配置与物理设置]
    Config --> Controls[experiments/controllers.py]
    Run --> Driver[固定或自适应共同推进器]
    Driver --> Schemes[注册时间格式]
    Schemes --> Momentum[CPU 阶段动量 adapter]
    Schemes --> Device[CUDA DeviceStage]
    Device --> Resident[设备模型与线性求解器]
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
和 FEM 是真实的空间离散选择。Riesz 与弱载荷也是实际存在的表示差异，保留相应 adapter。

## 运行记录的共同流程与专属读取

[run_support/records.py](../run_support/records.py) 拥有共同机制，不导入实验或计算入口。
experiments/records.py（本地材料：`../experiments/records.py`） 仅保留旧名兼容导出，不维护第二份记录实现：

| 函数 | 职责 |
| --- | --- |
| `run_identity` / `source.provenance` | 有效配置与来源的身份编码。显式源码清单、依赖、平台、线程环境记录 |
| `write_json` / `save_result` | 临时文件写入并替换。公共 HDF5 结果布局 |
| `load_record` | 配置/结果校验和及完成状态的共同检查，不替代专属表示校验 |
| `reusable_run` | 经专属 reader 查找同配置、同来源、同身份的完整结果 |
| `begin_run` | 新建尝试，保存配置、配置摘要和 running manifest |
| `finish_run` / `fail_run` | 已发布结果的完成状态，或无法产生结果时的设置/存储失败记录 |

计算入口先解析有效配置、补齐计算所需的来源信息，再查找可复用记录或新建尝试。模型
构造和积分仍由计算入口负责。公共结果先写入 pending 文件，实验补齐网格、标签、物理
观测及 attempts 后发布 `results.h5`，再最终化 manifest。MAC 与楔腔保留各自原有写入/
复用流程中的专属策略，建立和完成记录使用共同函数。保留各家族 `started`、`created_utc`、
`finished_utc` 等原字段约定，不为统一外观重命名旧字段。

| 记录家族 | 当前读取入口 | 校验或重建扩展 |
| --- | --- | --- |
| 通用 MAC | [load_record](../run_support/records.py) | [postprocess/mac.py](../postprocess/mac.py) 的保存场解释。旧 experiments.plotting 仅导出该入口 |
| MAC 自然节点续算 | [mac_checkpoint](../run_support/mac_checkpoint.py) | 独立的 `mac-natural-node-v1` 面场、SAV 标量和 PI 续算状态。[报告工具](../tools/mac_restart_report.py) 只读显式运行编号 |
| 排版/外部工具 | [postprocess/plotting.py](../postprocess/plotting.py) 的 `latex_binary`、`usetex_available`、`latex_style` | 唯一工具定位入口：先查 `PATH`，再查 `/Library/TeX/texbin`、`/usr/local/texlive/*/bin/*` 等标准位置（MacTeX 常不在非登录 shell 的 `PATH`）。`latex_style` 有工具链时启用 `text.usetex`、否则回退 mathtext。需要 PDF 表的分析（no_slip 参考收敛等）经此判断是否编译，缺工具记 `pdf_status` 而不是数值失败 |
| 周期 Fourier | `experiments/periodic_ns/records.py:load_periodic`（本地） | Fourier 表示、布局与压力标签 |
| 双周期 Fourier 定步基准 | [只读对照](../tools/report_fourier.py) | 在 `runs/fourier_single` 读取显式配对的清单与 NPZ。核对旧版 `fourier_leray` 和新版 `fourier_solenoidal`、`transverse_complex_v1` 标签。报告输出到 `reports/fourier_single` |
| 周期 Fourier MHD | `experiments/periodic_mhd/records.py:load_mhd`（本地） | 独立记录家族，补充 `final/magnetic`、`snapshots/magnetic`，省略阶段压力，检查两次校正计数。Zhou 算例另外保存和校验 `snapshots/flux` 与 `snapshots/current`，由本地 `analyze_zhou` 读取两条显式运行记录 |
| 受迫 MHD 逆级联 | `experiments/inverse_cascade/records.py:load`（本地） | 独立记录家族，复用公共 HDF5 与来源机制。补充磁场及 `spectra/{times,K,Pi_E,Pi_Q,E_u,E_B}`，检查谱抽样与接受步对齐、双场形状及两次标量校正。低通收支列 `E_low/Q_low/power_*_low/diss_*_low` 为**可选**：新记录写入并校验形状，旧记录缺列不得报错、不回填。只读分析显式指定运行、完成扫描或 chain，burn-in/块长为分析参数，不自动扫描或求解 |
| 受迫 MHD R1 | `experiments/mhd_r1/records.py:load_r1`（本地） | 复用公共 HDF5，补充初末磁场与 `spectra/{step,times,K,E_u,E_B,Pi_E,Pi_Q}`。仅完整记录可复用并生成报告 |
| 受迫 MHD R1 自适应 | `experiments/mhd_r1/adaptive_records.py`（本地） | `fourier-mhd-r1-adaptive-v1` 的检查点仍保存物理场。JSONL 提交前缀及按接受步去重的 NPZ 样本由 manifest 绑定提交边界与两代续算状态。只读加载无需构造模型，历史记录保留原身份，同源续算仍须校验配置和来源 |
| Channel | `experiments/channel_ns/records.py:load_channel`（本地） | 周期面布局、壁面与阶段压力 |
| Bandaru 通道 MHD | `experiments/bandaru_mhd/records.py`（本地） | 普通与 mr-ccSAV 固定步 SDIRK3。保存面速度、顶点磁通、中心线和受力时序。SAV 另存各阶段标量、两次校正及冻结因子。可另存较密的动画节点。格式对比及动画只读显式完整运行，不启动积分 |
| Bandaru Fig. 13 | `experiments/bandaru_mhd/plot_figure13.py`（本地） | 分支记录独立于单次启动。保存各 $Q$ 点的初末场、末段诊断、有限窗资格。只读绘图不续接、不积分 |
| 封闭 FEM | `experiments/fem_ns/records.py:load_fem`（本地） | 独立配置、网格/DOF、系数与阶段/根检查 |
| 圆柱 FEM | `experiments/cylinder_ns/records.py:load_cylinder`（本地） | 专属表示与物理观测。同文件还拥有 native benchmark 读取 |
| Hele–Shaw | `experiments/hele_shaw_airfoil/records.py:load`（本地） | 实际网格、MWR 压力/力与 Darcy 参照 |
| 楔腔 | `experiments/wedge_cavity/report.py:load`（本地） | 专属快照和逐帧阶段压力布局、旧配置约定 |

新只读代码直接导入专属 reader 与共同记录工具，不从计算入口取得读取函数。读取可按
保存网格重建基函数、插值和表示检查，不构造动力模型、重生成网格或启动积分。PETSc、
Gmsh 等计算依赖保持按需导入。已有保存网格的读取不要求这些依赖。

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
CUDA 另含设备实现、设备和 MPS 参数。分块间隔与累计目标不参与身份。
报告复核各次试步所用步长和 PI 历史，支持与连续推进对照。历史 `results.h5` 与
`HostHistory` 保持原语义。[复现实例](../tools/README.md#mac-续算验证)列出提交与读取命令。

### 来源范围与分阶段迁移

CPU 清单递归收集 `solver/` 时跳过公共与空间方法下的 `cuda/` 目录。CUDA 清单收集这些目录。
历史清单中的 `solver_gpu/` 仍按设备源码识别。记录按当时的文件名和内容核验，旧记录不重写。
路径变化会产生新的源码指纹。需要严格同源续算时，继续使用生成检查点的版本。

[run_support/source.py](../run_support/source.py) 拥有来源发现和哈希，具体用法见
[运行支持说明](../run_support/README.md)。新的 `provenance(task_paths=...)` 默认仅包含
`solver/`、`run_support/` 的 Python 文件及 `pyproject.toml`、`uv.lock`、`.python-version`。
任务需显式列出实际依赖的文件或目录。目录仅收集 Python，显式文件也可记录任务数据。
缺文件、空源码目录或越出源码根目录的路径均拒绝。显式源码清单拒绝根内/根外符号链接，
也拒绝路径中的链接及嵌套目录链接，避免静默漏项和快照丢失导入名称。源码根本身可规范化。
路径排序、去重，
以相对路径和文件 SHA256 生成 `source_schema=2` 的来源。`source_files` 保存确切清单。
绝对位置不进入代码哈希。平台、Python、依赖和线程设置仍独立参与完整来源。
显式来源补录必需的 scikit-fem/pymetis 版本。可选后端版本仍由实际计算入口补齐。
这是新身份策略，不是旧来源的重命名。不得以新策略重算并覆盖旧 manifest。

MAC 续算、CUDA FEM 和 Legendre 共用 `benchmark_provenance`。计算入口只声明自身路径和
是否使用 CUDA。该函数以实际导入的求解器为根，允许相邻作业目录单独提供 `tools` 或
`run_support` 包，按可迁移的相对路径记录。CUDA 另含设备、MPS、驱动、运行时和库版本。
作业编号不参与跨作业续算身份。只读报告保存输入路径与摘要、分析来源、参数和状态。
Legendre 报告用 `source_fingerprint` 从新记录的清单复算摘要，对有异常拒步的 PI 运行检查
逐次求解及分解计数。缺少这些字段的历史记录保留原来源，只检查可由历史字段确定的范围。

首个迁移入口为 `periodic_mhd/run.py`，显式包含自身、专属 reader、初值定义和包初始化。
只读分析和其他任务不再改变其计算身份。任务调用方拥有清单完整性，当前不自动推断导入闭包，
只支持同一源码根目录下的任务。专属 reader 继续验证真实表示，不由共同 load_record 替代。

尚未迁移的 `experiments.records.provenance` 仍使用 `legacy_provenance` 的广泛发现策略：
按历史顺序遍历 solver/experiments/tools，再附加 run_support/postprocess，确保抽取后的真实实现也被哈希。
这类入口仍会受无关本地任务影响，不能据此宣称所有实验已解耦。源码捕获和校验共用
`legacy_source_files` 或显式 `source_files`。圆柱/翼型/跨规模快照、低高频脚本均包含
run_support/postprocess。逆级联数值身份包含共同记录实现，但不把只读 postprocess 加入
计算核心目录。旧 chain 不允许被悄悄续接到新来源。
旧冻结源码本身不修改。生产 retarget 继续拒绝本次公共依赖变化。

### 历史兼容与冻结源码

- `experiments/workflow.py` 保留 MAC 计算入口和公共工具旧名的兼容导出。各实验 `run.py`
  保留 `load_*` 旧名导出。新当前源码调用方使用新的归属，旧调用路径不承载另一份实现。
- 冻结源码可能没有 `experiments.records` 或 `experiments.controllers`。在指定旧源码中
  运行的 worker/脚本保留该源码支持的导入路径。已存在的兼容入口包括圆柱对比 `WORKER`、
  三个 Kolmogorov `--source-root` 入口，以及 FEM benchmark worker（本地材料：`../tools/benchmark_fem_adaptive.py`）。
  修改这类入口时检查其实际解释器、工作目录和选定源码，不能只验证当前源码导入。
- 新配置不自动给旧可选参数补默认键。读取旧记录使用记录自带的来源计算身份。修改代码
  会改变新运行的来源哈希，不把新代码标记成旧来源，也不重写旧配置或结果。
- 实验表示标签明确区分自然出口、回流耗散出口及压力入口修正。瞬时半离散物理压力与
  阶段增量乘子分别命名。旧楔腔缺少字段时保留真实的 `r0=1`、移动角点解释。当前默认
  `r0=0`、静止角点不回填到旧记录。

## 公共只读后处理与任务工具

[postprocess](../postprocess/README.md) 是独立的只读 module：`mac.py` 解释完整保存的
MAC 面数组，`plotting.py` 拥有字段/历史图及公共 TeX 样式，`snapshots.py` 拥有快照
统计/报告/CLI，`diagnostics.py` 拥有显式保存诊断分析。它们只依赖共同记录、数组/绘图库
及 MACGrid 几何工具，不导入实验、任务工具、动力模型、推进器或线性求解实现。
solver/run_support 不反向依赖后处理，读取、持久化与渲染仍分开维护。

保持 `read_run_fields` 五元组、速度格心平均取模、内部顶点旋度及原请求/实际时刻规则。
读取前校验输入完整性/完成状态，额外拒绝显式非 MAC 布局、快照数量/形状不符及非有限
时刻/字段。不靠广播或截短 zip 悄悄解释其他布局。历史无标签 MAC 记录继续读取。
零快照可以读取历史，但快照报告拒绝补算。诊断分析保留旧固定步 MAC 字段要求，可描述
显式 failed 接受前缀，CSV 仍标记失败。分析成功不等于输入运行成功或物理合格。

公共命令 `python -m postprocess.snapshots --run ...` 不要求 tools/experiments。
原 `tools/plot_speed_snapshots.py` 和 `report` 导入委托同一 `main/report`，不再拥有
另一份参数解析/报告逻辑。`experiments.plotting/analysis` 保留旧名 adapter。固定两种
格式/斜率二的 reference-error 图仍留在实验。当前实验分析直接导入公共 owner，任务特有
统计、表示与报告仍不合并。参见 [工具归属清单](../tools/README.md)：其余 benchmark、
probe、rerun/search 会计算，仍保留任务依赖和原源码选择路径，不冒充只读命令。

新公共报告来源显式选择 postprocess 加默认核心/环境，覆盖实际读取/渲染/参数解析/报告
代码，不扫描其他任务。输入计算来源不回填或重算。旧广泛来源/快照清单在原有顺序末尾
附加 postprocess，缺该目录的真实旧源码仍支持。新依赖/来源改变不被自动视为旧同源。
尚未迁移的广泛来源入口仍会受分析文件改动影响，本阶段不整体迁移所有任务身份。

抽取时修复公共渲染的两个边界：单面板历史的 Axes 标量索引。没有 TeX 时默认显式关闭
继承的 usetex=True。可用性上下文覆盖字段/历史图及诊断报告的实际创建和保存，而非只
要求调用者主动进入样式 helper。调用者原本关闭 TeX 时不会因发现外部工具而自动启用。
TeX 工具定位及样式/PATH 在异常时恢复，由实际公开渲染/报告测试覆盖，不改变数值公式。既有记录、冻结源码、默认计算参数、忽略规则和跟踪范围不改。

## 保存布局与分析约定

`runs/<实验名>/<运行编号>/` 保存有效 `config.json`、含来源/状态/校验和的 `manifest.json`、
公共工作流的 `results.h5` 和 `run.log`。专属研究也有 NPZ/JSON 命名空间，以对应家族说明为准。
公共 HDF5 保存时间/步长、诊断、最终状态、请求/实际快照节点、阶段残差、标量校正诊断和历史根槽。

按具体方法名从 registry 读取 `n_stages` 和 `n_roots`，写入 `save_result` 时同时传递两个值。
对应组合有一阶 1/1，二阶 2/3、3/3，三阶 4/5、7/5，四阶 7/7。
七阶段三阶的校正数组沿用七阶段三列空间，只使用前两列，读取时按 `corrections/count` 取值。当前所有格式
的实际根计数为零，不使用的候选位置填 NaN。`final/stage_pressure` 是最后接受步的阶段乘子。

FEM 保存实际网格、DOF 映射和完整 P2/P1 系数。压力规范及所需库版本随表示检查。快照中
是否存在物理压力以专属标签为准，不能从阶段乘子推定同阶端点压力。更具体的布局见
[FEM](fem.md)、[Channel](channel.md)、[Fourier](fourier.md)、[谱方法](spectral.md)、
[Hele–Shaw](hele-shaw.md)和[回流出口](backflow-outlet.md)。

`--rerun` 新建尝试，失败或损坏记录不当作完整结果复用。设置/存储失败可能只有 manifest
和日志，读取仍需具备完整性检查所要求的文件。强制结束可能留下 running 或临时文件。
没有 checkpoint 续算或持久化事务保证。

分析只消费显式运行/批次编号，输出到 `reports/<分析名>/<分析编号>/`，记录输入路径、
校验和、分析代码来源、参数与状态。项目内输入使用可迁移的项目相对路径。失败前缀可
作诊断，精度/收敛表要求完整且兼容的记录。参考细化差是敏感性证据，不是严格误差上界。

专属研究诊断和参数配置另见[本地研究](architecture-local.md)。
