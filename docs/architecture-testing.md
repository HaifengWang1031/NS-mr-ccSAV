# 验证、核心检出与维护

[返回架构导航](architecture.md)

## 核心检出与完整本地工作区

Git 跟踪 `solver/`、旧导入兼容包 `solver_gpu/`、`run_support/`、`postprocess/`、公共工具、文档、核心和
可选 CUDA 测试、测试参照、`tests/checks/` 与 CI。完整研究工作区另有 `experiments/`、`tests/tasks/`、
专用计算工具和研究资料。公共接口必须能在缺少这些文件时独立使用。
[本地研究](architecture-local.md)说明专属模块的职责，[保留范围](core-localization-plan.md)列出备份清单。

| 要验证什么 | 在仓库根目录执行 |
| --- | --- |
| 类型标注与默认公共接口 | `python -m mypy` |
| 当前工作区所有可发现测试及跳过原因 | `python -m pytest -q -ra` |
| 去掉研究任务和工具后独立执行核心测试 | `python -m tests.core_distribution` |
| CPU 环境验证公开入口、旧导入和源码清单 | `python -m pytest -q tests/checks/test_model_factories.py tests/checks/test_cuda_imports.py tests/checks/test_source_layout.py` |
| 完整单卡环境逐项核查 CUDA 后端，确认没有跳过 | `python -m pytest -q -ra tests/gpu` |
| 额外检验本地实验和工具的类型 | `python -m mypy --explicit-package-bases solver solver_gpu run_support postprocess experiments tools tests/references` |

使用锁定依赖的解释器。默认类型检查的文件范围见 [pyproject.toml](../pyproject.toml)。
本地实验有多个同名的 `analyze.py`，扩展检查按仓库根目录解析包名。
发布时分别验证 Git 索引副本和本地工作区，单独列出可选依赖的跳过项。

取消跟踪不改变运行记录的来源范围。旧版扫描仍读取磁盘，显式清单仍包含所需的本地文件。
依赖配置的变化进入新来源哈希。旧记录、冻结源码、续算链和目标时间变更继续沿用原校验规则。
被忽略的文件仍可能因切换分支、重置或清理而丢失，备份和独立工作树需单独管理。

## 核心验证与任务测试的依赖边界

- `tests/core/` 验证算子、模型、阶段、定步与自适应推进、公共记录和只读后处理。
  解析 MHD 通量、扩散、开放边界功、FEM 求积、PETSc 和 Gmsh 等机制归这里。
- `tests/references/` 提供独立数学参照。`ode.py` 给出已知旋转解和可控的试步缺陷。
  `mac.py`、`fourier.py`、`channel.py` 只保留测试所需的构造。测试通过登记表选择格式，
  参照不导入任务配置或其他测试文件，运行时代码也不导入参照。
- `tests/tasks/` 在本机覆盖实验配置、专属读写和分析、参数扫描、动画、物理观测及历史材料。
  例如 MHD 的研究运行与比较、开放边界的保存标签、FEM 任务的模态投影与默认求积选择。
  核心与任务可以有同名文件，每个机制只保留一份代表性测试。
- `tests/checks/` 可调用工具和 Git，验证 CI 配置、核心测试缺失时的拒绝行为和临时 Git
  仓库的只读预检。默认测试会收集这一目录，隔离核心不需要它。

连续制造解的外力由解析导数给出。通道的固定网格时间参照使用独立的 NumPy 差分公式，
避免复用模型自身的离散算子。FEM 指数半离散轨迹只验证时间推进。任务与测试独立构造数学问题，
各自维护默认参数。

### 核心隔离如何检查

[隔离入口](../tests/core_distribution.py) 只复制核心库、`tests/core/`、`tests/references/`、
测试包初始化、隔离入口、必需测试清单与校验器、项目环境文件。在新进程中用 `-I` 避开原检出和
`PYTHONPATH`，禁用无关插件，阻止导入 `experiments`、`tools` 和 `tests.tasks`。
`test_core_distribution` 验证收集，发布时还需运行上表中的完整隔离命令。

[必需测试清单](../tests/core_requirements.json) 登记少量关键函数。[校验器](../tests/core_requirements.py)
在收集结束时检查这些函数是否仍在核心测试内。只收集和实际执行都会拒绝漏项。
按函数标识匹配参数化测试，不固定用例总数。审查时还需判断未登记的机制和参数组合是否充分。

`test_postprocess` 还会在没有实验、工具或测试包的副本中实际执行快照命令，限制数值导入到
`MACGrid` 所需范围，并逐字节检查输入。上述测试复用已安装的依赖，不能据此推断最小安装、
真实 TeX 或每个专属后处理都已验证。

## CI 与只读工作区预检

[core.yml](../.github/workflows/core.yml) 在拉取请求、推送至 `main` 和手动触发时，
用 Python 3.14 与锁定的开发依赖运行默认类型检查、全部可发现测试及隔离核心。
工作流将 Actions 固定到提交，仅授予内容读取权限，不保存检出凭据，失败即停止。
配置使用兼容 YAML 的 JSON 语法，便于标准库测试。托管执行和分支保护需另行核实。

[worktree_check.py](../tools/worktree_check.py) 只读取工作树身份。调用时明确给出根目录、分支、
完整的 `HEAD` 和工作区类型，还可指定解释器和上游。检查禁止可选索引刷新与文件监视钩子，
防止环境变量改变目标仓库。身份不匹配、工作区有改动、游离分支、非仓库或混合布局时返回 2。
`full-local` 只确认研究源码和任务测试存在。解释器按可执行路径区分虚拟环境，上游只读本地配置。
调用者用 `-B` 启动检查，成功后再用 `git -C` 指定同一目录。检查不会切换分支、安装钩子或执行
后续写入。检查结束后工作区仍可能变化。见[工具使用](../tools/README.md#工作区身份预检)。

## 修改后的验证与文档维护

| 修改内容 | 优先运行的已有测试 |
| --- | --- |
| 双周期 Fourier 坐标与压力 | `tests/core/test_fourier_{solenoidal,model,stokes,integration,mhd}.py`，实卡对照见 `tests/gpu/test_fourier.py`。运行与报告的读写检查见 `tests/checks/test_fourier_workflow.py` |
| 受迫 MHD 高／负阶耗散、常数摩擦与通量 | `tests/core/test_forced_mhd.py`。本地 `tests/tasks/test_inverse_cascade_workflow.py` 保留逆级联记录验证，`tests/tasks/test_r1_adaptive.py` 验证 R1 自适应续算 |
| 共同控制器配置 | `tests/tasks/test_controller_config.py` 及受影响家族的 workflow 测试 |
| FEM 装配或动量表示 | `tests/core/test_fem_weak_load.py`。core 下 `test_backflow_outlet.py`、`test_wedge_cavity.py`、`test_hele_shaw_inlet.py` 保留独立功参照 |
| CUDA 有限元 | `tests/checks/test_cuda_fem_assembly.py` 验证主机图和映射，`tests/gpu/test_fem.py` 在实卡对照独立求积、解析压力和拒步轨迹 |
| 逐点无散 Legendre | `tests/core/test_solenoidal_*.py` 验证原方程、顶盖、压力和拒步，`tests/gpu/test_solenoidal.py` 在实卡对照，`tests/checks/test_solenoidal_benchmark.py` 检查计时记录 |
| 核心记录与来源范围 | `tests/core/test_run_support.py`、`tests/core/test_record_compatibility.py`。旧导入/冻结 worker/显式 MHD 来源见 `tests/tasks/test_record_compatibility.py` |
| CUDA 阶段摘要与异常 | `tests/checks/test_cuda_stage_summary.py` 用主机标量核对两类失败及连续性解释，`tests/gpu/` 在实卡验证打包、压力和完整推进 |
| CI、必需核心节点与只读操作预检 | `tests/checks/` 和核心中的 `test_core_requirements.py`、`test_core_distribution.py`，发布时执行完整隔离命令 |
| 保存、复用、只读加载 | tasks 下各家族 workflow。`tests/tasks/test_fem_workflow.py` 含独立进程读取与 rerun/损坏检查 |
| 公共只读报告/CLI 与 TeX 样式 | `tests/core/test_postprocess.py`、`tests/core/test_plotting.py`。旧导入/冻结捕获另见 `tests/tasks/test_postprocess_compatibility.py`、`tests/tasks/test_record_compatibility.py` |
| MAC 检查点与进程间续算 | `tests/core/test_mac_checkpoint.py`、`tests/checks/test_mac_restart_*.py`，含独立启动和冻结源码布局 |
| 自适应接受、终点、失败观测与自然节点续算 | core 下 `test_adaptivity.py`、`test_min_step_policy.py`、`test_accepted_observers.py`、`test_adaptive_continuation.py`、`test_tensor_stokes_adaptive.py` |
| 线性后端或可选依赖 | 对应算子/求解器测试和完整阶段测试。单独报告跳过项的覆盖限制 |

每次数值修改后运行相关测试，持续运行 `uv run --locked mypy`。发布/合并代码前运行
`uv run --locked pytest -q` 及 `uv run --locked python -m tests.core_distribution`。
仅文档变动检查链接、描述与源码的一致性，不把上一次完整测试
写成本次重跑。验证结果与限制写入 [validation.md](validation.md)，不在本文件复制容易
过期的测试数量或性能排名。新增测试验证公开行为和独立参照，不复制内部函数的实现。

职责或接口变化时更新[架构导航](architecture.md)和对应章节。用户确认范围改变时更新 [spec.md](spec.md) 与
[CONTEXT](../CONTEXT.md)。领域术语和有实质取舍的决定分别进入 GLOSSARY 与 ADR。
保留模型、推进、持久化和分析的分工，避免在计算入口或读取器中重新复制共同机制。
