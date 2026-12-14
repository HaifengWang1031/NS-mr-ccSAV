# 工具归属

不要把所有工具当成只读分析，也不要为了清理仓库把任务计算搬进公共后处理。
当前仅选定的公共命令完成去实验依赖并随 Git 检出提供；表中其他五个脚本仅本地保留
原路径，兼容显式源码选择和历史快照，不在干净检出中提供。

| 文件 | 类型 | 依赖/归属 |
| --- | --- | --- |
| `plot_speed_snapshots.py` | 公共只读命令 adapter | 委托 `postprocess.snapshots.main/report`；可独立于实验目录使用 |
| `worktree_check.py` | 公共开发侧只读身份预检 | 只依赖stdlib/Git；核对当前工作区，不导入solver/研究包，不执行后续写操作 |
| `mac_restart.py`、`mac_restart.sbatch` | MAC 续算验证与 Slurm 提交 | 使用共享自适应推进器及运行层检查点，支持独立检出 |
| `mac_restart_report.py` | MAC 续算只读核验 | 仅依赖 CPU 环境，显式指定运行编号，输出独立报告 |
| `benchmark_cuda_fem.py` | Taylor–Hood 整步计算与计时 | 单线程 CPU 与单卡 CUDA 匹配网格、载荷、初态和步长，保留各轮计时和误差 |
| `benchmark_solenoidal.py` | [Legendre 强弱无散比较](../docs/solenoidal.md) | 单次显式运行编号，记录解析误差、散度、阶段残差和原始计时 |
| `benchmark_spectral_flux.py`、`report_spectral_flux.py` | [强无散通量对照](#spectral-flux) | 对照 CPU 或 CUDA 同一后端的两份源码，分别记录对流与完整步耗时 |
| `compare_channel_mhd.py` | [通道 MHD](../docs/fourier-legendre-mhd.md) 固定步对照 | 谱总场投到 MAC 面，记录两场相对差 |
| `fourier_legendre.py` | 通道谱 MHD 三阶 SAV | 计算 CPU/CUDA 计时、同终点 PI 对照或共同初态的分窗重放 |
| `channel_flux.py`、`channel_branch.py` | Bandaru 普通 SDIRK3 | 磁通排斥启动或逐点继承物理场的单向扫描 |
| `report_channel_flux.py`、`report_channel_branch.py` | Bandaru 只读报告 | 按显式编号核验快照或窗口记录，见[复现步骤](../docs/fourier-legendre-mhd.md#bandaru) |
| `benchmark_legendre_mhd.py` | [静壁矩形 MHD 基准](../docs/legendre-mhd.md#h100-与-cuda) | 双场 CPU/CUDA 对照，记录设模、首步、重复积分和误差 |
| `legendre_mhd_lid.py` | [竖直外场顶盖实验](../docs/legendre-mhd.md#h100-lid) | 在单位方腔分段推进，保存每步诊断、阶段最大残差与指定时刻的齐次系数 |
| `report_legendre_mhd_lid.py` | 只读时空加密对照 | 按运行编号校验来源和内容，输出场图、收支、谱尾及总场差异，拒绝混用短测和正式实验 |
| `report_solenoidal.py` | [直接法与低秩法对照](#solenoidal-benchmark) | 按指定运行编号生成 HTML、CSV 和分析清单，不调用求解器 |
| `benchmark_steps.py` | 会计算的单步计时 | 使用研究侧制造解；不是只读工具，本阶段不迁移参照或改计时语义 |
| `benchmark_fem_adaptive.py` | 会计算的 FEM 同状态回放/原生自适应计时 | 依赖指定实验 reader、配置与选定源码；保留旧源码兼容导入 |
| `probe_hele_shaw_inlet.py` | 会计算的翼型状态回放探针 | 专属 reader、入口处理与控制器，不是读图工具 |
| `rerun_low_high_stability_probe.py` | 会计算的低高频试算 | 历史基准、制造解、当前格式及源码捕获 |
| `search_low_high_stability_steps.py` | 会计算的步长搜索 | 复用低高频试算，保存每个尝试和批次，不自动放宽资格 |

公共快照绘图可直接调用后处理入口。

```sh
uv run --locked python -m postprocess.snapshots --run /path/to/run --fields speed vorticity
```

原 `python tools/plot_speed_snapshots.py ...` 参数和 `report` 导入保留；实现、支持的保存
布局和来源契约见 [postprocess](../postprocess/README.md)。表中末五个脚本依赖本地实验，
仅在本机保留。备份范围见[本地化说明](../docs/core-localization-plan.md)。

<a id="spectral-flux"></a>
## 强无散对流与完整步计时

把相同版本的基准脚本放在两个检出目录的 `tools/` 下。在各目录运行一次，分别将
`--run-id` 设为 `before` 和 `after`。计算覆盖双周期 NS、MHD 以及矩形 NS、MHD 的静壁与光滑顶盖。

```sh
uv run --locked python -m tools.benchmark_spectral_flux --backend cpu --run-id before \
    --fourier-sizes 256 512 --legendre-sizes 64 128 256 --repeat 7 --steps 4 --calls 24
```

实卡用已安装 `gpu-fem` 的 Python 和 `--backend cuda`，两端使用相同设备和运行参数。
每轮单独计时非线性及从相同初态开始的完整积分，首轮预热剔除。把两个运行目录放在
同一 `runs/spectral_flux/` 下，再执行只读分析。

```sh
uv run --locked python -m tools.report_spectral_flux --before before --after after --report-id pair
```

结果写入 `reports/spectral_flux/pair/comparison.json`。核验内容、限制与实测结果见
[验证记录](../docs/validation.md#spectral-flux)。

复现 [Legendre 阶段计时](../docs/validation.md#legendre-stage)时，基线检出 `89b7fce`。
两版分别传入不同的运行编号，沿用上面的只读分析命令。下面给出 H100 中小规模的参数。

```sh
python -m tools.benchmark_spectral_flux --backend cuda --run-id gpu-stage-final-before \
    --cases legendre-ns legendre-ns-lid legendre-mhd legendre-mhd-lid \
    --legendre-sizes 64 128 256 --repeat 9 --steps 6 --calls 16
```

整步比较读取 `step_ms`。单独计时的 `nonlinear_ms` 只覆盖对流，未执行移位求解与阶段复核。

## CUDA FEM

按[环境说明](../docs/fem.md#cuda-fem)安装 `gpu-fem`。在分配到的 GPU 节点执行以下命令。
从静止速度和非零辅助标量起步，每个进程独立建模。每次使用新的运行编号。

```sh
.venv-fem-gpu/bin/python -m tools.benchmark_cuda_fem --run-id square96 --size 96 --steps 5 --repeats 3
.venv-fem-gpu/bin/python -m tools.benchmark_cuda_fem --run-id ramp96 --size 96 --steps 5 --repeats 3 --variable
```

`--size` 是每边划分数，每格两个三角形。默认步长 0.01，`--variable` 按预定序列
从基准步长的 0.8 倍线性递增到 1.2 倍。每轮从相同初态开始，CPU 与 GPU 依次推进。
两端各保留一个最近移位。预热、建模、初值上传及终态下载分别在推进计时之外。
结果写入 `runs/cuda_fem/<run-id>/record.json`，包括配置、源码摘要、环境、各轮耗时、
显存采样、分解次数、误差与通过条件。超限时保留记录并返回非零状态。
这是整步性能对照，CPU 沿用原有力投影路径，GPU 预存常力的弱载荷。
显存仅为阶段结束时的采样，CuPy 池统计不含 cuDSS 的全部外部分配。

MAC、CUDA FEM 和 Legendre 使用[统一计算来源](../run_support/README.md#公共基准与续算的来源)。
FEM 与 Legendre 的 `record.json` 保留 `source_sha256` 和 `environment`，
增加可核对的 `provenance`。MAC 把完整来源放在每个已发布块的 `config.source`。

## MAC 续算验证

在仓库根目录用 Python 3.14 运行。算例为单位方腔、无外力、齐次无滑移，使用
SDIRK3-mr-ccSAV 和联合 PI。在同一后端比较一次推进和两个进程分段推进。
以下命令用 CPU 跑 32²。重跑时换一组运行编号。

```sh
uv sync --locked
.venv/bin/python -m tools.mac_restart --run-id full --stop-after 12
.venv/bin/python -m tools.mac_restart --run-id split --stop-after 6
.venv/bin/python -m tools.mac_restart --run-id split --resume --stop-after 12
.venv/bin/python -m tools.mac_restart_report --run-id split --compare-with full --expected-steps 12 --require-rejection
```

`--stop-after` 是累计接受步数。每隔 `--checkpoint-every` 步（默认 250）及目标步发布一个块，
仅在接受节点采样，保持绝对终点 20 和步长上限 0.008。工具要求目标步数小于 2500，
避免终点裁步。续算用相同运行编号、网格和设备加 `--resume`，从最后一个完整块继续。
如中途中止，未发布块的步数需重算。已发布块损坏时拒绝续算，保留原件。
旧记录可离线核验，续算需沿用原计算代码和环境。报告的 `summary.json` 记录核验参数、
脚本摘要、各输入块的相对路径和校验和，以及对照是否通过。

Slurm 支持从检出根目录启动，也支持在相邻的作业目录中使用冻结的 `../src`。
后一种布局须有同级的 `../source.sha256` 和 `../src/.venv`。脚本先核验冻结清单，
然后按实际导入位置记录入口和运行支持文件的摘要，运行与报告仍写到提交目录。
若需覆盖包，须连同 `__init__.py` 一起提供。覆盖 `run_support` 时也要提供新版
`source.py` 和 `mac_checkpoint.py`。不要修改冻结源码来适配新报告。

在 `eit-server-gpu` 使用有 CUDA 的 Linux 环境、共享文件系统和根目录的 `.venv`。
完整检出需预先执行 `uv sync --locked --extra gpu`。下面的依赖确保 512² 首步实际拒绝、
24 步与 12+12 步逐项一致后才跑 4096²，第 500 步核验成功后才续算至第 1000 步。

```bash
set -e
id=mac-$(date +%Y%m%d-%H%M%S)
sbatch --wait tools/mac_restart.sbatch verify "$id-small"
first=$(sbatch --parsable tools/mac_restart.sbatch first "$id-large")
sbatch --dependency=afterok:"$first" --kill-on-invalid-dep=yes tools/mac_restart.sbatch resume "$id-large"
```

作业日志为 `mac-restart-<job>.log`。单独复核时将整份
`runs/mac_restart/<id>/` 放在当前目录的相同相对路径，运行
`.venv/bin/python -m tools.mac_restart_report --run-id "$id-large" --expected-steps 1000`。
报告写到 `reports/mac_restart/<id>/<uuid>/`，不会启动求解或写入原记录。
显存范围取自每个接受节点的采样，阶段内峰值和其他进程占用需另测。
比较只排除计时、显存和分块等运行信息，要求数值记录及末态两套面数组完全相等。

## 工作区身份预检

在目标目录、干净状态下开始新的修改/分支操作/发布流程前运行。ROOT/PY使用显式绝对路径，
EXPECTED_HEAD填入本次已确认的完整提交SHA：

```sh
# 调用者先处于目标工作区；本命令不会自动cd或切换分支。
ROOT=/absolute/path/to/checkout
PY=/absolute/path/to/existing/venv/bin/python
EXPECTED_HEAD="${EXPECTED_HEAD:?请先设置本次已确认的完整提交SHA}"
"$PY" -B "$ROOT/tools/worktree_check.py" \
  --expect-root "$ROOT" --expect-branch main --expect-head "$EXPECTED_HEAD" \
  --profile core --expect-python "$PY" --expect-upstream origin/main \
  && git -C "$ROOT" status --short --branch
```

示例最后仅查询状态；真正写操作仍需用户授权，并使用成功连接`&&`及显式`git -C`目标。
CLI刻意拒绝dirty：它不是对已有待提交内容的通用pre-commit包装器。本轮已审阅修改的提交
仍须另核对目标身份与精确索引范围，不能用本工具声称批准任意待提交变更。
不要把已确认SHA替换为临时读取当前HEAD，否则会削弱识别错误版本的作用。也可从正确
目录以`python -B -m tools.worktree_check ...`调用；-B避免Python写入导入缓存。

- 必需：`--expect-root`（绝对路径）、`--expect-branch`、`--expect-head`（完整40/64位SHA）、
  `--profile core|full-local`。可选绑定`--expect-python`、`--expect-upstream`。
- 标准输出为JSON，包含actual cwd/root/branch/HEAD/upstream、解释器/环境前缀、布局、dirty
  和错误列表；匹配且干净返回0，不匹配/非仓库/dirty/detached返回2。参数语法错误使用argparse诊断。
- core要求没有已知本地研究目录/五个计算工具。full-local要求experiments含Python源码且
  tests/tasks含测试文件；只有部分目录、空目录或单独计算工具标为mixed并拒绝。这只是布局
  识别，不证明研究文件完整、依赖安装、测试收集或数据恢复资格。
- Git仅执行读取命令，禁用可选索引刷新与fsmonitor hook；拒绝GIT_DIR/GIT_WORK_TREE/
  GIT_INDEX_FILE/GIT_COMMON_DIR环境覆盖。解释器路径不跟随可执行文件符号链接，避免把两个
  使用同一基础Python的venv混为一谈。upstream只检查本地配置，不访问远端或确认同步状态。
- 它不是Git钩子、命令执行器或权限系统；不会拦截忽略退出码的人工操作，也不保证检查后
  工作区不再变化。后续写入仍需要Git自身的非强制/身份检查；本轮不安装hook或改全局配置。

<a id="solenoidal-benchmark"></a>
## Legendre 逐点无散对照

`benchmark_solenoidal.py` 一次运行一个方法和设备。下例采用同一强迫涡、黏性系数、
公共三阶 SAV 方案和联合投影的初值，比较 10,000 个交替步长。请给新运行不同的编号。

```sh
.venv/bin/python -m tools.benchmark_solenoidal --method strong --run-id strong-16-alt --size 16 --steps 10000 --variable --warmup 5
.venv/bin/python -m tools.benchmark_solenoidal --method weak --run-id weak-16-alt --size 16 --steps 10000 --variable --warmup 5
```

默认 `--nu .01 --dt .01 --sample 100`。`--variable` 交替使用给定步长的 0.8 和 1.2 倍。
这是给定步序列。真实 PI 控制使用 `--adaptive-until`。GPU 计时示例在分配到的计算节点运行，
使用包含 cuDSS 的 `gpu-fem` 环境。

```sh
.venv/bin/python -m tools.benchmark_solenoidal --device cuda --method strong --run-id gpu-strong-128 --size 128 --dt .001 --steps 32 --sample 16 --warmup 5
.venv/bin/python -m tools.benchmark_solenoidal --device cuda --method weak --run-id gpu-weak-128 --size 128 --dt .001 --steps 32 --sample 16 --warmup 5
```

结果保存到 `runs/solenoidal/<run-id>/record.json`，同名目录会被拒绝。`setup_s` 单计模型
构造及初态装入，不含共同的参考场投影。`first_step_s` 含首次求解，`median_step_ms`
排除前 `warmup` 步。每步在设备同步后停止计时，诊断和解析误差采样另算。
`step_s` 为逐步原始秒数，`stage_max` 为全程阶段上界，`samples` 包含抽样时间、
速度误差、动能、修正能量、梯度半范和标量。`pool_used_bytes` 只记采样时的 CuPy
活跃字节，不代表总峰值显存。读结果时指定运行编号，勿用最新目录推断方法。

### 低秩法与直接法

`--method strong` 可加 `--linear-solver direct` 或 `--linear-solver woodbury`，默认直接法。
`--projection` 单独指定两组共用的 CPU 初值投影，默认直接法。较大模态时，两组都可指定
`--projection woodbury` 避免在公共准备阶段做大规模稀疏 LU。先在同一设备上生成配对记录，
例如在项目根目录运行下列命令。实卡测量时把两条基准命令的设备都改为 `cuda`，另取新编号。

```sh
for solver in direct woodbury; do
    .venv/bin/python -m tools.benchmark_solenoidal --method strong --device cpu --size 128 \
        --linear-solver "$solver" --projection woodbury --run-id "demo-fixed-$solver" \
        --dt .001 --steps 24 --warmup 4 --sample 24
    .venv/bin/python -m tools.benchmark_solenoidal --method strong --device cpu --size 128 \
        --linear-solver "$solver" --projection woodbury --run-id "demo-pi-$solver" \
        --dt .2 --adaptive-until .2 --atol 1e-9 --rtol 1e-7 --scalar-atol 1e-8
done
.venv/bin/python -m tools.report_solenoidal --report-id demo-128 \
    --run-id demo-fixed-direct demo-fixed-woodbury demo-pi-direct demo-pi-woodbury
```

固定步的 `advance_s` 是同步单步时间之和。PI 的 `--dt` 是初始提议，终点由
`--adaptive-until T` 给定，`--steps`、`--sample`、`--warmup` 不参与 PI。
PI 的 `advance_s` 涵盖自适应积分、拒步、接受步诊断和设备同步，`attempts` 保存逐次决策、
误差和时间，`stage_max` 仅统计接受步，`samples` 仅记录终点。两种模式的
`total_s` 都等于 `setup_s + advance_s`，公共投影和额外解析误差采样不计时。
强无散 PI 另记录每次试步完成的求解和分解批数。阶段异常、非有限误差和误差超限
分别统计，缺失或非有限误差在 JSON 中写为 `null`。旧记录缺少逐次计数时只核验总量范围。

报告读取指定的固定步或 PI 记录，核对同组配置、设备、源码、终点及 PI 试步序列。
两种求解器在同一组内的重复次数应相等。各次记录用不同编号，按上例一起传给
`--run-id`。输出 `reports/solenoidal/<report-id>/index.html`、`summary.csv` 及
`analysis.json`，后者保留输入路径、校验和、工作量、拒步分类、分析来源、参数和状态。
已有报告不会覆盖。固定步比较预热后的单步中位数，PI 比较总时间，重复时再取组内中位数。
CSV 另列建模和推进各自的中位数及单独推进的加速比。分项中位数之和可与总时间中位数不同。
