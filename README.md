# MAC-mr-SAV-RK

二维不可压流的核心数值库：五类空间离散共用六种时间格式。阶段速度与压力满足同一移位
Stokes 系统；直接、Schur、Fourier 或带状求解是同一系统的不同求解方式，不是压力校正分裂。

当前 Git 文件树保留求解器、公共记录/只读后处理、数学说明及核心回归。研究配置、runner、
专属分析、任务测试及计算工具**仅本地保留在原路径**；它们不随新的源码检出提供。
[保留与恢复说明](docs/core-localization-plan.md)列出精确范围、备份和限制。Git 历史未重写。

## 当前算法与支持范围

格式身份、设计阶数和阶段数以 [registry.py](solver/schemes/registry.py) 为准：

| 时间格式配置名 | 速度设计阶数 | 阶段数 | SAV 标量校正 | 步长支持 |
| --- | --- | --- | --- | --- |
| `imex_euler` / `imex_euler_mrsav` | 1 | 1 | 每阶段一次，P₀=1 | 固定、给定序列 |
| `sdirk2` / `sdirk2_mrsav` | 2 | 2 | 每阶段一次，P₁(z)=1+z | 固定、给定序列、I/PI 自适应 |
| `sdirk3` / `sdirk3_mrsav` | 3 | 4 | 每阶段两次，P₂(z)=1+z+z² | 固定、给定序列、I/PI 自适应 |

普通版每阶段求一个 Stokes 右端，SAV 版求两个共享矩阵的右端。以先前阶段 r 为预测值，
固定进行 1/1/2 次标量商校正，使用倒数第二次值冻结 P、最后一次 r 恢复速度、压力及
lifting/SAV 功，再检查完整阶段方程。无多项式求根或 Newton 迭代；旧根槽及来源只读兼容。

| 空间模型 | 边界与离散 | 已实现的 Stokes 后端 |
| --- | --- | --- |
| [MAC](docs/numerics.md) | 矩形无滑移、二阶交错差分 | 稀疏直接；无矩阵 DST/DCT＋压力 Schur-CG（可选壁面预条件、多线程 FFT） |
| [Legendre](docs/spectral.md) | 张量积 Dirichlet 组合基、固定 lifting | 稀疏直接；广义特征分解＋压力 Schur-CG |
| [Legendre 逐点无散](docs/solenoidal.md) | 四壁无滑移或光滑多项式顶盖 | 旋度基正定系统，恢复完整阶段压力 |
| [Fourier–Leray](docs/fourier.md) | 双周期、严格 2/3 去混叠 | FFT 波数空间显式求解 |
| [Channel MAC](docs/channel.md) | 流向周期、上下无滑移 | 稀疏直接；流向 FFT＋法向带状 LU |
| [Taylor–Hood FEM](docs/fem.md) | 仿射三角网格、一致质量 P2/P1 | 直接 LU；旧因子缺陷校正/GMRES；可选 PETSc FGMRES＋块 AMG |

另保留开放边界、固定移动壁 lifting、[Hele–Shaw/Brinkman](docs/hele-shaw.md)、
周期 MHD/受迫 MHD、[双周期两层 QG](docs/fourier.md#双周期两层准地转-qg)与完整约束检查。
模型、表示与格式的适用条件由各自说明限定；
可选后端存在不等于已获所有配置资格。[FEM 后端说明](docs/fem-multigrid.md)单列测量限制。

[MAC 扰动 Boussinesq](docs/boussinesq.md) 在无滑移矩形上联合推进面速度和格心温度，
采用伴随浮力与分层插值、壁面约化 Stokes 和批量温度 DST 求解。文档给出带外源的
SDIRK3-mr-ccSAV 使用示例与验证范围。

[自适应说明](solver/adaptivity/README.md)区分 SDIRK2(1)/SDIRK3(2)、I/PI、标量缺陷控制、
拒步和最小步长策略。Euler 无嵌入或 step-doubling 实现；局部容差不是全局误差上界。
阶段压力不自动成为同阶端点物理压力。固定网格时间测试、PDE 空间收敛和长期统计资格分开。
具体研究和远端生产授权仍以本地记录为准，本仓库精简不扩大科学资格。

## 环境与首个计算

Python 3.14，依赖由 `uv.lock` 固定。使用 `uv sync --locked` 更新环境。已有 Python 3.12
运行继续使用各自的环境和冻结源码；不要在运行中的任务所用 `.venv` 上同步。无滑移 MAC
张量求解使用 `scipy.fft`；周期 Fourier 与 Channel 仍使用必需依赖 pyFFTW。
下面的两个零解小步不依赖研究包、不写正式 runs/reports，也不是精度或长期稳定性的验证。

```sh
uv run --locked python - <<'PY'
import numpy as np
from solver.core import State
from solver.mac.grid import MACGrid
from solver.mac_ns import MACNavierStokes
from solver.integrate import integrate, step_sizes
from solver.schemes.registry import make_scheme

grid = MACGrid(8, 6)
initial = State(0., np.zeros((grid.ny, grid.nx+1)), np.zeros((grid.ny+1, grid.nx)))
result = integrate(MACNavierStokes(grid, nu=.01), make_scheme('sdirk2_mrsav'),
                   initial, step_sizes(.02, dt=.01), snapshots=[0., .02])
assert result.status == 'complete', result.error
print(result.final.t, result.diagnostics[-1]['divergence_inf'])
PY
```

大网格 MAC 可显式注入 `TensorStokes(grid, preconditioner="wall_cross", fft_workers=4)`
作为 `MACNavierStokes(..., backend=...)` 的线性后端，无需组装稀疏矩阵。
若更看重内存，可选 `wall_pair`；见[配置与适用范围](docs/numerics.md#空间算子与-stokes-求解)。

### 可选 CUDA 后端

`solver_gpu.mac.CudaMAC` 支持单卡 CUDA FP64、齐次无滑移矩形 MAC、定常面外力和共享
`SDIRK3MRSAV`（固定/给定步长或联合 I、PI 自适应）。需要可用的 NVIDIA 驱动；在 Linux
x86-64 / WSL2 的独立环境执行 `uv sync --locked --extra gpu`。普通 CPU 环境不需要 CUDA。

```python
from solver.integrate import integrate
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV
from solver_gpu.mac import CudaMAC

model = CudaMAC(grid, nu=.01)  # force= 可传入 MACGrid.pack 顺序的定常 NumPy 向量
device_initial = model.upload_state(initial)
result = integrate(model, SDIRK3MRSAV(), device_initial, [.001])
assert result.status == 'complete', result.error
final = model.download_state(result.final)
stage_pressure = model.download_stage_pressure(result.final_stages[-1])
```

`grid` 和 `initial` 可沿用上面的 MAC 网格和主机 `State`。联合 I 自适应用同一个
`integrate_adaptive`、`IController` 与 `ScalarErrorControl`；仅在显式调用导出方法时下载全场。
阶段压力是阶段增量乘子。CUDA 不可用时不回退 CPU。
[MAC 续算验证](tools/README.md#mac-续算验证)提供无外力方腔的 CPU 和单卡联合 PI 算例，
可在接受节点写入 HDF5、跨进程恢复并离线核对拒步记录和全场。生产快照仍由应用层管理。
真实 CUDA 回归：`uv run --locked --extra gpu python -m pytest -q tests/gpu`。

同一 CUDA 环境下，`solver_gpu.spectral.CudaSpectral(space, nu, lifting=...)` 运行
**Legendre 谱方法**，支持齐次壁或固定 `LidLifting`。使用相同的 `upload_state`、
`SDIRK3MRSAV` 和导出接口；主机速度系数是 `[x mode, y mode]`，不是 MAC 面数组。
见[谱 GPU 用法](docs/spectral.md#cuda-legendre)和[实卡计时](docs/validation.md#cuda-legendre)。

逐点无散版本使用 `solver.spectral.solenoidal_model.SolenoidalModel` 和
`solver_gpu.spectral.CudaSolenoidalSpectral`。两者默认使用稀疏直接法，频繁换步长时可选
`linear_solver='woodbury'`。CUDA 复用独立的 `gpu-fem` 环境，包含 cuDSS 和 cuSOLVER。
初值投影、压力规范和顶盖条件见[方法与示例](docs/solenoidal.md)，实测见[对照结果](docs/validation.md#solenoidal-legendre)。

`solver_gpu.fourier` 提供双周期 **Fourier–Leray** CUDA 后端：
`CudaFourier`（Navier–Stokes）、`CudaFourierMHD`（电阻 MHD）和
`CudaForcedFourierMHD`（受迫 MHD）。初值和导出沿用 CPU Fourier 的实数周期网格布局，
时间推进仍用共享 `SDIRK3MRSAV`。见 [Fourier CUDA 用法](docs/fourier.md#cuda-fourier)、
[实卡计时](docs/validation.md#cuda-fourier)。

[`solver_gpu.fem.CudaFEM`](docs/fem.md#cuda-fem) 提供三角形 Taylor–Hood P2/P1
单卡 FP64 求解，支持齐次无滑移封闭域、定常或时变体力和三阶 SAV 固定/变步及联合 PI。
在 Linux x86-64 上用 `UV_PROJECT_ENVIRONMENT=.venv-fem-gpu uv sync --locked --extra gpu-fem`
安装独立环境。此选项自带 CuPy，因 cuBLAS 版本不同，与 `gpu` 二选一。
见 [H100 同网格对照](docs/validation.md#cuda-fem)。

保存与完整性 interface 见 [run_support](run_support/README.md)。已有完整 MAC 保存记录可
用公共只读命令分析，不生成新计算：

```sh
uv run --locked python -m postprocess.snapshots --run /path/to/run --fields speed vorticity
```

旧 `python tools/plot_speed_snapshots.py ...` 仍是同一实现的 adapter。
[postprocess](postprocess/README.md)说明支持的布局；不把 Fourier/Channel/FEM 系数猜作 MAC 场。

## 目录与本地研究

```text
solver/                 格式、Model、五类离散、完整线性求解及自适应
solver_gpu/             可选 CUDA 驻留 MAC、Legendre、Fourier 和有限元
run_support/            公共记录、身份、校验和显式/历史来源策略
postprocess/            保存 MAC 场、图/排版、诊断及快照报告/CLI
tests/core/             算子、阶段、推进、约束、记录与公共后处理回归
tests/gpu/              在真实 CUDA 上验证 MAC、Legendre、Fourier 和有限元
tests/references/       测试私有的已知 ODE/PDE/独立离散参照
tests/checks/           CI、核心必需机制门槛与只读工作区CLI回归
tests/core_distribution.py  无研究包的完整核心回归入口
tools/                  公共旧CLI adapter及只读工作区预检；本地计算脚本不随检出提供
docs/                   数学、架构、规范、资格/历史证据与恢复说明
archive/README.md       原桌面程序的只读来源说明
```

完整本地工作区另外有 `experiments/`、`tests/tasks/`、五个会计算的 tools、五份研究资料、
`runs/`、`reports/` 和 scratch。它们保持原路径、单独备份，不移动或复制到公共 module；
Git 忽略不保证不会被分支切换/reset/clean 覆盖。不要对唯一研究副本执行 `git clean -fdx`。
专属配置/reader/冻结 worker 的旧路径在本机保留；干净检出不承诺导入这些本地包。

新 `provenance(task_paths=...)` 不按 Git 跟踪状态筛选；本地被忽略的真实任务依赖仍需入清单。
尚未迁移的 legacy 来源继续广泛扫描磁盘。不要用新来源重算旧 manifest，或绕过旧链/retarget
的身份校验。修改 pyproject 配置也真实改变新运行来源；已有运行/冻结源码不回写。

## 验证与阅读

```sh
uv run --locked pytest -q                # 检出的所有测试；本地 tasks 存在时也收集
uv run --locked mypy                     # 默认公共目标，不递归本地计算工具
uv run --locked python -m tests.core_distribution
```

拥有完整本地研究文件时，另行运行：

```sh
uv run --locked pytest -q tests/tasks
uv run --locked mypy solver run_support postprocess experiments tools tests/references tests/core_distribution.py tests/core_requirements.py
```

[测试导航](tests/README.md)区分机制和任务；默认 `testpaths=["tests"]` 未缩窄。隔离入口
复用已安装环境，不是最小依赖安装验证；可选后端 skip 仍单列，不授予新资格。
[Core checks](.github/workflows/core.yml)将既有三项检查接入PR/main推送/手动CI；其配置通过本地
检查不等于托管运行已成功。关键核心回归由[唯一节点清单](tests/core_requirements.json)登记，
隔离收集和执行均拒绝漏项，不固定总测试数。

从干净状态开始新的Git写流程前，可用[只读工作区预检](tools/README.md#工作区身份预检)核对显式目标/分支/完整HEAD、
core或full-local布局及可选解释器/upstream；失败时退出非零，不切分支、不代替你执行写入。

- [数学实现](docs/numerics.md)、[架构与修改导航](docs/architecture.md)。
- [确认范围](docs/spec.md)、[领域约定](CONTEXT.md)、[术语](GLOSSARY.md)和 [ADR](docs/adr/)。
- [实际验证与局限](docs/validation.md)、[受迫 MHD 历史审计](docs/inverse-cascade-toolchain-audit.md)。
- [本地化清单与备份恢复](docs/core-localization-plan.md)、[工具归属](tools/README.md)。

数值测试不能替代数学证明、完整 DNS、统计稳态或生产续算资格。研究与输出历史文件仅作
按日期解释的证据，不是新公共计算任务或默认参数。
