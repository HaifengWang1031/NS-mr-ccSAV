# NS-mr-ccSAV

**二维不可压 Navier–Stokes 方程的 Python 求解器**，提供五类空间离散、八对时间格式和可选的单卡 CUDA 后端。固定网格与初值后，只需切换格式名，就能对照普通格式与 mr-ccSAV 的速度误差、散度和计算成本。

[快速开始](#环境与首个计算) · [选择空间离散](#当前算法与支持范围) · [时间推进](#时间推进) · [CUDA](#可选-cuda-后端) · [性能对照](#性能对照) · [开发与验证](#验证与阅读)

![双周期双剪切层的涡量演化。四幅图从左到右展示两条反向剪切层从轻微扰动发展成一对反向旋转的涡。](docs/assets/double-shear-layer.png)

**双剪切层卷起** · 双周期 Fourier，$160^2$ 网格，SDIRK3-mr-ccSAV。四幅图共用同一色标，暖色和冷色分别表示正、负涡量。

<details>
<summary>复现图中的四个涡量场</summary>

在单位双周期正方形上，给水平剪切流叠加一个竖直速度扰动。以下命令在仓库根目录运行，按 $\omega=\partial_x v-\partial_y u$ 计算涡量，输出每幅图的最大绝对值。图中仅为显示做了周期插值。

```sh
uv run --locked python - <<'PY'
import numpy as np
from solver.fourier import FourierModel, FourierSpace
from solver.integrate import integrate
from solver.schemes.registry import make_scheme

s = FourierSpace(160, 160, lx=1., ly=1.)
model = FourierModel(s, nu=2.5e-4)
u0 = np.tanh(30 * (0.25 - np.abs(s.y - 0.5)))
v0 = -0.05 * np.cos(2 * np.pi * s.x)
initial = model.state(0., s.velocity(u0, v0))
result = integrate(model, make_scheme("sdirk3_mrsav"), initial,
                   [0.002] * 750, snapshots=[0., 0.5, 1., 1.5])
assert result.status == "complete", result.error

for state in result.snapshots:
    u_hat, v_hat = model.basis.expand(model.vector(state))
    omega = s.to_physical(1j * (s.kx * v_hat - s.ky * u_hat))
    print(f"t = {state.t:.1f}   max |omega| = {np.abs(omega).max():.3f}")
PY
```

</details>

## 环境与首个计算

需要 [uv](https://docs.astral.sh/uv/) 和 Python 3.14。首次检出时在终端运行以下命令。已有工作区可直接进入仓库根目录，避免在计算任务正在使用的环境中同步依赖。

```sh
git clone https://github.com/HaifengWang1031/NS-mr-ccSAV.git
cd NS-mr-ccSAV
uv sync --locked
```

### 用 Taylor–Green 涡核对速度和散度

在双周期区域 $[0,2\pi)^2$ 上，无外力 Taylor–Green 涡的速度等于初速度乘以 $e^{-2\nu t}$。下面用 CPU 推进 10 步，直接与解析解比较。运行时无需 CUDA，也不写入实验目录。

```sh
uv run --locked python - <<'PY'
import numpy as np
from solver.fourier import FourierModel, FourierSpace
from solver.integrate import integrate
from solver.schemes import make_default_scheme

s = FourierSpace(32, 32)
nu = 0.1
model = FourierModel(s, nu=nu)
u0 = np.sin(s.x) * np.cos(s.y)
v0 = -np.cos(s.x) * np.sin(s.y)
initial = model.state(0., s.velocity(u0, v0))

result = integrate(model, make_default_scheme(3), initial, [0.05] * 10)
assert result.status == "complete", result.error
final = result.final
decay = np.exp(-2 * nu * final.t)
error = np.hypot(final.u - decay * u0, final.v - decay * v0).max()
div = result.diagnostics[-1]["divergence_inf"]
print(f"t = {final.t:.2f}   max error = {error:.2e}   max div = {div:.2e}")
PY
```

本机一次运行的输出如下，浮点末位会随平台变化。

```text
t = 0.50   max error = 3.52e-10   max div = 6.37e-32
```

`max error` 是各网格点速度误差的欧氏长度最大值，`max div` 是物理散度的最大绝对值。把 `make_default_scheme(3)` 换为 `make_default_scheme(3, sav=False)`，即可在同一网格和步长下对照普通三阶格式。

## 当前算法与支持范围

先按几何和边界条件选空间模型。矩形 Legendre 提供混合与逐点无散两种形式。

| 区域与边界条件 | 空间离散 | 线性求解方式 | CUDA 入口 |
| --- | --- | --- | --- |
| 矩形，无滑移壁 | [MAC 交错网格](docs/numerics.md) | 稀疏直接法、张量 Schur-CG、壁面约化 | `CudaMAC` |
| 矩形，齐次壁或固定边界提升 | [混合 Legendre](docs/spectral.md) | 稀疏直接法、广义特征分解与 Schur-CG | `CudaSpectral` |
| 矩形，齐次壁或固定光滑多项式顶盖 | [逐点无散 Legendre](docs/solenoidal.md) | 旋度基约化，直接法或 Woodbury 边界修正 | `CudaSolenoidalSpectral` |
| 双周期矩形 | [单复系数无散 Fourier](docs/fourier.md) | 逐模态对角求解，严格 $2/3$ 去混叠 | `CudaFourier` |
| 流向周期，上下无滑移 | [Channel MAC](docs/channel.md) | 稀疏直接法、流向 FFT 与法向带状 LU | 仅 CPU |
| 流向周期，静止平壁给定余弦法向磁场 | [双强无散通道 MHD](docs/fourier-legendre-mhd.md) | Fourier–Legendre 分模态对角缩放 | `CudaFourierLegendreMHD` |
| 三角网格，含复杂边界 | [Taylor–Hood 有限元](docs/fem.md) | 一致质量 P2/P1，直接法或[迭代后端](docs/fem-multigrid.md) | `CudaFEM`，限齐次无滑移封闭域 |

**双周期 Fourier 怎样保证无散？** 每个非零波数只沿垂直于波矢的方向展开。NS 的速度、MHD 的速度和磁场各用一个复系数，零模分别保存两个实均值。CPU 和 CUDA 共用这一约定。读取 CPU 状态时，`state.u`、`state.v` 仍是实数网格值。若要分别读取两个分量的谱系数，用 `model.basis.expand(model.vector(state))`。

**怎样选择两种 Legendre 方法？** 混合法在压力测试空间中满足弱不可压约束。若要求离散速度多项式的散度逐点为零，选 `SolenoidalModel`。它用旋度基构造速度，再恢复阶段压力。切换模型时应[重新投影初值](docs/solenoidal.md#从现有求解器开始)。恒速顶盖的角点跳跃超出当前光滑顶盖的适用范围。

大网格 MAC 可直接使用 [`WallReducedStokes`](docs/numerics.md#空间算子与-stokes-求解)，或给 `TensorStokes` 配置 `wall_cross` 预条件器。前者在切向壁面自由度上求解修正，后者在压力空间迭代。

**其他方程** · [扰动 Boussinesq](docs/boussinesq.md) · [周期 MHD](docs/fourier.md#双周期不可压电阻-mhd) · [双强无散矩形 MHD](docs/legendre-mhd.md) · [通道 MAC MHD](docs/channel.md#bandaru-通道-mhd) · [通道谱 MHD](docs/fourier-legendre-mhd.md) · [两层准地转 QG](docs/fourier.md#双周期两层准地转-qg) · [Hele–Shaw / Brinkman](docs/hele-shaw.md)

## 时间推进

[格式注册表](solver/schemes/registry.py)中每个系列都有普通版和 mr-ccSAV 版。配置名沿用 `_mrsav` 后缀。
[CPU 默认系数与验证](docs/sdirk-defaults.md)按同一总阶段数比较场误差。新任务可用 `make_default_scheme(order=3, gamma=1000.)`，并把返回的 `scheme.name` 记进配置。复算用 `make_scheme(saved_name, gamma)`。旧名称始终指向原表。

| 速度设计阶 | 普通版 | mr-ccSAV 版 | 阶段数 | SAV 校正次数 / 阶段 | 步长 |
| ---: | --- | --- | ---: | ---: | --- |
| 1 | `imex_euler` | `imex_euler_mrsav` | 1 | 1 | 固定、给定序列 |
| 2 | `sdirk2_3e` | `sdirk2_3e_mrsav` | 3 | 1 | CPU 默认，另支持 I / PI |
| 3 | `sdirk3_4t` | `sdirk3_4t_mrsav` | 4 | 2 | CPU 默认，另支持 I / PI |
| 3 | `sdirk3_7m` | `sdirk3_7m_mrsav` | 7 | 2 | CPU 备选，另支持 I / PI |
| 4 | `sdirk74_mom` | `sdirk74_mom_mrsav` | 7 | 3 | CPU 默认，另支持 I / PI |
| 2 | `sdirk2` | `sdirk2_mrsav` | 2 | 1 | 另支持 I / PI 自适应 |
| 3 | `sdirk3` | `sdirk3_mrsav` | 4 | 2 | 另支持 I / PI 自适应 |
| 4 | `sdirk74` | `sdirk74_mrsav` | 7 | 3 | 固定、给定序列（CPU） |

求解不可压 NS 方程时，速度与压力在同一个移位 Stokes 系统中耦合。普通版每阶段求解一个右端，mr-ccSAV 版求解两个共用矩阵的右端。两个响应算好后，[冻结因子标量校正](docs/adr/0002-fixed-sav-corrections.md)只更新标量，随后组合速度与压力并检查阶段方程。

- **自适应**用 [`integrate_adaptive`](solver/adaptivity/README.md)。从 `scheme_info(scheme.name).estimator_order` 读取场控制阶数。二、三阶分别取 2、3，新四阶取 4，返回 `None` 的格式只用固定或给定步长。局部容差不能直接当作全局误差上界。
- **压力**按阶段增量乘子解释。速度的设计阶数不能直接用于端点物理压力。各模型实际验证过的组合见[验证记录](docs/validation.md)。

## 可选 CUDA 后端

单卡 CUDA 使用 FP64 和原四阶段 `SDIRK3MRSAV`（`sdirk3_mrsav`），支持固定步长、给定步长序列和自适应推进。模型显式上传初态、下载结果。设备不可用时会报错。

**先选空间方法，再选设备。** 五个包都提供 `create_model`，默认使用 CPU。下面用同一网格和黏性系数分别构造模型。只有最后一行需要 CUDA 环境。

```python
from solver import mac
from solver.mac.grid import MACGrid

grid = MACGrid(32, 32)
cpu = mac.create_model(grid, nu=0.01)
gpu = mac.create_model(grid, nu=0.01, backend="cuda")
```

| 入口 | 如何选择方程和边界条件 |
| --- | --- |
| [mac](solver/mac/factory.py) | 齐次壁面，CPU 的 Stokes 求解器由 `stokes_backend` 指定 |
| [fourier](solver/fourier/factory.py) | `equation="ns"`、`"mhd"` 或 `"forced"` |
| [spectral](solver/spectral/factory.py) | `equation="ns"` 为混合形式，`"solenoidal"` 为旋度基，另有 `"mhd"` 和 `"mhd_lid"` |
| [fourier_legendre](solver/fourier_legendre/factory.py) | 传入通道空间及物理参数，或传入已经建好的通道或撕裂模模型复用基表 |
| [fem](solver/fem/factory.py) | 封闭域 Taylor–Hood。开放圆柱流仍用 CPU 的 `OpenFlowModel` |

也可以从 `solver.<方法>.cuda` 直接导入设备类，例如 `from solver.mac.cuda import CudaMAC`。旧脚本的导入替换与续算要求见[迁移说明](docs/adr/0005-cuda-ownership.md)。

在带 NVIDIA 驱动的 Linux x86-64 环境中，按用途选择一个依赖组。两个组固定了不同的 cuBLAS 版本，请分开安装。

| 依赖组 | 支持的模型 |
| --- | --- |
| `gpu` | MAC、[混合 Legendre](docs/spectral.md#cuda-legendre)、[Fourier NS 与 MHD](docs/fourier.md#cuda-fourier) |
| `gpu-fem` | 上述模型，以及[逐点无散 Legendre](docs/solenoidal.md#cuda-与验证)、[静壁矩形 MHD](docs/legendre-mhd.md#h100-与-cuda)、[外加磁场顶盖 MHD](docs/legendre-mhd.md#h100-lid)、[Fourier–Legendre 通道 MHD](docs/fourier-legendre-mhd.md) 和 [Taylor–Hood FEM](docs/fem.md#cuda-fem) |

要运行全部 GPU 测试，在获得 GPU 资源后执行以下命令。用 `-ra` 检查是否有测试因依赖或设备缺失而跳过。

```sh
UV_PROJECT_ENVIRONMENT=.venv-fem-gpu uv sync --locked --extra gpu-fem
.venv-fem-gpu/bin/python -m pytest -q -ra tests/gpu
```

<details>
<summary>仅安装基础 GPU 依赖并运行一个 MAC 时间步</summary>

```sh
UV_PROJECT_ENVIRONMENT=.venv-gpu uv sync --locked --extra gpu
.venv-gpu/bin/python - <<'PY'
import numpy as np
from solver.core import State
from solver.integrate import integrate
from solver.mac.grid import MACGrid
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV
from solver.mac import create_model

grid = MACGrid(32, 32)
initial = State(0., np.zeros((grid.ny, grid.nx + 1)), np.zeros((grid.ny + 1, grid.nx)))
gpu = create_model(grid, nu=0.01, backend="cuda")
result = integrate(gpu, SDIRK3MRSAV(), gpu.upload_state(initial), [0.001])
assert result.status == "complete", result.error
final = gpu.download_state(result.final)
pressure = gpu.download_stage_pressure(result.final_stages[-1])
print(final.t, final.u.shape, final.v.shape, pressure.shape)
PY
```

此处用零初值检查交错面布局和设备传输。非零初值、拒步和跨进程恢复见 [MAC 续算验证](tools/README.md#mac-续算验证)。

</details>

## 性能对照

[CPU 与 CUDA 布局迁移验证](docs/validation.md#cuda-layout)列出六组算例的数值误差以及同一张 RTX 3060 Ti 上的定步和变步长计时。

双周期 Fourier 的[新旧版本对照](docs/validation.md#fourier-single)分别列出固定步和 PI 自适应验证。可用[固定步基准](tools/benchmark_fourier.py)生成运行记录，再用[只读报告](tools/report_fourier.py)配对核验。

**频繁换步长时，Woodbury 能节省多少时间？** 逐点无散 Legendre 默认用稀疏直接法。设置 `linear_solver="woodbury"` 后，一维特征基跨步复用。新移位仍需更新边界小系统。

以下取自[同一强迫涡算例的 H100 对照](docs/validation.md#architecture-regression)。每组重复三次取中位数。固定步列为预热后的单步时间，PI 列为推进到 $T=0.2$ 的总时间，含建模、分解和拒步。

| 每向模态数 | 线性求解器 | 固定步 · ms/步 | PI · s |
| ---: | --- | ---: | ---: |
| 512 | 直接法 | 40.34 | 5.530 |
| 512 | Woodbury | 39.44 | 1.370 |

在这组 H100 PCIe 共享卡（MPS 25%）短测中，两法均接受 22 步、拒绝 3 步。Woodbury 的 PI 总耗时约为直接法的四分之一，固定步耗时接近。其他规模和硬件请按[配对基准步骤](tools/README.md#solenoidal-benchmark)实测。

## 目录与本地研究

| 要做的事 | 从这里开始 |
| --- | --- |
| 跟读一次三阶 SAV 试步 | [架构导航](docs/architecture.md#跟读一次三阶-sav-试步) · [求解器](solver/) · [CUDA 阶段与工作区](docs/architecture-cuda.md) |
| 追踪一次拒步或 GPU 残差报错 | [提交与回调顺序](docs/architecture-stepping.md#试步拒步与提交) · [设备阶段与工作区](docs/architecture-cuda.md) |
| 保存结果与续算 | [运行记录与来源](run_support/README.md) · [MAC 检查点](run_support/README.md#mac-自然节点续算) |
| 对照不同算法 | [Legendre 基准与离线报告](tools/README.md#solenoidal-benchmark) · [有限元 CPU/GPU 对照](tools/README.md#cuda-fem) |
| 分析已有 MAC 场 | [快照与涡量图](postprocess/README.md) · [公共工具](tools/README.md) |

计算记录放在 `runs/`，只读分析按显式运行编号或路径读取，报告另存到 `reports/`。普通 MAC 快照与续算检查点采用不同的存储格式。

<details>
<summary>为已有 MAC 运行生成速度和涡量快照</summary>

将路径替换为含完整 MAC 场的运行目录。此命令只读已有结果，不能直接读取上面的内存算例或 MAC 续算块。

```sh
uv run --locked python -m postprocess.snapshots --run /path/to/run --fields speed vorticity
```

</details>

Git 检出包含上表的公共工具。`experiments/`、`tests/tasks/`、专属研究脚本和实验输出仅在本地保留。清理工作区前请查阅[备份与恢复说明](docs/core-localization-plan.md)，避免删除唯一的研究副本。

## 验证与阅读

```sh
uv run --locked pytest -q -ra
uv run --locked mypy
uv run --locked python -m tests.core_distribution
```

默认测试会发现本机已有的任务测试。最后一条命令在不含研究包和工具目录的隔离副本中运行核心测试。数值回归的适用范围按模型、网格和时间区间分别记录。

[测试导航](tests/README.md) · [CI 配置](.github/workflows/core.yml) · [实现规格](docs/spec.md) · [领域约定](CONTEXT.md) · [术语](GLOSSARY.md) · [设计决策](docs/adr/) · [验证与局限](docs/validation.md)
