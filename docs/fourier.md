# 双周期 Fourier 强无散求解器

二维双周期矩形上的 NS 和 MHD 采用同一组[横向基函数](../solver/fourier/solenoidal.py)。
每个非零波数只需一个复系数表示速度，MHD 再用一个表示磁场。
两场逐模态满足无散约束。NS 保留阶段压力，MHD 在无散空间直接推进。
[两层 QG](#双周期两层准地转-qg) 沿用流函数变量。[通道 MHD](fourier-legendre-mhd.md) 只有一个周期方向，单独实现。

## 表示与算子

在 $[0,L_x)\times[0,L_y)$ 上均匀取点，端点不重复。物理场按 `[y,x]` 排列。
`rfft2` 只沿 $x$ 留半谱，$y$ 保留正负频率。正变换按 `norm="forward"` 归一化，逆变换显式指定原尺寸。
初始化、外力与乘积遵守严格 $2/3$ 频带，即 $|m_x|<n_x/3$、$|m_y|<n_y/3$，偶数网格的 Nyquist 模被排除。
`FourierSpace.to_spectral` 默认过滤。计算乘积前也要限制输入频带，否则高频会混入低频。

对物理波数 $k=(2\pi m_x/L_x,2\pi m_y/L_y)\ne0$，用单位向量 $q_k$ 表示横向分量。

$$
q_k=\frac{i}{|k|}(-k_y,k_x)^{\mathsf T},\qquad
\widehat u_k=q_k z_k,\qquad z_k=q_k^*\widehat u_k .
$$

因为 $ik^{\mathsf T}q_k=0$，重构的三角多项式处处无散，浮点实现仍逐点检查。
$q_{-k}=\overline{q_k}$ 使非零模满足通常的共轭对称条件。
**零模例外**。用 $z_0=\langle u_x\rangle+i\langle u_y\rangle$ 存两个独立实均值，尖括号表示空间平均。
磁场独立编码。直接对坐标执行标量逆变换会丢失第二个均值，也无法还原向量方向。

令 `nk = nx//2 + 1`。下表中的谱数组均为 `complex128`，物理数组为 `float64`。

| 数据 | NS | MHD |
|---|---|---|
| CPU 状态或 CUDA 下载结果 | `u,v` 各为 `(ny,nx)` | 另有 `magnetic` 为 `(2,ny,nx)` |
| `model.vector(state)` | `(1,ny,nk)` | `(2,1,ny,nk)`，首轴为速度、磁场 |
| 用户提供的外力谱 | `(2,ny,nk)`，保留梯度 | `(2,2,ny,nk)`，两场均须无散 |
| `model.nonlinear(z)` 的返回值 | `(2,ny,nk)` | `(2,1,ny,nk)` |
| 线性响应的压力谱 | `(ny,nk)` | 空数组 |

[CPU 空间](../solver/fourier/space.py)的 `s.velocity(u,v)` 返回两分量谱，默认投到无散空间。
`model.basis.compress(full)` 校验实场对称性、频带及散度后编码，`expand(z)` 还原两分量。
`model.state(t,z,r)` 导出实场，也接受已无散的两分量谱作为初值。
`model.vector(state)` 从物理场重建坐标。普通 NS 载荷使用 `basis.split_load(full)` 保留纵向部分。

Parseval 实内积在两分量谱与坐标中相同。$y$ 对全部有符号模求和，$x$ 的零列和偶数网格的 Nyquist 列权重为 1，其余列为 2。

$$
\langle a,b\rangle_h=L_xL_y
\sum_{m_y}\sum_{m_x=0}^{\lfloor n_x/2\rfloor}
w_{m_x}\operatorname{Re}(\overline{a_k}b_k).
$$

零模的实配对正好是两个均值的点积。MHD 对两场求和。在两分量谱上，梯度 $G=ik$ 和散度
$D=ik\cdot$ 满足 $G=-D^*$。
阶段残差使用谱系数最大模，物理散度则从重构分量计算 $ik\cdot\widehat u$ 并做全网格逆变换。

## Stokes 与零模

[NS](../solver/fourier/model.py) 的横向坐标天然满足 $\nabla\cdot u=0$。CPU 和 CUDA
都用两次标量逆变换得到速度分量 $u_x,u_y$，在完整乘积网格形成
$u_x^2,u_xu_y,u_y^2$，再做三次标量正变换。严格截断后在模态空间求通量散度

$$
\widehat N(k)=i
\begin{pmatrix}
k_x\widehat{u_x^2}+k_y\widehat{u_xu_y}\\
k_x\widehat{u_xu_y}+k_y\widehat{u_y^2}
\end{pmatrix}.
$$

零模速度参加乘积，通量散度的零模为零。一般两分量场还可能有非零散度，
因此保留以下旋转形式用于反对称对流

$$
\frac{(u\cdot\nabla)u+\nabla\cdot(u\otimes u)}{2}
=\omega(-u_y,u_x)+\nabla\frac{|u|^2}{2}+\frac12u\,\nabla\cdot u,
\qquad \omega=\partial_x u_y-\partial_y u_x .
$$

该一般场路径每次求值用四个标量逆变换和三个正变换。
`model.nonlinear(z)` 接受横向坐标，`model.cartesian_nonlinear(full)` 可直接检验一般两分量场的反对称性。
二者都返回完整载荷。提前去掉梯度会改变压力和阶段动量残差。
半散度项保证频带内一般实场的对流自功为零，周期边界的 lifting 配对为零。

[移位 Stokes](../solver/fourier/stokes.py) 对每个右端 $b$ 求解
$(m+\alpha |k|^2)\widehat u_k+ik\widehat\pi_k=\widehat b_k$，其中 $m$ 与 $\alpha$ 为非负的
`mass` 与 `viscosity`，不能同时为零。对 $k\ne0$ 有

$$
z_k=\frac{q_k^*\widehat b_k}{m+\alpha |k|^2},\qquad
\widehat\pi_k=-i\,\frac{k\cdot\widehat b_k}{|k|^2},\qquad
q_kq_k^*=I-\frac{kk^{\mathsf T}}{|k|^2}.
$$

最后一个恒等式说明速度与 Leray 投影解等价。$\widehat\pi_0=0$。
$m>0$ 时 $\widehat u_0=\widehat b_0/m$，平均外力可驱动均流。$m=0$ 时要求载荷在舍入误差内零均值，并取零均值解。

| NS 调用 | 右端 | 返回的 `velocity` |
|---|---|---|
| CPU `model.backend.solve` 和 `model.backend.solve_columns` | 两分量谱 | 两分量谱 |
| CPU `model.solve`、`model.solve_columns` 及 `model.stage_momentum().solve` | 两分量谱 | 横向坐标 |
| CUDA `model.solve`、`model.solve_columns` | 设备两分量谱 | 设备横向坐标 |

批量右端共享对角分母。每个响应都重构两个速度分量，检查含压力的完整动量方程及物理散度。
时间格式将谱乘子按阶段公式组合并除以步长。导出的阶段压力是增量乘子，尚未证明具有高阶终点压力精度。

## 公共使用

在仓库根目录执行 `uv sync --locked`。CPU 使用 pyFFTW，`fft_workers` 默认 1。
下面用保留均流的初值和未预投影的外力推进 NS。

```python
import numpy as np
from solver.fourier import FourierSpace, FourierModel
from solver.integrate import integrate, step_sizes
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV

s = FourierSpace(64, 48)
load = s.velocity(-np.sin(4*s.y), np.sin(s.y), project=False)
model = FourierModel(s, nu=.02, force=lambda t: load)
initial = model.state(0., s.velocity(.02+.1*np.sin(s.y), .1*np.cos(s.x)))
z = model.vector(initial)
assert z.shape == (1, 48, 33)
result = integrate(model, SDIRK3MRSAV(gamma=1000.), initial,
                   step_sizes(.1, dt=.001), snapshots=[0., .05, .1])
assert result.status == 'complete', result.error
```

CPU 支持[注册表](../solver/schemes/registry.py)里的普通和 mr-ccSAV 版 IMEX Euler、SDIRK2、SDIRK3。
六种格式均可用固定或给定步长。四种 SDIRK 格式可用 [I/PI 自适应](../solver/adaptivity/README.md)，
`estimator_order` 分别取 2、3。嵌入误差用物理 $L^2$ 内积，终点短步也执行误差与阶段检查。
`ScalarErrorControl` 衡量 SAV 局部缺陷，不能据此推出全局 $|r|$ 上界。

## 双周期不可压电阻 MHD

[FourierMHD](../solver/fourier/mhd.py) 分别推进 $z_u,z_B$。非线性先在物理网格形成
$u_x^2-B_x^2-u_y^2+B_y^2$、$u_xu_y-B_xB_y$ 和 $u_xB_y-u_yB_x$ 三个量，
再将动量通量散度与反对称感应通量散度直接收缩到横向基。压力梯度与基正交。
`solve_columns` 接受双场坐标，`solve_vector_columns` 专门检验原始两分量载荷的散度，避免编码掩盖错误。

对于 SDIRK3，步长 $\tau$ 下两个场的阶段分母分别为 $1+\tau\nu|k|^2/4$ 和 $1+\tau\eta|k|^2/4$。
mr-ccSAV 的两次校正复用两个响应，辅助标量由两场联合内积确定。
每个响应及合成阶段都检查完整横向方程和两场物理散度。
消元后的压力为空，范数为零。六格式的零解测试只验证接口，非零问题的精度与稳定性须看相应算例。

[ForcedFourierMHD](../solver/fourier/forced_mhd.py) 的阻尼为
$\nu_+|k|^4+\nu_-|k|^{-4}+\mathrm{drag}$。逆幂项在零模取零，摩擦保留。
外力输入为无散两分量谱，模型内部 `force(t)` 返回双场坐标。
按 $B=(\partial_y a,-\partial_x a)$ 定义磁势时，非零模 $\widehat a_k=-z_{B,k}/|k|$，均值取零。
壳谱、功率和耗散采用面积平均，磁势收支不包含均匀磁场。

## 双周期两层准地转 QG

`FourierQG` 实现 [Hsieh 等 (2021) 第 2 节式 (1)](https://doi.org/10.1175/JAS-D-20-0368.1)：
等静止层厚、$\beta$ 平面、热力松弛和仅下层的线性摩擦。沿用 `FourierSpace` 的严格
$2/3$ 去混叠，不加步末滤波或反向急流附近的局部阻尼；可选连续谱阻尼默认关闭。$F=\lambda^{-2}$，
$\tau=\psi_1-\psi_2$，其中第 1 层为上层。

$$
q_1=\Delta\psi_1-F\tau,\qquad q_2=\Delta\psi_2+F\tau .
$$

`q1/q2` 是扰动位涡，不包含非周期背景 $\beta y$。$\beta$、热力松弛和底层摩擦隐式推进，
Jacobian 显式推进；普通 Euler 每个波数求一个右端，mr-ccSAV 共用同一 $2\times2$ 矩阵的
两个右端，校正两层的同一个辅助标量。共同流函数均值归零，层差均值按热力松弛演化。
没有压力变量；共享阶段记录的 `pressure` 为空数组。

```python
import numpy as np
from solver.fourier import FourierQG, FourierSpace
from solver.integrate import integrate, step_sizes
from solver.schemes import IMEXEulerMRSAV

space = FourierSpace(24, 24)
sigma, tau0 = .65, .5
y = space.y[:, 0]
tau_eq = tau0*np.tanh(space.ly/(2*np.pi*sigma)*np.sin(2*np.pi*y/space.ly))
model = FourierQG(space, deformation_radius=1., beta=.2, r_t=.03, r_m=.2, tau_eq=tau_eq)
initial = model.initial(.05*np.cos(space.x)+.1*np.sin(space.y),
                        .03*np.cos(space.x+space.y))
result = integrate(model, IMEXEulerMRSAV(gamma=1.), initial,
                   step_sizes(.02, dt=.002), snapshots=[0., .02])
assert result.status == 'complete', result.error
psi1, q1 = result.final.psi1, result.final.q1
```

示例热力剖面是光滑周期双急流，不是论文的精确数值配置。`tau_eq` 为各 y 节点上的
定常实数样本，省略则无热力输入但仍可有松弛耗散。初值只接收同网格上的 `psi1/psi2`，
输出流函数和派生位涡为只读实数组 `(ny,nx)`。改用 `IMEXEuler()` 可作普通格式对照。
`diagnostics` 单列两层动能、有效位能、总能量、修正能量、热力输入、热力耗散、底摩擦
耗散和两层散度。能量与功率按面积平均；`modified_energy` 在物理能量上加
$(r-1)^2/(2L_xL_y)$。$\gamma$ 是方法参数，示例值不表示长期计算的推荐值。
固定步长已验证两个 Euler 格式及 `make_scheme("sdirk2_mrsav", gamma=...)`、
`make_scheme("sdirk3_mrsav", gamma=...)`（从 `solver.schemes` 导入 `make_scheme`）。
也可通过 `integrate_adaptive()` 使用 I 或 PI 控制器：二/三阶分别设 `estimator_order=2/3`。
默认以流函数的积分能量范数评估嵌入差；可用 `ScalarErrorControl(atol, gamma)` 联合控制
SAV 标量的局部缺陷，`gamma` 应与时间格式一致。定步长与自适应验证均为固定网格短时计算，
见[验证记录](validation.md#双周期两层-qg)。
不提供 QG 命令行、存盘或绘图。

### 连续谱滤波

在 `FourierQG` 构造时显式传入 `filter_cutoff=K_c`、`filter_strength=alpha` 启用下式的阻尼。

$$
\widehat{\mathcal Rq}=\alpha\max(|k|-K_c,0)^4\,\widehat q,\qquad q_t=\cdots-\mathcal Rq .
$$

$K_c>0$ 是物理波数，$\alpha>0$ 不随网格或时间步变化。`filter_strength=0`（默认）关闭。
两层使用同一阻尼，截止及以下的模态（含零模）不直接衰减。阻尼与热力松弛、底摩擦一起隐式
推进，不在步末乘衰减因子；启用后诊断单列面积平均的 `filter_energy_dissipation` 和
`filter_enstrophy_dissipation`，后者对应扰动位涡半平方的耗散率。

对论文的方形参考网格，令 `delta_ref = 128/256`，则
`filter_cutoff = 0.65*np.pi/delta_ref`、`filter_strength = 23.6*delta_ref**4/h_ref`。
`h_ref` 是用于标定阻尼的物理时间，不是当前步长；论文实际值尚未核实，无内置默认。
等价仅指滤波子问题，不是原 AB3 加步末滤波的完整算法。

## Banerjee–Pandit R1

本地算例 `experiments/mhd_r1` 按 [arXiv:1903.11160v1](https://arxiv.org/abs/1903.11160v1)
式 (5)–(6) 与表 I：双周期 $[0,2\pi)^2$，$k_{\rm inj}=2$，两场均取
四阶系数 $10^{-8}$ 与常数摩擦 $0.1$，不启用逆四阶耗散。速度外力为
$(0,-0.1\sin(2x))$，磁场外力为 $(0.01\sin(2y),0)$，使用论文的
$B=\hat z\times\nabla\psi$ 符号。初值采用固定种子 17 的 $k=1$ 相位扰动，
两场 RMS 均为 $10^{-3}$，不把它当成原文初值。

```sh
run=$(OPENBLAS_NUM_THREADS=1 uv run --locked python -B -m experiments.mhd_r1.run \
    --n 48 --final-time 10 --dt .025 --spectrum-every 20 --seed 17) &&
uv run --locked python -B -m experiments.mhd_r1.analyze "$run"
```

R1 固定步入口只用 `--fft-workers` 控制 pyFFTW 线程数，无需额外安装选项。EIT 短跑的
四线程配置同时设置 `OMP_NUM_THREADS=8`；不要把该节点的测量当作其他主机的最佳线程数。
配置记录线程数，运行来源记录 pyFFTW 和 FFTW 版本。
SDIRK3-mr-ccSAV + I 使用独立的 `experiments.mhd_r1.adaptive_run`，支持自然节点暂停、
校验续算和流式保存，见本地 `experiments/mhd_r1/README.md`。此固定步命令及 `analyze` 仍使用 v1。

运行目录 `runs/mhd_r1/` 保存配置、来源、初末场、逐步收支与抽样谱；同配置、同来源的完整记录
可复用，`--rerun` 强制创建新尝试。报告只读显式完整记录，输出到 `reports/mhd_r1/`。
能量为面积平均的 $|u|^2/2$ 与 $|B|^2/2$，壳 $j$ 取 $j-1<|k|\le j$；
`--start` 跳过此前的谱样本，对实际保留时间区间作梯形时间平均。

上述命令仅做小网格启动试算，用固定步普通 SDIRK3。论文采用二阶 RK。
这组试算不能验证论文 $1024^2$ 网格及稳态后约 $100\tau_{\rm eddy}$ 的统计。
当前报告不拟合谱斜率或生成 PDF 统计。见[试算数据](validation.md#banerjeepandit-r1-小网格试算)。

## CUDA Fourier

在 Linux x86-64 / WSL2 上使用 NVIDIA 驱动，通过 `uv sync --locked --extra gpu`
安装可选依赖。`solver.fourier.cuda` 可在没有 CUDA 的环境导入，但构造 CUDA 模型时
没有可用设备会报错，不回退 CPU。`device=0` 指第一张可见卡。

```python
import numpy as np
from solver.adaptivity import IController, ScalarErrorControl, integrate_adaptive
from solver.core import State
from solver.fourier import FourierSpace
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV
from solver.fourier.cuda import CudaFourier

s = FourierSpace(64, 48)
initial = State(0., .1 * np.sin(s.y), .1 * np.cos(s.x))
model = CudaFourier(s, nu=.02)
result = integrate_adaptive(
    model, SDIRK3MRSAV(gamma=1000.), model.upload_state(initial),
    .01, .001, controller=IController(rtol=1e-5),
    scalar_control=ScalarErrorControl(atol=1e-6, gamma=1000.),
)
assert result.status == 'complete', result.error
final = model.download_state(result.final)
stage_pressure = model.download_stage_pressure(result.final_stages[-1])
```

`CudaFourierMHD(s, nu, eta)` 和 `CudaForcedFourierMHD(s, nu_plus, nu_minus, force=..., drag=...)`
上传 CPU `MHDState` 并导出相同的实数场布局。NS 外力按 `(2,ny,nx//2+1)` 提供，
受迫 MHD 外力按 `(2,2,ny,nx//2+1)` 提供且两场均须无散。两者都支持常量或
以绝对时间为参数的回调；NumPy 外力系数会上传，CuPy 回调按模型设备返回系数时不需
上传。外力须满足严格频带，NS 外力不预投影。接受态和阶段压力留在设备，
需要主机场时显式导出；消去压力的 MHD 返回空数组。

CUDA 仅接入共享 `SDIRK3MRSAV` 的固定、给定步长和自适应推进。
非线性、双右端求解与校正驻留设备，CPU 控制器读取规约结果。
NS 在核内重构两分量并检查含压力的阶段方程。两类模型均做完整物理散度逆变换。
当 $n_xn_y\ge 2048^2$ 时，MHD 按物理 $y$ 行分块求积，只对保留的 $x$ 列做 $y$ 方向 FFT。
当 $n_xn_y\ge4096^2$ 时，跨阶段的扩散与非线性历史仅保留严格频带，两个右端逐个做双场散度逆变换。
这些优化只缩减临时存储和变换量，仍访问全部物理点。

## 旧记录与续算

`FourierSpace.metadata()` 在新记录中标明 `discretization="fourier_solenoidal"` 和
`coefficient_layout="transverse_complex_v1"`。历史 `fourier_leray` 保持原标记。
物理场、谱坐标与持久化记录有不同的边界。

- 旧实场经原读者验证后，用 CPU `model.vector(state)` 或 CUDA `model.upload_state(state)` 重新编码。
  旧的无散两分量谱可用 CPU `basis.compress(full)` 转换。改变形状无法完成这一变换。
- 本地 R1、`mhd_k100` 和 `inverse_cascade_fig2` 的检查点保存物理场。原位 `resume` 仍要求原配置、
  源码和运行环境一致，恢复时间、辅助量、控制器历史及采样进度。跨版本读取物理场不授予原位续算资格。
- R1 可从合格的旧检查点显式 `branch`，新记录绑定父段身份及检查点哈希，沿用物理场、时间和 $r$，
  重置控制器与段内计数。直接在新版本启动的分支不能视作原步序的逐位重放。

## 数值回归与计时

从仓库根目录用 Bash 或 Zsh 执行。CPU 回归覆盖零模、共轭对称、梯度外力、非线性、双场守恒配对和自适应拒步。
CUDA 命令在有可见设备的 Linux 环境执行，检查报告中的跳过项。
`FOURIER_LARGE=1` 额外比较 $2048\times2050$ 和 $4096^2$ 上启用及禁用分块、紧凑历史的完整一步。

```bash
uv run --locked python -m pytest -q tests/core/test_fourier_{space,solenoidal,stokes,model,integration,mhd,qg}.py \
  tests/core/test_forced_mhd.py tests/checks/test_fourier_workflow.py
uv run --locked --extra gpu python -m pytest -q -rs tests/gpu/test_fourier.py
FOURIER_LARGE=1 uv run --locked --extra gpu python -m pytest -q -rs tests/gpu/test_fourier.py -k stage_band
```

[计时工具](../tools/benchmark_fourier.py)按 `ns`、`mhd`、`forced` 分进程运行，使用固定步长
SDIRK3-mr-ccSAV，$\gamma=1$。先执行建模和冷启动单步，再从同一初值重复完整积分，CUDA 每轮同步。
记录保存在 `runs/fourier_single/<run-id>/`。编号不可复用。GPU 计时将 `--backend cpu` 改为
`--backend gpu`，并在 `uv run` 后加 `--extra gpu`。

```sh
uv run --locked python -m tools.benchmark_fourier --run-id ns256-new --backend cpu \
  --case ns --n 256 --dt .001 --steps 6 --repeat 3
```

已有旧版 `ns256-old` 和新版 `ns256-new` 两份匹配记录时，用[只读报告](../tools/report_fourier.py)复核。
两版须使用相同基准脚本、环境、后端、参数和时间节点，旧版必须由原实现运行，保留来源及校验和。

```sh
uv run --locked python -m tools.report_fourier --pair ns256-old ns256-new --report-id ns256
```

报告写到 `reports/fourier_single/<report-id>/`。它核对逐节点诊断、四阶段标量和末态速度、
磁场或 NS 末级压力。场按步幅 $\lceil n/512\rceil$ 抽样，数值比较的绝对和相对容差均为
$2\times10^{-11}$，各版残差与散度单独要求不超过 $10^{-10}$。
单步时间取预热后整段耗时中位数除以步数，倍率为旧耗时除以新耗时。进程峰值 RSS 和
CuPy 池保留量分别报告，后者不含池外显存。固定步长计时不覆盖自适应拒步、长时统计或写盘。
具体硬件与适用范围见[验证记录](validation.md#fourier-single)。
