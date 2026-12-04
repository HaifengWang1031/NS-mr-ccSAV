# 周期 Fourier–Leray 求解器

`solver/fourier/` 是五类空间离散之一，通过共同 `Model` 接口复用六种时间格式：
`imex_euler/imex_euler_mrsav`、`sdirk2/sdirk2_mrsav`、`sdirk3/sdirk3_mrsav`。
六格式支持固定/给定步长，四种 SDIRK 格式支持 I/PI 自适应；Euler 尚无自适应估计器。
格式元数据见[注册表](../solver/schemes/registry.py)，控制规则见[自适应说明](../solver/adaptivity/README.md)。
MAC 与 Legendre 的构造、数组、阶段公式和旧实验入口保持原语义。

## 表示与算子

二维双周期矩形域 `(0,lx)×(0,ly)`；节点为 `(j lx/nx,i ly/ny)`，不重复终点。`State.u/v` 均为实数 `(ny,nx)`。内部速度为复数 `(2,ny,nx//2+1)`，压力为 `(ny,nx//2+1)`。`rfft2/irfft2` 使用 `norm="forward"` 和显式逆变换尺寸，支持矩形奇偶网格。

初始化、外力和非线性统一使用严格频带 `|mx|<nx/3, |my|<ny/3`。偶数网格的 Nyquist 模被排除；不能把全频输入仅在乘积之后截断，否则低频别名仍可能存在。实际保留范围及全谱/半谱模数记录在配置中。`to_spectral` 默认过滤；Stokes 和非线性拒绝频带外的内部载荷。

物理波数 `k=(2πmx/lx,2πmy/ly)`，`K=|k|²`，`G=i k`，`D=i k·`。内积为

\[
\langle a,b\rangle_h=lx\,ly\sum_{m_y,m_x\ge0}w_{m_x}
 \operatorname{Re}\bigl(\overline{\hat a}\cdot\hat b\bigr),
\]

其中普通正 `mx` 权重 2，零列与偶数网格 Nyquist 列权重 1；只对 x 使用半谱，y 仍为完整有符号谱。这等于网格物理 L2 求积，`G=-D*`。`max_abs` 是系数最大模，用于阶段相对残差；物理散度单独通过完整逆 FFT 检查。

非线性使用 `1/2[(u·∇)u+div(u⊗u)]`，保留原始梯度部分，产品严格去混叠。频带内实数场满足离散反对称能量配对；散度为零时与通常的 advective Galerkin 对流一致。周期模型的 lifting 配对为零。

CPU 与 CUDA 的 NS 非线性均用等价旋转形式
\(\omega(-v,u)+\nabla(|\boldsymbol u|^2/2)+\boldsymbol u\,\nabla\cdot\boldsymbol u/2\)，
其中 \(\omega=\partial_x v-\partial_y u\)。每次求值需要四个标量二维逆变换和三个正变换；
梯度项留给压力求解，半散度项保证非无散输入仍满足零自功。

## Stokes 与零模

求解 `(mass I+viscosity K)u+G pi=b, Du=0`。非零波数上

\[
\hat\pi=-i(k\cdot\hat b)/|k|^2,\qquad
\hat u=(I-kk^T/|k|^2)\hat b/(mass+viscosity|k|^2).
\]

压力均值固定为零。`mass>0` 时速度均值为 `b0/mass`，因此保留初始均值，并允许平均外力驱动平均速度。`mass=0` 时要求外力零均值（仅允许舍入级残留），固定解的速度均值为零；不相容时明确失败。系数非负且不能同时为零。

`solve_columns` 在同一组波数上批量计算多载荷，不组装稀疏矩阵、不需要 LU 或迭代压力预条件器。每个解检查完整动量残差和完整物理散度。外力及非线性不提前做 Leray 投影，否则压力梯度及 SAV 阶段缺陷会丢失。

求解返回原始谱乘子，时间格式仍按原公式除以 `dt`。`model.stage` 仅把组合后的压力转换为实数场输出；它是 **incremental stage multiplier**，没有证明为高阶物理终点压力。

## 公共使用

```python
import numpy as np
from solver.fourier import FourierSpace, FourierModel
from solver.integrate import integrate, step_sizes
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV

s = FourierSpace(64, 48)  # 默认 (0,2*pi)^2
load = s.velocity(-np.sin(4*s.y), np.zeros(s.shape), project=False)
model = FourierModel(s, nu=.02, force=lambda t: load)
z0 = s.velocity(.1*np.sin(s.y), .1*np.cos(s.x))
initial = model.state(0., z0, r=0.)
result = integrate(model, SDIRK3MRSAV(gamma=1000.), initial,
                   step_sizes(.1, dt=.001), snapshots=[0., .05, .1])
assert result.status == 'complete', result.error
```

外力回调返回 **已过滤、未投影** 的谱速度载荷；可通过 `s.velocity(u,v,project=False)` 或 `s.to_spectral(stack)` 构造。`s.velocity` 默认投影，适合初值。`model.vector(state)` 返回谱场，`model.state(t,z,r)` 返回实数场。零外力无需提供回调。

`FourierSpace` 使用 pyFFTW，默认 `fft_workers=1`，可显式传入 `fft_workers=4`。
归一化仍为 `norm="forward"`；严格去混叠、调用者数组所有权和全格点散度检查不变。

`integrate_adaptive` 的用法与既有模型相同；二阶格式设置 `estimator_order=2`，三阶格式为 3，误差范数直接使用上述物理 L2 内积。最后接受节点仍严格等于 `initial.t+T`，终点短步继续执行误差与阶段检查。`ScalarErrorControl` 沿用既有局部缺陷定义，实验入口仅为 SDIRK3-mrSAV 提供联合控制选项；它不代表全局 `|r|` 误差上界。

独立算例、存储、分析及验证入口见 periodic_ns README（本地材料：`../experiments/periodic_ns/README.md`）。长期湍流、高雷诺数、3D、混合边界及 MPI 尚未验证。周期 MAC 同条件对照尚未实现，不能用既有无滑移 MAC 计时推断周期算法加速比。

## 双周期不可压电阻 MHD

同一 Fourier 空间也由 [FourierMHD](../solver/fourier/mhd.py) 使用。动量非线性
以通量散度计算后作 Leray 投影。感应项以反对称通量计算，其散度在精确算术下为零。
阶段算子对速度和磁场分别除以 `1 + tau*nu*k2/4` 和 `1 + tau*eta*k2/4`。
两个响应均检查完整投影残差和两场物理散度；共同 SAV 标量以两场 $L^2$ 内积之和
计算校正，两次校正复用同一对响应。阶段压力已消元，MHD 记录单独保存磁场与磁散度。
上述1/4对角系数和两次SAV校正描述两种SDIRK3格式，不是所有六格式共同的阶段系数。
共同Model以空数组表示已消去的压力，空压力范数定义为零；MHD及受迫MHD均以registry
六格式的零解验证公开接口兼容。该零解测试不建立Euler/SDIRK2在非零MHD算例上的精度、
稳定性或物理研究资格，原非零扩散/受迫剪切时间验证仍限SDIRK3。
固定步 Orszag–Tang 入口、物理诊断及验证范围见实验说明（本地材料：`../experiments/periodic_mhd/README.md`）。

## Banerjee–Pandit R1

本地算例 `experiments/mhd_r1` 按 [arXiv:1903.11160v1](https://arxiv.org/abs/1903.11160v1)
式 (5)–(6) 与表 I：双周期 \([0,2\pi)^2\)，\(k_{\rm inj}=2\)，两场均取
四阶系数 \(10^{-8}\) 与常数摩擦 \(0.1\)，不启用逆四阶耗散。速度外力为
\((0,-0.1\sin(2x))\)，磁场外力为 \((0.01\sin(2y),0)\)，使用论文的
\(B=\hat z\times\nabla\psi\) 符号。初值采用固定种子 17 的 \(k=1\) 相位扰动，
两场 RMS 均为 \(10^{-3}\)，不把它当成原文初值。

```sh
run=$(OPENBLAS_NUM_THREADS=1 uv run --locked python -B -m experiments.mhd_r1.run \
    --n 48 --final-time 10 --dt .025 --spectrum-every 20 --seed 17) &&
uv run --locked python -B -m experiments.mhd_r1.analyze "$run"
```

R1 固定步入口只用 `--fft-workers` 控制 pyFFTW 线程数，无需额外安装选项。EIT 短跑的
四线程配置同时设置 `OMP_NUM_THREADS=8`；不要把该节点的测量当作其他主机的最佳线程数。
配置记录线程数，运行来源记录 pyFFTW 和 FFTW 版本。
SDIRK3-mr-ccSAV + I 使用独立的 `experiments.mhd_r1.adaptive_run`，支持自然节点暂停、
校验续算和流式保存，见[自适应短试命令](../experiments/mhd_r1/README.md#本机短试与续算)
（本地材料）。此固定步命令及 `analyze` 仍使用 v1。

运行目录 `runs/mhd_r1/` 保存配置、来源、初末场、逐步收支与抽样谱；同配置、同来源的完整记录
可复用，`--rerun` 强制创建新尝试。报告只读显式完整记录，输出到 `reports/mhd_r1/`。
能量为面积平均的 \(|u|^2/2\) 与 \(|B|^2/2\)，壳 \(j\) 取 \(j-1<|k|\le j\)；
`--start` 跳过此前的谱样本，对实际保留时间区间作梯形时间平均。

默认仅跑小网格启动试算，用固定步普通 SDIRK3，不是论文的二阶 RK。原文
\(1024^2\) 和统计稳态后的约 \(100\tau_{\rm eddy}\) 采样未执行；
当前报告不拟合谱斜率或生成 PDF 统计。见[试算数据](validation.md#banerjeepandit-r1-小网格试算)。

## CUDA Fourier

在 Linux x86-64 / WSL2 上使用 NVIDIA 驱动，通过 `uv sync --locked --extra gpu`
安装可选依赖。`solver_gpu.fourier` 可在没有 CUDA 的环境导入，但构造 CUDA 模型时
没有可用设备会报错，不回退 CPU。`device=0` 指第一张可见卡。

```python
import numpy as np
from solver.adaptivity import IController, ScalarErrorControl, integrate_adaptive
from solver.core import State
from solver.fourier import FourierSpace
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV
from solver_gpu.fourier import CudaFourier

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

CUDA 仅接入共享 `SDIRK3MRSAV`（固定、给定步长及自适应）。场、双右端求解和
SAV 校正在设备，控制器读取规约结果。不更改 CPU 六格式支持、生产记录和续算入口。
NS 计算与原反对称形式等价的
\(\omega(-v,u)+\nabla(|\boldsymbol u|^2/2)+\boldsymbol u\,\nabla\cdot\boldsymbol u/2\)，
保留压力所需的梯度项和非无散输入的修正项；两种方程都执行完整物理散度逆变换。
大网格 MHD 的非线性沿物理 y 行分块，在完整网格上计算乘积；沿 y 轴的 FFT 只处理
严格保留的 x 半谱列。物理散度检查仍覆盖所有点，只有用完即丢的临时半谱可以被
cuFFT 覆盖，接受态与用户导出源不变。
网格点数至少为 \(4096^2\) 时，MHD 的跨阶段载荷只保存严格频带；两个右端的响应
逐个做双场散度逆变换，复用同一变换工作区，仍检查全部物理点。
见 [RTX 3060 Ti 验证](validation.md#cuda-fourier)。
