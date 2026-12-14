# Fourier–Legendre 双强无散通道 MHD

适用于二维平直通道，一个流向磁场周期，两侧静止无滑移壁施加相同的余弦法向磁场。
压降驱动平均流，流量由方程算出。圆管、三维流动、绝缘外域匹配和任意时变壁磁场超出本模型范围。
[算例参数与边界](https://arxiv.org/pdf/1505.02313#page=3)取自 Bandaru 等人的 MHD 问题。
下文的旋度基、对角缩放和三阶 SAV 是本仓库的离散选择。
[数值验收](validation.md#fourier-legendre-mhd)列出精度、耗时和未通过的检查。

## 快速开始

```python
import numpy as np
from solver.fourier_legendre import ChannelSpace, FourierLegendreMHD
from solver.integrate import integrate
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV

space = ChannelSpace(kmax=12, n=24, kappa=1.)
model = FourierLegendreMHD(space, beta=1., epsilon=.005, Q=.5)
scheme = SDIRK3MRSAV(gamma=1000.)
run = integrate(model, scheme, model.initial(), [.005]*200)
if run.status != 'complete':
    raise RuntimeError(run.error)
print(run.diagnostics[-1])
x = np.linspace(0., space.length, 128, endpoint=False)
z = np.linspace(-1., 1., 65)
u, w, bx, bz, omega, j = model.evaluate(run.final, x, z)
```

`initial()` 给出静止速度和完整调和背景。`project(u,w,bx,bz)` 接收在 `model.x, model.z`
求积网上的物理总场，返回展开向量。`state(t, vector, r)` 包装节点，`sample(vector)` 返回求积网总场。
`evaluate` 的输入是两条一维坐标轴，输出顺序为 `[x,z]`。CPU 可令
`model.force = lambda t: model.load(fx, fz, g)` 指定两分量动量源和标量磁势源。
替换回调会同时替换默认压降，若仍需要压降应在 `fx` 中计入。
此时诊断移除默认驱动功。周期压力已消去，空压力数组不能用作物理压力场。

## 1　壁条件、流函数和磁势

设 $L=2\pi/\kappa$，$x$ 以 $L$ 为周期，$z\in[-1,1]$。
用 $\mathbf U=(u,w)$、$\mathbf B=(B_x,B_z)$ 表示两场。取
$c=1/(\beta\kappa)$、$m=\kappa/Q$、$\nu=\epsilon$、$\eta=1/\beta$，各参数为正。
默认体力为 $\mathbf f=(1,0)$，磁势源 $g=0$。本模型采用的符号为

$$
\begin{aligned}
\partial_t\mathbf U+c(\mathbf U\cdot\nabla)\mathbf U+\nabla p
  -\nu\Delta\mathbf U-mj\nabla a &= \mathbf f,\\
\partial_t a+c\mathbf U\cdot\nabla a-\eta\Delta a &= g,\\
\mathbf B&=(-a_z,a_x),\qquad j=-\Delta a .
\end{aligned}
$$

零模以外取 $\mathbf U=(\psi_z,-\psi_x)$。以 $P_i$ 表示 Legendre 多项式，取

$$
\phi_i=P_i-P_{i+2},\qquad
b_i=\frac{\phi_i}{2i+3}-\frac{\phi_{i+2}}{2i+7},\qquad 0\le i<n.
$$

$b_i(\pm1)=b_i'(\pm1)=0$。非零模流函数展开在 $b_i$ 上，速度两分量在壁上都为零。
**流向零模**单独取 $(\bar u(z),0)$，用 $\phi_i$ 表示 $\bar u$。
如果对零模也取两壁同值的流函数，流量会被强制为零，无法描述压降驱动。

取 $a=a_L+\alpha$，包括零模在内的全部磁势扰动展开在 $\phi_i$ 上。调和背景为

$$
a_L=\frac{A}{\kappa}\sin(\kappa x)\frac{\cosh(\kappa z)}{\cosh\kappa}.
$$

于是两壁 $B_z=A\cos(\kappa x)$，切向磁场由解给出。两壁磁势取同一积分常数，
故 $\int_{-1}^1 B_x\,dz=0$。$j=-\Delta\alpha$，离散基直接约束 $\alpha$ 壁值，
未另行强制电流多项式在壁上逐点为零。两场散度均由混合偏导交换恒等消去，
零模的法向分量为零。独立检查保留模态的完整散度系数及求积点值，舍入误差仍可测。

## 2　按流向波数预分解

每个场每个波数形成场的质量矩阵 $M=R^\top R$，用加权旋度矩阵 $C$ 表示扩散型
$C^\top C$。对 $CR^{-1}$ 做奇异值分解，以减轻高阶小特征值精度损失。

$$
CR^{-1}=P\Sigma V^\top,\qquad S=R^{-1}V,\qquad
S^\top M S=I,\qquad S^\top C^\top C S=\Sigma^2 .
$$

正余弦共享分解。磁基再除以 $\sqrt W$，$W=m/c=\beta\kappa^2/Q$。
在这个坐标中，内积为普通点积。三阶 SDIRK 每个阶段分别把两场右端除以

$$
1+\frac{\Delta t}{4}\nu\lambda_{u,i},\qquad
1+\frac{\Delta t}{4}\eta\lambda_{b,i}.
$$

改变步长只更新分母。两列独立检查移位方程、模态和物理散度，阶段检查针对消压后的方程。
实现见[空间](../solver/fourier_legendre/space.py)和[模态](../solver/fourier_legendre/modes.py)。

## 3　非线性与能量

实系数按 `(2,2*K+1,n)` 展平，场序为速度、磁扰动，流向行为均值、余弦、正弦。
$K$ 是最高 Fourier 索引，$n$ 是每行壁向自由度数。当前用稠密矩阵实现 Fourier 合成与投影。
流向 $3K+1$ 个不重复的等距点避免保留模态的二次混叠，壁向 Gauss 积分覆盖三重多项式。
双曲函数提升用额外求积点近似，其积分精度仍依赖 $\kappa$ 及阶数。

记 $\omega=w_x-u_z$。速度非线性载荷取 $c\omega(-w,u)-mj\nabla a$，梯度项并入压力。
磁势方程用 $W(-\Delta\delta\alpha)$ 测试。两者在[同一求积网](../solver/fourier_legendre/fields.py)上配对，
交换功为 $(-m+Wc)(j,\mathbf U\cdot\nabla a)=0$。调和背景与扰动的磁能交叉项为零，
故总物理能量与两场展开向量 $y$ 满足

$$
E=\tfrac12\big(\|\mathbf U\|^2+W\|\mathbf B\|^2\big)
=\tfrac12 y^\top y + \frac{WLA^2\tanh\kappa}{2\kappa}.
$$

黏性与焦耳耗散为 $\nu\|\omega\|^2+W\eta\|j\|^2$。该空间恒等式不保证任意时间步下的全离散物理能量单调。

## 4–6　推进与独立对照

CPU 支持普通 `SDIRK3()` 和共享 `SDIRK3MRSAV(gamma=...)`。SAV 共同缩放动量非线性与感应项，
保留压降原幅值，每阶段两次冻结因子校正。运行下列检查可复核解析壁值、Poiseuille 平均流、
梯度力、两列移位、能量交换、含非零压力和外力的制造解及两个方向的独立投影误差。

```sh
python -m pytest -q tests/core/test_fourier_legendre*.py
python -m tools.compare_channel_mhd
```

MAC 对照采用相同初态、压降、步长和普通 SDIRK3。在 $T=1$ 用 18 点 Gauss 求积把谱总场
取平均到原生 MAC 面，壁面权重减半，周期端点不重复。运行独立写入 `runs/fourier_legendre/mac-v1/`。
细谱解是比较基准，解析误差另由制造解测量。

## 7–8　CUDA 与联合 PI

安装仓库的 `gpu-fem` 可选环境。`CudaFourierLegendreMHD(model, graph=True)` 从同一个 CPU
模型建立设备表，仅接收默认定常驱动和三阶 SAV。`upload_state` 和 `download_state` 显式传输节点，
结束调用 `close()`。图重放覆盖非线性和散度检查，移位及标量校正仍随当前试步计算。
单列和双列检查在建模时捕获，更多列直接计算。顺序切换 CUDA 流时，两条路径共用
[工作区完成事件](architecture-cuda.md#图捕获重放和释放)。外部输入的就绪顺序由调用者保证。
下面各命令从仓库根目录执行，使用不同的新运行编号。CPU 单线程基准需限制 BLAS 线程。

```sh
python -m pytest -q -ra tests/gpu/test_fourier_legendre.py
python -m tools.fourier_legendre --run-id fixed --backends cpu eager graph --steps 24 --repeat 3
python -m tools.fourier_legendre --run-id pi --case adaptive --sizes 12x20 32x48 --backends cpu graph --steps 100 --repeat 2
python -m tools.fourier_legendre --run-id replay --case replay --backends cpu graph --q .5 --sizes 12x24 --dt .005 --steps 12020 --repeat 1 --window-steps 200
```

固定步基准区分建模、首步和预热后重复积分。PI 用联合能量范数估计两场误差，另控标量，
保存接受节点和所有尝试，同终点对照固定、交替和 CPU 八倍细步。`replay` 每窗把 CPU 起点及
标量传到设备，逐窗比较末态，检验局部一致性。连续长跑用 `--case benchmark` 和相同物理参数，
删除 `--window-steps` 后换新 ID。两种检查分别记录，均保留绝对差 $10^{-9}$ 的判据。

<a id="bandaru"></a>
## 9　磁通排斥与正反扫

固定 $\beta=\kappa=A=1$、$\epsilon=0.005$ 和单位压降。下列 CPU 启动和扫描使用普通 SDIRK3。
先用 `--phase screen` 做短测。正式启动实验记录每个接受节点及指定时刻的总场，报告核对
四条完整记录的共同时间节点。每次计算会打印运行 ID，按本机实际 ID 替换下面的占位符。

```sh
for q in .3 .5; do
  python -m tools.channel_flux --Q "$q" --kmax 12 --n 24 --dt .005 --phase production
  python -m tools.channel_flux --Q "$q" --kmax 18 --n 32 --dt .0025 --phase production
done
python -m tools.report_channel_flux --runs LOW1 LOW2 HIGH1 HIGH2 --report-id startup
python -m tools.channel_branch --phase production --run-id up --points .30 .40 .425 .43 .435 .445 .50
python -m tools.channel_branch --phase production --run-id down --points .50 .445 .435 .43 .425 .40 .30
python -m tools.report_channel_branch --up up --down down --report-id coarse
python -m tools.channel_branch --phase production --run-id up-fine --kmax 18 --n 32 --dt .0025 --points .30 .40 .425 .43
python -m tools.channel_branch --phase production --run-id down-fine --kmax 18 --n 32 --dt .0025 --points .50 .445 .435 .43
python -m tools.report_channel_branch --up up-fine --down down-fine --report-id fine
```

每个方向从静止流体和调和磁场开始。下一点用 `model.transfer(previous)` 保留物理场并将时间归零，
磁扰动系数乘 $\sqrt{Q_{\rm old}/Q_{\rm new}}$。这要求几何、分辨率和壁面提升一致。
起点使用上一参数点的末态，即使上一点未满足窗口判据，也保留这一事实。
原始计算在 `runs/fourier_legendre/`，报告只读指定 ID，另存 `reports/fourier_legendre/`。
报告的 $U_c=\langle u(x,0)\rangle_x$ 和 $E_c=\langle|\mathbf B(x,0)|^2\rangle_x$
是中心线均值，后者未乘 $W/2$。对照[预印本图 11(b)](https://arxiv.org/pdf/1505.02313#page=14)
时应分别比较路径、时间窗和分辨率，不能用单次启动末态估计临界点。
