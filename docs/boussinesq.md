# 齐次壁面 MAC 扰动 Boussinesq

[MACBoussinesq](../solver/mac_boussinesq.py) 在二维矩形上推进稳定线性分层背景附近的扰动。四边速度无滑移，温度扰动为零。总温度可由 $\Theta=\theta+\alpha y+T_0$ 重建，其中 $T_0$ 为任取的背景常数。求解器保留正的物理黏度 $\nu$、热扩散 $\gamma$ 和分层强度 $\alpha$。物理方程为

$$
\begin{aligned}
\mathbf u_t+(\mathbf u\cdot\nabla)\mathbf u-\nu\Delta\mathbf u+\nabla p
 &=\theta\mathbf e_y+\mathbf f,\\
\theta_t+\mathbf u\cdot\nabla\theta-\gamma\Delta\theta+\alpha v&=g,\qquad
\nabla\cdot\mathbf u=0 .
\end{aligned}
$$

## Python 入口

~~~python
import numpy as np

from solver.integrate import integrate, step_sizes
from solver.mac.grid import MACGrid
from solver.mac_boussinesq import BoussinesqState, MACBoussinesq
from solver.schemes.registry import make_scheme

grid = MACGrid(nx=64, ny=48, lx=1.2, ly=1.0)
x, y = grid.coordinates('p')
profile = np.sin(np.pi*x/grid.lx)*np.sin(np.pi*y/grid.ly)
u0, v0 = grid.unpack(np.zeros(grid.size))
initial = BoussinesqState(0., u0, v0, temperature=.1*profile)
model = MACBoussinesq(grid, nu=.01, gamma=.02, alpha=2.,
                     heat_source=lambda t: .05*np.cos(t)*profile)
# 这里 gamma 是辅助变量阻尼 σ。热扩散系数在 model 中设定。
scheme = make_scheme('sdirk3_mrsav', gamma=1.)
result = integrate(model, scheme, initial, step_sizes(.1, dt=.005),
                   snapshots=[0., .1])
if result.status != 'complete':
    raise RuntimeError(result.error)
theta = result.final.temperature
energy = result.diagnostics[-1]['total_energy']
~~~

$u$ 形状为 (ny, nx+1)，$v$ 为 (ny+1, nx)，温度扰动与压力都为 (ny, nx)。首个坐标轴是竖直方向。动量外源可通过 force(t) 传入 grid.pack(fu, fv) 的自由面载荷，热源 heat_source(t) 返回格心数组。两个外源都可随时间变化，进入独立的加性载荷。未给定的外源取零。对于非零速度初值，应像原 MAC 模型一样使用离散无散数据，例如在顶点上取满足壁面条件的流函数再求离散旋度。

固定步与显式给定变步长均通过共享 integrate 使用。共享 SDIRK 格式的嵌入状态同时包括速度和温度，默认误差配对会按下述联合权重计入两个场。本模型的数值验收范围见[验证记录](validation.md#齐次壁面-mac-扰动-boussinesq)。

返回结果的末态和内存快照都含温度。原速度专用 HDF5 记录器没有温度字段；需要持久保存时由调用方显式保存 temperature，并与对应时刻和速度场配对。阶段压力是增量乘子。

## 离散算子和阶段求解

速度使用原 MAC 对流与 Stokes 算子，温度对流使用格心守恒通量减去半个输运速度散度的反对称形式。内部竖直面上的浮力为相邻两格温度的算术平均，格心分层反馈用上下两面竖直速度的算术平均。边界法向速度取零。这两个插值在离散面积配对下互为伴随。用

$$
\langle (U,\theta),(V,\phi)\rangle_h
=h_xh_y\big[U^\mathsf{T}V+\alpha^{-1}\theta^\mathsf{T}\phi\big]
$$

计算时，两项耦合的做功相消，两个对流算子也各自零做功。共享格式以同一个 SAV 因子作用于这四项，用同一联合配对更新 $r$。诊断分别提供动能、加权热能、总能、修改能、两种耗散及外源功。

隐式部分是速度 Stokes 和温度 Helmholtz 的块对角系统。格心温度的负拉普拉斯使用奇延拓；每方向的一维边界对角为 $3/h^2$，内部为 $2/h^2$，相邻非对角为 $-1/h^2$。这个矩阵由正交 DST-II 对角化，模态 $k=1,\ldots,N$ 的一维特征值是

$$
\lambda_k=\frac4{h^2}\sin^2\!\frac{k\pi}{2N}.
$$

二维特征值是两方向之和。温度解在同一批变换内处理两个 SAV 右端，缓存最近一次精确移位的逆谱对角。相同步长的四个 SDIRK3 阶段共用该移位。每个批列的残差在原始格心 stencil 上逐格检查。

速度默认使用 [WallReducedStokes](numerics.md#空间算子与-stokes-求解)。它只在壁面自由度上做迭代，并回查原动量方程和全部格心散度。可传入现有的 TensorStokes 或 DirectStokes 对照。例如 backend=DirectStokes(MACOperators(grid))，两者分别从 solver.mac.stokes 和 solver.mac.operators 导入。fft_workers 控制温度 FFT，也控制默认 Stokes 的 FFT。自带后端时，由该后端单独设置其线程参数。
