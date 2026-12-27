# MAC 离散与 SDIRK2 阶段实现

本页给出无滑移 MAC 的空间算子和原两阶段二阶增量格式推导。[新 CPU 系数](sdirk-defaults.md)采用同一阶段方程。当前求解器共实现八对时间格式与
五类空间模型，完整清单见[项目总览](../README.md#当前算法与支持范围)；
一阶公式见 [IMEX Euler](imex-euler.md)，三阶阶段矩阵见
[SDIRK3](../solver/schemes/sdirk3.py)与 [SDIRK3-mr-ccSAV](../solver/schemes/sdirk3_mrsav.py)，
原四阶实现见 [SDIRK(7,4)](../solver/schemes/sdirk74.py)，各表的嵌入输出及 I/PI 见[自适应说明](../solver/adaptivity/README.md)。

在矩形上用均匀 MAC 网格。u 数组形状 `(ny,nx+1)`，v 为 `(ny+1,nx)`，压力为 `(ny,nx)`；第一个轴是 y。法向边界速度直接为零，切向边界采用关于墙面的奇延拓。自由向量按 u 内面、v 内面顺序拼接，速度内积为 `hx*hy*dot(a,b)`。

## 空间算子与 Stokes 求解

单元散度为面通量差除以网格宽度，记为 D；梯度 G=-Dᵀ；K 为正的离散负向量 Laplacian。切向半网格边界使对应一维 K 边界对角为 3，法向方向对角为 2。K 对称正定。

每个阶段求解

\[
(mI+\kappa K)U+Gq=b,\qquad DU=0.
\]

稀疏直接法删去一个压力自由度及一个线性相关的散度约束。两种后端都将压力归一到零均值，
检查**全部**散度行和完整动量残差；不是压力校正分裂。阶段矩阵中的 q=τπ；输出的 π 是增量压力乘子。

上述消元与稀疏 LU 对应默认 [DirectStokes](../solver/mac/stokes.py)。可选
[TensorStokes](../solver/mac/tensor_stokes.py)用 DST/DCT 求速度移位算子的逆、
预条件 CG 求真实压力 Schur 补，并对原动量与全部散度行重新检查。
它求解同一 MAC 系统，不改变时间格式。大网格可在构造模型时选择：

```python
from solver.mac.grid import MACGrid
from solver.mac.tensor_stokes import TensorStokes
from solver.mac_ns import MACNavierStokes

grid = MACGrid(1024, 1024)
backend = TensorStokes(grid, preconditioner="wall_cross", fft_workers=4)
model = MACNavierStokes(grid, nu=0.1, backend=backend)
```

直接传网格时，速度 Laplacian、散度和梯度在推进与诊断中用 stencil 实现，不组装稀疏
`K`、`D`、`G`。旧的 `TensorStokes(operators)` 入口保留；实验配置是否开放该后端见各实验说明。

张量后端默认是 `preconditioner="poisson"`，以自由滑移模型的谱对角压力 Schur 逆
$m(DD^\mathsf{T})^\dagger+\kappa I$（作用于零均值压力）作为预条件。`"wall_pair"` 加入两对平行壁的
切向无滑移修正，忽略相互垂直的壁之间的耦合；每个壁向模态解一个 $2\times 2$ 系统。
`"wall_cross"` 在此基础上恢复一阶垂直壁耦合：若 $J$ 为完整壁面矩阵，$J_0$ 为只保留
两对平行壁的块对角部分，则将 `"wall_pair"` 中的 $J_0^{-1}$ 替换为

$$
J_0^{-1}-J_0^{-1}(J-J_0)J_0^{-1}.
$$

一阶项的权重固定为 $\beta=1$。归一化交叉项 $X=J_0^{-1/2}(J-J_0)J_0^{-1/2}$
的特征值成正负对；由 $I+X$ 正定可知 $I-X$ 也正定，故该修正可用于 CG。
它不需要额外的全域 FFT，但要缓存一块 $(n_y-1)\times(n_x-1)$ 的双精度顶点谱权重，
并在每次预条件应用中遍历一次；内存紧张时可用 `"wall_pair"`。

两种壁面预条件都把两组壁面提升、谱权重和对角项在一次遍历中写回正 DCT 的输出，
不再为回填构造全域临时数组；预条件公式和变换次数不变。

真实 Schur 算子仍用原来的无滑移速度逆，每个右端独立执行 CG。壁面预条件缓存只保留最近
一组精确的 $(m,\kappa)$，供同移位的阶段复用；移位改变时更新，$\kappa=0$ 时仍用 Poisson 预条件。

另一种后端是壁面约化求解器：用 `from solver.mac.wall_stokes import WallReducedStokes`，
将上例的 `backend` 换成 `WallReducedStokes(grid, fft_workers=4)`。它不是压力 Schur
预条件选项：先将自由滑移 Stokes 在张量谱空间对角化，再对 \(2(n_x+n_y-2)\) 个
切向壁面自由度求解完整低秩修正，保留所有垂直壁耦合。CG 使用两对平行壁的谱块
预条件，迭代内直接收缩顶点谱权重，不进行全域变换。最后从修正后的谱载荷恢复
速度和零均值压力，以原有无滑移 stencil 验证完整动量和散度。
最近一个精确移位的权重与壁面算子跨阶段复用；零黏性不需要壁面迭代。

大网格可显式设置 `WallReducedStokes(grid, parity=True, fft_workers=16)`。
它按两方向的正弦模奇偶性打包四个交叉块，保留完整壁面算子和原 CG 预条件；
每个新移位额外构造约 \(8(n_x-1)(n_y-1)\) 字节的双精度系数。
超算原型作业 `56697` 的变步长回放中，仅奇偶分块使 1024² 和 4096² 整步
中位耗时分别减少 16.1% 和 7.6%；不含 I 控制器拒步，合入版尚未在超算重测。

4096² 等大网格也可显式设置 `parallel_recovery=True`，仅谱恢复使用最多四个
Numba 线程，结束后恢复原线程设置。默认仍为串行；壁面回填和完整检查不变。
超算原型作业 `56764` 中，4096² 谱恢复中位数从 0.458 s 降至 0.127 s，
整步从 14.051 s 降至 13.644 s；包含变移位，不含 I 控制器拒步。

壁面约化 Stokes 的完整残差检查使用最多四个可用 Numba 线程，结束后恢复
原线程设置；仍检查所有右端的动量、全部格心散度和有限性。超算 4096²
原型作业 `57213` 中，整步中位数从 12.416 s 降到 10.899 s（12.2%）；
两组均使用串行谱恢复，该回放不含 I 控制器拒步。

`fft_workers` 接受正整数（默认 1），显式传给该求解器的 `scipy.fft` DCT/DST 调用，
不修改外部 FFT、BLAS 或 Numba 的线程设置。
超算同节点 ABBA 对照 `57221`（4096²、16 FFT 线程、4 Numba 线程）中，
仅替换变换实现，整步中位数即由 FFTW 的 25.487 s 降至 SciPy 的 11.160 s；
该结果不含 I 控制器拒步，不外推到 Fourier 或 Channel。
该路径适用于常系数、均匀矩形、齐次无滑移 MAC；不适用于 Channel 或其他边界模型。
性能与容差边界见[验证记录](validation.md#mac-无矩阵张量后端与平行壁面预条件)。

对流使用双控制体中心通量，减去半个双控制体散度乘以当地输运速度，使 `(N(U),U)_h=0` 在舍入误差内成立。切向虚拟值使用奇延拓；法向墙通量为零。测试用独立 NumPy 通量表达式及随机非散度自由场检查 Numba 核和反对称性。

## 增量格式

设 η=1−1/√2，δ=−1/√2，因此 δ−η=−1。对每一步，第一阶段：

\[
R_u=U^n+\eta\tau f(t_n),\quad R_r=r^n,\quad \widetilde N=\eta N(U^n).
\]

第二阶段：

\[
\begin{aligned}
R_u&=U_1-\nu\tau(1-2\eta)KU_1+\tau[-f(t_n)+(1-\delta)f(t_n+\eta\tau)],\\
R_r&=[1-\gamma\tau(1-2\eta)]r_1,\\
\widetilde N&=-N(U^n)+(1-\delta)N(U_1).
\end{aligned}
\]

每阶段先用同一Stokes矩阵分别求右端Rᵤ与Ñ，得到V、W，记
α=(Ñ,V)ₕ、β=(Ñ,W)ₕ≥0，d=1+γητ。存在lifting时α另加同一已知边界功。

令p为格式阶数，P₀(z)=1、P₁(z)=1+z、P₂(z)=1+z+z²、$P_3(z)=1+z+z^2+z^3$。对预测值z，冻结C=P_{p-1}(z)，
阶段方程和消元结果为

\[
U+\nu\eta\tau KU+\tau G\pi=R_u-\tau C(1-r)\widetilde N,\qquad DU=0,
\]
\[
dr=R_r-\tau C(\widetilde N,U)_h,
\qquad U=V-\tau C(1-r)W,
\]
\[
\Phi(z)=\frac{R_r-\tau C\alpha+\tau^2C^2\beta}{d+\tau^2C^2\beta}.
\]

分母严格为正。首阶段预测值为节点r，后续阶段预测值为前阶段r；
一阶与二阶每阶段固定一次更新r^[1]=Phi(r^[0])，三阶每阶段固定两次更新，
额外计算r^[2]=Phi(r^[1])。四阶每阶段做三次更新。次数不会因残差已经很小而提前终止。
最终令m=1/1/2/3，C=P_{p-1}(r^[m-1])、r=r^[m]，统一使用耦合C(1-r)恢复速度和压力：

\[
U=V-\tau C(1-r)W,\qquad
\pi=\pi_V/\tau-C(1-r)\pi_W.
\]

二阶的d采用上述η；三阶和四阶采用各阶段D[i,i]，Euler采用1+γτ。
每次Phi只做标量计算，多次校正也仅复用原来的V/W，不新增Stokes求解。
各空间模型通过共同动量adapter保留质量、lifting和开放边界SAV功；
对最终冻结系数的完整动量、标量和全部连续性行重新验收。

生产格式不再构造三次/五次多项式、不枚举实根、不做Newton或按容差追加迭代。
有限次校正与原自洽多项式不同，故冻结标量残差也不是该多项式根残差。
当前Stage记录预测值、校正序列和冻结因子；历史根候选只用于旧数据读取。
详见[ADR0002](adr/0002-fixed-sav-corrections.md)及[保存契约](architecture.md#保存布局与分析约定)。

普通 IMEX-SDIRK2 使用同样的增量系数，直接以 Rᵤ−τÑ 求速度。它不推进辅助变量；输出 r=0 用于统一诊断结构。

修正能量是 `||U||²/2+(r−1)²/2`，辅助变量平衡点仍为 r=0。γr(r−1) 并非总为非负，因此不把无外力修正能量的每步单调性当作一般验收准则。实际记录动能、修正能量、H1 半范数、散度和 r；离散阶段能量抵消另有数值测试。

## 制造解

流函数 ψ=A sin²(πx/Lx) sin²(πy/Ly)e^(−t)，速度 `(ψ_y,−ψ_x)`，压力 `A cos(πx/Lx)cos(πy/Ly)e^(−t)`。从连续公式构造外力，初值以顶点流函数的离散旋度构造，保证离散散度为零；它与连续面采样相差 O(h²)。定常 Stokes 取 t=0 并去掉时间及对流项。空间误差对连续面速度及中心压力计算；时间误差用同网格细时间参考解，避免空间误差掩盖时间阶。

公式来源：Obsidian 系列第 03 篇“mr-ccSAV 扩展与 SDIRK2 格式”和第 04 篇“阶段存在性与条件唯一性”。原 `Stokes_BC.py` 仅作为 MAC 布局参考，新实现独立组装相容矩阵。
