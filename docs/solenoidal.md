# 矩形区域的逐点无散 Legendre 谱方法

`SolenoidalModel` 在速度基中直接满足无滑移和不可压约束，适用于二维矩形、
齐次无滑移壁或固定光滑多项式顶盖。保留原有 [混合方法](spectral.md) 供对照。
两者的速度系数布局相同，初值投影、压力空间和连续性检查不同。

## 从现有求解器开始

```python
import numpy as np

from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV
from solver.spectral.assembly import Space
from solver.spectral.solenoidal_model import SolenoidalModel

space = Space(16)
model = SolenoidalModel(space, nu=.01)
initial = model.project_velocity(
    lambda x, y: np.pi*np.sin(np.pi*x)**2*np.sin(2*np.pi*y)/8,
    lambda x, y: -np.pi*np.sin(2*np.pi*x)*np.sin(np.pi*y)**2/8,
)
state = model.state(0., initial, r=0.)
scheme = SDIRK3MRSAV()
trial = scheme.step(model, state, .001)
print(model.diagnostics(trial.state))
print(model.max_abs(model.apply_D(model.vector(trial.state))))
model.close()
```

- `project_velocity(u, v)` 对总速度作联合 $L^2$ 投影，先减去已知提升。外力仍然用
  `np.concatenate([model.project(fx), model.project(fy)])`，保留压力梯度信息。
- `state.u` 与 `state.v` 保存齐次部分，各为 $n\times n$，第一维为 $x$ 模态。
  从原混合模型切换时，需重新投影不满足完整散度约束的初值。
- CPU 默认恢复压力。仅求速度时可用 `recover_pressure=False`，阶段压力为空数组，
  动量检查改为所有旋度试验函数上的投影残差。CUDA 始终恢复压力。
- 固定顶盖用 `from solver.spectral.solenoidal_lifting import SolenoidalLid`，
  建模时传入 `lifting=SolenoidalLid(space)`。`model.zero_velocity()` 表示仅有提升的初态。

## 文献与构造

一维夹持基来自 [Shen, SIAM J. Sci. Comput. 1994，引理 3.1 式 (3.4)](https://www.math.purdue.edu/~shen7/pub/LegendreG.pdf#page=7)，
此处改变了归一化。该文讨论四阶椭圆问题。[Guo 与 He 1998](https://doi.org/10.1137/S0036142996297084)
研究二维非定常不可压流的 Legendre 流函数全离散。[Guo 与 Jiao 2016](https://doi.org/10.1007/s10915-015-0054-z)
直接研究无滑移 NS 的无散谱基。

速度向量基与 [Qin、Li 和 Yang 的预印本命题 2.3，式 (2.25)–(2.27)](https://arxiv.org/pdf/2312.12218#page=7)
在矩形上对应同一多项式空间。其[期刊论文](https://doi.org/10.1007/s10444-026-10384-7)
研究 MHD，这里只取 $H_0^1$ 速度空间。该文的时间格式和稳定性结论不能直接移用到本项目。
以下压力规范、边界提升和共享 SAV 适配为本项目的实现选择。

设每向速度模态数为 $n\ge3$，$\xi=2x/\ell_x-1$，$\eta=2y/\ell_y-1$。由 Legendre 恒等式可得

$$
\begin{aligned}
\phi_i &= L_i-L_{i+2},\qquad \phi_i'=-(2i+3)L_{i+1},\\
b_i &= \frac{\phi_i}{2i+3}-\frac{\phi_{i+2}}{2i+7},
\qquad b_i'=-\phi_{i+1},\qquad 0\le i\le n-3 .
\end{aligned}
$$

因此 $b_i$ 和 $b_i'$ 在两端都为零。令 $Z$ 的每列为下列速度在原有两分量基中的系数

$$
\boldsymbol z_{ij}=
  (\partial_y,-\partial_x)\big[b_i(\xi)b_j(\eta)\big].
$$

物理导数含 $2/\ell_x$ 或 $2/\ell_y$。任一列只有四个非零系数，四壁速度为零。
由于混合偏导可交换，$\nabla\cdot\boldsymbol z_{ij}\equiv0$。各阶段及其线性校正均继承该恒等式。
浮点计算仍有舍入误差。`apply_D` 返回 $(n+2)^2$ 个完整散度系数，另记录 Gauss 点物理散度最大值。
原混合空间只检验 $n^2-1$ 个压力矩，无法检测所有高模散度。

## 移位系统与压力

令 $M,K$ 表示两分量质量与刚度矩阵，$A=mM+\sigma K$，$F$ 为弱载荷。
$m,\sigma$ 非负且不同时为零。求解

$$
(Z^\top A Z)a=Z^\top F,\qquad c=Za .
$$

独立未知数有 $(n-2)^2$ 个。原混合空间的弱约束核有 $n^2+1$ 个自由度。
默认 `linear_solver='direct'` 通过一维 $b,b',b''$ 的 Gram 矩阵按需组装稀疏 Kronecker 和，
无须形成稠密零空间基。CPU 的 `cache_size` 限制直接法缓存的精确移位 LU 因子数。
每列分别检查约化动量与全散度，散度阈值按 $1+\|c\|_\infty$ 缩放。

### 无散速度的对流与去混叠

令 $U=(u,v)$ 为总速度，含固定提升。因为 $\nabla\cdot U=0$ 且壁上 $U\cdot n=0$，
对齐次试验函数和提升本身都有

$$
((U\cdot\nabla)U,W)
=-\int_\Omega\left[u^2\partial_x W_1+
uv(\partial_y W_1+\partial_x W_2)+v^2\partial_y W_2\right]\,dx\,dy .
$$

通量算法在求积点只重构两张速度表。将三个通量投影到试验函数导数上，
用包含一维质量逆的投影矩阵得到两个分量的完整系数。直接调用非线性项时，
传入的齐次速度必须属于旋度空间，建议先调用 `project_velocity`。

对固定顶盖，记 $U=w+G$。$G\otimes G$ 在顶壁有非零切向分量，直接对它使用通量公式
会放大高阶质量逆中的舍入误差。因此用原反对称形式预计算 $N(G)$。每次只组装
$w\otimes w+w\otimes G+G\otimes w$，最后加回 $N(G)$。提升功使用同一变动通量，
因为 $b(G,G,G)=0$。

每向 $n$ 个速度模态最高次数是 $n+1$，每向 Gauss 点数 $q$ 满足
$2q-1\ge 3(n+1)$，保证多项式乘积对保留试验空间的精确积分。
混合模型仍保留适用于一般速度的反对称形式。

### 压力恢复

记 $D$ 为从速度系数到全部散度系数的映射，$W$ 为全 Legendre 压力质量对角阵。
压力恢复解的是

$$
D^\top w=Ac-F,\qquad
w_{ij}=W_{ij}p_{ij},\qquad W_{ij}=\frac{\ell_x\ell_y}{(2i+1)(2j+1)} .
$$

这里 $W_{ij}$ 表示对应模态的对角权重。由 $\phi_k'$ 和 $\phi_k$ 的短展开，
每一行只给出相隔两个指标的矩之差。`PressureRecovery` 沿 $y$ 分奇偶累加，
用两列沿 $x$ 确定行常数，最后补两条边。CPU 的双精度扫描先求行常数，再把累加结果
与常数相加，直接写入输出。禁用 JIT 时和 CuPy 共用数组实现。
四个孤立角和四个连通奇偶组各有一个自由常数。
固定索引属于 $\{0,n+1\}^2$ 或 $\{n-1,n\}^2$ 的八个系数为零，包含零均值条件。
这是压力等价类的一个代表元，高阶压力比较应使用同一规范。恢复后逐列复核全部动量行，
组合阶段再次检查包含压力的系数方程。

`stage.pressure` 长度为 $(n+2)^2$，语义为阶段增量乘子。用
`model.pressure_space.evaluate_pressure(stage.pressure.reshape(n+2, n+2), x, y)` 求值。
原混合方法按 $n^2$ 存储压力的读写器不适用于该布局。当前入口为模型和公共推进器，
未新增旧实验配置或断点格式。

<a id="woodbury"></a>
## 频繁换步长时的低秩求解器

在 `SolenoidalModel`、`SolenoidalStokes` 或 `CudaSolenoidalSpectral` 构造时传入
`linear_solver='woodbury'` 即可使用。速度、压力、外力和顶盖接口均保持原样。

```python
model = SolenoidalModel(Space(128), nu=.01, linear_solver='woodbury')
```

令 $G,H,L$ 分别是一维 $b_i,b_i',b_i''$ 的 Gram 矩阵。由于
$b_i''=(2i+5)L_{i+2}$，第二导数恰好张成 $L_2,\ldots,L_{n-1}$。
把 $b_i$ 投影到这个空间，分部积分给出 $(b_i,b_j'')=-H_{ij}$，
因此投影部分的 Gram 矩阵是 $HL^{-1}H$。剩余部分只有四个可能的次数
$0,1,n,n+1$。将对应的正交归一系数按列放入 $R$，有

$$
G=HL^{-1}H+RR^\top .
$$

按奇偶分别对角化 $Hq_i=\lambda_i L q_i$。每个非空组有两列边界系数。
记 $Q$ 的列为该组的特征向量，$B=Q^\top R$ 限于同组，得到

$$
Q^\top LQ=I,\qquad Q^\top HQ=\Lambda,\qquad
Q^\top GQ=\Lambda^2+BB^\top .
$$

设 $a_x=(2/\ell_x)^2$，$a_y=(2/\ell_y)^2$，$J=\ell_x\ell_y/4$。
在每对奇偶组中，用 $Q_x\otimes Q_y$ 做合同变换，并将方程两侧同除以 $J$。
令 $s_{ij}=a_x\lambda_j^y+a_y\lambda_i^x$。按行展平后约化算子为 $D_0+UU^\top$，其中

$$
\begin{aligned}
(D_0)_{ij,ij}
   &=s_{ij}(m\lambda_i^x\lambda_j^y+\sigma s_{ij}),\\
c_i^x&=\sqrt{a_x(m\lambda_i^x+\sigma a_x)},\qquad
c_j^y=\sqrt{a_y(m\lambda_j^y+\sigma a_y)},\\
U&=\left[\operatorname{diag}(c^x)\otimes B_y,\quad
B_x\otimes\operatorname{diag}(c^y)\right].
\end{aligned}
$$

实现按小块直接构造 $I+U^\top D_0^{-1}U$，不显式存储稠密 $U$。
每组大小为 $n_x,n_y$ 时，边界系统阶数为 $2(n_x+n_y)$。例如 $n=128$ 时，
每次新移位分解四个 252 阶系统。把变换后的载荷记为 $f$，计算

$$
\begin{aligned}
v&=D_0^{-1}f,\\
(I+U^\top D_0^{-1}U)w&=U^\top v,\\
y&=D_0^{-1}(f-Uw).
\end{aligned}
$$

变回旋度系数后，用原速度算子得到 $Z^\top(Ac-F)$，
用同一分解再求解一次并减去该误差。最后重新计算速度、恢复压力并检查原方程和散度。
仅保留最近一次精确移位的 Cholesky 因子。单次新移位分解与基变换的计算量均为
$O(n^3)$，存储量为 $O(n^2)$。变步长仍有边界矩阵更新成本。

`performance_metrics()` 中的 `stokes_factorizations` 按新分解的移位计，
`stokes_solves` 按求解批次计，包含线性残差校正。每个完整 SDIRK3 试步含四个阶段，
每阶段两列共用分解。故直接法每次试步计 4，Woodbury 计 8。拒步前做过的工作也计入。
独立调用 CUDA 直接法时每两列为一批。

## 非齐次顶盖

设 $t_y=y/\ell_y$，以流函数 $\psi_L=\ell_y g(\xi)t_y^2(t_y-1)$ 构造同一方向的旋度。
顶边速度为 $(g,0)$，其余边为零。默认 $g=(1-\xi^2)^2$。自定义
`numpy.polynomial.Polynomial` 的次数最多为 $n+1$，须满足 $g(\pm1)=g'(\pm1)=0$。
直接恒速顶盖有角点跳跃，不能用这一光滑提升。求值校验会拒绝已检出的不稳定幂基多项式。
仅首列带入提升刚度，两分量的提升功均进入 SAV 配对。

## CUDA 与验证

在支持 CUDA 的 Linux 环境复用 `uv sync --locked --extra gpu-fem` 的 cuDSS 依赖。
使用已安装环境的 Python，按前面示例生成 `space`、`state` 和 `scheme`。

```python
from solver.spectral.cuda import CudaSolenoidalSpectral

gpu = CudaSolenoidalSpectral(space, nu=.01)
try:
    resident = gpu.upload_state(state)
    result = scheme.step(gpu, resident, .001)
    host = gpu.download_state(result.state)
    p = gpu.download_stage_pressure(result.stages[-1])
finally:
    gpu.close()
```

设备端使用 FP64、双右端和共享三阶 SAV 阶段循环。默认 cuDSS 对同一稀疏图只做一次符号分析。
光滑顶盖及每向少于 640 模态的静壁 NS 使用 CUDA Graph 重放通量投影。
更大的静壁 NS 沿用按 Gauss 点奇偶反射的速度和导数采样，仍对全部积分点求值。
这是按 H100 分项计时选择的实现分界，见[通量对照](validation.md#spectral-flux)。
选择 `linear_solver='woodbury'` 时，CPU 只准备一次一维奇偶基，CUDA 端用 cuSOLVER
批量 Cholesky 和 cuBLAS 三角回代。奇数模态用零行列补齐较短组，虚拟特征值取正。
使用旧的 `gpu-fem` 环境时需同步更新锁文件中新增的 cuSOLVER。
Woodbury 双右端在首次求解时捕获 CUDA Graph，覆盖旋度投影、两次回代、压力恢复、
投影和完整动量残差以及全部散度系数。新步长在图外原位更新对角权重、边界因子和
复核所用的质量与黏性系数。其余列数直接执行相同的运算。
组合阶段另算完整系数残差，每次用本阶段的步长和 SAV 响应系数。物理散度仍在全部
Gauss 点检查。性能及数值对照见[阶段优化验证](validation.md#legendre-stage)。
同一个模型供顺序调用。若切换流，先同步构造和上传操作，并保证输入已就绪。
测试覆盖顺序切换计算流，未验证同一模型被多流并发调用。结束后应调用 `close()`。
见[可复现实验](../tools/README.md#solenoidal-benchmark)和[实测及边界](validation.md#solenoidal-legendre)。
