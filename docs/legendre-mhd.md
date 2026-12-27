# 二维全非周期矩形的双强无散 Legendre MHD

[CPU 模型](../solver/spectral/mhd.py)使用矩形 $[0,L_x] \times [0,L_y]$，常数运动黏度 $\nu>0$ 和磁扩散率 $\eta>0$。磁场以 Alfvén 速度为单位，密度归一化。默认四壁静止无滑移；磁场可取任意均匀背景 $B_0$，默认 $B_0=0$ 时 $B\cdot n=0$，非零背景时总法向磁通等于 $n\cdot B_0$。电流 $j=0$ 作为自然条件，切向磁场可以非零。

## 从物理初值开始

在仓库根目录运行。下例从静止流体和非零磁势开始，磁力会驱动流动。

```python
import numpy as np
from solver.integrate import integrate
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV
from solver.spectral.assembly import Space
from solver.spectral.mhd import LegendreMHD

m = LegendreMHD(Space(16, 1.5, 1.), nu=.02, eta=.035, linear_solver="woodbury")
z = np.zeros(3*m.modes)
z[2*m.modes:2*m.modes+4] = [.02, .005, .002, -.001]
initial = m.state(0., z)
run = integrate(m, SDIRK3MRSAV(gamma=1.), initial, [.001, .003]*10)
assert run.status == "complete", run.error
print(run.diagnostics[-1])
u, v, bx, by, omega, j = m.sample(m.vector(run.final))
m.close()
```

已知四个物理分量时，在 `m.x, m.y` 上采样，调用 `m.project(ux, uy, bx, by)` 得到初值向量。体力和感应源通过 `m.force = lambda t: m.load(fx, fy, gx, gy)` 提供。回调返回弱载荷，不能传已乘逆质量阵的系数。向量按 C 顺序拼接三张 $n\times n$ 表 `u,v,a`，最后一张为磁势。系数和本模型的采样均按 `[x,y]` 排列。用 `m.evaluate(state, x, y)` 在一维坐标轴的张量积上重构，注意与 `Space.evaluate` 的输出轴顺序不同。

## 空间与方程

记 $\nabla^\perp a=(a_y,-a_x)$，$\omega=v_x-u_y$，$j=\partial_x B_y-\partial_y B_x=-\Delta a$。速度沿用[夹持流函数旋度空间](solenoidal.md)。磁势用 $\phi_i=P_i-P_{i+2}$ 的张量积，$0\le i<n$，总磁场为
$B=B_0+\nabla^\perp a$，其中 $B_0=(B_{0x},B_{0y})$ 是可选的均匀背景场（默认零）。
构造函数的关键字参数 `background_bx`、`background_by` 给出 $B_0$，状态仍只存扰动 $a$。
两场的无散性都来自多项式混合偏导可交换。速度有 $(n-2)^2$ 个独立系数，磁场有 $n^2$ 个。
磁势在整条边界为零，因此扰动法向磁通为零，总法向磁通等于 $n\cdot B_0$；切向磁场可以非零。
对有限阶近似，壁上 $j$ 不必逐点为零。总场通过 `sample`、`evaluate` 返回；`project` 接收物理总场，
先减去背景再投影扰动。

动量方程左侧非线性为 $(-\omega v+jB_y,\ \omega u-jB_x)$，其中 $(B_x,B_y)$ 是总磁场；
感应方程对 $C=\nabla^\perp c$ 的非线性为 $-(uB_y-vB_x,\operatorname{curl}C)$，也使用总场。
静壁下以解自测，两者在同一 Gauss 网格上功率相消。均匀背景场满足 $\nabla\times B_0=0$、$\nabla\cdot B_0=0$，
只进入这两个乘积项，不改变 $j$ 与磁扩散算子；零速度、零扰动磁势加任意均匀背景仍是精确稳态。恢复的压力是旋转形式的阶段乘子。按对流形式动量方程含 $-(B\cdot\nabla)B+\nabla p$ 的约定，旋转形式对应 $p+(|U|^2-|B|^2)/2$，阶段乘子还受时间离散和规范约束。

### 通量组装与外场边界功

CPU 和 CUDA 在非线性阶段只重构 $U=(u,v)$ 和 $B=(B_x,B_y)$。
利用两个场逐点无散，把上面的旋转力写成 $\nabla\cdot T$，其中

$$
T=U\otimes U-B\otimes B-\tfrac12(|U|^2-|B|^2)I.
$$

对齐次试验函数 $W$，动量载荷为 $-\int_\Omega T:\nabla W$。
各向同性项保证恢复的压力仍对应旋转形式。二维只需两个应力分量
$T_{11}=-T_{22}$ 和 $T_{12}=T_{21}$。感应载荷仍用
$(uB_y-vB_x,\Delta c)$，与动量载荷共用满足 $2q-1\ge 3(n+1)$ 的张量 Gauss 求积。
诊断和场导出仍计算涡量与电流。

对固定提升 $U_L$，顶壁速度为 $(g,0)$，背景磁场为 $(0,b)$。
分部积分还给出磁牵引的边界功

$$
(\nabla\cdot T,U_L)=-\int_\Omega T:\nabla U_L\,dx\,dy
- b\int_{\mathrm{top}} g B_x\,dx .
$$

实现把右端第二项预计算成磁势系数的线性泛函。具体用同一求积规则计算
背景场对应的旋转力与提升的配对，再减去其应力体功。常量背景应力的散度与切向功均为零，
可以在形成乘积时消去。感应方程的电边界条件保持不变。

对磁势，质量与扩散分别为

$$
M_B(a,c)=(\nabla a,\nabla c),\qquad K_B(a,c)=(\Delta a,\Delta c).
$$

[磁场解算](../solver/spectral/magnetic.py)按奇偶分组，一维广义特征变换后使用对角逆和小型边界修正，复用最近一个精确移位并做一次残差校正。磁场不组装稠密的 $n^2\times n^2$ 矩阵。速度默认稀疏直接法，允许选择 `woodbury`。共享时间格式以 $\nu$ 乘整个隐式块，磁场块内部乘 $\eta/\nu$。每列分别检查原动量、感应方程和两场散度。接受节点的 `divergence_inf` 与 `magnetic_divergence_inf` 分别对应速度与磁场，阶段记录取两者最大值。

## 自适应与续算

[注册表](sdirk-defaults.md)中各格式均可给定步序。使用支持 I 或 PI 的嵌入格式时，嵌入估计器的 `error_u` 采用速度与磁场的联合能量范数。SAV 可另设标量控制器。以下代码接在上例 `m.close()` 前。用独立路径存放各接受节点，写入拒绝覆盖。调用者须提供足以复建计算的配置，包括外力标识、代码版本、格式、控制器和绝对终点。

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from run_support.legendre_mhd_checkpoint import save_checkpoint, load_checkpoint
from solver.adaptivity import PIController, ScalarErrorControl, integrate_adaptive

config = dict(scheme="sdirk3_mrsav", gamma=1., force="zero", end_time=.03,
              initial_step=.03, scalar_atol=1.e-4, source="example-v1",
              pi=dict(atol=1.e-8, rtol=1.e-5, max_step=.03))

def advance(state, **kwargs):
    return integrate_adaptive(
        m, SDIRK3MRSAV(config["gamma"]), state, None, config["initial_step"],
        end_time=config["end_time"], controller=PIController(**config["pi"]),
        scalar_control=ScalarErrorControl(config["scalar_atol"], config["gamma"]), **kwargs,
    )

prefix = advance(initial, pause_requested=lambda: True)
assert prefix.status == "paused", prefix.error
with TemporaryDirectory() as directory:
    file = Path(directory)/"node.h5"
    save_checkpoint(file, m, prefix, config)
    state, history = load_checkpoint(file, m, config)
    tail = advance(state, continuation=history)
    assert tail.status == "complete", tail.error
```

[检查点](../run_support/legendre_mhd_checkpoint.py)仅覆盖 CPU 静壁基类、自然接受节点与相同配置。外力函数本身不序列化，恢复时须重建。验证范围见[验收记录](validation.md#legendre-mhd)。

## H100 与 CUDA

[设备模型](../solver/spectral/cuda/mhd.py)需要 Linux 上的 `gpu-fem` 环境，静壁和光滑顶盖都采用三阶 SDIRK3-mr-ccSAV。初始投影由 CPU 完成。下例沿用上面的 `m` 和 `initial`。时变体力回调须返回打包的 FP64 弱载荷。磁场双右端的变换、精化和原方程残差使用 CUDA Graph，换步长时原位更新对角逆、边界 Cholesky 因子与移位系数。两场系数和压力留在设备上。

磁势的质量作用等于同一基下的标量 Dirichlet 刚度作用，设备端复用带状核。
双列响应和组合阶段各用一张独立的检查图，分别核对两场的全部散度系数和求积点值。
同一模型的通量图和这两张检查图共享一块 32 MiB 的 cuBLAS 工作区。
每张图保留独立的临时数组，线性求解器另有工作区。步长和载荷可变。
同一实例顺序切换 CUDA 流时通过完成事件排序，详见[图的生命周期](architecture-cuda.md#图捕获重放和释放)。
若改变扩散系数、固定边界或容差，须重新构造模型。用完调用 `close()`。
计时与误差见[阶段优化验证](validation.md#legendre-stage)。

```python
from solver.spectral.cuda import CudaLegendreMHD

gpu = CudaLegendreMHD(m.space, m.nu, m.eta, linear_solver="woodbury")
try:
    start = gpu.upload_state(initial)
    run = integrate(gpu, SDIRK3MRSAV(gamma=1.), start, [.001, .003]*10)
    assert run.status == "complete", run.error
    final = gpu.download_state(run.final)
finally:
    gpu.close()
```

在已获配 CUDA 设备的节点运行下列命令。去掉 `--cuda` 可单独跑 CPU。基准保存到
`runs/legendre_mhd_benchmark/<run-id>/`，包括环境和来源、原始时间、节点时刻、
末态系数、误差和分解计数。末态向量末尾另附 $r$。默认单线程 CPU。

```bash
python -m pytest -q tests/gpu/test_legendre_mhd.py
python -m tools.benchmark_legendre_mhd --cuda --run-id mhd-h100 --sizes 32 64 128 --steps 8 --repeats 3
```

`setup_seconds` 包含设备初始化及上传，不含公共物理初值生成。`first_seconds` 计一个未预热的格式步。
后续用相同初值重复完整积分，取墙时中位数除以接受步数，包含诊断、PI 拒步和设备同步。
固定 $0.001$ 与交替 $0.0005,0.0015$ 的终点一致。PI 独立选步，按同一终点比较。
`cupy_pool_reserved_bytes` 是默认内存池当时的保留量，不能代表峰值显存。

## 光滑顶盖与固定竖直磁通

`tools.legendre_mhd_lid` 选 `--backend cpu` 时默认 `sdirk3_4t_mrsav`。
`--scheme sdirk3_mrsav` 可复算下面的历史格式，`--scheme sdirk3_7m_mrsav` 可试七阶段三阶。
CUDA 仍只用 `sdirk3_mrsav`。运行清单保存解析后的名称，细化比较要求方法名一致。

[CPU 顶盖模型](../solver/spectral/mhd_lid.py)以 $U=U_L+U_h$ 和 $B=(0,b)+\nabla^\perp a_h$ 计算，
状态只存 $U_h$ 和 $a_h$。给定初值使用物理总量做投影。下面的零系数表示从稳恒速度提升及均匀背景磁场启动。

```python
import numpy as np
from solver.integrate import integrate
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV
from solver.spectral.assembly import Space
from solver.spectral.mhd_lid import LegendreMHDLid

m = LegendreMHDLid(Space(96), nu=1/5000, eta=1/100, vertical_field=.1,
                   linear_solver="woodbury")
initial = m.state(0., np.zeros(3*m.modes))
run = integrate(m, SDIRK3MRSAV(gamma=1.), initial, [.0025]*400)
assert run.status == "complete", run.error
print(run.diagnostics[-1])
m.close()
```

单位方腔默认顶盖速度为 $g(x)=16x^2(1-x)^2$，提升流函数为 $g(x)y^2(y-1)$。
保持 $B\cdot n=(0,b)\cdot n$，以实验室系的零切向电场作为自然条件。采用
[Hu、Ma 和 Xu 的电场形式](https://arxiv.org/pdf/1410.1095#page=10)的法拉第定律与欧姆定律，
在本模型的量纲约定下可写为

$$
E_z=\eta j-(uB_y-vB_x),\qquad
\partial_t B+\nabla^\perp E_z=G.
$$

对磁场试验函数 $C$ 分部积分，边界满足 $E_z=0$ 时得到

$$
(\partial_t B,C)+(\eta j-uB_y+vB_x,\operatorname{curl} C)=(G,C).
$$

顶壁相应有 $\eta j=b g$。这是本实验选择的电边界。它不同于随壁运动的理想导体条件，
也不同于 [Qin、Li 和 Yang 例 5 式 (4.4)](https://arxiv.org/pdf/2312.12218#page=16)的恒速顶盖和零壁电流。
若另加磁源，须保证法向分量与固定磁通及电边界相容。
使用均匀初始磁场时，非零顶盖处的初始 $j=0$ 与上述自然条件不相容，会出现初始层。
[解析稳态测试](../tests/core/test_legendre_mhd_lid.py)另选完全相容的多项式验证电场条件及非零壁电流。

时间推进将固定黏性提升移入已知载荷，SAV 用总场算非线性并补足与 $U_L$ 的功。
常背景磁场旋度为零，不贡献额外的感应功。动能和磁能按总场计算，误差内积只作用于差值。
顶盖的机械输入使静壁下的无外力耗散结论不能直接使用。检查点仍限静壁 CPU 模型。

<a id="h100-lid"></a>
## H100 顶盖实验与分辨率检验

[CUDA 顶盖模型](../solver/spectral/cuda/mhd_lid.py)使用相同的光滑提升、总场与提升功公式。
设模时计算并上传固定提升场和黏性载荷。三阶 SDIRK3-mr-ccSAV 的每个阶段在设备上计算
非线性、提升功、标量校正与原方程残差。时变载荷回调返回外加弱载荷，模型负责扣除提升的黏性项。
若已在 CPU 构造初态，可用 `gpu.upload_state(initial)`，两端须使用相同的区域、基函数、顶盖及外场。

### 最小调用

```python
import numpy as np
from solver.integrate import integrate
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV
from solver.spectral.assembly import Space
from solver.spectral.cuda import CudaLegendreMHDLid

gpu = CudaLegendreMHDLid(Space(128), nu=1/10000, eta=1/100, vertical_field=.1,
                         linear_solver="woodbury")
try:
    initial = gpu.state(0., np.zeros(3*gpu.modes))
    result = integrate(gpu, SDIRK3MRSAV(gamma=1.), initial, [.005]*40)
    assert result.status == "complete", result.error
    host_state = gpu.download_state(result.final)
    print(result.diagnostics[-1])
finally:
    gpu.close()
```

### 复现加密实验

在已分配 H100 的 Linux 节点使用 `gpu-fem` 环境，固定单线程 BLAS。
以下命令给出本次五组正式算例的等价串行用法。每个运行编号只写一次。
首次运行先用 `--phase screen --end .5` 和独立编号筛查，检查解析参照、散度、残差和步长敏感性。

```bash
python -m pytest -q --import-mode=importlib tests/core/test_legendre_mhd_lid.py \
  tests/gpu/test_legendre_mhd.py tests/gpu/test_legendre_mhd_lid.py

for n in 64 96 128 192; do
  python -m tools.legendre_mhd_lid --phase production --backend cuda \
    --run-id "re10k-long-v1-$n" --n "$n" --dt .005 --end 100
done
python -m tools.legendre_mhd_lid --phase production --backend cuda \
  --run-id re10k-long-v1-half --n 128 --dt .0025 --end 50
```

[计算入口](../tools/legendre_mhd_lid.py)固定 $Re=10000$、$Rm=100$、$b=0.1$、$\gamma=1$ 和 $r_0=0$。
`--backend cpu` 使用同一物理配置。各组在 `runs/legendre_mhd_lid/<run-id>/` 下保留以下文件。

| 文件 | 含义 |
|---|---|
| `manifest.json`、`progress.log` | 运行状态、配置、源码与数据校验和、环境、Slurm 作业编号、计时及进度 |
| `history.npz` | 每个接受节点的总场动能、磁能、耗散、两场散度、辅助标量和本步各阶段最大残差。初值阶段列填零 |
| `snapshots.npz` | 物理时间、标量与按 `u,v,a` 拼接的齐次系数。含初态、0.1、0.2、0.5、1、2、其后每 5 个时间单位和终点 |
| `peaks.npz` | 分段末的 Gauss 内点速度模与磁场模最大值，不包括壁面。不能用它推断全时空极值 |
| `latest.npz` | 最近一个完整分段的末态，供检查与核对。当前不提供顶盖重启接口 |

把完整运行目录放在分析机相同相对路径下。以下[只读命令](../tools/report_legendre_mhd_lid.py)
无需 CUDA，按显式编号校验来源、完整性和共同物理配置。输出写入 `reports/legendre_mhd_lid/<report-id>/`。

```bash
python -m tools.report_legendre_mhd_lid --report-id re10k-long-v1 --runs \
  re10k-long-v1-64 re10k-long-v1-96 re10k-long-v1-128 re10k-long-v1-192 re10k-long-v1-half
```

[后处理](../postprocess/legendre_mhd_lid.py)把每个齐次系数表展开成普通 Legendre 多项式，补回顶盖和磁场，
再对总场做解析求导和正交归一化。以 Parseval 求和独立复核动能、磁能和耗散。
空间加密比较相同步长，时间加密比较相同模态数。只使用实际共有的快照，以较细一组的范数归一化。
总磁场差和感应磁场差使用相同分子，后者的归一化分母扣除共同的外场。
谱尾取至少一个方向次数达到 $\lfloor 0.8(n+2)\rfloor$ 的系数，报告其 $L^2$ 范数占比。
磁场和速度的散度约束来自多项式空间。壁面电场是自然条件，另以每边 321 个余弦点检查。

对本例的无体力、无磁源、不可穿透平壁和实验室系 $E_z=0$ 条件，连续总物理能量满足

$$
\frac{d}{dt}\frac{\|U\|^2+\|B\|^2}{2}
+\nu\|\omega\|^2+\eta\|j\|^2
=-\nu\int_0^1 g(x)\omega(x,1)\,dx.
$$

顶壁 $v(x,1)=0$ 给出 $\partial_y u=-\omega$。右端由多项式壁面迹与顶盖剖面的内积计算。
报告用相邻接受节点的二阶差分估计能量导数，内部用中心差分，终点用后差，初值略去。
收支残差同时含时间、空间、自然边界和差分误差。它只检验物理一致性，不能证明离散能量稳定。
实测边界和数据范围见[验证记录](validation.md#h100-lid-validation)。

针对初始层的补充对照只跑到 $T=2$。两种空间分辨率各取三个步长，和正式长跑分开分析。

```bash
for n in 128 192; do
  for dt in 0.005 0.0025 0.00125; do
    python -m tools.legendre_mhd_lid --phase screen --run-id "re10k-transient-v1-$n-$dt" \
      --n "$n" --dt "$dt" --end 2
  done
done
python -m tools.report_legendre_mhd_lid --phase screen --report-id re10k-transient-v1 \
  --no-figures --runs re10k-transient-v1-{128,192}-{0.005,0.0025,0.00125}
```
