# CPU 的 SDIRK 系数选择

新任务按阶数选用下表的默认方法。四张默认表都使用严格递增的共同节点，所有隐式阶段有相同的正对角元。原方法名称保留原表。可用 `scheme.name` 保存具体方法名，复算按记录的名称和参数建立方法。

| 阶数 | CPU 默认校正版 | 系数标识 | 隐式阶段数 | 对角元 $\alpha$ | $\lambda_{\min}(S)$ 约值 |
| --- | --- | --- | ---: | ---: | ---: |
| 一 | `imex_euler_mrsav` | `1S1f` | 1 | $1$ | 1 |
| 二 | `sdirk2_3e_mrsav` | `2S3e` | 3 | 0.2182640400294284 | 0.160729393377 |
| 三 | `sdirk3_4t_mrsav` | `old43T` | 4 | $1/4$ | 0.015502805240 |
| 四 | `sdirk74_mom_mrsav` | `old74Smom` | 7 | $1/14$ | 0.014159811989 |

`sdirk3_7m_mrsav` 是七阶段三阶备选，表标识 `3S7m`，对角元为 $0.0914375581711$，最小特征值约为 $0.073380121355$。在下面 $\gamma=1000$ 的涡流算例中，它允许用较少的时间步达到同一场误差门槛。相同总阶段数下，四阶段表在下列工作量上误差更小。七阶段版按三阶做两次标量校正。

普通版只需去掉方法名末尾的 `_mrsav`。二、三、四阶的原校正版依次为 `sdirk2_mrsav`、`sdirk3_mrsav`、`sdirk74_mrsav`。它们分别使用 2、4、7 个隐式阶段。原三阶有 $c_3=c_4=1$。三阶新默认保持原四阶段的 $1/4$ 对角元，改用

$$
c=(0,1/4,11/16,7/8,1)^\top.
$$

四阶新默认保持原节点、显式表、隐式对角元、两套输出权重和 $A(c_1,\ldots,c_s)^\top$。隐式累积表的第 4、5、6 行有 11 个元素改变。做行差分时第 7 行也随之改变。

## 调用与重放

~~~python
from solver.schemes import make_default_scheme, make_scheme, scheme_info, sdirk_table

scheme = make_default_scheme(order=3, gamma=1000.)
config = dict(scheme=scheme.name, gamma=1000.)
restored = make_scheme(config["scheme"], gamma=config["gamma"])
assert restored.name == "sdirk3_4t_mrsav"
legacy = make_scheme("sdirk3_mrsav", gamma=config["gamma"])
seven = make_scheme("sdirk3_7m_mrsav", gamma=config["gamma"])
plain = make_default_scheme(order=3, sav=False)
meta = scheme_info(scheme.name)
t = sdirk_table("old43T")
print(t.c, t.A, t.Ahat, t.D, t.Dhat, t.b, t.bhat, t.S, t.lambda_min)
~~~

这里的 $\gamma=1000$ 用于示范周期 MHD 对照。库函数仍沿用 $\gamma=1$ 的参数默认值。`DEFAULT_SCHEMES` 保留二阶与三阶各一个普通版和一个校正版的研究组合。对应原组合在 `LEGACY_DEFAULT_SCHEMES`，全部方法名在 `SCHEMES`。

- 读取 `scheme_info(name)` 的 `n_stages`、`n_corrections`、`n_roots`、`estimator_order`。使用 `save_result` 时同时传入 `n_stages` 和 `n_roots`。七阶段三阶和七阶段四阶的校正次数分别为 2 和 3。读取历史根槽和实际校正值时分别遵循 `roots/count` 和 `corrections/count`。
- 场控制器的 `estimator_order` 为二、三或四阶方法的主阶。值为 `None` 的 Euler 与原四阶只用固定或给定步长。新四阶 I/PI 已在小算例上验证，长时间生产算例仍需独立做容差加密。标量控制的阶数与场控制独立。
- CUDA 驻留路径仍选原 `sdirk3_mrsav`。新 CPU 表遇到驻留设备协议会明确拒绝。显式固定了旧方法名或旧类的任务继续使用原表。已有检查点仍要求对应的代码版本、环境、方法名和参数。
- `tools.legendre_mhd_lid` 的 `--backend cpu` 使用三阶新默认，`--scheme sdirk3_mrsav` 可回到旧表。指定 `--backend cuda` 时保留原方法。不能混用不同方法的记录估计加密阶数。

## 同一左端怎样复用

第 0 节点是输入。$A$ 列号为 $1,\ldots,s$，$\widehat A$ 列号为 $0,\ldots,s-1$。全局刚性准确使末阶段成为输出，权重为末行。设 $E_{ij}=1$ 当 $j\le i$，其余为零。定义

$$
D=E^{-1}A,\qquad \widehat D=E^{-1}\widehat A,\qquad
S=\tfrac12(D+D^\top).
$$

[精确三角表](../solver/schemes/_sdirk_exact.py)按有理数做行差分，再由[装载器](../solver/schemes/sdirk_coefficients.py)转成只读双精度数组。[阶段循环](../solver/schemes/_sdirk_step.py)在一个时间步里只计算一次移位。以速度子块为例，所有阶段的左端均为 $M+\nu h\alpha K$，磁场对应的扩散率是 $\eta$。不同物理子块各自复用。改变步长或空间算子可能需要重建分解。

普通版每阶段解一列右端，校正版由同一矩阵解两列右端。后面的冻结校正只更新标量。三次固定步长测试中，MAC 直接法只分解一次，闭腔 Legendre 的速度与磁场块各构建一次。步长减半后各新增一次。周期 Fourier 后端检查的是移位缓存的构建次数。

## 误差证据和限制

周期 Orszag–Tang 型对照采用 $256^2$ 网格、严格 $2/3$ 去混叠、$T=4$、$\nu=10^{-3}$、$\eta=2\times10^{-3}$、$\gamma=1000$ 和 $r^0=0$。初场为 $u=(-\sin y,\sin x)$ 与 $B=(-\sin 2y,\sin x)$。参考为同空间离散的细步长 DOP853，两个参考在终时的联合相对差约为 $4.64\times10^{-14}$。

下表按相同总隐式阶段数 $W=sN$ 比较终时速度和磁场联合相对 $L^2$ 误差，均为校正版。$W$ 统计求解工作量，实际耗时还受后端、诊断和向量组合影响。

| 阶数 | $W$ | 原表步数 | 新表步数 | 原表误差 | 新表误差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 二 | 7680 | 3840 | 2560 | $3.3011\times10^{-5}$ | $5.3373\times10^{-7}$ |
| 三 | 4480 | 1120 | 1120 | $1.0504\times10^{-5}$ | $7.6370\times10^{-6}$ |
| 四 | 4480 | 640 | 640 | $1.8897\times10^{-8}$ | $1.8706\times10^{-8}$ |

三阶七阶段备选在 $N=640$、$W=4480$ 时的误差为 $8.0582\times10^{-6}$。四阶变化很小。在 $32^2$ 同类算例上，640 步的新表误差高约 $0.07\%$。经加密看到的优势随问题变化。

$\lambda_{\min}(S)>0$ 给出阶段耗散二次型的下界。它不能保证场误差、梯度误差或线性稳定区间随该下界单调改善。三阶新默认的纯隐式子法是 L 稳定的。七阶段三阶、原四阶和新四阶的纯隐式子法均不具备这一性质。实际选步要检查目标物理量的加密收敛。

### 库默认的 $\gamma=1$ 会改变排名

把上面的 $\gamma=1000$ 改为 1，保持网格、终时和初值不动。下表列同一工作量的校正版终时场误差。

| 阶数 | $W$ | 原表 | 新默认 | 七阶段三阶备选 |
| --- | ---: | ---: | ---: | ---: |
| 二 | 7680 | $3.9370\times10^{-3}$ | $3.3437\times10^{-3}$ | |
| 三 | 4480 | $1.7348\times10^{-3}$ | $7.0576\times10^{-4}$ | $4.4735\times10^{-4}$ |
| 四 | 4480 | $3.1129\times10^{-5}$ | $3.1129\times10^{-5}$ | |

$\gamma=1$ 时新二阶的误差降低约 $15.1\%$，新三阶四阶段降低约 $59.3\%$。七阶段三阶比新四阶段还低约 $36.6\%$。四阶两表在此精度下几乎相同。再将各阶统一到 $W=6048$，一至四阶默认方法的误差依次约为 $0.332$、$5.45\times10^{-3}$、$2.76\times10^{-4}$、$8.91\times10^{-6}$。一阶在该次计算中物理总能量没有回升，场误差仍很大。

若目标是这个周期问题上 $\gamma=1$ 时的三阶小误差，可显式选七阶段。闭腔制造解则给出相反排序。在八模态、$\gamma=1$、$W=448$ 时，新四阶段误差为 $8.63\times10^{-11}$，七阶段为 $4.92\times10^{-10}$。通用默认保留四阶段。记录算例时应同时写明方法名与 $\gamma$。

[专项测试](../tests/core/test_sdirk_selected.py)精确核对主表的全套双色有根树条件、低阶组合及平移矩阵的有理数消元主元。精确阶条件针对底层加性 RK 对，含校正格式的阶数另由带精确解的数值试验检查。详见[验证记录](validation.md#sdirk-cpu-defaults)。
