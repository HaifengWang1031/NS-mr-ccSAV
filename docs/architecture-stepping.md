# 时间推进、试步状态与 SAV 校正

[返回架构导航](architecture.md)

## 时间推进、状态与线性求解

[新任务默认值](sdirk-defaults.md)从 `default_scheme_name(order, sav=True)` 获得。新 CPU 计算可直接调用
`make_default_scheme`。一阶沿用 `imex_euler`，二、三、四阶分别用 `sdirk2_3e`、`sdirk3_4t`、
`sdirk74_mom`，三阶另可选 `sdirk3_7m`。校正版均加 `_mrsav`。
原 `sdirk2`、`sdirk3`、`sdirk74` 及其校正版继续按原系数推进，保留同一配置的可复算性。
CUDA 驻留路径只用原 `sdirk3_mrsav`，新表不进入该设备协议。
[CPU 阶段循环](../solver/schemes/_sdirk_step.py)把对角移位提到循环外。逐阶段取显式载荷，
可写的数组外力在后续回调前保留副本。嵌入低阶场按节点累加，无需额外求解。
矩形 MAC、通道 MAC、Legendre、双周期 Fourier、Fourier–Legendre 和 FEM 各自支持的组合
见[项目总览](../README.md#当前算法与支持范围)。
八对格式均支持固定或给定步长。二、三阶及新四阶共六对有嵌入估计。Euler 和原四阶没有该估计。
`DEFAULT_SCHEMES` 保留二、三阶两对研究默认值，原选择在 `LEGACY_DEFAULT_SCHEMES`。共同推进能力与实验入口允许的
配置分别描述：例如通用 MAC 固定步 runner 使用 direct。楔腔入口可选六格式固定步，
默认 SDIRK2-mr-ccSAV，未开放自适应或给定步长序列。
FEM 的 Brinkman/Hele–Shaw 是物理模型扩展，Darcy 是独立标量参照。Riesz/弱载荷是动量
表示选择，均不另计为空间离散或时间格式。可选后端的实测资格见各后端文档。

[IMEX–SDIRK(7,4) 系数](../solver/schemes/sdirk74_coefficients.py) 取自
`IMEX-RK-mr-ccSAV.pdf` 附录 A.2。节点 `C` 含输入点，隐式表 `A` 从第 1 列开始，
显式表 `AHAT` 从第 0 列开始。逐行做有理数差分后得到增量表 `D` 和 `DHAT`，
最后转换为双精度。[系数测试](../tests/core/test_sdirk74_coefficients.py) 核对共同节点、
四阶显隐耦合条件和强制性下界。[七阶段推进器](../solver/schemes/sdirk74.py) 的普通版在每个阶段直接求解，
校正版以先前阶段标量为初值，采用 $P_3(z)=1+z+z^2+z^3$ 做三次冻结校正。
场恢复与标量残差均使用第二次迭代处的因子和第三次迭代得到的标量。

## 如何跟读一个时间步

从 [固定步推进](../solver/integrate.py) 或 [自适应推进](../solver/adaptivity/controller.py) 的
`scheme.step` 进入具体格式。先看 [普通 SDIRK3](../solver/schemes/sdirk3.py) 中的增量系数与已知项，
再看 [三阶 SAV](../solver/schemes/sdirk3_mrsav.py) 中的标量预测与双右端。
核对单阶段恢复公式时进入 [公共 SAV 阶段](../solver/schemes/_sav_stage.py)。
查空间表示时沿 [Momentum](../solver/momentum.py) 到对应模型的 `solve_columns`。

- [core.py](../solver/core.py) 定义 `State`、`Trial`、`Stage` 与格式协议。
  格式只读上个接受态并返回试算结果。固定步与自适应共同使用 `Result.final` 保存当前接受态，
  `_record_accepted` 更新阶段与诊断记录。`History` 保留供旧调用方导入。
- [registry.py](../solver/schemes/registry.py) 是格式名称、工厂、阶数、估计器阶数、阶段数
  和根容量的归属。增加格式时修改注册信息，调用方从中取得存储容量，不按名称猜阶数。
- [固定步日程](../solver/schedule.py) 累计给定步长并选择最近快照节点。
  [自适应日程](../solver/adaptivity/_schedule.py) 处理终点与严格输出分步。拒步取消当前分步，
  只有接受节点进入快照候选。

## 试步、拒步与提交

对外入口仍是 [integrate_adaptive](../solver/adaptivity/controller.py)。调用者用原来的关键字参数传入选项。
一次调用内，`TrialPolicy` 汇集速度和标量控制、误差范数、CFL、最小步策略与向量复用选项。
[`control.py`](../solver/adaptivity/control.py) 定义 I/PI 因子、两种标量控制和 `AdaptiveContinuation`。
旧的 `solver.adaptivity.controller` 导入仍可使用。

场控制器的 `estimator_order` 来自时间格式的嵌入估计阶。
`ScalarErrorControl` 与 `ScalarAmplitudeControl` 各自显式拥有步长律采用的
`estimator_order`，默认值均为 2，保留旧调用及旧轨迹的因子数值。
`TrialEvaluator` 只为标量控制复制控制器的安全系数、倍率范围和 I/PI 类型，
并从标量控制对象读取阶数，不再把阶数暗中固定为 2。局部缺陷的渐近阶仍为 2；
幅值控制的阶数是所选控制律的幂次，不表示局部误差阶。拒绝试步时各分量只用当前
误差的 I 因子，整体倍率上限 0.8 集中在同一处计算。接受历史 `previous_r` 仍表示
上一接受节点的归一化标量 `error_r`，幅值控制下即 `|r|/atol`。

| 时点 | 负责代码 | 此时可见的状态 |
| --- | --- | --- |
| 选择步长 | [OutputSchedule.select](../solver/adaptivity/_schedule.py) | 处理终点、严格快照和最小步长 |
| 评估试步 | [TrialEvaluator.evaluate](../solver/adaptivity/_trial.py) | `Attempt` 暂存候选场、误差、诊断、拒步原因和建议因子 |
| 记录试步 | `_record_attempt`、`on_attempt` | 已记录试步，尚未提交。此回调失败时，续算仍从前一接受点开始 |
| 拒绝 | `schedule.reject`、`evaluator.retry` | 取消输出分步，按当前 I 估计缩步。保持接受态、缓存与 PI 历史 |
| 接受 | `evaluator.accept`、`_commit` | 同步发布场、标量、下一步长、两分量误差历史及累计计数 |
| 通知 | `_Observers.after_commit` | 先后执行 `on_accept`、`progress`、`on_advance`，最后检查暂停请求 |

接受后的回调失败会保留已提交结果和匹配的续算信息。自然节点暂停不能与严格输出分步合用。
验证见[回调顺序和连续续算](../tests/core/test_adaptive_continuation.py)、
[固定步与自适应回调失败](../tests/core/test_accepted_observers.py)及[步长下限](../tests/core/test_min_step_policy.py)。

共同推进器保留当前状态、每步标量诊断、最后接受步的阶段压力及指定快照，不默认保存
每一步全场。诊断、阶段和根历史随步数增长。快照保存请求与实际时刻。最近节点同距时
取较早节点。失败试算不成为接受结果。已接受状态及允许保存的前缀保留。自适应终点可
用短于最小步长的对齐步，但仍执行原有误差和阶段检查。显式 `min_step_policy=force`
另有允许有限超容差下限步的规则，见[规格](spec.md)，不据此声明原容差已满足。

## 共享固定次数标量校正与记录

各 SAV 格式负责构造自己的阶段右端和预测值。[StageEquation](../solver/schemes/_sav_stage.py)
保存已知系数，并定义速度、压力和标量残差的恢复公式。CPU 四种校正格式共用 `solve_sav_stage`，
其中两列响应共享同一移位矩阵。动量表示负责质量与边界提升配对，三阶可选融合计算保持原有顺序。

[标量校正](../solver/schemes/scalar_correction.py) 定义公共标量商和各阶每阶段固定的 1、1、2、3 次校正。
速度、压力和残差使用倒数第二次迭代处的冻结因子与最终标量值。
试步中响应内积溢出会触发数值拒步，非法格式参数仍作为输入错误报告。
registry的n_corrections对普通格式为0、SAV为1/1/2/3。n_roots保留历史存储预留容量。

run_support/records.py的save_scalar_corrections共用写入附加标量诊断。公共save_result
与楔腔独立循环都调用它。Molenaar流式布局另有同接受步对齐的scalar_corrections数据集，
列为count/predictor/r1/r2/frozen_factor，保留原stage_records历史根槽。

Stage的corrections、correction_predictor、frozen_factor是当前标量诊断，
stage_diagnostics由固定与自适应推进器共用。当前candidates/root_residuals为空，
不再把校正值当成原自洽多项式的实根。普通格式的校正序列也为空。

公共HDF5保留schema_version=1并增添scalar_solver、stages/r和
corrections/count/values/predictor/frozen_factor。
scalar_solver为fixed_count_frozen_factor时，count必须按阶数为1/1/2/3，
values末值等于阶段r，冻结因子对应倒数第二次迭代值。unused位置填NaN。
普通格式scalar_solver为none、count为0。FEM及复用其校验的圆柱/Hele–Shaw读取器
验证次数、有限性、填充、末值及冻结因子一致性。

roots/*的历史预留形状不变。当前根计数为0，候选和根残差均为NaN。
roots/selected是stages/r的兼容别名，不能解释为原多项式的实根。
没有scalar_solver属性的旧记录继续执行历史实根候选校验。不回填校正字段或重写来源。
来源哈希区分新旧算法，旧冻结worker保留其原实现和导入路径。

## 控制器配置只在共同入口实现

experiments/controllers.py（本地材料：`../experiments/controllers.py`） 拥有：

- `make_controller`：I/PI 构建、嵌入估计器阶数匹配、`max_step=null` 到内部无穷的转换。
  `max_steps`、`max_rejections` 必须是整数，布尔值和浮点数不作为整数接受。
- `controller_settings`：将实际控制器转成可保存的配置，无穷最大步长写为 JSON `null`。

每个实验仍拥有默认容差、初始步长、快照规则及是否允许联合标量控制。新增当前源码调用方
直接导入共同模块，不依赖周期实验的 `run.py`。控制器的数值更新公式仍在 `solver/adaptivity`。
