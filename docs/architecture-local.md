# 本地研究入口与历史配置

[返回架构导航](architecture.md)

本页保留工作区中研究实验的归属、参数与历史决定。干净检出可能没有这些路径。公共接口与当前能力以[项目规格](spec.md)及[时间推进](architecture-stepping.md)为准。

## 力矩转变：预检、参数搜索与生产

torque_transition（本地材料：`../experiments/torque_transition/README.md`） 的 `preflight.py` 仅拥有
X0–X12 无滑移问题的短时物理配置、观测和进程/线程基准。共享空间模型、SDIRK3-mr-ccSAV、
控制器工厂及旧保存契约不改。旧谱预检128指非线性Gauss点数，对应84个去混叠速度模态。
新显式 `discretization=mac` 路径由 `mac_model.py` 拥有面外力、面积平均观测及顶点涡量。
复用MACNavierStokes与既有tensor/direct后端。256指每方向单元数，保存原MAC自由面布局。
种子携带表示标签并拒绝跨MAC/谱误用，旧无标签种子仅按谱兼容解释，数值旧记录不回填。
专属NPZ/JSON保留测试场、自然节点、最近采样和来源，不伪装成公共生产HDF5。
`analyze_preflight.py`仅读取显式预检目录，独立重构保存系数及核对已记录的校验和，
不导入计算入口或构造动力模型。`analyze_mac.py`另行校验MAC记录、独立全格心通量散度、
面积归一化与2:1面通量限制的短时网格差，不把离散散度零解释为空间/长期统计收敛。
`latest.npz`仅是测试进度态，缺PI历史，不提供严格续算。
`tune.py`拥有显式种子的自适应参数矩阵和单次不超过2时间单位的搜索。参考为独立普通
SDIRK3固定细步/半步，每条参考最多20000步，试算保留速度/标量误差分量与G/全散度检查。
`tuning_report.py`只读计划、成员配置/结果哈希与保存面场，校验同种子/网格/窗口/源码，
参考粗细差和物理门槛通过后才排名。不通过放宽科学门槛选择最快。最终候选配置另存
`configs/recommended_adaptivity.json`，明确短窗资格、生产未批准、生产流式与步数预算未就绪。
共同控制器公式、旧预检默认及既有数值记录不改。仅新增显式选择。
预检入口仍禁止单probe超过100，不把预检通过解释为生产科学资格。

2026-11-11用户明确批准直接正式运行、无需再试算，仅保留后台进程日志。
`production.py`拥有独立production_v1计划、6个单线程子进程生命周期及30分钟进程摘要日志。
固定MAC256、13相位从零到T100000，候选文件的历史未批准标记不回写，实际授权单独写入生产plan。
共享`integrate_adaptive`新增可选retain_history=False、on_attempt/on_advance observer及
AdaptiveContinuation。默认保留原全历史，阶段/误差公式和检查不改。显式流式模式只保留末次记录，
用accepted_steps/attempted_steps计数，continuation保留双分量PI历史、下一建议步长与累计计数。
2026-11-12主分支审查修复将接受态的建议步长/continuation提交移到on_accept之前。
on_accept及on_advance异常返回的状态与上下文属于同一接受节点。on_attempt仍在提交前通知，
其中断的未提交试算不进入上一个接受节点的快照。自然节点恢复不支持strict_snapshots分割边界。生产不采用这种分割。
`production.Recorder`最多持有两个接受态，标量每1/场每10只按前后接受节点选最近者、等距取早，
不插值或截断步长。逐试步attempts.csv、接受阶段摘要stages.csv、scalars.csv和fields.jsonl
独立追加。只读消费者必须以manifest为准，不能扫描所有NPZ假定它们都已提交。
checkpoint原子发布当前面场/SAV、PI上下文、采样下标及已fsync的日志字节偏移。恢复校验plan/源码、
状态SHA256，截断未提交的日志尾部。字段NPZ逐项带SHA256，未提交旧字段可被原子重写。
每物理10或900墙钟秒checkpoint。磁盘低于20GiB在checkpoint后停算，启动要求220GiB空闲。
失败不强制接受、不自动重跑或篡改终点。只对完整到T100000的成员标complete。
首次启动时按用户要求未运行新增回归/重启等价性验证，只作静态类型检查。这项历史缺口
必须保留，不能声称该次生产持久化已通过端到端测试。后续主分支审查修复将纯求解器的
bounded-history/联合PI续算回归移到tests/core/test_adaptive_continuation.py，新增失败回调覆盖。
Recorder/retarget回归仍在本地tests/tasks/test_torque_production.py，两者不相互授予资格。

随后用户将终点缩短为**T10000（包含从零启动段，不额外加过渡时间）**，覆盖原T100000目标。
当前production.py的FINAL_T及标量/场输出上界均为10000。显式retarget入口只接受已停止的较长
父计划，校验父源码完整哈希、除production操作入口外全部数值/依赖源码逐字节一致、父checkpoint
身份/状态哈希、提交日志偏移及场文件哈希。复制前缀到新冻结目录，保存parent-plan.json及其哈希。
允许一次绑定的父plan checkpoint进入新计划，不重写旧场的plan标签。后续checkpoint/新场绑定新plan。
恢复仍保留原双PI/建议h/计数和采样相位，不从零重跑。父计划和原目录保留，不得恢复旧T100000批次。
当前目录`/home/hfwang/torque-production-T10000-20261111T144708Z/`，supervisor PID164396。
旧X0正常停止超时后只结束该进程，从最后持久checkpoint恢复。其未提交尾部按偏移丢弃，其他五个
成员在接受节点保存后停止。信号标记改为无锁幂等StopFlag、supervisor用RLock，避免信号重入锁风险。
此次同样不做额外数值试验。持久化和恢复等价性验证限制不变。

## 通道壁面撕裂

本地墙面撕裂长跑入口 `.scratch/wall-tearing/checkpointed_tearing.py` 使用同一绝对终点、
自然接受节点分块及同一自适应续算上下文。单块保留最近节点采样，先发布 HDF5 再以
校验和侧车提交。未提交文件不用于恢复。恢复要求源、运行配置和节点链一致。
结束后逐帧合并为原 `channel_tearing_flux_v1` 文件。只有合并和结果校验和完成才标记 `complete`。

## Banerjee–Pandit 与周期受迫 MHD

R1 的只读回调显式启用打包入口及接受节点谱复用：同一份旧谱用于试步和误差估计，新谱
用于误差估计与诊断。默认推进仍调用公开 `step` 和 `diagnostics`。R1 拒步不替换缓存，
续算从物理态重建缓存，保留物理场往返和终点对齐后的原诊断路径。

Banerjee–Pandit R1（本地 `experiments/mhd_r1`）由 `run.py` 拥有论文参数、初值、定步长推进与
接受节点谱抽样。`records.py` 验证 R1 表示及抽样与接受节点的对应。`analyze.py` 只读显式
完整记录，按指定起点生成能量与谱报告，不导入 runner。见[运行命令](fourier.md#banerjeepandit-r1)。
独立 `experiments/mhd_r1/adaptive_run.py` 复用同一初值和物理参数，运行 SDIRK3-mr-ccSAV + I。
`adaptive_physics.py` 扩展逐节点诊断，`adaptive_records.py` 拥有追加记录、原子检查点与只读校验。
自适应 CLI 不改变 v1 的表示或入口。
R1 新开自适应 CLI 默认初始步长 $10^{-5}$，固定步长上限可省略。配置用 JSON `null`
表示无固定上限，仅传给 I 控制器时解释为正无穷。R1 从已计算的端点诊断为共享驱动提供
`cfl_control`：CFL 超限在接受前拒绝并缩步，下一步用接受节点特征速率限制 I 建议值。
R1 新开运行使用 $\gamma=1000$ 和共享 `ScalarAmplitudeControl(atol=1e-4)`，按试步终点
的 $|r|$ 拒步。配置保存 `scalar_control.mode=amplitude`，试步保存 `trial_r` 和归一化幅值。
旧标量缺陷模式的语义不变。SAV 耦合偏差仍是独立的终止门槛。续算要求数值配置和冻结源码一致。
`branch` 不等同于 `resume`：从已核验父检查点保留物理态和绝对采样表，新的运行身份绑定
`parent_checkpoint`，控制器重新起步，步数按段计。父检查点必须满足新 $|r|$ 界，不将它重置为零。
新段只记录尚未由父段负责的采样目标。因此检查点可以合法持有零行谱/全场映射，直到第一个目标被新节点夹住。

独立的 `experiments/mhd_k100.py` 定义圆壳 $|k|=100$ 的双场定常外力、可复现无散初场
和正／逆四阶耗散。不改 R1 物理参数。它以显式物理构造器复用 R1 自适应执行与记录格式，
使用独立运行目录及 `problem.case=mhd_k100`。续算要求同一算例、有效配置、源码和环境。
可选 `--small-box` 将边长从 $2\pi$ 改为 $\pi/2$，以盒模 25 注入同一物理波数 100。
外力限制到四分之一盒的整数格，保留全部 $k=100$ 外力方向和相位。初场取与小盒兼容的
物理波数 $80\le|k|\le96$ 模态并重归一化。配置及续算校验绑定实际盒长，谱统计用物理波数。

## 逆级联与图 2 复现

逆级联实验（本地材料：`../experiments/inverse_cascade/README.md`） 的 config/problem 拥有论文单位、
定常双场外源和可复现扰动初值。run 通过接受态 observer 抽样谱，不在分析时重新计算流动。
同目录另有四个只读或执行辅助模块，职责不得混用：

| 模块 | 归属 | 契约 |
| --- | --- | --- |
| `experiments/inverse_cascade/stats.py`（本地） | 相关系数与有限窗筛查 | 只接受均匀采样的标量序列。常量、样本不足返回明确状态，不造有限误差 |
| `experiments/inverse_cascade/segments.py`（本地） | 分段执行与 checkpoint | 每段调用同一 `integrate`。只在段边界原子发布。未达计划终点不标完成 |
| `experiments/inverse_cascade/chain.py`（本地） | chain 的只读组装 | 拒绝缺段、重叠时间、重复采样、校验和变化与未完成段。不构造模型 |
| `experiments/inverse_cascade/inventory.py` / `plan.py`（本地） | 探索性库存与部分候选预算 | inventory 只读扫描。plan 默认 dry run，显式本地 execute 须配置/代码/证据绑定的人工审批。无远程提交 |

分段 chain 是独立记录家族（`runs/inverse_cascade_chains/<id>/`）：
`chain.json` 拥有段索引、累积步数、样本数与分段校验和，`manifest.json` 仍走
公共开始/完成流程。schema 2 的 `results_sha256` 为段及 checkpoint 元数据校验和的有序摘要。
新记录绑定父 checkpoint、配置/来源身份、全局采样相位及完整接受态连续性。failed 不可续算。
所有提交段在重启前逐个校验，`load_chain(assemble=False)` 不累计全历史。空谱采样段合法。
单写者锁、孤儿文件及不一致提交一律 fail closed，需人工检查。不承诺断电事务恢复。
max_wall_seconds 仅在段边界检查。旧 schema 1 可只读，但不能用当前实现续算历史来源。
分析入口用 `--chain` 转成与单次运行相同的数组接口。分析仍组装完整历史，非流式分析。
分析 schema 3 修正 IPS、注入尺度漂移、双非重叠窗筛查、完整块区间中心。不改阶段算法。
执行审批检查具名人工审阅及文件完整性，不证明科学判断。37 条候选矩阵不是完整研究规范。
详见[审计及兼容限制](inverse-cascade-toolchain-audit.md)。

图 2 的 A2 自适应复现入口独立于上述历史工具链（本地
`experiments/inverse_cascade_fig2`）。`config/problem` 持有强迫、初值、单位及
三阶 mr-ccSAV（`gamma=1000`）与 I 控制。`sampling` 只选最近接受节点（等距取早），
窗口边界保留独立积分辅助点。`scheme` 检查 mr-ccSAV 每个试步的阶段耦合偏差，
超限作为阶段失败缩步重试。`run` 在 I 控制同时约束场误差及 SAV 局部缺陷，并在
接受节点提交采样游标、标量和 `AdaptiveContinuation`，不因采样截步。
`records` 按不可变块写诊断，清单原子选择检查点和已提交块。续算核验配置、源码、
环境和块完整性。旧普通 SDIRK3 与历史逆级联记录不能续接到此格式。
`analyze` 只读显式完整运行，按实际节点时刻裁切积分、计算通量和动/磁能谱
及收支，图表与运行目录分开。`python -m experiments.inverse_cascade_fig2.run plan`
只打印配置。计算需显式 `run --mu ...`，续算需显式 `resume --run-id ...`，
分析入口 `python -m experiments.inverse_cascade_fig2.analyze --run-id ...` 不启动计算。

## 本地制造解与低高频诊断

低/高频制造解诊断由 `tools/rerun_low_high_stability_probe.py` 重跑当前格式，
沿用独立 `runs/low_high_stability_probe/<run-id>/` NPZ/JSON 命名空间。
它读取显式旧基准参数、创建新身份并保存当前源码。不将新固定校正冒充旧求根结果。
schema 2 的九列历史以 metadata/history_columns 为准，其中第六列记录实际耦合因子偏离1的最大值。
额外 `stage_records` 保存两次校正、预测值、冻结因子、实际耦合及完整残差，
以 `stage_times=history[1:,0]` 对齐，列名由 metadata/stage_columns 给出。
对应报告内的 `plot.py`、`verify.py` 仅读取显式运行目录，旧schema 1及旧报告保持原记录。
`tools/search_low_high_stability_steps.py`复用该计算入口，仅覆盖有效配置的dt，
在`step_search/<batch-id>/cases/`保存各步长两方法的新运行。搜索索引保留全部状态，
按全过程SAV误差、前期精度及原格式范数爆破条件筛选。并发进程数是执行控制，不改数值公式。
`tools`是可导入的辅助脚本包，命令行入口仍可直接执行。分析脚本仅读显式完成批次及已核验基准。
128²长算将当前数值源码冻结到`search_128/<job-id>/source`，从该副本导入并保存每档记录。
独立报告的state/completion标记计算、核验和绘图阶段。短窗定位与正式T=30表分开，
必要的T=40观察单列，不把线性化Ritz筛查或短窗成功当作完整非线性资格。
