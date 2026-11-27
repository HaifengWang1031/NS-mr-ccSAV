# CPython 版本与求解性能

## 可迁移性

项目的 [Python 范围](../pyproject.toml#L4)、[本机版本钉选](../.python-version) 和 [锁文件](../uv.lock#L3) 在本次基准执行时都只允许 3.12。上游最新稳定线为 **3.15**（补丁 3.15.2）；3.14 和 3.15 在常规维护期，3.12 和 3.13 已进入仅安全修复期，预期分别到 2028-10 和 2029-10。3.16 是开发线，不是稳定迁移候选。[CPython 分支状态](https://devguide.python.org/versions/#supported-versions) · [3.15 发布排期](https://peps.python.org/pep-0790/#bugfix-releases)

以下是 PyPI 发布文件对普通 GIL CPython、macOS arm64 的覆盖，不包含自由线程、Rosetta 和源码构建。两种新版本即使有 wheel，也不能直接使用基准当时的 3.12 锁文件安装。

| 当前核心依赖 | 3.12、3.13、3.14 | 3.15 |
| --- | --- | --- |
| [NumPy 2.5.3](https://pypi.org/pypi/numpy/2.5.3/json)、[SciPy 1.18.1](https://pypi.org/pypi/scipy/1.18.1/json) | 有 wheel | 有 wheel |
| [Numba 0.67.0](https://pypi.org/pypi/numba/0.67.0/json)、[llvmlite 0.49.0](https://pypi.org/pypi/llvmlite/0.49.0/json) | 有 wheel | 不支持。可另用 Numba 0.68.1 + llvmlite 0.50.0，两者有 wheel，仍支持 NumPy 2.5.3 |
| [pyFFTW 0.15.1](https://pypi.org/pypi/pyfftw/0.15.1/json)、[pymetis 2025.2.2](https://pypi.org/pypi/pymetis/2025.2.2/json)、[h5py 3.16.0](https://pypi.org/pypi/h5py/3.16.0/json) | 有 wheel；pyFFTW 要 macOS 14+ | 无 wheel，且这三项的稳定版仍是表中版本 |

Numba 支持范围以[官方矩阵](https://numba.readthedocs.io/en/stable/user/installing.html#numba-support-info)为准，而不是只看 `Requires-Python`。缺 wheel 不等于源码绝对无法构建；本研究未试构建。PETSc、Gmsh 和 Linux PARDISO/MKL 不在本机求解基准范围内。

## 上游跑分的适用范围

- CPython 3.14 所称 **3–5%** 是 `pyperformance` 在同版中启用尾调用解释器分派相对未启用的几何均值，不是 3.12 → 3.14 的承诺。尾调用分派也不是 JIT。[3.14 发行说明](https://docs.python.org/3.14/whatsnew/3.14.html#whatsnew314-tail-call-interpreter)
- CPython 3.15 所称 macOS arm64 **11–12%** 来自实验 JIT 对优化过的尾调用解释器的通用基准，不是普通无 JIT 环境或数值求解端到端的加速。3.15 提供显式 `lazy import`，但不会自动加速现有普通导入。[3.15 JIT](https://docs.python.org/3.15/whatsnew/3.15.html#whatsnew315-jit) · [延迟导入](https://docs.python.org/3.15/whatsnew/3.15.html#whatsnew315-lazy-imports)
- 本项目的 MAC 张量求解包含 SciPy DCT/DST、Numba stencil 与 Python 层 Krylov 调用；Fourier MHD 使用 FFTW 和 Numba 融合核。[架构](architecture.md#时间推进状态与线性求解) 因此更快的解释器只能直接改善其中受解释器影响的部分；小网格和大网格不应预期有相同收益。

## 本机短基准

Apple M4、原生 arm64，源代码 `34a3b25ada94`。普通 GIL 版 CPython，关闭 CPython JIT，保留 Numba 编译。NumPy 2.5.3、SciPy 1.18.1 均使用 Accelerate wheel；BLAS、Numba、FFT 设为单线程。每版本使用同一份源码及相同依赖发行版本，但 wheel 仍随 Python ABI 分别构建。因此测量的是**切换实际环境的效果**，不是单独剥离解释器开销。

- 所有算例使用 `sdirk3_mrsav`（`gamma=1000`）、固定 `dt=0.001`。无滑移 MAC 使用 `TensorStokes(preconditioner="wall_cross")`，域 `1.3 × 0.8`，`nu=0.1`，以 `tests.references.mac.initial_velocity` 的幅度 `0.2` 模式起步，无外力。周期 Fourier MHD 在 `[0,2π)²` 取 `u=(-sin y, sin x)`、`b=(-sin y, sin 2x)`，`nu=0.02`、`eta=0.03`。
- 小网格每样本 32 步，大网格 4 步。每版本、每算例先完整预热两次；计 `integrate()` 调用墙钟，包括阶段及节点诊断，不计导入、首次 Numba 编译、模型构造、FFT 首次规划或落盘。每组 12 轮，同轮同算例串行交叉执行版本，每种排列用两次。
- 表值是每步毫秒中位数；括号为相对同组 3.12 的**逐轮配对耗时变化中位数**，正值较慢。毫秒中位数之比与配对中位数不必相同。

### A. 使用项目锁定依赖：3.12 / 3.13 / 3.14

`python-build-standalone` 的同批构建（Clang 22.1.3，PGO/LTO，3.14 包含尾调用分派）。3.12 用项目现有解释器，3.13/3.14 用临时环境安装并检查相同版本的求解依赖，包括 Numba 0.67.0、llvmlite 0.49.0、pyFFTW 0.15.1（FFTW 3.3.10）。

| 算例 | 3.12.14 | 3.13.15 | 3.14.7 |
| --- | ---: | ---: | ---: |
| MAC 16² | 1.951 | 2.051 (+5.1%) | 2.010 (+2.8%) |
| MAC 128² | 24.993 | 25.228 (+1.0%) | 25.247 (+0.5%) |
| Fourier MHD 24² | 0.593 | 0.619 (+4.6%) | 0.612 (+3.6%) |
| Fourier MHD 256² | 19.293 | 19.449 (+0.6%) | 19.548 (+0.5%) |

两个小网格上，3.13 和 3.14 各有 11/12 轮慢于 3.12。256² MHD 的 3.14 配对耗时变化四分位区间为 −1.55% 至 +1.68%，不宜把中位数差值当作可复现的回退。没有观察到稳定提速。

### B. 最新补丁的 MAC 子集：3.12 / 3.14 / 3.15

同一批 [python-build-standalone 20261124](https://github.com/astral-sh/python-build-standalone/releases/tag/20261124)（Clang 23.1.3），三版本都切到 Numba 0.68.1 与 llvmlite 0.50.0，NumPy/SciPy 不变。MAC 求解不需要缺 wheel 的 pyFFTW、pymetis、h5py；这不是完整项目安装，也不能跨表比较来归因。

| 算例 | 3.12.16 | 3.14.10 | 3.15.2 |
| --- | ---: | ---: | ---: |
| MAC 16² | 1.967 | 2.050 (+4.4%) | 1.969 (+0.1%) |
| MAC 128² | 25.216 | 25.337 (+0.3%) | 25.055 (−0.9%) |

3.15 的 MAC 128² 配对范围为 −3.43% 到 +1.74%，不能当作稳定提速。两组均按计划步数完成，跨版本终态场及 SAV 标量最大绝对差为 0；所有预热比较的已接受节点全域散度至多 `1.14e-13`，阶段动量残差至多 `1.04e-15`。这些检查是短算例等价性证据，不验证自适应拒步、持久化、FEM、服务器多线程或长时统计。

## 基准后的建议

**不为提速迁移默认 Python。** 继续用 3.12 的安全补丁；若为维护周期考虑升级，3.14 是近期更实际的候选，先在独立 CI 环境核对核心算例、记录读写和实际生产后端，再改项目约束和锁。3.15 等必需依赖的可复现环境就绪后再评估 Fourier MHD；MAC 子集结果没有显示为它提前迁移的性能理由。若目标是缩短生产作业，先在目标机器上定位 FFT、数组遍历与线性求解的实际占比。

项目随后为维护周期迁移到 Python 3.14，而非为性能；[迁移验证](validation.md#python-314-默认环境迁移)与上述跑分是两份不同证据。
