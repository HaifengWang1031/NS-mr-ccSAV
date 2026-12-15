# 0005 按空间方法组织单卡 CUDA 后端

2026-12-15 采用。更新 [ADR 0003](0003-gpu-resident-mac.md) 中的包位置和来源范围，保留共享时间推进、设备驻留、显式传输和单卡 FP64 约定。

## 归属

同一离散方法的 CPU 和 GPU 代码需要一起审查基函数、场布局、约束和边界条件。把设备实现放在对应空间包的 `cuda/` 下。CPU 算子仍用原来的数组和线性求解器，设备算子保留专门的内核、图捕获和显存管理。

| 层次 | 负责的内容 |
| --- | --- |
| [时间格式](../../solver/schemes/device_stage.py) | 一份阶段协议和试步顺序，接受或拒绝由原积分器决定 |
| [共享 CUDA 代码](../../solver/cuda/) | 驻留状态、标量校正、摘要打包、图执行、BLAS 和跨流事件 |
| [通道](../../solver/fourier_legendre/cuda/)、[周期](../../solver/fourier/cuda/)、[矩形谱](../../solver/spectral/cuda/)、[MAC](../../solver/mac/cuda/)、[FEM](../../solver/fem/cuda/) | 各自的空间算子、工作区、完整残差和模型类 |
| 各包的 `factory.py` | 构造时选择一次设备，返回原生模型。默认 CPU，显式选择 CUDA 失败时抛出异常 |

## 迁移已用的入口

顶层 `solver_gpu` 兼容包已删除。旧脚本需将 `from solver_gpu.<方法> import ...` 改为 `from solver.<方法>.cuda import ...`。五个方法名分别为 `mac`、`fem`、`fourier`、`spectral` 和 `fourier_legendre`，公开类名不变。

例如，可以写 `from solver.mac.cuda import CudaMAC`，或者调用 `solver.mac.create_model(grid, nu, backend="cuda")`。原有 `MACNavierStokes` 的 `backend` 仍代表 Stokes 求解器，在新工厂中用 `stokes_backend` 传入。只读快照程序只需要 `solver.mac.grid`。

不保证以下划线开头的内部模块路径稳定。需要旧内核、未迁移的私有导入或严格同源续算时，保留原检出和依赖环境。新设备模型的上传、下载、关闭和边界限制见[设备约定](../architecture-cuda.md)。同一实例仅支持顺序使用。

## 实验身份与回归

CPU 默认源码清单跳过设备目录。CUDA 基准包含共享和方法专属设备代码。公共工厂、共享 CPU 代码和 `pyproject.toml` 仍计入两类来源。从 mypy 配置移除旧包会改变新运行的源码指纹，旧清单、结果和检查点保持原样。

旧 Legendre 报告按记录中的原目录名校验。要求相同脚本摘要的配对报告继续执行原检查。跨版本性能对照应让同一份计时程序分别调用两份检出，保存每份代码的身份和完整测量条件。

修改时运行[依赖边界](../../tests/checks/test_solver_dependencies.py)、[公开导入](../../tests/checks/test_cuda_imports.py)、[构造器](../../tests/checks/test_model_factories.py)、[来源](../../tests/checks/test_source_layout.py)和实际设备测试。结果与适用范围见[迁移验收](../validation.md#cuda-layout)。
