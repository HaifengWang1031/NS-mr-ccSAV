# Channel MAC model

`solver.channel.ChannelModel` solves two-dimensional incompressible velocity-pressure
Navier–Stokes on `(0,Lx) × (0,H)`, periodic in x and stationary homogeneous no-slip
at y=0,H. Both spatial directions use second-order MAC differences. The default
coupled sparse `DirectStokes` and optional FFT backend solve the same MAC equations.
All six shared schemes operate
through the Model seam: `imex_euler/imex_euler_mrsav`, `sdirk2/sdirk2_mrsav`, and
`sdirk3/sdirk3_mrsav`. All support fixed/prescribed steps; the four SDIRK schemes
also support embedded I/PI adaptivity. Euler has no adaptive estimator. See the
[registry](../solver/schemes/registry.py) and [adaptive guide](../solver/adaptivity/README.md).

## Faces and independent degrees of freedom

`u` has shape `(ny,nx+1)` at `(i*hx,(j+.5)*hy)`, with `u[:,-1]=u[:,0]`.
`v` has shape `(ny+1,nx)` at `((i+.5)*hx,j*hy)`, with zero bottom/top rows.
Pressure has shape `(ny,nx)` at cell centres. Packing concatenates `u[:,:nx]`
and `v[1:-1,:]`; there are `nx*(2*ny-1)` real velocity unknowns. The repeated
periodic endpoint is never counted in inner products or diagnostics.

`pack` checks finite real data, periodic endpoint agreement to roundoff, and exact
zero normal wall velocities. `unpack` restores canonical boundary values without
mutating input. `pack_load` samples only independent faces and does not require a
physical force to vanish on the wall. `curl` accepts a periodic vertex streamfunction
with each wall constant in x; distinct bottom/top constants can represent net flux.

Tangential u values are half a cell from the walls; they are not forced to zero.
Odd ghost values give the u negative-Laplacian endpoint diagonal `3/hy²`.
The v block eliminates zero normal wall faces and uses the ordinary tridiagonal
Dirichlet stencil. Periodic x neighbours connect across the seam.

## Coupled solve and mean flow

`D` contains every cell's face-flux difference, `G=-D.T`, and `K` is symmetric
positive definite because of the y walls. The solve is

```text
(mass I + viscosity K) w + G p = rhs,  D w = 0.
```

`viscosity` here is the shifted stage coefficient, e.g. `nu*dt*Dii`, not always
physical nu. `DirectStokes` accepts common sparse operators via a structural protocol;
its original solve algorithm is unchanged. It removes one dependent continuity row
and one pressure gauge, then checks ALL momentum and continuity equations. Factors
use the exact `(mass,viscosity)` key with bounded LRU reuse (default four entries).
SAV right-hand sides share a matrix and use one batched solve.

The only pressure ambiguity is a global constant. No streamwise mean-velocity
constraint is imposed. A steady solve with mass=0 accepts nonzero mean forcing.
Uniform acceleration `f=(F,0)` represents `-d(p/rho)/dx=F`; the computed pressure
is the periodic reduced pressure, excluding the background `-F*x`.

## FFT backend

`ChannelModel(grid,nu,backend='fft')` selects `FFTStokes`; `backend='direct'` or
the default selects the sparse reference backend. A custom `StokesBackend` can
still be injected. The FFT solver uses single-worker pyFFTW orthonormal rFFT in x only, retaining ALL
MAC modes, including the even-grid Nyquist mode. The x divergence symbol is
`d=(exp(i*theta)-1)/hx`, gradient is `-conj(d)`, and negative-Laplacian eigenvalue
is `4*sin(theta/2)^2/hx²`. Using `i*k` or dropping a 2/3 band would change the
discretisation and is deliberately avoided.

Each nonzero mode solves the full one-dimensional velocity-pressure system.
Reordering by y gives bandwidth three; pivoted complex LAPACK band LU supports
multiple right-hand sides and bounded exact-shift caching. The geometry bands
and discrete x symbols are assembled once; a new shift fills the existing band
layout and recomputes its exact factors without rebuilding sparse saddle blocks.
Mode zero has v=0,
a tridiagonal u solve, and pressure reconstructed from the vertical load with
zero y mean. The y mean of nonzero pressure modes remains unrestricted.
Factors/solves have O(nx*ny) work/storage per cached shift, plus x FFT cost
O(nx*ny*log(nx)); physical momentum and complete divergence are checked against
the SAME assembled MAC operators after inverse FFT.

## Nonlinearity and diagnostics

The channel Numba kernel evaluates centred dual-cell fluxes with periodic x indices
and odd tangential y ghosts, retaining the conservative-minus-half-dual-divergence
skew form. Its energy pairing vanishes to roundoff even away from ker(D).
Forces and nonlinear loads remain unprojected so stage pressure information is retained.
There is no spectral filter or dealiasing operation.

Inner products are `hx*hy` times the dot product of independent velocities. Diagnostics
include kinetic/modified energy, full physical divergence, H1 seminorm, force power,
viscous dissipation, bulk velocity, mean flow rate, and streamwise flow-rate spread.
`Q_i=hy*sum_j u[j,i]` is independent of i for a solenoidal impermeable field.
`wall_shear_bottom/top` are kinematic signed y-gradient estimates `nu*(2*u_bottom/hy)`
and `nu*(-2*u_top/hy)` averaged in x. They are not signed outward wall tractions,
and a general second-order wall-shear accuracy claim has not been established.

## References and validation boundaries

The steady continuous Poiseuille profile is `F*y*(H-y)/(2*nu)`. With this half-cell
closure, the exact discrete equilibrium adds `F*hy²/(8*nu)` to its u samples.
Consequently continuum L2 error is second order, while discrete-equilibrium residuals
can be at roundoff. The poiseuille case starts from the discrete equilibrium;
startup starts from rest; perturbed adds a solenoidal vertex-curl perturbation.

Continuous MMS uses analytic derivatives of
`psi=a(t)*(sin(k*x)+.2*sin(2*k*x))*sin²(pi*y/H)` and a nonzero analytic pressure.
It verifies spatial accuracy. The fixed-grid discrete MMS builds loads using
independent NumPy stencils/fluxes, without invoking the solver's operators or kernel,
and verifies temporal order without a spatial error floor. Both initial fields use
the vertex curl. The startup sine-series reference is evaluated at the actual saved
time; initial wall regularity makes it unsuitable as the sole temporal-order test.

Stage pressure is the existing incremental multiplier, not a demonstrated high-order
physical endpoint pressure. Scalar local-defect control is not a global bound on |r|.
Short MMS and perturbed-channel checks do not validate long-time high-Re turbulence.
Moving walls, prescribed flow-rate feedback, stretched grids, MPI backends and
checkpoint continuation are not implemented in the current model.

See experiment entry points（本地材料：`../experiments/channel_ns/README.md`） and
[recorded verification](validation.md).

## Bandaru 通道 MHD

同一压降和壁面磁场也可选 [Fourier–Legendre 通道 MHD](fourier-legendre-mhd.md)。
两种离散分别保存面值和谱系数。`python -m tools.compare_channel_mhd` 将谱场按 MAC 面积分再比较。

[`solver.channel.mhd.ChannelMHD`](../solver/channel/mhd.py) 复用上述速度壁面、算子及 FFT Stokes，
不是通过配置为 `ChannelModel` 加磁场。驱动为定常流向加速度。流向取一个磁场波长；
\(H=2\)、论文坐标 \(z=y-1\)。以壁上 \(a=A\sin(\kappa x)/\kappa\) 的离散调和延拓
作背景，演化顶点上的零壁值扰动 \(\alpha\)。两壁相同积分常数选择零净流向磁通；
法向磁场是壁面小段上的余弦平均，不把切向磁场设为零。
面磁场由 \(B_x=-D_y a,\ B_z=D_x a\) 重建，每格的差分磁散度抵消。
顶点磁平流和面洛伦兹载荷成伴随对；磁能相对动能的权重是 \(\beta\kappa^2/Q\)。
普通 SDIRK3 和三阶 mr-ccSAV 均隐式推进动量黏性及标量磁扩散，显式计算自对流和双向磁耦合。
SAV 用联合动能–磁能配对，成对缩放磁平流和洛伦兹力；恒定压降不被标量因子缩放。
SAV 的两列响应共享一次速度 FFT/带状回代批处理和一次磁扩散变换批处理；
每列分别校验原始方程残差及速度、磁场全格点散度。

本地运行入口 `python -m experiments.bandaru_mhd.run --Q 0.3` 与 `--Q 0.5`；
`python -m experiments.bandaru_mhd.analyze LOW_RUN HIGH_RUN` 只读两条显式完整记录。
带 `--scheme sdirk3_mrsav` 使用两次冻结因子校正（默认 `--gamma 1000`）。
`python -m experiments.bandaru_mhd.compare_schemes PLAIN_LOW PLAIN_HIGH SAV_LOW SAV_HIGH`
读取四条显式运行，比对有效参数、网格、时间节点和求解器来源后报告差异，不重算基线。
动画用运行入口的 `--movie-frames 301` 加密快照，再用
`python -m experiments.bandaru_mhd.animate LOW_RUN HIGH_RUN` 只读渲染 MP4（需要 `ffmpeg`）。
画面使用最近的实际接受态，不在旧快照之间插值。
加 `--with-velocity` 同步展示同一帧的速度场和磁力线，输出独立视频，不覆盖磁力线版。
默认同一静止初值、\(\beta=\kappa=1,\epsilon=0.005\)，壁磁场持续施加，不固定流量。
均匀网格对照不是论文近壁加密网格的逐帧复刻。

### Fig. 13 的 \(Q\) 扫描

本地入口 `python -m experiments.bandaru_mhd.sweep --epsilon 0.005 --direction up --q 0.3 0.4 0.43 0.5`。
对照 \(\epsilon=0.005,0.015,0.0175\)，固定 \(\beta=\kappa=1\)，普通固定步 SDIRK3。
每条分支从静止开始；以后各点用上一个 \(Q\) 的终态作初值，仅重置该点计时。
中心线流向速度与中线磁能按末段时间窗平均；相邻两窗的漂移未通过者只作为有限窗结果。
`python -m experiments.bandaru_mhd.plot_figure13 RUN [RUN ...] --output DIR` 只读显式分支，
绘制 \(U_c\)-\(Q\) 和临界区放大；空心点表示达到积分上限但未满足漂移判据。
`--allow-prefix` 显示失败分支已完成的前缀；可用 `sweep --seed-run RUN` 从该前缀的最后
合格点开始新分支，原记录不改。换步长的后半段在图例单独标记。
有限时窗的正反分支分离不等于已证明双稳态；阈值还受 \(Q\) 采样、网格和步长限制。
