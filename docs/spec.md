# Confirmed implementation specification

## Current capability summary

All four SAV schemes use the common fixed-count frozen-factor scalar map,
with 1/1/2/3 corrections per stage for orders 1/2/3/4. The predictor is the previous stage r (the old node r for the
first stage). Use the penultimate iterate for P and the last iterate for r in
velocity, pressure, lifting work and frozen-equation residuals. No polynomial
root selection or Newton iteration remains in the production schemes.
The two common-matrix Stokes RHS and full original equation/constraint checks
remain. New records identify the fixed correction method, count and iterates;
old root-array layouts and their saved provenance remain readable.

The registry contains eight ordinary/SAV pairs. The [CPU defaults](sdirk-defaults.md) for orders 1–4 are
`imex_euler`, `sdirk2_3e`, `sdirk3_4t` and `sdirk74_mom` with 1/3/4/7 implicit solves per step.
`sdirk3_7m` offers seven stages at order three. `sdirk2`, `sdirk3` and `sdirk74` keep their former
2/4/7-stage tables. Each SAV variant appends `_mrsav` to the concrete name stored for replay.
All support fixed and prescribed positive steps. Orders two and three and the new fourth-order pair
provide embedded field estimates for I/PI. Euler and the original `sdirk74` pair have no embedded
estimate. The resident CUDA choice remains `sdirk3_mrsav`. Current spatial families include no-slip MAC, Legendre, doubly
periodic Fourier, Channel MAC, Fourier–Legendre channels and Taylor–Hood P2/P1 FEM.
Experiment-specific choices can be narrower than the common solver API.

[Doubly periodic Fourier](fourier.md) uses a unit transverse basis for NS,
resistive MHD and forced MHD on CPU and CUDA. Store one complex coefficient per
retained nonzero mode per field. Pack the two real means at the origin.
Keep forward-normalized rFFT weights, strict $2/3$ dealiasing and real collocated
exports. Check solenoidality before encoding a Cartesian state or MHD force.
The two-layer QG streamfunctions and channel discretizations keep their own layouts.

NS convection and external loads retain both components. The CPU and CUDA
model solves return velocity coordinates. The CPU `FourierStokes.solve` and
`solve_columns` interfaces export both Cartesian components. Recover zero-mean
pressure from the longitudinal load and check the original momentum equation,
steady mean compatibility and full physical divergence separately for each
right-hand side. MHD advances both fields in transverse coordinates. Check the
reduced momentum and induction equations, both physical divergences and the
joint energy pairing. Test nonzero means, guide fields, drag, energy and magnetic
potential budgets, rejected trials and accepted-node restarts.

For transverse Fourier NS use the divergence of the three dealiased momentum
fluxes. Keep the skew form for general Cartesian inputs. Rectangular curl NS and
MHD transport expects solenoidal stage fields and exact Gauss integration of
tested products. Preserve full pressure loads, stationary lid work and the
magnetic traction on a moving wall. Compare against independently differentiated
fields before measuring [nonlinear and full-step timings](validation.md#spectral-flux).

Label new spectra with `fourier_solenoidal` and `transverse_complex_v1`. Preserve
historical record identities and restart checks. The [fixed-step report](../tools/report_fourier.py)
accepts explicit old/new pairs and compares matching runs at the same nodes.
Validate provenance, checksums, sampled fields, stage defects and diagnostics
before reporting timings. See [validation and limits](validation.md#fourier-single).

The [Fourier–Legendre Bandaru channel](fourier-legendre-mhd.md) uses one periodic wavelength,
no-slip walls, prescribed sinusoidal normal flux and an independent pressure-driven
mean flow. Check both solenoidal fields in modal and physical space, each shifted
column and the weighted energy exchange. Use a primitive-variable manufactured
solution and compare with Channel MAC on native faces. CPU supports ordinary
and SAV SDIRK3. Resident CUDA supports the constant drive with SDIRK3-mr-ccSAV.
Distinguish matched-time joint PI, independent trajectories and windowed replay.
Sweep Q by preserving physical fields under the change of magnetic energy weight.
A window drift test cannot certify a bifurcation or a steady solution.

[Free magnetic tearing](tearing.md) shares the Fourier–Legendre operators and
resident CUDA path. Use stationary no-slip walls at $y=\pm h$, $h=4$, zero wall
potential and no drive. Set $B=(-A_y,A_x)$ and $J=-\Delta A$. Project the tapered
potential in magnetic energy, retaining the mean and both perturbation harmonics.
For $X=x/h$, $Z=y/h$, use $\kappa=hk$, $U=hu$, $H=hB$ and $a=A$. Divide both
diffusivities and both nonlinear coefficients by $h^2$. Physical time, the SAV
scalar, integrated energy and dissipation are unchanged. Keep `project` and
`evaluate` in internal units. `physical_fields` and `flux` take physical axes
and return arrays in `[x,y]` order. Convert internal vorticity, current and
pointwise divergences to physical units by dividing by $h^2$.
For archived node diagnostics divide `centerline_velocity` and `core_normal_rms`
by $h$ and `core_magnetic_energy` by $h^2$. Leave the modal constraint residual
in solver units.

For both channel models, split the wall basis by parity at $n\ge 128$.
Keep both blocks, merge by diffusion eigenvalue and reuse each transform for
both Fourier phases. Check the mean and nonzero modes against a full solve,
including the energy metric and physical reconstruction. CUDA graph replay
shares each transform across right-hand sides and retains per-column checks.

The tearing run uses SDIRK3-mr-ccSAV with I control. Enforce $|r|\le 10^{-4}$
at accepted endpoints. Record stage and trial scalars separately. Production
runs cap the physical step at $1.6/K$ or less for Fourier cutoff $K$.
This empirical limit does not guarantee stability. Bind restart coefficients
to the actual basis, including SVD signs. Keep requested and nearest accepted
times distinct.

The `raw` archive stores modal states and flux at every frame. The read-only
report accepts `full` and `validation` archives. Both store measurements at
every frame. Use `field_indices` to locate ordinary Legendre coefficients
at all frames (`full`) or selected frames (`validation`). The mean velocity
row stores axial velocity. The remaining velocity rows store the stream function.
Differentiate the magnetic potential before sampling current on the diagnostic
grid in `[y,x]` order. Report missing islands as gaps. Check spatial and temporal
refinement independently. See [validation and limits](validation.md).

[Legendre MHD](legendre-mhd.md) combines no-slip curl velocities with Dirichlet
magnetic potentials. Use full polynomial divergence checks for both fields,
separate diffusivities and a common quadrature for energy exchange. Exercise
off-grid wall traces, independent manufactured forcing, rejected trials and
accepted natural-node restart for static walls on the CPU. Both wall models
support resident CUDA SDIRK3-mr-ccSAV. The smooth-lid extension fixes vertical flux
and imposes zero laboratory tangential electric field naturally. Its wall current
can be nonzero. Check a compatible steady polynomial independently of the
transient uniform-field startup. Keep the lid work in both scalar correction and
residual checks. Verify physical total fields, fused forces, rejected trials and
full-step CPU/CUDA agreement. For grid studies compare matching physical times
and record time-step refinement separately from spatial refinement.

Legendre now has two velocity spaces. The opt-in [curl space](solenoidal.md) requires
at least three modes per axis. It retains the packed velocity layout but changes the
initial projection, continuity rows, lid and pressure layout. The original mixed model
and its defaults are unchanged. CPU shares the ordinary stage interface. CUDA uses
the resident SDIRK3-mr-ccSAV path and the cuDSS environment. The original mixed
experiment readers cannot infer a curl-space pressure layout from velocity shape.
Both curl models accept `linear_solver='direct'` (default) or `'woodbury'`. The latter
uses one-dimensional eigenvectors, an exact low-rank boundary correction and one
linear refinement per right-hand-side batch. The same trial checks, pressure gauge,
SAV corrections and adaptive controller apply to both. CUDA uses the cuSOLVER
and cuBLAS libraries from the optional `gpu-fem` environment.

MACBoussinesq extends the closed rectangular MAC model to stable, linearly
stratified perturbations with homogeneous Dirichlet velocity and temperature.
The explicit load combines both transports with the adjoint buoyancy and
stratification operators in one SAV pairing. Momentum and heat sources are
additive. Wall-reduced Stokes is the default velocity solve. An independent
batched DST-II solve handles the temperature. Each solve checks its original
equations and the composed stage checks the joint residual and full velocity
divergence. Fixed and prescribed SDIRK2/3-mr-ccSAV are verified with nonzero
manufactured data. See [model and usage](boussinesq.md).

`FourierQG` is the equal-depth, doubly periodic two-layer QG model of Hsieh et al.
(2021), section 2 Eq. (1), with strict 2/3 dealiasing and no local sponge or
step-end filter. An optional fixed-cutoff continuous PV damping rate
\(d(k)=\alpha(|k|-K_c)_+^4\) enters the implicit linear term; it defaults off.
The two Euler schemes and SDIRK2/3-mr-ccSAV are verified at
fixed steps through the public Python integrator. Set the common streamfunction
mean to zero without discarding the baroclinic mean. The PV is a derived
perturbation field and pressure is absent. Adaptive SDIRK2/3-mr-ccSAV with I/PI
is verified on a fixed-grid short-time case for both field-only and joint
scalar-defect control. Persistence and long-run statistics are outside scope.

The optional `solver.mac.cuda.CudaMAC` is an execution of the same homogeneous
no-slip rectangular MAC model, not a new space or time scheme. Its initial
qualification is single-device CUDA FP64, constant face force, shared
`SDIRK3MRSAV` with fixed/prescribed steps or joint I adaptivity, and explicit
state and stage-pressure export. See [ADR 0003](adr/0003-gpu-resident-mac.md).

The [MAC restart check](../tools/README.md#mac-续算验证) adds joint PI control
for an unforced square cavity. It pauses on accepted natural nodes, saves full
FP64 faces, the SAV scalar and controller state, and resumes on the same backend.
The reference comparison includes rejected attempts. The check covers a planned
process restart, with no guarantee of power-loss recovery or compatibility
between different environments.

The optional [CudaFEM](fem.md#cuda-fem) uses FP64 on one GPU with a closed,
homogeneous Dirichlet Taylor–Hood P2/P1 space on affine triangles. It shares
the SDIRK3-mr-ccSAV stage loop and adaptive controller. The consistent mass,
skew weak convection, all continuity rows and the pressure integral remain
part of the verification. Physical quadrature divergence is reported separately.
The CPU implementation retains the broader boundary and time scheme support.

The shared [device stage protocol](../solver/schemes/device_stage.py) keeps the
time coefficients and acceptance policy in the CUDA-independent solver package.
Each CUDA adapter checks its own equations before returning a trial summary.
The [execution guide](architecture-cuda.md) documents data ownership and stream ordering.
The [adaptive driver](architecture-stepping.md) retains the public keyword arguments,
observer order and natural-node continuation format.

See the [current capability table](../README.md#当前算法与支持范围),
[architecture](architecture.md), [registry](../solver/schemes/registry.py), and
[adaptive rules](../solver/adaptivity/README.md). The dated decisions below retain
their original scope; later extensions supersede initial exclusions. Their test
or production evidence applies only to the stated configurations and dates.

## Engineering guardrails (2026-11-13)

The user accepted the first three retrospective recommendations:

1. Add a read-only-permission GitHub Actions job for pull requests, main pushes
   and manual dispatch. Use the version pinned in [`.python-version`](../.python-version)
   and locked dev dependencies; run the existing default mypy, whole-tree pytest
   (with skip reporting) and actual
   `tests.core_distribution`, without narrowing discovery or ignoring failures.
   Workflow configuration is validated locally; hosted execution and branch
   protection are not claimed or configured by this change.
   The migration from Python 3.12 to 3.14 left the three checks, test discovery
   and failure handling unchanged. Saved run provenance was not rewritten.
2. Keep a small, authoritative machine-readable index of required core regression
   functions. Both isolated collection and execution must fail if an indexed
   function is absent or moved to tasks. Parameterized node variants count toward
   their function; do not freeze total test counts or claim unregistered coverage.
   Test registration remains a review judgement, not automatic coverage inference.
3. Add a stdlib-only, read-only worktree preflight CLI. It reports the actual cwd,
   Git root/branch/HEAD/upstream, interpreter and observed core/full-local layout.
   Explicit expected absolute root, branch, full commit and profile must match;
   optional interpreter/upstream expectations must match. Interpreter paths must
   distinguish virtualenvs even when their executables share a symlink target.
   Dirty, detached, partial-layout or non-repository inputs fail closed. It never
   changes directory/branch, stages, commits, installs hooks or executes subsequent
   writes. Callers use -B, success chaining and explicit Git target paths. Reject
   ambient repository/index overrides; this is not a hook or a post-check race guard.

Test seams: workflow artifact configuration, isolated pytest collection/function
availability, and the preflight CLI against real temporary Git repositories.
Operational tests belong to tracked `tests/checks`, not research tasks or the
solver-only isolated suite. Preserve solver bytes, numerical defaults, uv.lock,
old records/frozen source and original research files. Reuse the installed local
interpreter, without installing dependencies or creating a new local environment.
Run main/default checks and an explicit complete-local source copy with retained
research files; document skipped backends and the unexecuted hosted CI boundary.
Commit locally on main; pushing and remote branch-protection changes need separate
permission. No backup-framework, history-cleanup or numerical-extension scope.

## Main-merge review corrections (2026-11-12)

The user authorized fixing the three findings before considering any merge:

- Commit the accepted node's next-step proposal, PI history and cumulative
  counters before `on_accept`, as already required for `on_advance`. A failed
  post-accept observer must return a continuation matching `final`; restarting
  with the same controls must preserve uninterrupted natural nodes and counters.
- Define the eliminated MHD pressure's empty-field infinity norm as zero. Exercise
  both FourierMHD and ForcedFourierMHD through every registered fixed-step scheme.
  The exact rest-state regression verifies interface compatibility, not nonzero
  Euler/SDIRK2 accuracy, nonlinear stability or additional physical qualification.
- Move, do not duplicate, the pure bounded-history/joint-PI continuation test from
  the ignored torque task module into core, without changing its body or limits.
  Keep Recorder/retarget tests local and retain default whole-tree pytest discovery.
  Back up and independently restore the local test before editing it; retain its
  migration diff separately because ignored files are not protected by Git.

These are focused solver/interface/test repairs on the optimization branch, not
an authorization to merge, push, run production, relax research-chain identities,
resume failed research chains or repair archived continuation metadata. Preserve
old runs/frozen source; changed solver source must enter new provenance honestly.
The earlier localization-only promise of unchanged Python bytes applies to that
completed extraction snapshot, not this separately authorized repair.

## Core repository extraction: run records and provenance (2026-11-11)

First stage only: extract shared persistence/integrity to `run_support.records`,
with explicit core/task source inventories owned by `run_support.source`.
Core provenance must work with no experiments directory, track core plus explicitly
selected task files, reject missing/escaping sources, and expose a versioned,
portable relative-path inventory. Real task code must not be silently excluded.
Preserve existing record schemas, full stage diagnostics, historical identities,
legacy imports and frozen-source compatibility; do not rewrite existing runs.
Existing experiment callers keep a transitional broad provenance policy including
the new shared implementation. Periodic MHD is the first explicitly scoped caller.
Update source-capture and numerical-identity inventories wherever extracting the
shared writer creates a new dependency. Do not change numerical formulas, remove
experiments/tests, edit gitignore or migrate all workflows in this stage.
Validate standalone save/load, source identity behavior, legacy loading and a
source-selected worker. Core-test/task-test separation follows in the second stage.

## Core repository extraction: independent validation (2026-11-11, second stage)

Separate `tests/core` (operators, solves, stages/integration, adaptivity and common
records) from `tests/tasks` (research configuration, campaigns, run/load/analyze,
plots, tool probes and historical-data workflows). Split mixed files by mechanism,
not by filename or import count; retain existing tests, parameterizations and
numerical thresholds. Optional solver backends still belong in core validation;
a skipped optional backend is not claimed as verified.

Test-owned shared references live in `tests/references`, not in collected test
modules. Keep known ODE solutions, analytical PDE fields and independent fixed-grid
stencils distinct; none imports experiments, tools or task tests. Core tests
construct the solver Model directly and import schemes from its registry. Keep
research-built MMS/configuration behavior tested on the task side unchanged.
Do not move solver semantics or task production reference ownership in this stage.

Keep default pytest discovery over all existing tests. Provide an explicit core
command and `python -m tests.core_distribution`: copy only solver, run_support,
core tests/references and required environment files into a temporary source root,
reuse the current interpreter, isolate its import path and forbid research imports
while executing the entire core suite (not just collection). No dependency install,
experimental calculation, gitignore edit, untracking or saved-record rewrite.
Document the retained coverage, test paths and remaining tool/task coupling.

## Core repository extraction: portable readonly tools (third stage)

Move shared MAC stored-field reading, figure/LaTeX utilities, recorded-diagnostics
analysis and snapshot reporting into `postprocess`, separate from solver stepping,
run persistence and research configuration. Keep `experiments.plotting` and
`experiments.analysis` compatibility imports and the existing
`tools/plot_speed_snapshots.py` command/report interface. Leave research-specific
plotting policy and computation/benchmark/probe/search tools with their tasks;
do not introduce a universal reader/runner or relocate their frozen-source paths.

Readers verify saved integrity and finalization, preserve MAC field meanings and
requested/actual snapshot rules, and reject unsupported field layouts rather than
silently interpreting Fourier/Channel/FEM coefficients as no-slip MAC fields.
Snapshot reporting requires complete saved data; diagnostics may describe an
explicit failed accepted prefix, without presenting it as a successful run.
The standalone `python -m postprocess.snapshots` CLI and historical tool path
share one `main/report` implementation. Shared rendering handles one recorded
history panel and defaults to mathtext without TeX even if the caller previously
enabled usetex; style/PATH restoration must survive errors.
Reports keep explicit input references/checksums and separate output directories.
Neither reading nor analysis constructs a dynamical model, generates a mesh,
solves a linear system or advances time. Do not rewrite input files/provenance.

New reports record explicit analysis-source inventories including `postprocess`,
independent of unrelated task files. Transitional broad source capture must include
the extracted implementation; old source encodings without it, saved identities
and frozen workers remain read-only. New dependencies must not be falsely labelled
as the old numerical source. Keep computational core source scope separate from
analysis source scope.

Validate known saved MAC fields and public reports, compatibility adapters,
integrity/incomplete/layout rejection, failed-prefix diagnostics, and an actual
snapshot CLI in a temporary copy with no experiments or task tools. Extend core
distribution validation to include the new public readonly module while retaining
its ban on tools imports. Run focused/full tests and mypy; document validation
limits and remaining task tools. No numerical formula, gitignore, untracking,
remote production computation, push or merge in this stage.

## Core repository extraction: approved local research retention (2026-11-12, fourth stage)

Keep the complete solver, public records/postprocess, core tests/references and
public CLI adapter tracked. Preserve the approved 412 baseline research paths on
disk at their original locations while removing only their Git index entries;
retain 170 baseline public paths plus the new localization guide. Do not rewrite
history, move research implementations or change numerical formulas/defaults.

Before untracking, back up both actual worktrees (including ignored local data)
and all Git refs to the user-selected external ~/GameStation volume. Verify
archive/file hashes, independent Git recovery and actual recovered-data readers
without computation. Keep historical failed/running labels; remote production
is not part of this local backup. Preserve original OS security attributes in
metadata, but document macOS provenance/TCC regeneration at restored locations.

Default mypy explicitly targets public modules and the two public tools files;
full local checking explicitly includes experiments/tools. Default pytest still
collects all existing tests, including local tasks. Verify both the exact retained
index export with no research present and the complete local workspace. Public
documentation uses public interfaces; optional historical research paths are
labelled local, with scientific restrictions preserved. Keep uv.lock unchanged.

Source inventories remain filesystem-based, not Git-filtered. Changes to the
tracked pyproject are honestly reflected in new provenance; never rewrite old
records/frozen source or bypass chain/retarget checks. After validation/review,
commit only the optimization branch; no push/merge, server operation or cleanup
of local research/restoration evidence. See [retention and recovery](core-localization-plan.md).

## Confirmed extensions and historical scope

Banerjee–Pandit R1 startup pilot: `ForcedFourierMHD` adds optional constant
drag in both fields, including the zero mode. With drag unset, inverse-cascade
damping and diagnostic columns are unchanged. The local `mhd_r1` experiment
uses the v1 paper force and dissipation, seeded low-mode initial fields and
fixed-step SDIRK3. Record sampled shell energies and nonlinear fluxes on
accepted nodes; only explicit complete records enter read-only energy/spectrum
reports. The small-grid run does not qualify the paper-resolution stationary
statistics. See [R1 usage](fourier.md#banerjeepandit-r1).
独立 R1 自适应入口复用相同物理设置，采用 SDIRK3-mr-ccSAV + I；逐试步、逐接受节点
流式保存，按实际时间取最近接受节点（等距取早）写谱和四场。检查点只在自然节点提交，
保存控制器历史、源环境和采样游标；暂停及崩溃续算不改变全局终点和自适应节点。
新开 R1 用 \(\gamma=1000\) 和端点幅值 \(|r_{\rm trial}|\le10^{-4}\)（默认容差）替代
SAV 局部缺陷控制；场容差、CFL 与阶段耦合门槛不变。历史运行保留其冻结时间策略。
v1 定步读写不变；本机小网格证据不授予 EIT 生产、长期稳态或 PDF 结论。见
[验证记录](validation.md#r1-自适应记录与自然节点续算)。

2026-11-07 requested inverse-cascade reproduction: independent `inverse_cascade`
experiment uses the exact Seshasayanan et al. (2014) mechanical/magnetic forcing
and equal fourth-order plus negative-fourth-order dissipation on the existing
periodic MHD/shared SDIRK3 and two-correction SAV seam. It records actual E/Q
injection, split dissipations, raw nonlinear fluxes and spectra; read-only analysis
uses explicit records, completed scans or segmented chains and user-selected
burn-in/block windows. Reduced-Re pilots and the `512²,kf=8,Re+=1400` grid are
separate; that grid was run only at reduced window (`T*=100/300`, not the paper's
`T*=2000`). Reported quantities keep raw flux, injection-normalised flux,
large-scale-dissipation fraction and large-scale-dissipation-over-injection apart,
and emit `null` rather than a silent unit divisor. Long windows use segmented
chains with atomic per-segment checkpoints and explicit, identity-checked resume;
an unfinished chain is never analysed as a complete sample. The 2026-11-10 audit
supersedes schema-2 correlation/qualification claims: analysis schema 3 uses corrected
Geyer IPS, injection-scaled drift and two fixed non-overlapping windows. Chain schema 2
hash-links checkpoint metadata and full accepted-state boundaries; failed chains are
not resumable. Matrix execution requires an explicit configuration/code/evidence-bound
manual approval; it is not automated proof of scientific qualification. See
[inverse-cascade-toolchain-audit.md](inverse-cascade-toolchain-audit.md) for limits and
invalidated historical plan artifacts. 2026-11-08 adds the
serial-correlation/storage screen: existing scan points fail it, so they support
finite-window trends only. No critical-parameter/exponent, stationarity,
convergence or divergence qualification is implied.
See experiment scope (optional local `experiments/inverse_cascade/README.md`).

2026-11-06 periodic incompressible resistive MHD: reuse the Fourier space,
projected momentum and antisymmetric induction flux, with joint velocity/magnetic
pairing and the shared fixed two-correction SDIRK3-mr-ccSAV stage. The Orszag–Tang
entry point supports ordinary and SAV SDIRK3 with fixed steps. Pressure is eliminated
and both full divergences are checked. See the study (optional local `experiments/periodic_mhd/README.md`)
for fixed-grid time refinement, independent grid/step checks of the paper curves,
and the separate initial-amplitude sensitivity case.

The Zhou magnetic-island case uses the same fixed-step model, derives viscosity
and magnetic diffusivity from the initial island Lundquist number, and saves
the zero-mean flux and current with each requested snapshot. Its paired,
read-only analysis checks the initial fields and compares magnetic decay,
prominent O-point counts, and spectral peaks.

2026-11-01 approved Hele-Shaw airfoil extension: separate pressure-driven MWR
inertial Brinkman model, fixed full-gap NACA0012, explicit closure coefficients,
optional zero-default consistent-mass reaction operator and independent scalar
Darcy reference. Reuse all six stages/root algorithms and existing adaptive drivers.
Pressure-traction ends differ from Darcy pressure Dirichlet data; no mean gauge.
Save actual meshes/maps, physical snapshot pressure, force semantics and all failure
prefixes. Readonly analysis never generates geometry or advances a flow.
No 3D applicability, unconditional open-boundary stability or grid-independent claim.
See [model and validation scope](hele-shaw.md).

2026-11-01 wedge-cavity implementation repair: new runs use r0=0, stationary
shared lid/wall end vertices, and the fixed-lifting skew pairing b(U,U,g) from
the same quadrature as N(w). Zero normal boundary flux does not eliminate this
volume pairing. Preserve old recorded r=1/corner conventions when loading legacy
runs. Fixed-step records and the final snapshot strictly reach T. The new saved-run
movie path reuses static artists and streams frames to ffmpeg; it never advances
the flow and does not present stage multipliers as endpoint physical pressures.
These changes do not establish steady-state or spatial/time-convergence qualification.

2026-10-30 FEM performance goal: retain the exact consistent-mass shifted system,
all continuity/gauge/coefficient checks and SAV/boundary semantics. The recycled
path first tries checked multicolumn defect correction, falls back to the existing
GMRES path, then a fresh robust factorization. Diagonal scaling only screens
when complete checks may succeed. Linear-response physical divergence contracts
the required derivatives directly at all quadrature points for multiple RHS; a single
response retains the full field cache for its next stage evaluation. Existing config keys
and saved-run identities are unchanged. Frozen-source replay, native adaptivity,
parallel factor engines, larger linear-system probes and size/format measurements
have qualified the selected strategies;
no global optimum or unmeasured acceleration is claimed. See [work and evidence](fem-optimization.md).

The same system now supports cached structural METIS ordering (`auto` at 20000
unknowns, or explicit `mmd`/`metis`), exact sharing of uncoupled identical mass
component factors, and optional pinned Linux x86_64 PARDISO with a local thread
limit. PARDISO's own ordering requires `auto`; it keeps two internal refinements.
Every path restores original DOF coordinates before all original checks and
retains robust SuperLU fallback. New options are optional canonical config keys;
derived adaptive cylinder campaigns preserve the explicit outlet and factor options.

2026-10-28 optional backflow-damped outlet: add half the negative normal speed
times velocity on natural facets and the identical boundary-work correction in
SAV. Natural is still the default. New case/boundary/pressure metadata and
nonnegative dissipation diagnostics separate this changed boundary model from
the original DFG reference. See [definition and limits](backflow-outlet.md).

2026-10-28 explicit forced minimum-step option: `integrate_adaptive` defaults to
`min_step_policy=fail`. The user-requested `force` option clamps ordinary step
proposals to the floor and accepts finite over-tolerance trials at exactly that
floor, retaining the original errors/acceptance records and complete stage checks.
Nonfinite states/errors or failed stages/diagnostics are not accepted; short final
alignment steps keep the existing error check. Cylinder configuration stores this
option only when explicit, preserving old canonical configuration identities.
Forcing does not establish that the requested local tolerances or physical
accuracy have been achieved.

2026-10-28 cylinder/adaptive FEM extension: existing six fixed formats and four
embedded SDIRK2/3 I/PI formats are reused without changing stages or SAV root
selection. DFG2D-2 Re100 uses a fixed parabolic inlet, no-slip cylinder/walls and
gradient-form natural outlet; verified polygonal P2/P1 meshes retain all actual
saved topology. Open pressure is ungauged, and physical force/probe pressure is
separate from incremental stage multipliers. Boundary-consistent SAV work is in
[ADR0001](adr/0001-open-flow-sav-boundary-work.md).

FEM optimization preserves consistent mass, all pressure-test rows and original
residual tolerances: cached P2 quadrature, one-call arbitrary force projection,
known MMS-mode preprojection, checked direct ordering and bounded exact-matrix
recycled-factor preconditioning. Old fixed records remain readable; adaptive
attempts and failed accepted prefixes are validated. Numerical qualification must
use developed lift cycles, separate mesh/geometry/time sensitivity and the cited
sampled reference; performance uses repeated interleaving and identical-schedule
replay, not weaker error gates. Cylinder guide (optional local `experiments/cylinder_ns/README.md`)
and [validation](validation.md) separate achieved evidence from remaining limits.

2026-10-27 confirmed FEM extension: independent scikit-fem continuous Taylor–Hood
P2 velocity/P1 pressure on deterministic rectangular triangular meshes, homogeneous
no-slip, consistent mass/Riesz coefficient representation and antisymmetric convection.
Unpenalized direct shifted Stokes checks every weak continuity row and physical-integral
pressure gauge; physical gradient divergence is reported separately. All six shared
formats support fixed/prescribed steps. Dedicated run/load/reconstruct/readonly analysis
retains full coefficients and mesh/DOF metadata; legacy layouts remain unchanged.
That initial release excluded adaptivity and nonhomogeneous boundaries; the
2026-10-28 extension above added both. Its evidence did not establish a production
campaign or PDE time-order proof. See [FEM conventions](fem.md) and
[measured evidence](validation.md#2026-10-27-fem-release-verification).

2026-10-05 Legendre performance extension: cached immutable internal quadrature,
exact 1D closed forms, tensor mass solves, shared weak operators and batched RHS.
Default direct Stokes retains all equation/physical-divergence checks. Optional
spectral tensor Stokes uses reusable 1D generalized eigenspaces and true Schur-CG;
all six schemes and existing I/PI rejection/endpoint rules are exercised separately.
No spatial, convection, lifting or pressure semantics change. See docs/legendre-optimization.md.
2026-10-05 illustrative TS instability: `case=ts_wave` adds an experimental initial
condition, not new solver equations. It stores the linearised MAC eigenvalue/unit
seed; positive growth is qualified against an independent continuous reference,
short time/grid refinements and a stable control before nonlinear visualisation.
The TS movie uses an explicitly labelled moving coordinate frame. Existing cases,
operator/stage formulas and laboratory-frame saved fields retain their semantics.

2026-10-04 confirmed first-order extension: independent IMEXEuler/IMEXEulerMRSAV
with old-time explicit convection/forcing and constrained backward Euler viscosity.
SAV uses G=1-r, Q=1, two common-matrix RHS solves and one unique linear scalar solution.
One-stage Trial, complete residuals/continuity, fixed and prescribed steps, all four
Model implementations and public MAC/periodic/channel run/load/analyze paths.
Registry metadata replaces stage/order guessing in these entry points. Legacy
methods and default comparison groups retain their conventions. Euler has no
embedded estimate in this release. See docs/imex-euler.md.

2026-10-04 confirmed channel extension: independent `ChannelGrid/ChannelOperators/ChannelModel`
under `solver/channel`, periodic-x and stationary no-slip-y second-order MAC. Real full
face arrays preserve the existing shape convention but identify the duplicated periodic
u endpoint; packed velocities count only independent faces. Shared DirectStokes uses a
structural operator protocol with its existing algorithm unchanged. All four schemes,
fixed/prescribed/adaptive drivers, mean-flow forcing, complete residual checks and dedicated
run/load/analyze workflows are covered. The subsequent optional FFT/banded backend
solves the identical MAC discretisation and is compared to direct solves before timing.
The default remains direct. See docs/channel.md.

### Original design (2026-09-20; historical scope)

Source: user-confirmed initial design. Later confirmed extensions above and below
supersede this section's original two-scheme and fixed-step scope.

- Separate desktop project MAC-mr-SAV-RK; source Stokes_BC.py and Fourier project remain unchanged.
- Uniform rectangular MAC, homogeneous no-slip, mean-zero pressure, compatible divergence/gradient, positive viscous matrix, energy-compatible centered convection.
- Numba local kernels, no fastmath initially; direct sparse coupled Stokes backend and bounded factorization reuse; an interface for future iterative backends. Confirmed 2026-09-21: a discretisation-agnostic model seam so the two schemes are written once (`docs/model-seam-spec.md`); `solver/model.py` is that seam, both schemes reach the problem only through it, and `solver/spectral/` is a second discretisation behind it (`docs/spectral.md`), including the inhomogeneous moving-lid boundary as a `LidLifting` whose loads move to the right-hand side, so the saddle-point matrix is unchanged exactly as in the MAC lid load — which is what makes the seam's requirement of a single vector space observable, since the MAC model satisfies it silently through a diagonal mass matrix.
- Two schemes: ordinary IMEX-SDIRK2 and the notes' incremental SDIRK2-mr-ccSAV. Fixed and prescribed steps. Each SAV stage uses two common-matrix RHS solves and a cubic. Enumerate numerical real roots, validate residuals, choose minimum absolute r, save candidate roots/count/selection/residual. Handle degeneracy.
- State carries named u,v arrays and SAV r; separate incremental stage-pressure output.
- Experiments: lid-driven cavity (moving top lid, grid comparison, streamline/vorticity figures); the A/B steady-force rotation study on `(0,2*pi)^2` (net-torque versus zero-torque forcing, long-time boundedness, energy budget, angular-momentum reversals) with its own observables `angular_momentum`, `power` and `dissipation` in the model diagnostics; and the forced no-slip cavity (`f = (0, amplitude*sin(2*pi*m*x))` with an isotropic clamped-beam initial condition, fixed-step temporal accuracy of both schemes against a fine-step reference). The smooth manufactured fields of `experiments/problems.py` remain as the independent spatial/temporal reference inside the test suite rather than as runnable experiment kinds.
- Agreed test seams: public MAC operators and boundary behavior; JIT kernels versus independent reference; Stokes/stage residuals and root behavior; integration/run-save-load-analyze-reuse; initial-condition construction (beam values against a high-precision reference, wall compatibility, divergence and projection) and forcing sampling.
- runs/<experiment>/<run-id> has config.json, manifest.json, results.h5, run.log. Actual times, diagnostics, requested/actual snapshot mapping, final state and stage roots are retained. Analysis writes reports/<analysis>/<id> with analysis.json, figures, tables, analysis.log and explicit input run IDs.
- Identity includes effective config, code and environment. Reuse only verified complete compatible results. Preserve failures and accepted prefixes; rerun creates new identity attempt. No checkpoint continuation. Batches record config and members.
- Validate 32²,64²,128² and one non-square grid, algebraic structure, spatial/time convergence and workflows. Separate JIT warmup, factorization and integration timings.

Latest confirmed refinements: place modules directly under solver/ (no nextgen/). Manage the environment with uv, commit uv.lock, and use uv run for all commands.

2026-10-04 introduced the original doubly periodic Fourier–Leray model under
`solver/fourier/` with the four SDIRK/mr-ccSAV methods and I/PI drivers.
Its `experiments/periodic_ns` workflow preserved the MAC and Legendre APIs.
Operator, stage, nonlinear MMS, steady infinite-modal spatial, adaptive and
persistence tests have distinct scopes. See [the current transverse representation](fourier.md).
The original study made no periodic MAC comparison or long-time turbulence claim.

2026-11-02 授权范围补充：Hele-Shaw可显式启用energy_stable_pressure入口，方向性动能牵引及SAV边界功采用相同transport；原natural默认及旧运行身份保留。可显式配置velocity_limit/scalar_limit作运行资格终止，不作状态裁剪。独立inlet_recovery从零初值先检查T=1.1，再从零运行Re_D=10000至T=20，生产使用既有backflow_damped出口。时间格式、线性系统及完整残差规则不改。

### Optional FEM scalability comparison (2026-11-02)

Explicit `stokes_backend=petsc`, `mass_backend=cg|metis` and `fem_load_mode=weak` are independent
optional controls for the shared closed/open/reaction FEM path. Defaults and old run
identities do not acquire these keys. Six time formats share one momentum adapter; weak
load storage changes no physical operator, trace, pressure scale or SAV root rule. All
original residual/continuity/gauge checks remain mandatory. Global LU fallbacks are counted
and disqualify an AMG-only performance claim. Comparison runs freeze both sources, actual
meshes and initial states; reports read explicit saved run IDs without launching flow solves.
Distributed FEM and unmeasured Hypre performance are outside this adapter's qualification.
