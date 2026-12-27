# Embedded SDIRK2(1), SDIRK3(2) and SDIRK4(3) I/PI controllers

`integrate_adaptive` uses the shared Model interface for MAC, Legendre, Fourier,
Channel and FEM. Its accepted solution comes from the main endpoint state.
Euler and the original `sdirk74` pair support fixed/prescribed stepping only.
The [CPU table guide](../../docs/sdirk-defaults.md) lists the other six pairs.
No step doubling is implemented. Public callers construct
IController/PIController directly and match the estimator order in the
[registry](../schemes/registry.py). Optional local experiment configurations use
`experiments/controllers.py:make_controller` for their own policy/serialization;
that adapter is not required or shipped with a core-only checkout.

## Embedded velocities and velocity error

The embedded combinations reuse already computed stages:

| Main schemes | Main/embedded velocity order | `estimator_order` |
| --- | --- | --- |
| `SDIRK2`, `SDIRK2MRSAV` | 2/1 | 2 |
| `SDIRK3`, `SDIRK3MRSAV` | 3/2 | 3 |
| `sdirk2_3e` with or without `_mrsav` | 2/1 | 2 |
| `sdirk3_4t` and `sdirk3_7m` with or without `_mrsav` | 3/2 | 3 |
| `sdirk74_mom` with or without `_mrsav` | 4/3 | 4 |

Here `estimator_order` is the local power of the main-minus-embedded difference,
one higher than the embedded order. Each new CPU pair combines states 0 through
s-1 with its own exact weights in [the tables](../schemes/_sdirk_exact.py).
The following two formulas apply only to the legacy pairs.
With `eta=1-1/sqrt(2)`, SDIRK2 uses

\[
\bar u^{n+1}=(1-1/\eta)u^n+U_{n,1}/\eta.
\]

SDIRK3 uses

\[
\bar u^{n+1}=\tfrac23u^n-\tfrac{128}{99}U_{n,1}
                 +\tfrac{50}{33}U_{n,2}+\tfrac19U_{n,3}.
\]

By default the model inner product defines the velocity norm. The optional
`error_norm` callback replaces it consistently for the difference and both states:

\[
E_u=\frac{\|u^{n+1}-\bar u^{n+1}\|}
 {\mathrm{atol}+\mathrm{rtol}\max(\|u^n\|,\|u^{n+1}\|)}.
\]

With local power `q=estimator_order`, the default I update is
`0.9 * E_u**(-1/q)`, clipped to `[0.2, 2]`; zero error gives the maximum factor.
PI uses I for its first accepted step, then
`0.9 * max(E_u,1e-14)**(-0.7/q) * max(previous_E_u,1e-14)**(0.4/q)`
with the same clips. These factors and the PI exponents/floor are configurable.
The controller defaults to `estimator_order=3`. Pass 2 for the second-order pairs and 4 for `sdirk74_mom`.

## Optional scalar control

Passing `ScalarErrorControl(atol, gamma, estimator_order=2)` adds

\[
E_r=\frac{|r^{n+1}-e^{-\gamma h}r^n|}{\mathrm{atol}_r},
\qquad E=\max(E_u,E_r).
\]

The scalar control owns its step-law power `q_r=estimator_order`, which defaults
to 2 for compatibility with existing trajectories. Its local defect remains
second order in the auxiliary update; changing the step-law power does not make
that defect asymptotically first order. The scalar has its own accepted PI error
history and uses the controller's configured safety and factor bounds. Velocity
and scalar each propose a step factor and the driver takes the smaller. The
default remains velocity-only control.
Experiment eligibility is local: periodic and Channel expose scalar control for
`sdirk3_mrsav`; FEM, cylinder and Hele–Shaw accept either adaptive SAV format.
This defect against `r'=-gamma*r` does not bound accumulated scalar error or `|r|`.

`ScalarAmplitudeControl(atol, estimator_order=2)` uses
`E_r = abs(r_trial)/atol` instead. It bounds accepted trial endpoint amplitudes,
not stage values or an error against the damped scalar equation. A trial above
the bound is rejected even at a forced step floor. Its explicit step-law power
`q_r=estimator_order` defaults to 2 for compatibility. A caller may select 1,
for example, to use `clip(0.9*E_r**(-1), 0.2, 2)`; this describes the chosen
control law and is not an asymptotic error-order claim. Attempts record signed
`trial_r` in this mode and leave `scalar_defect` unset (`NaN` in memory).

For either scalar control, let `q_u=controller.estimator_order` and
`q_r=scalar_control.estimator_order`. The accepted I factor is
`clip(safety*E**(-1/q), min_factor, max_factor)` separately for field error
with `q_u` and scalar error with `q_r`. PI uses the same separate powers in its
history terms. Rejection uses only current-error I factors and computes
`min(0.8, field_factor, scalar_factor, CFL_factor)` when those components are
present. `previous_r` is always the last accepted normalized scalar `error_r`;
resuming therefore requires the same scalar control type, tolerance and order.

## Acceptance, rejection and output nodes

Under the default `min_step_policy='fail'`, a trial must have `E<=1`, finite state,
error and diagnostics, and successful stage and scalar checks. A rejected trial restarts
from the last accepted state. Its shrink factor uses the current-trial I estimate
and is capped at 0.8; rejected trials never update accepted PI histories or the
committed SAV scalar. Repeated failure returns the accepted prefix with
`status='failed'`. A zero error scale (relative tolerance alone and both
fields zero) yields an undefined normalized error. It is rejected with a
finite shrink factor. A positive absolute tolerance avoids this case.
Overflow in a SAV response pairing also triggers a retry.

An optional `cfl_control=(limit, rate_from_diagnostics)` checks
`C = h * max(rate_old, rate_trial)` after an error-eligible trial and before
acceptance. `C > limit` logs `cfl_exceeded` and restarts at the same accepted
node; the retry factor is at most `safety * limit / C` and 0.8. The next
ordinary proposal is also bounded by `safety * limit / rate_accepted` when
the rate is positive. A CFL-rejected trial cannot enter snapshots or
continuation history. This does not check CFL at the internal stages.

`reuse_accepted_vector=True` selects the packed `step_from_vector` and
`diagnostics_from_vector` hooks and reuses the exact accepted vector across
trials. The scheme and observers must treat accepted state and vector as
read-only. Rejection leaves the cache unchanged; resume rebuilds it from the
saved physical state. By default the driver calls `step` and `diagnostics`.

The last step is clipped to `endpoint - current.t`. Set the endpoint with
duration `T` (`initial.t + T`), or pass `T=None, end_time=...` to retain the
same absolute endpoint across invocations. The terminal step may be shorter
than `min_step` but still undergoes the usual checks; state, time record,
endpoint snapshot and callbacks use that exact endpoint.

`strict_snapshots=False` maps requests to nearest accepted nodes, taking the earlier
node on an exact tie. With `strict_snapshots=True`, steps align to increasing output
requests; near an internal output boundary the driver may partition the remaining
interval into two or four steps. Internal output alignment does not permit ordinary
steps below `min_step`.
On pause, only requests up to the last accepted time are emitted. Pass later
requests to the resumed invocation.

Explicit `min_step_policy='force'` clamps ordinary proposals to `min_step` and
permits a finite over-tolerance field error or scalar local defect exactly at that floor.
Stage failures, nonfinite states/errors and invalid diagnostics still fail; terminal
alignment steps shorter than the floor retain the error check. Attempts preserve
the original error and acceptance decision. This option does not establish that
the requested local tolerance is met, and experiment exposure is configuration-specific.

## API and saved records

```python
from solver.adaptivity import PIController, integrate_adaptive
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV

result = integrate_adaptive(
    model, SDIRK3MRSAV(), initial, T=2.0, initial_step=0.01,
    controller=PIController(atol=1e-8, rtol=1e-4, max_step=0.1),
    snapshots=[0.0, 1.0, 2.0],
)
```

`result.attempts` records physical start time, trial step, normalized error,
previous accepted error, chosen factor, controller type, acceptance and rejection
reason for every trial. `result.times`, diagnostics,
stages and snapshots contain accepted states only. Snapshot times are absolute.
`integrate_adaptive` itself returns an in-memory result;
experiment runners write manifests, HDF5 and accepted/rejected attempts through the
shared record layer. Saved workflows exist for MAC adaptive studies, periodic,
Channel, FEM, cylinder and Hele–Shaw; Legendre uses the same API in dedicated studies.
See [architecture](../../docs/architecture.md) for shared record interfaces;
`experiments/README.md` is an optional local index of specialized entry points/readers.

### Optional bounded history and natural-node continuation

`retain_history=False` keeps only the initial/latest time and latest trial,
diagnostics and stage summaries. Use `result.accepted_steps` / `attempted_steps`,
not list lengths, for invocation counters. Explicit snapshot requests still retain
their requested states; production streaming therefore passes no snapshot list.
`on_attempt(record)` receives every trial before acceptance is committed.
`on_accept(state)`, `progress(count, t, seconds)` and `on_advance(result)` run in that order only
after its next-step proposal and continuation have been committed. Observer errors
stop with a failed prefix; they never authorize accepting a numerically rejected trial.
For normal pause, `pause_requested()` is evaluated after the accepted-node
observers, on natural-node runs only. A true return produces `status='paused'`
before the next trial, with the committed continuation. The terminal node still
returns `complete`; observer exceptions still return `failed`.
A failure in any of these three post-commit callbacks returns matching state, PI history,
next step and cumulative counters. Resume at that same node with unchanged controls.
A pre-commit `on_attempt` failure leaves the last accepted snapshot unchanged;
its uncommitted trial can appear in invocation attempts but not that snapshot's counters.

`result.continuation` is an `AdaptiveContinuation` with proposed `step`, previous
joint/velocity/scalar accepted errors and cumulative accepted/attempted counters.
Pass it together with the same accepted state and controller/scalar settings to
continue a natural-node trajectory. Strict-output boundary partitions are not
restartable through this interface (`strict_snapshots=True` is rejected on resume).
Experiments own identity checks, atomic storage, sampler cursors and log offsets;
the solver does not itself publish checkpoints. Default history retention and
numerical formulas remain unchanged. The first production use was explicitly
requested without further tests; those launch-time limitations remain historical.
Core `test_adaptive_continuation` now checks bounded-history/joint-PI restart and
post-accept observer failures against uninterrupted natural-node trajectories.
This is solver verification, not authorization to resume failed research chains,
rewrite old checkpoints or replace frozen production source. It grants no new
production-persistence, PDE accuracy or long-time statistical qualification.

The main-minus-embedded difference estimates the lower-order local error. It is
not a proved local or global error bound for the main output. Variable-step SAV
accuracy, PDE convergence and long-time stability require their own assumptions
and evidence; implemented adaptivity alone does not establish them.
