"""Independent checks of the closed-wall coupled MAC Boussinesq equations."""

import numpy as np
import pytest

from solver.integrate import integrate, step_sizes
from solver.mac.grid import Array, MACGrid
from solver.mac.operators import MACOperators
from solver.mac.stokes import DirectStokes
from solver.mac_boussinesq import BoussinesqState, MACBoussinesq
from solver.mac_ns import MACNavierStokes
from solver.schemes.registry import make_scheme, scheme_info
from solver.schemes.sdirk3 import D
from tests.references.mac import exact_fields, forcing, initial_velocity


def _thermal_matrix(grid: MACGrid) -> Array:
    def difference(n: int) -> Array:
        # Grid centres are half a cell from a wall. The odd ghost therefore
        # adds one extra diagonal contribution at each end.
        return np.diag([3.] + [2.]*(n-2) + [3.]) - np.eye(n, k=1) - np.eye(n, k=-1)

    return (np.kron(np.eye(grid.ny), difference(grid.nx))/grid.hx**2
            + np.kron(difference(grid.ny), np.eye(grid.nx))/grid.hy**2)


def _advected_temperature(grid: MACGrid, u: Array, v: Array, theta: Array) -> Array:
    """Conservative cell flux minus half the transport-field divergence."""
    flux_x = np.zeros_like(u)
    flux_y = np.zeros_like(v)
    flux_x[:, 1:-1] = u[:, 1:-1]*(theta[:, :-1]+theta[:, 1:])/2
    flux_y[1:-1, :] = v[1:-1, :]*(theta[:-1, :]+theta[1:, :])/2
    return (np.diff(flux_x, axis=1)/grid.hx + np.diff(flux_y, axis=0)/grid.hy
            - theta/2*(np.diff(u, axis=1)/grid.hx + np.diff(v, axis=0)/grid.hy))


def _buoyancy(grid: MACGrid, theta: Array) -> Array:
    v_force = np.zeros((grid.ny+1, grid.nx))
    v_force[1:-1, :] = (theta[:-1, :]+theta[1:, :])/2
    return grid.pack(np.zeros((grid.ny, grid.nx+1)), v_force)


def test_skew_temperature_transport_and_adjoint_coupling_on_rectangular_grid() -> None:
    grid = MACGrid(7, 5, 1.4, .8)
    alpha = 2.3
    model = MACBoussinesq(grid, nu=.11, gamma=.24, alpha=alpha)
    rng = np.random.default_rng(1323)
    # The transport pairing also holds for intermediate vectors with nonzero
    # discrete divergence, as long as the normal wall velocities vanish.
    faces = rng.standard_normal(grid.size)
    u, v = grid.unpack(faces)
    theta = rng.standard_normal((grid.ny, grid.nx))
    state = BoussinesqState(0., u, v, r=.23, temperature=theta)
    zero_theta = BoussinesqState(0., u, v, temperature=np.zeros_like(theta))
    x = model.vector(state)
    load = model.nonlinear(x)
    load0 = model.nonlinear(model.vector(zero_theta))
    np.testing.assert_allclose(load[:grid.size]-load0[:grid.size], -_buoyancy(grid, theta),
                               rtol=0., atol=2e-14)
    expected_stratification = alpha*(v[:-1, :]+v[1:, :])/2
    np.testing.assert_allclose(load0[grid.size:].reshape(theta.shape), expected_stratification,
                               rtol=0., atol=2e-14)
    np.testing.assert_allclose(load[grid.size:].reshape(theta.shape),
                               _advected_temperature(grid, u, v, theta)+expected_stratification,
                               rtol=0., atol=2e-14)
    assert abs(model.inner(x, load)) < 5e-14
    physical = .5*grid.area*(faces @ faces + np.sum(theta**2)/alpha)
    assert model.inner(x, x)/2 == pytest.approx(physical, rel=2e-14)
    diagnostic = model.diagnostics(state)
    assert diagnostic["thermal_energy"] == pytest.approx(.5*grid.area*np.sum(theta**2)/alpha)
    assert diagnostic["total_energy"] == pytest.approx(physical)
    assert diagnostic["modified_energy"] == pytest.approx(physical+.5*(state.r-1.)**2)


@pytest.mark.parametrize("backend_name", ["direct", "wall"])
def test_joint_shifted_responses_match_manufactured_fields_and_pressure(backend_name: str) -> None:
    grid = MACGrid(9, 6, 1.3, .72)
    nu, gamma, alpha = .06, .29, 1.7
    backend = DirectStokes(MACOperators(grid)) if backend_name == "direct" else None
    model = MACBoussinesq(grid, nu=nu, gamma=gamma, alpha=alpha, backend=backend)
    thermal = _thermal_matrix(grid)
    operators = MACOperators(grid)
    rng = np.random.default_rng(41)
    velocities = [initial_velocity(grid, .3), initial_velocity(grid, -.9)]
    temperatures = rng.standard_normal((2, grid.ny, grid.nx))
    pressures = rng.standard_normal((2, grid.ny, grid.nx))
    pressures -= pressures.mean(axis=(1, 2), keepdims=True)
    # Replay the same shift, change it, then replay the original shift
    # so the direct-solve oracle can also detect a stale thermal denominator.
    for viscosity in (.19, .19, .026, .19):
        mass = .83
        rhs = []
        for velocity, temperature, pressure in zip(velocities, temperatures, pressures, strict=True):
            rhs.append(np.r_[mass*velocity + viscosity*(operators.K @ velocity)
                             + operators.G @ pressure.ravel(),
                             mass*temperature.ravel()
                             + viscosity*(gamma/nu)*(thermal @ temperature.ravel())])
        saved = np.array(rhs).copy()
        zero = np.zeros_like(rhs[0])
        batched = model.solve_columns([*rhs, zero], mass=mass, viscosity=viscosity)
        np.testing.assert_array_equal(batched[-1].velocity, zero)
        assert batched[-1].residual == batched[-1].divergence_inf == 0.
        np.testing.assert_array_equal(rhs, saved)
        single = model.solve(rhs[0], mass=mass, viscosity=viscosity)
        np.testing.assert_allclose(single.velocity, batched[0].velocity, atol=2e-11)
        for j, result in enumerate(batched[:-1]):
            np.testing.assert_allclose(result.velocity, np.r_[velocities[j], temperatures[j].ravel()],
                                       rtol=0., atol=2e-11)
            np.testing.assert_allclose(result.pressure, pressures[j], rtol=0., atol=2e-10)
            assert np.max(np.abs(model.apply_D(result.velocity))) < 2e-10
            assert result.residual < 2e-10


def test_thermal_only_columns_retain_individual_checks_and_public_batch_maximum() -> None:
    grid = MACGrid(7, 5)
    model = MACBoussinesq(grid, nu=.1, gamma=.1, alpha=1., backend=DirectStokes(MACOperators(grid)))
    loads = np.random.default_rng(72).normal(size=(2, grid.ny, grid.nx))
    loads[0] *= 1e-6
    thermal = model.temperature_solver
    fields, maximum = thermal.solve_columns(loads, mass=1., diffusivity=.02)
    columns = [np.r_[np.zeros(grid.size), load.ravel()] for load in loads]
    responses = model.solve_columns(columns, mass=1., viscosity=.02)
    for field, load, result in zip(fields, loads, responses, strict=True):
        defect = field - load + .02*thermal.apply_K(field)
        assert result.residual == np.max(np.abs(defect))/(1 + np.max(np.abs(load)))
        assert result.divergence_inf == 0.
    assert isinstance(maximum, float)
    assert maximum == max(result.residual for result in responses)


@pytest.mark.parametrize("name", ["sdirk2_mrsav", "sdirk3_mrsav"])
@pytest.mark.parametrize("mode", ["fixed", "prescribed"])
def test_coupled_manufactured_semidiscrete_trajectory_has_design_time_order(name: str, mode: str) -> None:
    grid = MACGrid(8, 6, 1.4, .9)
    nu, gamma, alpha = .04, .07, 2.
    initial_faces = initial_velocity(grid, .28)
    u, v = grid.unpack(initial_faces)
    x, y = grid.coordinates("p")
    theta = .6*np.sin(np.pi*x/grid.lx)*np.sin(2*np.pi*y/grid.ly)
    pressure = .11*np.cos(np.pi*x/grid.lx)*np.cos(np.pi*y/grid.ly)
    # Independent heat and feedback loads. For velocity advection and
    # diffusion, reuse the established, unmodified MAC Navier–Stokes block.
    velocity_model = MACNavierStokes(grid, nu)
    nonlinear_velocity = velocity_model.nonlinear(initial_faces)
    rate_velocity = initial_faces + nu*velocity_model.apply_K(initial_faces)
    gradient = velocity_model.apply_G(pressure)
    buoyancy = _buoyancy(grid, theta)
    rate_theta = -.5*theta+gamma*(_thermal_matrix(grid) @ theta.ravel()).reshape(theta.shape)
    advection_theta = _advected_temperature(grid, u, v, theta)
    stratification = alpha*(v[:-1, :]+v[1:, :])/2
    # Exact in time on this grid: u(t)=exp(t) u0 and theta(t)=exp(-t/2) theta0.
    model = MACBoussinesq(
        grid, nu=nu, gamma=gamma, alpha=alpha,
        force=lambda t: (np.exp(t)*rate_velocity + np.exp(2*t)*nonlinear_velocity
                         - np.exp(-t/2)*buoyancy+(1+t)*gradient),
        heat_source=lambda t: np.exp(-t/2)*rate_theta + np.exp(t/2)*advection_theta
                              + np.exp(t)*stratification,
    )
    initial = BoussinesqState(0., u, v, temperature=theta)
    original_temperature = theta.copy()
    scheme = make_scheme(name, gamma=1.6)
    terminal = .4
    exact = np.r_[np.exp(terminal)*initial_faces, np.exp(-terminal/2)*theta.ravel()]
    errors = []
    for n in (8, 16, 32):
        dt = terminal/n
        steps = (step_sizes(terminal, dt=dt) if mode == "fixed"
                 else step_sizes(terminal, steps=[.75*dt, 1.25*dt]*(n//2)))
        run = integrate(model, scheme, initial, steps, snapshots=[0., terminal])
        assert run.status == "complete", run.error
        np.testing.assert_allclose(run.snapshot_times, [0., terminal], rtol=0., atol=5e-16)
        difference = model.vector(run.final) - exact
        errors.append([grid.norm(difference[:grid.size]),
                       np.sqrt(grid.area)*np.linalg.norm(difference[grid.size:])])
        assert max(stage.residual for stage in run.final_stages) < 1e-10
        assert max(stage.divergence_inf for stage in run.final_stages) < 1e-10
        assert max(stage.scalar_residual for stage in run.final_stages) < 1e-10
        assert all(len(stage.corrections) == scheme_info(name).n_corrections for stage in run.final_stages)
    rates = np.log2(np.array(errors[:-1])/errors[1:])
    assert np.min(rates) > scheme_info(name).order-.25, (errors, rates)
    np.testing.assert_array_equal(initial.temperature, original_temperature)


def test_coupled_continuous_manufactured_solution_converges_in_space() -> None:
    nu, gamma, alpha, amplitude = .08, .13, 1.4, .16
    terminal = .05
    errors = []
    for nx, ny in ((8, 6), (16, 12), (32, 24)):
        grid = MACGrid(nx, ny, 1.3, .8)
        kx, ky = np.pi/grid.lx, np.pi/grid.ly
        x, y = grid.coordinates("p")
        xv, yv = grid.coordinates("v")
        profile = np.sin(kx*x)*np.sin(ky*y)
        dx = kx*np.cos(kx*x)*np.sin(ky*y)
        dy = ky*np.sin(kx*x)*np.cos(ky*y)
        base_u = amplitude*ky*np.sin(kx*x)**2*np.sin(2*ky*y)
        base_v = -amplitude*kx*np.sin(2*kx*x)*np.sin(ky*y)**2
        base_buoyancy = .4*(np.sin(kx*xv)*np.sin(ky*yv))[1:-1, :].ravel()

        def body_force(t: float) -> Array:
            result = forcing(grid, nu, amplitude, t)
            result[grid.nu:] -= np.cos(t)*base_buoyancy
            return result

        def heat_source(t: float) -> Array:
            a, b = np.exp(-t), .4*np.cos(t)
            return ((-.4*np.sin(t)+gamma*(kx*kx+ky*ky)*b)*profile
                    + a*b*(base_u*dx+base_v*dy) + alpha*a*base_v)

        model = MACBoussinesq(grid, nu=nu, gamma=gamma, alpha=alpha,
                              force=body_force, heat_source=heat_source)
        u, v = grid.unpack(initial_velocity(grid, amplitude))
        initial = BoussinesqState(0., u, v, temperature=.4*profile)
        run = integrate(model, make_scheme("sdirk3_mrsav"), initial, step_sizes(terminal, dt=.0025))
        assert run.status == "complete", run.error
        velocity, _ = exact_fields(grid, nu, amplitude, terminal)
        temperature = .4*np.cos(terminal)*profile
        errors.append([grid.norm(model.vector(run.final)[:grid.size]-velocity),
                       np.sqrt(grid.area)*np.linalg.norm(run.final.temperature-temperature)])
    rates = np.log2(np.array(errors[:-1])/errors[1:])
    assert np.min(rates) > 1.7, (errors, rates)


def test_active_sav_correction_balances_joint_stage_work() -> None:
    grid = MACGrid(8, 6, 1.4, .9)
    evaluated: list[Array] = []

    class RecordingModel(MACBoussinesq):
        def nonlinear(self, velocity: Array) -> Array:
            evaluated.append(velocity.copy())
            return super().nonlinear(velocity)

    model = RecordingModel(grid, nu=.04, gamma=.09, alpha=2.)
    u, v = grid.unpack(initial_velocity(grid, .35))
    x, y = grid.coordinates('p')
    temperature = 3*np.sin(np.pi*x/grid.lx)*np.sin(2*np.pi*y/grid.ly)
    initial = BoussinesqState(0., u, v, temperature=temperature)
    dt, damping = .4, 1.6
    trial = make_scheme('sdirk3_mrsav', gamma=damping).step(model, initial, dt)
    fields = [*evaluated, model.vector(trial.state)]
    r = [initial.r, *(stage.r for stage in trial.stages)]
    assert len(fields) == len(r) == 5
    factors = [stage.frozen_factor*(1.-stage.r) for stage in trial.stages]
    assert max(abs(g-1.) for g in factors) > 1e-3
    assert max(stage.scalar_residual for stage in trial.stages) < 1e-12

    # Sum the four original increment equations tested by their current stage.
    # Only diffusion and scalar damping remain when the SAV work cancels.
    energy_change = (model.inner(fields[4], fields[4])+(r[4]-1.)**2
                     - model.inner(fields[0], fields[0])-(r[0]-1.)**2)
    increments = diffusive_work = 0.
    for i in range(1, 5):
        change = fields[i]-fields[i-1]
        increments += model.inner(change, change)+(r[i]-r[i-1])**2
        for j in range(1, i+1):
            diffusive_work += D[i-1, j-1]*(
                model.nu*model.inner(model.apply_K(fields[j]), fields[i])
                + damping*r[j]*(r[i]-1.)
            )
    assert abs(energy_change+increments+2*dt*diffusive_work) < 2e-12
