"""Independent MAC and evolution checks for a channel with nonzero wall flux."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.linalg import expm

from solver.channel.grid import ChannelGrid
from solver.channel.mhd import ChannelMHD
from solver.integrate import integrate, step_sizes
from solver.schemes.sdirk3 import SDIRK3


def test_discrete_potential_field_stays_at_rest_with_through_wall_flux():
    grid = ChannelGrid(16, 10, 2*np.pi, 2.)
    model = ChannelMHD(grid, kappa=1., beta=1., epsilon=0.005, Q=0.3, drive=0.)
    initial = model.initial()
    a = model.magnetic_potential(initial.alpha)
    # With this wall mode, the exact homogeneous second difference has cosh
    # eigenfunction in y, with the finite-difference rather than continuum rate.
    theta = 2*np.arcsinh(grid.hy/grid.hx*np.sin(grid.hx/2))
    j = np.arange(grid.ny+1)-grid.ny/2
    x = grid.hx*np.arange(grid.nx+1)
    np.testing.assert_allclose(a, np.cosh(theta*j[:, None])/np.cosh(theta*grid.ny/2)*np.sin(x),
                               rtol=0., atol=2e-14)
    bx, bz = model.magnetic_field(initial.alpha)
    x_mid = grid.hx*(np.arange(grid.nx)+0.5)
    wall = 2*np.sin(grid.hx/2)/grid.hx*np.cos(x_mid)
    np.testing.assert_allclose(bz[[0, -1]], np.stack([wall, wall]), rtol=0., atol=5e-15)
    direct_div = np.diff(bx, axis=1)/grid.hx + np.diff(bz, axis=0)/grid.hy
    assert np.max(np.abs(direct_div)) < 5e-15
    result = integrate(model, SDIRK3(), initial, step_sizes(0.1, dt=0.02))
    assert result.status == 'complete', result.error
    assert np.max(np.abs(result.final.u)) < 1e-13
    assert np.max(np.abs(result.final.v)) < 1e-13
    np.testing.assert_allclose(model.magnetic_potential(result.final.alpha), a, rtol=0., atol=1e-13)


def test_streamwise_uniform_magnetic_mode_has_exact_diffusive_decay():
    grid = ChannelGrid(10, 8, 2*np.pi, 2.)
    beta = 2.
    model = ChannelMHD(grid, kappa=1., beta=beta, epsilon=0.005, Q=0.5, drive=0., wall_amplitude=0.)
    sine = np.sin(np.pi*np.arange(1, grid.ny)/grid.ny)
    alpha = np.broadcast_to(sine[:, None], (grid.ny-1, grid.nx)).copy()
    initial = replace(model.initial(), alpha=alpha)
    lam = 4*np.sin(np.pi/(2*grid.ny))**2/grid.hy**2
    np.testing.assert_allclose(model.current(alpha), lam*alpha, atol=2e-14)
    T = 0.4
    exact = np.exp(-lam*T/beta)*alpha
    errors = []
    for dt in (0.04, 0.02, 0.01):
        result = integrate(model, SDIRK3(), initial, step_sizes(T, dt=dt))
        assert result.status == 'complete', result.error
        assert np.max(np.abs(result.final.u)) < 1e-12
        assert np.max(np.abs(result.final.v)) < 1e-12
        errors.append(np.max(np.abs(result.final.alpha-exact)))
    assert errors[-1] < 2e-8
    assert min(errors[0]/errors[1], errors[1]/errors[2]) > 7


@pytest.mark.parametrize('workers', [None, 1, 4])
def test_batched_shifted_mhd_recovers_independent_field_and_pressure_modes(workers: int | None) -> None:
    grid = ChannelGrid(12, 8, 2*np.pi, 2.)
    model = ChannelMHD(grid, kappa=1., beta=2., epsilon=.05, Q=.5, drive=0., workers=workers)
    j = np.arange(1, grid.ny)
    i = np.arange(grid.nx)
    x = 2*np.pi*i/grid.nx
    pressures = [np.broadcast_to(np.sin(x), (grid.ny, grid.nx)),
                 (j.size/2-np.arange(grid.ny)[:, None]) * (-1.)**i]
    modes = [(1, 0), (3, 2)]
    alphas = [np.sin(ky*np.pi*j[:, None]/grid.ny)*np.cos(kx*x) for ky, kx in modes]
    for shift in (.01, .07, .01):
        loads = []
        for (ky, kx), alpha, pressure in zip(modes, alphas, pressures):
            eigenvalue = 4*((np.sin(ky*np.pi/(2*grid.ny))/grid.hy)**2
                           + (np.sin(kx*np.pi/grid.nx)/grid.hx)**2)
            rhs_alpha = (1.+shift*(model.eta/model.nu)*eigenvalue)*alpha
            loads.append(model.apply_G(pressure) + np.r_[np.zeros(grid.size), rhs_alpha.ravel()])
        results = model.solve_columns(loads, mass=1., viscosity=shift)
        for result, alpha, pressure in zip(results, alphas, pressures, strict=True):
            np.testing.assert_allclose(result.velocity[:grid.size], 0., atol=2e-13)
            np.testing.assert_allclose(result.velocity[grid.size:], alpha.ravel(), atol=2e-13)
            np.testing.assert_allclose(result.pressure, pressure, atol=2e-13)
            assert result.divergence_inf < 2e-13


def test_pressure_startup_with_zero_magnetic_field_matches_poiseuille_reference():
    grid = ChannelGrid(10, 8, 2*np.pi, 2.)
    viscosity = 0.06
    model = ChannelMHD(grid, kappa=1., beta=1., epsilon=viscosity, Q=0.5, wall_amplitude=0.)
    # Independent exact-in-time 1D MAC startup: odd reflection at each wall.
    K = np.diag([3.]+[2.]*(grid.ny-2)+[3.])
    K -= np.eye(grid.ny, k=1)+np.eye(grid.ny, k=-1)
    K /= grid.hy**2
    T = 0.4
    steady = np.linalg.solve(viscosity*K, np.ones(grid.ny))
    exact = steady-expm(-T*viscosity*K)@steady
    result = integrate(model, SDIRK3(), model.initial(), step_sizes(T, dt=0.01))
    assert result.status == 'complete', result.error
    np.testing.assert_allclose(result.final.u, np.broadcast_to(exact[:, None], result.final.u.shape),
                               rtol=0., atol=3e-7)
    assert np.max(np.abs(result.final.v)) < 1e-12
    diagnostics = result.diagnostics[-1]
    assert diagnostics['mean_flow_rate'] == pytest.approx(grid.hy*np.sum(exact), abs=3e-7)
    assert diagnostics['mean_viscous_x'] == pytest.approx(-np.mean(viscosity*K@exact), abs=3e-7)
    assert diagnostics['mean_lorentz_x'] == 0.
    assert diagnostics['core_magnetic_energy'] == 0.


def test_magnetic_induction_direction_and_nonlinear_work_cancellation():
    grid = ChannelGrid(24, 16, 2*np.pi, 2.)
    beta, Q = 1.4, 0.5
    model = ChannelMHD(grid, kappa=1., beta=beta, epsilon=0.005, Q=Q, drive=0.)
    initial = model.initial()
    z_faces = (np.arange(grid.ny)+0.5)*grid.hy-1.
    u = np.broadcast_to((1-z_faces**2)[:, None], initial.u.shape).copy()
    state = replace(initial, u=u)
    dt = 1e-6
    z = grid.hy*np.arange(1, grid.ny)-1.
    x = grid.hx*np.arange(grid.nx)
    deriv = -(1-z[:, None]**2)*np.cosh(z[:, None])/np.cosh(1.)*np.cos(x)/beta
    advanced = SDIRK3().step(model, state, dt).state
    np.testing.assert_allclose(advanced.alpha/dt, deriv, rtol=0., atol=0.01)
    # Prescribe an independent magnetic perturbation for nonzero current and
    # a nonzero cross term with the background field; the nonlinear model
    # has zero total physical work, not zero work in either field alone.
    alpha = np.asarray((1-z[:, None]**2)*np.cos(x), dtype=np.float64)
    vector = model.vector(replace(state, alpha=alpha))
    load = model.nonlinear(vector)
    velocity_only = model.vector(state)
    assert abs(model.inner(velocity_only, load)) > 0.1
    assert abs(model.inner(vector, load)) < 1e-11
