"""Numerical contracts of the public model selectors, including CPU-only failures."""
import sys

import numpy as np
import pytest

from solver import fem, fourier, fourier_legendre, mac, spectral
from solver.mac.grid import MACGrid
from solver.mac.wall_stokes import WallReducedStokes
from solver.schemes.sdirk3_mrsav import SDIRK3MRSAV
from solver.spectral.assembly import Space


def test_mac_keeps_stokes_backend_and_constant_face_force():
    grid = MACGrid(8, 8)
    stokes = WallReducedStokes(grid)
    force = np.arange(grid.size, dtype=float)
    model = mac.create_model(grid, nu=.01, stokes_backend=stokes, force=force)
    assert model.backend is stokes
    force.fill(0.)
    np.testing.assert_array_equal(model.force(.5), np.arange(grid.size, dtype=float))


def test_fem_gradient_force_recovers_zero_mean_pressure():
    model = fem.create_model(fem.Space(4, 4), nu=.01)
    gradient = model.project(lambda x, y: (1., 0.))
    solution = model.solve(gradient, mass=0., viscosity=model.nu)
    np.testing.assert_allclose(solution.velocity, 0., atol=1.e-11)
    np.testing.assert_allclose(solution.pressure, model.pressure_basis.doflocs[0]-.5,
                               rtol=0., atol=1.e-11)


def test_closed_fem_never_fixes_the_inlet_and_outlet_of_a_cylinder():
    cylinder = fem.CylinderSpace(.5)
    for backend in ('cpu', 'cuda'):
        with pytest.raises(TypeError, match='OpenFlowModel'):
            fem.create_model(cylinder, nu=.01, backend=backend)


def test_fourier_constant_acceleration_and_independent_mhd_diffusion():
    space = fourier.FourierSpace(16, 16)
    force = np.zeros((2, *space.spectral_shape), dtype=complex)
    force[0, 0, 0] = 2.
    model = fourier.create_model(space, equation='ns', nu=.01, force=force)
    state = model.state(0., model.zero_velocity())
    trial = SDIRK3MRSAV().step(model, state, .01)
    np.testing.assert_allclose(trial.state.u, .02, rtol=0., atol=1.e-13)
    mhd = fourier.create_model(space, equation='mhd', nu=.01, eta=.03)
    assert (mhd.nu, mhd.eta) == (.01, .03)


def test_legendre_solver_selection_and_channel_basis_reuse():
    model = spectral.create_model(Space(8), equation='solenoidal', nu=.01, linear_solver='woodbury')
    assert model.linear_solver == 'woodbury'
    channel = fourier_legendre.create_model(fourier_legendre.ChannelSpace(2, 8),
                                            beta=2., epsilon=.01, Q=.5)
    assert (channel.nu, channel.eta) == (.01, .5)
    assert fourier_legendre.create_model(channel, backend='cpu') is channel


def test_invalid_choices_never_fall_back_to_a_different_model(monkeypatch):
    grid = MACGrid(8, 8)
    with pytest.raises(ValueError):
        mac.create_model(grid, nu=.01, backend='auto')
    with pytest.raises(ValueError):
        fourier.create_model(fourier.FourierSpace(16, 16), equation='unknown', nu=.01)
    with pytest.raises(ValueError):
        spectral.create_model(Space(8), equation='unknown', nu=.01)
    monkeypatch.setitem(sys.modules, 'cupy', None)
    with pytest.raises((TypeError, ValueError)):
        mac.create_model(grid, nu=.01, backend='cuda', force=lambda t: np.zeros(grid.size))
    with pytest.raises(RuntimeError):
        mac.create_model(grid, nu=.01, backend='cuda')
