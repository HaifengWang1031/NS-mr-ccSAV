"""Spatial accuracy and pressure robustness of the clamped-curl Stokes space."""

import numpy as np
from numpy.polynomial import Legendre
from numpy.polynomial.legendre import legder, legval

from solver.spectral.assembly import Space
from solver.spectral.solenoidal import SolenoidalStokes
from solver.spectral.stokes import SpectralStokes
from tests.references.mac import _expressions


def test_shifted_stokes_converges_spectrally_with_full_divergence_and_no_slip():
    # psi = sin²(pi*x/lx) sin²(pi*y/ly), p = cos(pi*x/lx) cos(pi*y/ly).
    # The independent symbolic reference supplies -nu*Delta u + grad p at t=0.
    lx, ly, nu, mass = 1.3, .8, .1, 1.
    u, v, _, fx, _, fy, *_ = _expressions(lx, ly, nu)
    nodes = np.linspace(-1., 1., 73)
    x, y = np.meshgrid((nodes+1)*lx/2, (nodes+1)*ly/2, indexing='ij')
    exact = np.stack((u(x, y, 0.), v(x, y, 0.)))
    errors = []
    for n in (8, 12, 16, 20):
        space = Space(n, lx, ly)
        solver = SolenoidalStokes(space)
        bx = space.load(lambda x, y: mass*u(x, y, 0.) + fx(x, y, 0.), extra=10)
        by = space.load(lambda x, y: mass*v(x, y, 0.) + fy(x, y, 0.), extra=10)
        load = np.concatenate((bx.ravel(), by.ravel()))
        velocity = solver.solve_loads(load[:, None], mass=mass, viscosity=nu)[:, 0]
        assert np.max(np.abs(solver.D @ velocity)) < 1e-11

        # Evaluate L_k - L_{k+2} and its derivative independently on a grid including all walls.
        basis = np.eye(n+2, n) - np.eye(n+2, n, k=-2)
        phi, dphi = legval(nodes, basis), legval(nodes, legder(basis))
        cx, cy = velocity.reshape(2, n, n)
        field = np.stack((phi.T @ cx @ phi, phi.T @ cy @ phi))
        divergence = (2/lx)*(dphi.T @ cx @ phi) + (2/ly)*(phi.T @ cy @ dphi)
        assert np.max(np.abs(divergence)) < 1e-11
        assert np.max(np.abs(field[:, [0, -1], :])) < 1e-13
        assert np.max(np.abs(field[:, :, [0, -1]])) < 1e-13
        errors.append(np.max(np.abs(field - exact)))

    assert errors[1] < .01*errors[0] and errors[2] < .01*errors[1], errors
    assert errors[3] < 1e-11, errors


def test_pressure_gradient_outside_the_weak_pressure_space_leaves_velocity_zero():
    # For a pure pressure gradient the exact velocity vanishes at either degree.
    n = 8
    space = Space(n, 3., 1.)
    loads = []
    for degree in (n-1, n):
        dp = Legendre.basis(degree).deriv()
        loads.append(space.load(lambda x, y: (2/space.lx)*dp(2*x/space.lx-1), extra=8))
    zeros = [np.zeros_like(b) for b in loads]
    rhs = np.column_stack([np.stack((bx, by)).ravel() for bx, by in zip(loads, zeros, strict=True)])
    strong = SolenoidalStokes(space).solve_loads(rhs, mass=1., viscosity=.01)
    np.testing.assert_allclose(strong, 0., atol=1e-11)

    # The weak solver balances L_{n-1} exactly. L_n escapes its continuity test.
    weak = SpectralStokes(space)
    low, high = weak.solve_columns(loads, zeros, mass=1., viscosity=.01)
    assert space.l2_norm(low.velocity_x) + space.l2_norm(low.velocity_y) < 1e-11
    assert space.l2_norm(high.velocity_x) > 1e-3
    residual = weak.divergence_x @ high.velocity_x.ravel() + weak.divergence_y @ high.velocity_y.ravel()
    assert np.max(np.abs(residual)) < 1e-11
    assert high.divergence_inf > 1e-3
