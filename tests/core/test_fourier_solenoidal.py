"""Analytic transverse coordinates, physical Fourier synthesis and load splitting."""

import numpy as np
import pytest

from solver.fourier import FourierSpace
from solver.fourier.solenoidal import SolenoidalBasis


@pytest.mark.parametrize('nx,ny', [(18, 17), (19, 16)])
def test_single_coordinate_orientation_means_and_parseval(nx, ny):
    space = FourierSpace(nx, ny, lx=np.pi, ly=2*np.pi)
    basis = SolenoidalBasis(space)
    x, y = space.x, space.y
    # Rotated gradient of sin(4x-3y) + cos(2y) + sin(2x), plus two independent means.
    wave = np.cos(4*x-3*y)
    physical = np.stack((.25+3*wave+2*np.sin(2*y), -.75+4*wave+2*np.cos(2*x)))
    full = space.to_spectral(physical)
    before = full.copy()
    z = basis.compress(full)
    assert z.shape == (1, *space.spectral_shape)
    expected = np.zeros_like(z)
    expected[0, 0, 0] = .25-.75j
    expected[0, -3, 2] = -2.5j
    expected[0, [2, -2], 0] = 1.
    expected[0, 0, 1] = -1j
    np.testing.assert_allclose(z, expected, rtol=0., atol=4e-15)
    np.testing.assert_array_equal(full, before)
    np.testing.assert_allclose(basis.expand(z), full, rtol=0., atol=4e-15)
    assert space.inner(z, z) == pytest.approx(space.area*np.mean(np.sum(physical**2, axis=0)),
                                               rel=2e-15)


def test_batched_load_split_recovers_gradient_and_rejects_it_as_a_state():
    space = FourierSpace(21, 18, lx=np.pi, ly=2*np.pi)
    basis = SolenoidalBasis(space)
    x, y = space.x, space.y
    pressure = np.sin(2*x+3*y)
    gradient = np.stack((2*np.cos(2*x+3*y), 3*np.cos(2*x+3*y)))
    field = np.stack((.1+np.sin(4*y), -.6+np.cos(2*x)))
    # One bad vector in the final batch position must not be concealed by the others.
    fields = np.stack([[field, -field], [2*field, field]])
    loads = fields.copy()
    loads[-1, -1] += gradient
    rhs = space.to_spectral(loads)
    with pytest.raises(ValueError):
        basis.compress(rhs)
    ref = np.zeros((2, 2, *space.shape))
    ref[-1, -1] = pressure
    z, p = basis.split_load(rhs)
    assert z.shape == (2, 2, 1, *space.spectral_shape)
    assert p.shape == (2, 2, *space.spectral_shape)
    np.testing.assert_array_equal(p[..., 0, 0], 0.)
    np.testing.assert_allclose(space.to_physical(p), ref, rtol=0., atol=4e-15)
    transverse = basis.expand(z)
    np.testing.assert_allclose(transverse, space.to_spectral(fields), atol=2e-15, rtol=0.)
    np.testing.assert_allclose(transverse+space.gradient(p), rhs, atol=2e-15, rtol=0.)


def test_highest_retained_waves_agree_with_projection_and_cancel_off_grid():
    space = FourierSpace(24, 21, 3., 5.)
    basis = SolenoidalBasis(space)
    rng = np.random.default_rng(653)
    rhs = space.to_spectral(rng.standard_normal((2, *space.shape)))
    z, _ = basis.split_load(rhs)
    expanded = basis.expand(z)
    np.testing.assert_allclose(expanded, space.project(rhs), rtol=0., atol=3e-16)
    assert np.abs(z[0, -6, 7]) > 1.e-5
    np.testing.assert_allclose(basis.compress(expanded), z, rtol=0., atol=2e-16)
    # Synthesize both derivatives separately at non-collocation points.
    kx = 2*np.pi*np.fft.rfftfreq(space.nx, space.lx/space.nx)
    ky = 2*np.pi*np.fft.fftfreq(space.ny, space.ly/space.ny)
    phase = np.exp(1j*(rng.uniform(0., space.lx, (30, 1, 1))*kx
                       + rng.uniform(0., space.ly, (30, 1, 1))*ky[:, None]))
    phase[..., 1:-1] *= 2  # x Nyquist is outside the strict band
    ux = np.sum(phase*(1j*kx*expanded[0]), axis=(1, 2)).real
    vy = np.sum(phase*(1j*ky[:, None]*expanded[1]), axis=(1, 2)).real
    assert np.max(np.abs(ux)) > 1.
    np.testing.assert_allclose(ux+vy, 0., rtol=0., atol=1e-14)


def test_reject_invalid_coordinates_before_projection_or_reconstruction():
    space = FourierSpace(18, 15)
    basis = SolenoidalBasis(space)
    for operation, components in ((basis.compress, 2), (basis.split_load, 2), (basis.expand, 1)):
        with pytest.raises(ValueError):
            operation(np.zeros((3, *space.spectral_shape), complex))
        # Unpaired y coefficient on x=0, cutoff in x, cutoff in y, nonfinite interior.
        for j, i, value in ((1, 0, 1j), (0, 6, 1.), (5, 1, 1.), (1, 1, np.nan)):
            bad = np.zeros((2, components, *space.spectral_shape), complex)
            bad[-1, 0, j, i] = value
            with pytest.raises(ValueError):
                operation(bad)
    for tol in (-1., np.nan, np.inf):
        with pytest.raises(ValueError):
            basis.compress(np.zeros((2, *space.spectral_shape), complex), tolerance=tol)


def test_conjugacy_tolerance_uses_the_scale_of_each_field():
    s = FourierSpace(16, 16)
    basis = SolenoidalBasis(s)
    full = np.zeros((2, 2, *s.spectral_shape), complex)
    full[0, 0, 0, 0] = 1e4
    full[0, 0, 1, 0] = 1e-9
    z = basis.compress(full)
    np.testing.assert_allclose(basis.expand(z), full, rtol=0., atol=1e-20)
    z[1, 0, 1, 0] = 1e-9
    with pytest.raises(ValueError, match='real'):
        basis.expand(z)
