"""Fourth-order time integration of a resolved, coupled periodic Alfvén mode."""
import h5py
import numpy as np
import pytest
from scipy.linalg import expm

from run_support.records import save_result
from solver.fourier import FourierMHD, FourierSpace
from solver.integrate import integrate
from solver.schemes.registry import make_scheme, scheme_info


@pytest.mark.parametrize('name', ['sdirk74', 'sdirk74_mrsav'])
def test_coupled_wave_and_stage_storage(name, tmp_path):
    space = FourierSpace(16, 16, fft_workers=1)
    model = FourierMHD(space, .03, .05)
    x = space.x
    fields = np.array([[0*x+.7, np.cos(2*x)], [0*x+.45, .5*np.sin(2*x)]])
    initial = model.state(0., space.to_spectral(fields))
    # Transport by the two mean fields and distinct diffusion on mode k=2.
    matrix = np.array([[-.12-1.4j, .9j], [.9j, -.20-1.4j]])
    amplitudes = expm(matrix) @ [1., -.5j]
    exact = np.real(amplitudes[:, None, None]*np.exp(2j*x))
    errors = []
    for n in (16, 32, 64):
        result = integrate(model, make_scheme(name, gamma=1000.), initial, [1/n]*n)
        assert result.status == 'complete', result.error
        state = result.final
        np.testing.assert_allclose(state.u, .7, atol=1e-13, rtol=0.)
        np.testing.assert_allclose(state.magnetic[0], .45, atol=1e-13, rtol=0.)
        diff = np.array([state.v, state.magnetic[1]]) - exact
        errors.append(np.sqrt(space.area*np.mean(diff**2, axis=(1, 2))))
    rates = np.log2(np.array(errors[:-1])/errors[1:])
    np.testing.assert_allclose(rates, 4., rtol=0., atol=.12)
    path = tmp_path/'results.h5'
    save_result(path, result, {}, n_stages=scheme_info(name).n_stages, include_stage_pressure=False)
    with h5py.File(path) as data:
        count = scheme_info(name).n_corrections
        assert data['corrections/values'].shape == (n, 7, 3)
        assert np.all(data['corrections/count'][:] == count)
        assert np.max(data['stages/residual'][:]) < 1e-12
        assert np.max(data['stages/scalar_residual'][:]) < 1e-12
        if count:
            assert np.max(np.abs(data['stages/r'][:])) > 1e-9
            np.testing.assert_array_equal(data['corrections/values'][:, :, -1], data['stages/r'][:])
        else:
            assert np.isnan(data['corrections/values'][:]).all()
