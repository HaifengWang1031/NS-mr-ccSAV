"""Two-layer QG checks with analytic modes and an independent Galerkin reference."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from solver.adaptivity import IController, PIController, ScalarErrorControl, integrate_adaptive
from solver.fourier import FourierQG, FourierSpace
from solver.integrate import integrate
from solver.schemes import IMEXEuler, IMEXEulerMRSAV, make_scheme


F, BETA, R_T, R_M = 1.25, .55, .35, .21
EULER_SCHEMES = [IMEXEuler(), IMEXEulerMRSAV(gamma=1.7)]
FILTER_CUTOFF, FILTER_STRENGTH = 2.5, .25


def _psi(state):
    return np.stack((state.psi1, state.psi2))


@pytest.mark.parametrize('scheme', EULER_SCHEMES, ids=lambda scheme: scheme.name)
@pytest.mark.parametrize('layer_sign', [1, -1], ids=['barotropic', 'baroclinic'])
def test_rossby_mode_has_correct_phase_and_pv(scheme, layer_sign):
    space = FourierSpace(12, 10, lx=3., ly=4.)
    model = FourierQG(space, deformation_radius=1/np.sqrt(F), beta=BETA)
    kx, ky = 2*np.pi/space.lx, 4*np.pi/space.ly
    wave = np.exp(1j*(kx*space.x+ky*space.y))
    # Input contains the exact 2/3 cutoff, which must be dropped before products.
    initial = model.initial(wave.real+np.cos(4*kx*space.x), layer_sign*wave.real)
    step, count = .04, 3
    result = integrate(model, scheme, initial, [step]*count)
    assert result.status == 'complete', result.error
    eigenvalue = kx*kx+ky*ky+(1-layer_sign)*F
    expected = (wave*(1-1j*step*BETA*kx/eigenvalue)**-count).real
    final = result.final
    np.testing.assert_allclose(_psi(final), [expected, layer_sign*expected], atol=2e-13, rtol=0.)
    np.testing.assert_allclose([final.q1, final.q2], -eigenvalue*np.stack([expected, layer_sign*expected]),
                               atol=5e-13, rtol=0.)
    assert abs(final.r) < 1e-13  # A single aligned wave has no nonlinear work.
    assert result.final_stages[0].pressure.size == 0


@pytest.mark.parametrize('scheme', EULER_SCHEMES, ids=lambda scheme: scheme.name)
def test_only_common_mean_is_gauge_and_layer_difference_relaxes(scheme):
    space = FourierSpace(10, 9)
    tau_eq = .65
    model = FourierQG(space, deformation_radius=1/np.sqrt(F), beta=BETA, r_t=R_T, r_m=R_M,
                      tau_eq=np.full(space.ny, tau_eq))
    initial = model.initial(np.full(space.shape, 4.8), np.full(space.shape, 4.1))
    np.testing.assert_allclose(_psi(initial).mean(axis=(1, 2)), [.35, -.35], atol=2e-15, rtol=0.)
    step, count = .15, 5
    result = integrate(model, scheme, initial, [step]*count, snapshots=[0., step*count])
    assert result.status == 'complete', result.error
    expected = tau_eq+(.7-tau_eq)*(1+step*R_T)**-count
    final = result.final
    np.testing.assert_allclose(final.psi1, .5*expected, atol=2e-15, rtol=0.)
    np.testing.assert_allclose(final.psi2, -.5*expected, atol=2e-15, rtol=0.)
    np.testing.assert_allclose(final.q1, -F*expected, atol=2e-15, rtol=0.)
    np.testing.assert_allclose(final.q2, F*expected, atol=2e-15, rtol=0.)
    np.testing.assert_array_equal(_psi(result.snapshots[-1]), _psi(final))


@pytest.mark.parametrize('grid', [(16, 16), (24, 20)])
def test_continuous_filter_preserves_low_modes_and_damps_high_modes_at_a_fixed_rate(grid):
    space = FourierSpace(*grid)
    # Collinear waves have zero Jacobian in both layers. The middle mode is
    # exactly at the physical cutoff on both grids.
    phase = space.x+space.y
    low = np.stack((.2+.3*np.cos(phase), -.2+.1*np.cos(2*phase)))
    amplitude = np.array([.4, -.1])
    high = amplitude[:, None, None]*np.cos(3*phase)
    model = FourierQG(space, deformation_radius=1/np.sqrt(F), filter_cutoff=2*np.sqrt(2.),
                      filter_strength=.75)
    steps = [.07, .03, .11]
    result = integrate(model, IMEXEulerMRSAV(), model.initial(*(low+high)), steps)
    assert result.status == 'complete', result.error
    # 0.75*(3*sqrt(2) - 2*sqrt(2))**4 = 3. No step-end exponential is applied.
    rate = 3.
    factor = np.prod([1./(1.+rate*h) for h in steps])
    np.testing.assert_allclose(_psi(result.final), low+factor*high, atol=2e-14, rtol=0.)
    pv = -18*amplitude-F*(amplitude[0]-amplitude[1])*np.array([1., -1.])
    expected_rates = .5*rate*factor**2*np.array([-amplitude@pv, pv@pv])
    diagnostics = result.diagnostics[-1]
    np.testing.assert_allclose([diagnostics['filter_energy_dissipation'],
                                diagnostics['filter_enstrophy_dissipation']], expected_rates, rtol=1e-13)


def _filter_rate(k2, enabled):
    return FILTER_STRENGTH*np.maximum(np.sqrt(k2)-FILTER_CUTOFF, 0.)**4 if enabled else 0.


def _energy_norm(samples):
    return np.sqrt(2*np.sum(_area_energies(samples)))


def _mixed_case(filtered=False):
    space = FourierSpace(12, 10)
    x, y = space.x, space.y
    fields = np.stack((.5*np.cos(x)+.3*np.sin(2*y)+.14*np.sin(3*x+y)+.12,
                       -.25*np.cos(x+y)+.28*np.cos(2*x-y)-.08))
    profile = .25+.5*np.sin(y[:, 0])
    model = FourierQG(space, deformation_radius=1/np.sqrt(F), beta=BETA,
                      r_t=R_T, r_m=R_M, tau_eq=profile,
                      filter_cutoff=FILTER_CUTOFF if filtered else None,
                      filter_strength=FILTER_STRENGTH if filtered else 0.)
    return space, model, fields, profile


def _area_energies(fields):
    ny, nx = fields.shape[-2:]
    k2 = np.fft.fftfreq(nx, 1/nx)**2+np.fft.fftfreq(ny, 1/ny)[:, None]**2
    kinetic = .5*np.sum(k2*np.abs(np.fft.fft2(fields, norm='forward'))**2, axis=(-2, -1))
    potential = .5*F*np.mean((fields[0]-fields[1])**2)
    return np.r_[kinetic, potential]


@pytest.mark.parametrize('filtered', [False, True], ids=['unfiltered', 'filtered'])
def test_nonlinear_zero_work_and_euler_sav_energy_budget(filtered):
    space, model, fields, profile = _mixed_case(filtered)
    old = model.initial(*fields, r=.12)
    old_fields = _psi(old)
    load = space.to_physical(model.nonlinear(model.vector(old)))
    assert np.max(np.abs(load)) > .1
    np.testing.assert_allclose(np.mean(old_fields*load, axis=(1, 2)), 0., atol=2e-15, rtol=0.)

    step, gamma = .08, 1.7
    trial = IMEXEulerMRSAV(gamma=gamma).step(model, old, step)
    new = trial.state
    after = _psi(new)
    energy = _area_energies(after)
    tau = after[0]-after[1]
    area = space.lx*space.ly
    work = R_T*F*np.mean(tau*profile[:, None])
    thermal, drag = R_T*F*np.mean(tau**2), 2*R_M*energy[1]
    assert work > .001 and drag > .001
    filter_loss = 0.
    if filtered:
        k2 = np.fft.fftfreq(space.nx, 1/space.nx)**2+np.fft.fftfreq(space.ny, 1/space.ny)[:, None]**2
        z = np.fft.fft2(after, norm='forward')
        filter_loss = np.sum(_filter_rate(k2, True)*(k2*np.sum(np.abs(z)**2, axis=0)
                                                    + F*np.abs(z[0]-z[1])**2))
        assert filter_loss > .001
    scalar_work = area*np.mean(np.sum(after*load, axis=0))
    assert abs(scalar_work) > 1e-3
    assert abs(new.r-old.r+step*(gamma*new.r+scalar_work)) < 2e-14
    old_modified = np.sum(_area_energies(old_fields))+.5*(old.r-1)**2/area
    new_modified = np.sum(energy)+.5*(new.r-1)**2/area
    balance = (new_modified-old_modified+np.sum(_area_energies(after-old_fields))
               +.5*(new.r-old.r)**2/area+step*(thermal+drag+filter_loss-work+gamma*new.r*(new.r-1)/area))
    assert abs(balance) < 2e-14
    diagnostics = model.diagnostics(new)
    assert diagnostics.get('filter_energy_dissipation', 0.) == pytest.approx(filter_loss, abs=2e-14)
    np.testing.assert_allclose([diagnostics[name] for name in
                                ('kinetic_1', 'kinetic_2', 'potential', 'total_energy', 'modified_energy',
                                 'thermal_input', 'thermal_dissipation', 'bottom_drag_dissipation')],
                               [*energy, np.sum(energy), new_modified, work, thermal, drag],
                               atol=2e-14, rtol=0.)
    assert max(diagnostics['divergence_1_inf'], diagnostics['divergence_2_inf']) < 1e-12
    assert trial.stages[0].residual < 1e-12 and trial.stages[0].scalar_residual < 1e-12


def _galerkin_reference(fields, profile, end, filtered=False):
    """Full signed Fourier convolution, with exact mode sums and no QG calls."""
    ny, nx = fields.shape[-2:]
    mx, my = (nx-1)//3, (ny-1)//3
    modes = [(i, j) for j in range(-my, my+1) for i in range(-mx, mx+1)]
    index = {mode: i for i, mode in enumerate(modes)}
    kx, ky = np.array(modes).T
    k2 = kx*kx+ky*ky
    ix, iy = kx % nx, ky % ny
    triads = [(index[(px+qx, py+qy)], p, q, py*qx-px*qy)
              for p, (px, py) in enumerate(modes) for q, (qx, qy) in enumerate(modes)
              if (px+qx, py+qy) in index and py*qx != px*qy]
    target, left, right, cross = np.array(triads).T
    pv_map = -(k2[:, None, None]*np.eye(2)+F*np.array([[1, -1], [-1, 1]]))
    inverse_pv_map = np.linalg.pinv(pv_map, hermitian=True)
    rate = _filter_rate(k2, filtered)
    thermal_eq = np.fft.fft(profile, norm='forward')[iy]*(kx == 0)

    def jacobian(psi, pv):
        result = np.zeros_like(pv)
        np.add.at(result, (slice(None), target), cross*psi[:, left]*pv[:, right])
        return result

    def rhs(_time, pv):
        q = pv.reshape(2, -1)
        psi = np.einsum('kij,jk->ik', inverse_pv_map, q)
        tendency = -jacobian(psi, q)-1j*BETA*kx*psi-rate*q
        relax = R_T*F*(psi[0]-psi[1]-thermal_eq)
        tendency[0] += relax
        tendency[1] += R_M*k2*psi[1]-relax
        return tendency.ravel()

    def samples(values):
        full = np.zeros(fields.shape, dtype=complex)
        full[:, iy, ix] = values
        return np.fft.ifft2(full, norm='forward').real

    psi = np.fft.fft2(fields, norm='forward')[:, iy, ix]
    pv = np.einsum('kij,jk->ik', pv_map, psi)
    endpoints = []
    for max_step in (np.inf, end/16):
        ref = solve_ivp(rhs, (0., end), pv.ravel(), method='DOP853',
                        rtol=2e-13, atol=2e-14, max_step=max_step)
        assert ref.success, ref.message
        endpoint = np.einsum('kij,jk->ik', inverse_pv_map, ref.y[:, -1].reshape(2, -1))
        endpoints.append(samples(endpoint))
    reference_gap = np.sqrt(2*np.sum(_area_energies(endpoints[1]-endpoints[0])))
    return samples(-jacobian(psi, pv)), endpoints[1], reference_gap


@pytest.mark.parametrize('scheme, order, filtered', [
    *(pytest.param(s, 1, False, id=s.name) for s in EULER_SCHEMES),
    *(pytest.param(make_scheme(f'sdirk{order}_mrsav', gamma=1.7), order, filtered,
                   id='sdirk{}_mrsav-{}'.format(order, 'filtered' if filtered else 'unfiltered'))
      for order in (2, 3) for filtered in (False, True)),
])
def test_nonlinear_time_order_against_independent_galerkin_reference(scheme, order, filtered, record_property):
    space, model, fields, profile = _mixed_case(filtered)
    end = .32
    expected_load, endpoint, reference_gap = _galerkin_reference(fields, profile, end, filtered)
    initial = model.initial(*fields)
    load = space.to_physical(model.nonlinear(model.vector(initial)))
    np.testing.assert_allclose(load, expected_load, atol=2e-13, rtol=0.)
    errors = []
    stage_keys = ('residual', 'scalar_residual', 'divergence_inf', 'continuity_residual')
    stage_maxima = np.zeros(len(stage_keys))
    max_coupling_deviation = 0.
    for count in (8, 16, 32):
        result = integrate(model, scheme, initial, [end/count]*count)
        assert result.status == 'complete', result.error
        errors.append(_energy_norm(_psi(result.final)-endpoint))
        if order > 1:
            stages = [stage for row in result.stages for stage in row]
            maxima = np.max([[stage[key] for key in stage_keys] for stage in stages], axis=0)
            stage_maxima = np.maximum(stage_maxima, maxima)
            for stage in stages:
                corrections = stage['corrections']
                assert len(corrections) == order-1
                z = stage['correction_predictor'] if order == 2 else corrections[-2]
                expected_factor = 1+z+(z*z if order == 3 else 0.)
                assert abs(stage['frozen_factor']-expected_factor) < 1e-14
                coupling = stage['frozen_factor']*(1-stage['r'])
                max_coupling_deviation = max(max_coupling_deviation, abs(coupling-1.))
    ratios = np.array(errors[:-1])/errors[1:]
    assert np.all(np.abs(ratios/2**order-1.) < .075), (errors, ratios)
    assert reference_gap < .01*min(errors)
    record_property('energy_norm_errors', ', '.join(f'{e:.9e}' for e in errors))
    record_property('observed_orders', ', '.join(f'{p:.6f}' for p in np.log2(ratios)))
    record_property('reference_gap', f'{reference_gap:.3e}')
    if order > 1:
        assert np.all(stage_maxima < 1e-12), stage_maxima
        assert max_coupling_deviation > 1e-8
        record_property('max_stage_residuals', ', '.join(f'{e:.3e}' for e in stage_maxima))
        record_property('max_coupling_deviation', f'{max_coupling_deviation:.3e}')


@pytest.mark.parametrize('name, estimator_order, controller_type, joint, filtered', [
    *(pytest.param(f'sdirk{order}_mrsav', order, controller, joint, False,
                   id='sdirk{}-{}-{}'.format(order, controller.__name__, 'joint' if joint else 'field'))
      for order in (2, 3) for controller in (IController, PIController) for joint in (False, True)),
    pytest.param('sdirk3_mrsav', 3, IController, False, True, id='sdirk3-I-filtered'),
])
def test_adaptive_mrsav_controls_error_on_nonlinear_qg(name, estimator_order, controller_type,
                                                     joint, filtered, record_property):
    space, model, fields, profile = _mixed_case(filtered)
    end, gamma = .32, 1.7
    _, endpoint, reference_gap = _galerkin_reference(fields, profile, end, filtered)
    initial = model.initial(*fields)
    scheme = make_scheme(name, gamma=gamma)

    # Both runs first try the whole interval. Recompute the embedded difference
    # in sample space, with the domain-area factor used by the default controller.
    first_trial = scheme.step(model, initial, end)
    high, low = _psi(first_trial.state), space.to_physical(first_trial.embedded_velocity)
    root_area = np.sqrt(space.area)
    difference = root_area*_energy_norm(high-low)
    scale_norm = root_area*max(_energy_norm(_psi(initial)), _energy_norm(high))
    errors, accepted_counts = [], []
    for rtol in (1e-4, 1e-5):
        controller = controller_type(atol=.01*rtol, rtol=rtol, estimator_order=estimator_order,
                                     max_step=end, max_steps=500)
        scalar = ScalarErrorControl(atol=.5*rtol, gamma=gamma) if joint else None
        result = integrate_adaptive(model, scheme, initial, end, end, controller=controller,
                                    scalar_control=scalar, snapshots=[0., end])
        assert result.status == 'complete', result.error
        assert result.final.t == result.times[-1] == result.snapshots[-1].t == end
        assert result.snapshot_times == [0., end]
        first = result.attempts[0]
        assert not first['accepted'] and first['reason'] == 'error_exceeded'
        assert first['t'] == result.attempts[1]['t'] == 0.
        assert first['error_u'] == pytest.approx(difference/(controller.atol+rtol*scale_norm), rel=1e-10)

        accepted = [a for a in result.attempts if a['accepted']]
        np.testing.assert_array_equal([a['t'] for a in accepted], result.times[:-1])
        steps = np.array([a['step'] for a in accepted])
        assert np.ptp(steps[:-1]) > 1e-6*np.max(steps)
        assert all(a['error'] <= 1. for a in accepted)
        if scalar is not None:
            r = np.array([d['r'] for d in result.diagnostics])
            indicator = np.abs(r[1:]-np.exp(-gamma*steps)*r[:-1])/scalar.atol
            np.testing.assert_allclose([a['error_r'] for a in accepted], indicator, atol=1e-12)
            field_errors = np.array([a['error_u'] for a in accepted])
            np.testing.assert_allclose([a['error'] for a in accepted], np.maximum(field_errors, indicator),
                                       atol=1e-12)
            assert np.any(indicator > field_errors)
        stage_maximum = max(s[key] for row in result.stages for s in row
                            for key in ('residual', 'scalar_residual', 'divergence_inf', 'continuity_residual'))
        assert stage_maximum < 1e-12
        error = _energy_norm(_psi(result.final)-endpoint)
        errors.append(error)
        accepted_counts.append(result.accepted_steps)
        rejected = result.attempted_steps-result.accepted_steps
        record_property(f'rtol={rtol:g}', f'error={error:.8e}, accepted={result.accepted_steps}, '
                        f'rejected={rejected}, max_stage_residual={stage_maximum:.3e}')
    assert accepted_counts[1] > accepted_counts[0]
    assert errors[0] < 1e-3 and errors[1] < .3*errors[0], errors
    assert reference_gap < .01*errors[1]
