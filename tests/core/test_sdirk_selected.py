"""Exact SDIRK order/positivity, explicit names, and the two-column CPU solve contract."""
from fractions import Fraction as Q
from itertools import combinations_with_replacement
from math import prod

import h5py
import numpy as np
import pytest
from scipy.linalg import expm

from run_support.records import save_result
from solver.adaptivity import IController, integrate_adaptive
from solver.fourier import FourierMHD, FourierSpace
from solver.integrate import integrate
from solver.mac.grid import MACGrid
from solver.mac_ns import MACNavierStokes
from solver.schemes import (DEFAULT_SCHEMES, LEGACY_DEFAULT_SCHEMES, SCHEMES, default_scheme_name,
                            make_default_scheme, make_scheme, scheme_info, sdirk_table)
from solver.schemes._sdirk_exact import EXACT
from solver.spectral.assembly import Space
from solver.spectral.mhd import LegendreMHD
from tests.references.ode import ODEModel

# The intervals have width 10^-9. Lower ends are checked with rational pivots.
NAMES = {'1S1f': ('imex_euler', 999999999), '2S3e': ('sdirk2_3e', 160729393),
         'old43T': ('sdirk3_4t', 15502805), '3S7m': ('sdirk3_7m', 73380121),
         'old74Smom': ('sdirk74_mom', 14159811)}


def _check_trees(matrices, p, w):
    """One state weight vector per unordered two-colour rooted tree."""
    previous = []
    for n in range(1, p+1):
        group = []
        for size in range(n):
            for children in combinations_with_replacement(range(len(previous)), size):
                if sum(previous[j][0] for j in children) != n-1:
                    continue
                factor = n*prod(previous[j][1] for j in children)
                v = np.full(len(matrices[0]), Q(1), dtype=object)
                for j in children:
                    v *= previous[j][2]
                for a in matrices:
                    y = a @ v
                    assert y[-1] == Q(1, factor)
                    if n < p:
                        assert w @ y[:-1] == y[-1]
                    group.append((n, factor, y))
        assert len(group) == (2, 4, 14, 52)[n-1]
        previous.extend(group)
    if p > 1:
        assert any(w @ z[:-1] != z[-1] for _, _, z in group)


@pytest.mark.parametrize('tag', NAMES)
def test_exact_tables_coloured_trees_and_positivity(tag):
    t = sdirk_table(tag)
    p, implicit, explicit, weights = EXACT[tag]
    name, lower = NAMES[tag]
    s = t.stages
    assert p == t.order == scheme_info(name).order
    assert s == scheme_info(name).n_stages
    matrices = []
    for rows, offset, cumulative, increment in ((implicit, 1, t.A, t.D), (explicit, 0, t.Ahat, t.Dhat)):
        a = np.full((s+1, s+1), Q(0), dtype=object)
        for i, row in enumerate(rows, 1):
            a[i, offset:i+offset] = list(map(Q, row.split()))
        matrices.append(a)
        raw = a[1:, offset:s+offset]
        np.testing.assert_array_equal(raw.astype(float), cumulative)
        np.testing.assert_array_equal((raw-a[:-1, offset:s+offset]).astype(float), increment)
    c = matrices[0].sum(axis=1)
    assert c[0] == 0 and c[-1] == 1 and np.all(np.diff(c) > 0)
    np.testing.assert_array_equal(c, matrices[1].sum(axis=1))
    np.testing.assert_array_equal(t.c, c.astype(float))
    assert c[1] > 0 and np.all(matrices[0].diagonal()[1:] == c[1])
    w = np.array(list(map(Q, weights)), dtype=object)
    np.testing.assert_array_equal(w.astype(float), t.embedded)
    assert sum(w) == (0 if p == 1 else 1)
    _check_trees(matrices, p, w)
    d = np.diff(matrices[0][:, 1:], axis=0)
    a = (d+d.T)*Q(1, 2)-np.eye(s, dtype=object)*Q(lower, 10**9)
    for j in range(s):
        assert isinstance(a[j, j], Q) and a[j, j] > 0
        x = a[j+1:, j]
        a[j+1:, j+1:] -= np.outer(x, x)/a[j, j]
    assert lower/1e9 < t.lambda_min <= (lower+1)/1e9
    np.testing.assert_array_equal(t.b, t.A[-1])
    np.testing.assert_array_equal(t.bhat, t.Ahat[-1])
    np.testing.assert_array_equal(t.S, (t.D+t.D.T)/2)
    for array in (t.c, t.A, t.Ahat, t.D, t.Dhat, t.b, t.bhat, t.S, t.embedded):
        with pytest.raises(ValueError):
            array.setflags(write=True)


def test_default_and_legacy_names_are_disjoint_and_replayable():
    assert LEGACY_DEFAULT_SCHEMES == ('sdirk2', 'sdirk2_mrsav', 'sdirk3', 'sdirk3_mrsav')
    assert DEFAULT_SCHEMES == ('sdirk2_3e', 'sdirk2_3e_mrsav', 'sdirk3_4t', 'sdirk3_4t_mrsav')
    assert make_default_scheme().name == 'sdirk3_4t_mrsav'
    for p, name in enumerate(('imex_euler', 'sdirk2_3e', 'sdirk3_4t', 'sdirk74_mom'), 1):
        for sav in (False, True):
            concrete = name+('_mrsav' if sav else '')
            assert default_scheme_name(p, sav=sav) == concrete == make_default_scheme(p, sav=sav).name
    for name in SCHEMES:
        assert make_scheme(name).name == name
    for p in (True, 0, 5, 2.0):
        with pytest.raises(ValueError):
            default_scheme_name(p)
    with pytest.raises(ValueError):
        make_default_scheme(3, gamma=-1.)
    with pytest.raises(ValueError):
        make_default_scheme(3, gamma=None)
    with pytest.raises(ValueError):
        sdirk_table('unregistered')
    model = ODEModel()
    initial = model.state(0., model.exact(0.))
    for h in (0., -1., float('nan')):
        with pytest.raises(ValueError):
            make_default_scheme().step(model, initial, h)
    model._sdirk3_mrsav_device = object()
    with pytest.raises(TypeError, match='CPU only'):
        make_default_scheme().step(model, initial, .1)


@pytest.mark.parametrize('tag', NAMES)
@pytest.mark.parametrize('sav', [False, True])
def test_fixed_shift_no_extra_solve_for_embedded_or_corrections(tag, sav):
    name = NAMES[tag][0]+('_mrsav' if sav else '')
    meta = scheme_info(name)
    scheme = make_scheme(name, 1000.)
    grid = MACGrid(8, 6)
    load = np.random.default_rng(123).normal(size=grid.size)
    model = MACNavierStokes(grid, nu=.1, force=lambda time: np.cos(time)*load)
    original = model.backend.solve
    calls = []

    def count(rhs, *, mass, viscosity):
        calls.append((mass, viscosity, 1 if rhs.ndim == 1 else rhs.shape[1]))
        return original(rhs, mass=mass, viscosity=viscosity)

    model.backend.solve = count
    initial = model.state(0., np.zeros(grid.size))
    r = integrate(model, scheme, initial, [.01]*3)
    assert r.status == 'complete', r.error
    assert np.linalg.norm(model.vector(r.final)) > 1e-4
    assert np.max(np.abs(model.apply_D(model.vector(r.final)))) < 1e-11
    assert all(abs(np.mean(stage.pressure)) < 1e-11 for stage in r.final_stages)
    assert all(st['correction_count'] == meta.n_corrections for stages in r.stages for st in stages)
    assert model.backend.factorizations == 1
    assert len(calls) == 3*meta.n_stages and len(set(calls)) == 1
    assert calls[0] == (1., model.nu*.01*sdirk_table(tag).diagonal, 2 if sav else 1)
    scheme.step(model, r.final, .005)
    scheme.step(model, r.final, .01)
    assert model.backend.factorizations == 2


@pytest.mark.parametrize('tag', NAMES)
def test_velocity_and_magnetic_blocks_have_their_own_factorizations(tag):
    model = LegendreMHD(Space(8, 1.5, 1.), .02, .035)
    z = np.zeros(3*model.modes)
    z[2*model.modes:2*model.modes+4] = [.02, .005, .002, -.001]
    scheme = make_scheme(NAMES[tag][0]+'_mrsav', 1000.)
    result = integrate(model, scheme, model.state(0., z), [.01]*3)
    assert result.status == 'complete', result.error
    assert model.stokes.factorizations == model.magnetic.factorizations == 1
    assert np.linalg.norm(model.vector(result.final)[:2*model.modes]) > 1e-10
    for key in ('magnetic_divergence_inf', 'divergence_inf'):
        assert max(row[key] for row in result.diagnostics) < 1e-10
    scheme.step(model, result.final, .005)
    assert model.stokes.factorizations == model.magnetic.factorizations == 2
    model.close()


@pytest.mark.parametrize('tag', [k for k in NAMES if k != '1S1f'])
@pytest.mark.parametrize('sav', [False, True])
def test_adaptive_exact_wave_accepted_vector_and_stored_metadata(tag, sav, tmp_path):
    name = NAMES[tag][0]+('_mrsav' if sav else '')
    scheme, meta = make_scheme(name, gamma=1000.), scheme_info(name)
    space = FourierSpace(16, 16, fft_workers=1)
    model = FourierMHD(space, .03, .05)
    x = space.x
    fields = np.array([[0*x+.7, np.cos(2*x)], [0*x+.45, .5*np.sin(2*x)]])
    initial = model.state(0., space.to_spectral(fields))
    controller = IController(rtol=1e-5, atol=1e-7, estimator_order=meta.estimator_order)
    runs = [integrate_adaptive(model, scheme, initial, .3, .3, controller=controller,
                               reuse_accepted_vector=flag) for flag in (False, True)]
    modes = expm(.3*np.array([[-.12-1.4j, .9j], [.9j, -.20-1.4j]])) @ [1., -.5j]
    exact = np.real(modes[:, None, None]*np.exp(2j*x))
    for r in runs:
        assert r.status == 'complete' and r.final.t == .3, r.error
        assert r.attempted_steps > r.accepted_steps
        np.testing.assert_allclose([r.final.v, r.final.magnetic[1]], exact, atol=2e-5, rtol=0.)
    np.testing.assert_allclose(runs[0].times, runs[1].times, rtol=1e-8, atol=1e-11)
    path = tmp_path/'results.h5'
    save_result(path, r, {}, n_stages=meta.n_stages, n_roots=meta.n_roots,
                pressure_semantics=meta.pressure_semantics, include_stage_pressure=False)
    with h5py.File(path) as data:
        assert data['roots/candidates'].shape == (r.accepted_steps, meta.n_stages, meta.n_roots)
        assert np.all(data['corrections/count'][:] == meta.n_corrections)
        assert np.max(data['stages/residual'][:]) < 1e-11
        values = data['corrections/values'][:]
        assert np.isnan(values[:, :, meta.n_corrections:]).all()
        if sav:
            np.testing.assert_array_equal(values[:, :, meta.n_corrections-1], data['stages/r'][:])
    if meta.n_stages == 3:
        save_result(path, r, {}, n_stages=meta.n_stages, include_stage_pressure=False)
        with h5py.File(path) as data:
            assert data['roots/candidates'].shape[-1] == meta.n_roots


@pytest.mark.parametrize('tag', NAMES)
def test_scalar_damping_uses_the_same_implicit_table(tag):
    model = MACNavierStokes(MACGrid(6, 4), nu=.1)
    q0 = model.state(0., np.zeros(model.grid.size), r=.23)
    t = sdirk_table(tag)
    for gamma in (0., 1000.):
        scheme = make_scheme(NAMES[tag][0]+'_mrsav', gamma)
        step = scheme.step(model, q0, .025)
        expected = np.linalg.solve(np.eye(t.stages)+(.025*gamma)*t.A, np.full(t.stages, q0.r))
        np.testing.assert_allclose([s.r for s in step.stages], expected, rtol=2.e-13, atol=2.e-15)
        assert q0.r == .23 and step.state.r == step.stages[-1].r
        np.testing.assert_array_equal(model.vector(step.state), 0.)


@pytest.mark.parametrize('tag', ['2S3e', 'old43T', '3S7m', 'old74Smom'])
def test_force_history_survives_recycled_callback_buffer(tag):
    model = ODEModel()
    saved = model.force
    scheme = make_scheme(NAMES[tag][0]+'_mrsav')
    state = model.state(.3, model.exact(.3))
    ref = scheme.step(model, state, .05)
    callback_times = []
    buffer = np.zeros(2)

    def recycled(t):
        callback_times.append(t)
        buffer[:] = saved(t)
        return buffer

    model.force = recycled
    trial = scheme.step(model, state, .05)
    np.testing.assert_array_equal(callback_times, state.t+.05*sdirk_table(tag).c[:-1])
    np.testing.assert_array_equal(trial.state.velocity, ref.state.velocity)
    assert trial.state.r == ref.state.r
