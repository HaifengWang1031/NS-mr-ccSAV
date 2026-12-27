"""CPU lid records, physical traces and independent spatial refinement checks."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
import pytest

from postprocess.legendre_mhd_lid import compare
from solver.integrate import integrate
from solver.schemes import make_scheme
from solver.spectral.assembly import Array, Space
from solver.spectral.mhd_lid import LegendreMHDLid
from tools.legendre_mhd_lid import Config, compute
from tools.report_legendre_mhd_lid import report


CASE = Config(n=8, dt=.005, T=.03, phase='screen', backend='cpu',
              log_interval=.01, snapshot_interval=.015)


def _model(cfg: Config) -> LegendreMHDLid:
    return LegendreMHDLid(Space(cfg.n), 1/cfg.re, 1/cfg.rm, vertical_field=cfg.b,
                          linear_solver=cfg.linear_solver)


@pytest.mark.parametrize('name', ['sdirk3_4t_mrsav', 'sdirk3_mrsav', 'sdirk3_7m_mrsav'])
def test_logged_blocks_preserve_the_uninterrupted_trajectory(tmp_path: Path, name: str) -> None:
    folder = tmp_path/'blocked'
    compute(folder, replace(CASE, scheme=name))
    model = _model(CASE)
    initial = model.state(0., np.zeros(3*model.modes))
    whole = integrate(model, make_scheme(name, CASE.gamma), initial, [CASE.dt]*6, snapshots=[0., .015, .03])
    assert whole.status == 'complete', whole.error
    with np.load(folder/'history.npz') as history:
        np.testing.assert_array_equal(history['time'], whole.times)
        for key in ('r', 'kinetic_energy', 'magnetic_energy'):
            np.testing.assert_array_equal(history[key], [d[key] for d in whole.diagnostics])
    with np.load(folder/'snapshots.npz') as frames:
        np.testing.assert_array_equal(frames['time'], whole.snapshot_times)
        np.testing.assert_array_equal(frames['z'], [model.vector(s) for s in whole.snapshots])
    model.close()

    first = compare([folder])['cases'][0]['snapshots'][0]
    # At y=1 the initial lift satisfies u_y=4g and the integral of g² is 128/315.
    assert first['lid_power'] == pytest.approx(512/(315*CASE.re), abs=1e-16)
    assert first['wall_electric_inf'] == pytest.approx(CASE.b, abs=1e-14)
    assert first['j_l2'] == first['induced_l2'] == 0. and first['energy_rate'] is None
    assert first['dissipation'] == pytest.approx(512/(105*CASE.re), abs=1e-15)


def test_modal_refinement_matches_independent_gauss_quadrature(tmp_path: Path) -> None:
    coarse, fine, half = tmp_path/'coarse', tmp_path/'fine', tmp_path/'half'
    refined = replace(CASE, n=12)
    x, w = leggauss(17)
    nodes, weights = (x+1)/2, np.outer(w, w)/4
    fields = []
    for folder, cfg in ((coarse, CASE), (fine, refined)):
        compute(folder, cfg)
        model = _model(cfg)
        with np.load(folder/'snapshots.npz') as frames:
            state = model.state(cfg.T, frames['z'][-1])
        fields.append(np.stack(model.evaluate(state, nodes, nodes)))
        model.close()
    compute(half, replace(refined, dt=CASE.dt/2, snapshot_interval=.01))
    pairs = {p['kind']: p for p in compare([half, fine, coarse])['pairs']}
    # The unmatched interior snapshots at .01, .015 and .02 must not be paired.
    np.testing.assert_allclose([s['time'] for s in pairs['time']['snapshots']], [0., CASE.T])
    space = pairs['space']
    assert (space['coarse'], space['fine']) == ('coarse', 'fine')
    assert space['snapshots'][0]['j_rel'] is None
    final = space['snapshots'][-1]

    def norm(q: Array) -> float:
        return float(np.sqrt(np.sum(weights*q**2)))

    for key, components in (('u', slice(2)), ('b', slice(2, 4)), ('omega', 4), ('j', 5)):
        a, b = fields[0][components], fields[1][components]
        error = norm(a-b)
        assert final[key+'_abs'] == pytest.approx(error, abs=1e-13)
        assert final[key+'_rel'] == pytest.approx(error/norm(b), abs=1e-13)
    induced = fields[1][2:4].copy()
    induced[1] -= CASE.b
    assert final['induced_rel'] == pytest.approx(final['b_abs']/norm(induced), rel=1e-12)


def test_comparison_rejects_modified_snapshots(tmp_path: Path) -> None:
    folder = tmp_path/'changed'
    compute(folder, CASE)
    with (folder/'snapshots.npz').open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ValueError, match='(?i)checksum'):
        compare([folder])


def test_explicit_read_only_report_keeps_screen_runs_separate(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    root = Path('runs/legendre_mhd_lid')
    compute(root/'one', CASE)
    compute(root/'two', replace(CASE, dt=CASE.dt/2))
    inputs = {p: p.read_bytes() for p in root.glob('*/*')}
    with pytest.raises(ValueError, match='phase'):
        report(['one', 'two'], 'comparison', figures=False)
    with pytest.raises(ValueError, match='Invalid'):
        report(['one', 'two'], '../escape', phase='screen', figures=False)
    folder = report(['one', 'two'], 'comparison', phase='screen', figures=False)
    assert folder == Path('reports/legendre_mhd_lid/comparison')
    data = json.loads((folder/'metrics.json').read_text())
    assert data['pairs'][0]['kind'] == 'time'
    assert set(json.loads((folder/'analysis.json').read_text())['manifests']) == {'one', 'two'}
    assert inputs == {p: p.read_bytes() for p in root.glob('*/*')}
    with pytest.raises(FileExistsError):
        report(['one', 'two'], 'comparison', phase='screen', figures=False)


def test_cpu_lid_default_is_explicit_and_cannot_mix_with_legacy(tmp_path: Path) -> None:
    assert CASE.scheme == 'sdirk3_4t_mrsav'
    assert Config(8, .005, .03, 'screen', 'cuda').scheme == 'sdirk3_mrsav'
    with pytest.raises(ValueError, match='CUDA'):
        replace(CASE, backend='cuda')
    paths = [tmp_path/'new', tmp_path/'legacy']
    compute(paths[0], CASE)
    compute(paths[1], replace(CASE, scheme='sdirk3_mrsav', dt=.0025))
    with pytest.raises(ValueError, match='same solver'):
        compare(paths)
