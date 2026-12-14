"""Analytic trigonometric and polynomial fields, independent of the time solver."""
import numpy as np
import pytest
from numpy.polynomial.legendre import poly2leg

from postprocess.tearing import fields, measure


def _coefficients(waves, profile=(1., 0., -1.), *, k=.6, height=4.):
    """Outer product of unnormalized Fourier amplitudes and powers of y/height."""
    rows = np.asarray(waves)*np.sqrt(np.pi/(k*height))
    rows[0] *= np.sqrt(2.)
    return np.outer(rows, poly2leg(profile))


def test_signed_current_and_flux_in_physical_coordinates():
    k, h = .73, 3.5
    q = _coefficients([1.5, .4, 0., 0., -.15], k=k, height=h)
    x, y, a, j = fields(q, k=k, height=h, nx=51, ny=40)
    assert a.shape == j.shape == (41, 51)
    assert x[0] == 0. and x[-1] == pytest.approx((2*np.pi/k)*50/51)
    np.testing.assert_array_equal(y[[0, 20, -1]], [-h, 0., h])
    wave = 1.5+.4*np.cos(k*x)-.15*np.sin(2*k*x)
    minus_dxx = k*k*(.4*np.cos(k*x)-.6*np.sin(2*k*x))
    profile = 1.-(y[:, None]/h)**2
    np.testing.assert_allclose(a, profile*wave, atol=3.e-15)
    np.testing.assert_allclose(j, profile*minus_dxx+2/h**2*wave, atol=3.e-15)


def test_single_island_current_search_across_the_seam_and_connected_fwhm():
    # X is at x=0. The search reaches x=±0.5 where the profile is J=4-12y².
    # The half maximum encloses only the central peak, not the outer lobes.
    q = _coefficients([1., -.1, 0.], (1., 0., -2., 0., 1.), k=np.pi, height=1.)
    result = measure(q, k=np.pi, height=1., nx=128, ny=512)
    assert result['primary_o'] == pytest.approx(1.)
    assert result['primary_x'] == result['current_saddle_x'] == 0.
    assert result['primary_depth'] == pytest.approx(.2)
    assert result['peak_current'] == pytest.approx(4.)
    assert result['current_peak_x'] in (.5, 1.5)
    assert result['current_peak_y'] == 0.
    assert np.isnan(result['saddle_spacing'])
    assert result['sheet_width'] == pytest.approx(2/np.sqrt(6.), abs=2.e-5)
    assert np.isnan(result['secondary_depth'])


def test_negative_current_at_x_and_local_spectral_half_height_refinement():
    # At x=0, J = 1/4 - pi²(1-y²)/8. Its central negative lobe dominates.
    q = _coefficients([.25, -.125, 0.], k=np.pi, height=1.)
    result = measure(q, k=np.pi, height=1., nx=128, ny=64)
    assert result['current_peak_x'] == result['current_peak_y'] == 0.
    assert result['signed_current'] == pytest.approx(.25-np.pi**2/8)
    assert result['peak_current'] == -result['signed_current']
    radius = np.sqrt(.5-1/np.pi**2)
    assert result['sheet_lower'] == pytest.approx(-radius, abs=1.e-6)
    assert result['sheet_upper'] == pytest.approx(radius, abs=1.e-6)
    assert result['sheet_width_16x'] == result['sheet_upper']-result['sheet_lower']
    assert result['sheet_width_8x'] == pytest.approx(2*radius, abs=7.e-6)
    assert abs(result['sheet_width']-2*radius) > 1.e-4


def test_off_center_sheet_uses_physical_y_and_same_column_on_both_refinements():
    # Shift J at the two winning columns to 4-12(y-d)² by adding a mean flux.
    d = .117
    q = _coefficients([1., -.1, 0.], (1., 0., -2., 0., 1.), k=np.pi, height=1.)
    q[0, :4] += np.sqrt(2.)*poly2leg([0., 0., 6*d*d, -4*d])
    result = measure(q, k=np.pi, height=1., nx=128, ny=128)
    assert result['current_peak_y'] == pytest.approx(round(d*64)/64)
    assert result['signed_current'] == pytest.approx(4.-12*(result['current_peak_y']-d)**2)
    assert result['sheet_lower'] == pytest.approx(d-1/np.sqrt(6.), abs=1.e-6)
    assert result['sheet_upper'] == pytest.approx(d+1/np.sqrt(6.), abs=1.e-6)
    assert result['sheet_width_8x'] == pytest.approx(2/np.sqrt(6.), abs=4.e-6)


def test_two_islands_higher_saddle_and_half_depth_width_at_periodic_seam():
    # At phase 0 and π the maxima are 2.3 and 2.7. The added 0.1 sin³
    # leaves both saddle positions fixed but raises the one at π/2.
    q = _coefficients([2., -.15, .5, -.05, .075, 0., -.025])
    period = 2*np.pi/.6
    result = measure(q, nx=192, ny=512, previous_o=period-.05)
    assert result['saddle_spacing'] == pytest.approx(period/2)
    for side, x, top in [('primary', period/2, 2.7), ('secondary', 0., 2.3)]:
        assert result[side+'_o'] == pytest.approx(x)
        assert result[side+'_x'] == pytest.approx(period/4)
        assert result[side+'_depth'] == pytest.approx(top-1.6)
        width = 8*np.sqrt((top-1.6)/(2*top))
        assert result[side+'_width'] == pytest.approx(width, abs=5.e-5)
    assert result['secondary_candidates'] == result['secondary_near_candidates'] == 1
    lost = measure(q, nx=192, ny=512, previous_o=period/2)
    assert lost['secondary_candidates'] == 1 and lost['secondary_near_candidates'] == 0
    assert np.isnan(lost['secondary_width'])


def test_multiple_secondary_candidates_are_filtered_before_ranking():
    q = _coefficients([2., .1, 0., .6, .08, 0., 0.])
    all_loops = measure(q, nx=192, ny=192)
    local = [measure(q, nx=192, ny=192, previous_o=x) for x in (3.5, 7.)]
    assert all_loops['secondary_candidates'] == 2
    assert all(v['secondary_near_candidates'] == 1 for v in local)
    assert local[0]['secondary_o'] < 5. < local[1]['secondary_o']
    assert all_loops['secondary_depth'] == max(v['secondary_depth'] for v in local)


def test_sampling_more_densely_does_not_relax_the_reference_width_cutoff():
    # The secondary half-depth contour is about 0.014 wide, over three
    # fine-grid cells but fewer than three cells of the reference MAC grid.
    q = _coefficients([100., .0002, .0004, 0., 0.])
    result = measure(q, nx=128, ny=2048)
    assert result['secondary_candidates'] == 1
    assert np.isnan(result['secondary_width'])


def test_no_closed_structure_and_no_half_height_crossing_are_missing():
    flat = measure(_coefficients([1.]), nx=96, ny=128)
    assert all(np.isnan(flat[key]) for key in ('primary_depth', 'secondary_depth', 'peak_current'))
    wide = measure(_coefficients([1., .2, 0.]), nx=96, ny=128)
    assert np.isfinite(wide['peak_current']) and np.isnan(wide['sheet_width'])
    for key in ('sheet_width_8x', 'sheet_width_16x', 'sheet_lower', 'sheet_upper'):
        assert np.isnan(wide[key]) and np.isnan(flat[key])
    for key in ('current_peak_x', 'current_peak_y', 'signed_current', 'saddle_spacing'):
        assert np.isnan(flat[key])


def test_reject_aliasing_and_unsampled_centerline():
    q = _coefficients([1., .2, 0., 0., .1])
    with pytest.raises(ValueError, match='Fourier'):
        fields(q, nx=4)
    with pytest.raises(ValueError, match='centerline'):
        measure(q, nx=16, ny=5)
