"""Allocation-light MHD array sweeps; no fastmath or dropped modes."""
import numpy as np
from numba import literal_unroll, njit, prange
from numpy.typing import NDArray

from .space import ComplexArray, RealArray


_BLOCK_SIZE = 4096


# Compile literal_unroll before the caller's parallel loop is lowered.
@njit(cache=True)
def _combine_block(first: ComplexArray, scale: float, second: ComplexArray, second_scale: float,
                   scales: tuple[float, ...], spectra: tuple[ComplexArray, ...],
                   out: ComplexArray, start: int, stop: int) -> None:
    for i in range(start, stop):
        value = scale*first[i]+second_scale*second[i]
        if len(spectra):
            j = 0
            for spectrum in literal_unroll(spectra):
                value += scales[j]*spectrum[i]
                j += 1
        out[i] = value


@njit(cache=True)
def linear_combination(first: ComplexArray, scale: float,
                       second: ComplexArray, second_scale: float,
                       scales: tuple[float, ...], spectra: tuple[ComplexArray, ...]) -> ComplexArray:
    out = np.empty_like(first)
    _combine_block(first, scale, second, second_scale, scales, spectra, out, 0, first.size)
    return out


@njit(cache=True, parallel=True)
def linear_combination_parallel(first: ComplexArray, scale: float,
                                second: ComplexArray, second_scale: float,
                                scales: tuple[float, ...], spectra: tuple[ComplexArray, ...]) -> ComplexArray:
    out = np.empty_like(first)
    for block in prange((first.size+_BLOCK_SIZE-1)//_BLOCK_SIZE):  # type: ignore[attr-defined]
        start = np.int64(block)*_BLOCK_SIZE
        # prange's induction variable can be unsigned; keep the bound signed.
        _combine_block(first, scale, second, second_scale, scales, spectra, out,
                       start, min(start+_BLOCK_SIZE, first.size))  # type: ignore[arg-type]
    return out


@njit(inline='always')
def _linear_residual_block(velocity: ComplexArray, multiplier: RealArray,
                           rhs: ComplexArray, convection: ComplexArray, shift: float, response: float,
                           keep_linear: bool, linear: ComplexArray, field: int, start: int, stop: int
                           ) -> tuple[float, float, float, bool]:
    defect_max = rhs_max = convection_max = 0.
    # Forced MHD broadcasts one damping multiplier to both fields.
    dfield = 0 if multiplier.shape[0] == 1 else field
    for comp in range(velocity.shape[1]):
        for i in range(start, stop):
            u = velocity[field, comp, i]
            ku = multiplier[dfield, i]*u
            if keep_linear:
                linear[field, comp, i] = ku
            a, b = rhs[field, comp, i], convection[field, comp, i]
            d = (u+shift*ku)-a+response*b
            d2 = d.real*d.real+d.imag*d.imag
            if np.isnan(d2):
                return 0., 0., 0., True
            defect_max = max(defect_max, d2)
            rhs_max = max(rhs_max, a.real*a.real+a.imag*a.imag)
            convection_max = max(convection_max, b.real*b.real+b.imag*b.imag)
    return defect_max, rhs_max, convection_max, False


@njit(cache=True)
def linear_residual_squares(velocity: ComplexArray, multiplier: RealArray,
                            rhs: ComplexArray, convection: ComplexArray,
                            shift: float, response: float, keep_linear: bool
                            ) -> tuple[ComplexArray, float, float, float]:
    """Form the next linear load while checking the full original stage equation."""
    linear = np.empty_like(velocity) if keep_linear else np.empty((0, 0, 0), dtype=np.complex128)
    defect_max = rhs_max = convection_max = 0.
    for field in range(velocity.shape[0]):
        d2, a2, b2, invalid = _linear_residual_block(
            velocity, multiplier, rhs, convection, shift, response, keep_linear, linear,
            field, 0, velocity.shape[2],
        )
        if invalid:
            return linear, np.nan, np.nan, np.nan
        defect_max = max(defect_max, d2)
        rhs_max = max(rhs_max, a2)
        convection_max = max(convection_max, b2)
    return linear, defect_max, rhs_max, convection_max


@njit(cache=True, parallel=True)
def linear_residual_squares_parallel(velocity: ComplexArray, multiplier: RealArray,
                                     rhs: ComplexArray, convection: ComplexArray,
                                     shift: float, response: float, keep_linear: bool
                                     ) -> tuple[ComplexArray, float, float, float]:
    linear = np.empty_like(velocity) if keep_linear else np.empty((0, 0, 0), dtype=np.complex128)
    nblocks = (velocity.shape[2]+_BLOCK_SIZE-1)//_BLOCK_SIZE
    count = velocity.shape[0]*nblocks
    maxima = np.empty((count, 3), dtype=np.float64)
    invalid = np.empty(count, dtype=np.bool_)
    for block in prange(count):  # type: ignore[attr-defined]
        field, local = divmod(np.int64(block), nblocks)
        start = local*_BLOCK_SIZE
        maxima[block, 0], maxima[block, 1], maxima[block, 2], invalid[block] = _linear_residual_block(
            velocity, multiplier, rhs, convection, shift, response, keep_linear, linear,
            field, start, min(start+_BLOCK_SIZE, velocity.shape[2]),
        )
    defect_max = rhs_max = convection_max = 0.
    for block in range(count):
        if invalid[block]:
            return linear, np.nan, np.nan, np.nan
        defect_max = max(defect_max, maxima[block, 0])
        rhs_max = max(rhs_max, maxima[block, 1])
        convection_max = max(convection_max, maxima[block, 2])
    return linear, defect_max, rhs_max, convection_max


@njit(cache=True)
def divergence(z: ComplexArray, kx: RealArray, ky: RealArray, result: ComplexArray) -> None:
    _, _, ny, nk = z.shape
    for field in range(2):
        for j in range(ny):
            for i in range(nk):
                result[field, j, i] = 1j*(kx[j, i]*z[field, 0, j, i]+ky[j, i]*z[field, 1, j, i])


@njit(inline='always')
def _products_row(fields: RealArray, result: RealArray, j: int) -> None:
    for i in range(fields.shape[3]):
        u, v = fields[0, 0, j, i], fields[0, 1, j, i]
        bx, by = fields[1, 0, j, i], fields[1, 1, j, i]
        result[0, j, i] = (u*u-bx*bx)-(v*v-by*by)
        result[1, j, i] = u*v-bx*by
        result[2, j, i] = u*by-v*bx


@njit(cache=True)
def products(fields: RealArray, result: RealArray) -> None:
    """Fill the three trace-free momentum and induction flux planes."""
    for j in range(fields.shape[2]):
        _products_row(fields, result, j)


@njit(cache=True, parallel=True)
def products_parallel(fields: RealArray, result: RealArray) -> None:
    for j in prange(fields.shape[2]):  # type: ignore[attr-defined]
        _products_row(fields, result, j)


@njit(inline='always')
def _project_flux_row(flux: ComplexArray, kx: RealArray, ky: RealArray,
                      inverse_k2: RealArray, mask: NDArray[np.bool_], scale: float,
                      result: ComplexArray, j: int) -> None:
    for i in range(flux.shape[2]):
        x, y = kx[j, i], ky[j, i]
        # Keep the scale then mask order; multiplying by zero does not hide NaNs.
        keep = mask[j, i]
        diff = (flux[0, j, i]*scale)*keep
        uv = (flux[1, j, i]*scale)*keep
        emf = (flux[2, j, i]*scale)*keep
        # Curl of the momentum flux, scaled by -1/k². Its gradient
        # rotated by 90 degrees is the Leray projection.
        transverse = ((x*x-y*y)*uv-(x*y)*diff)*inverse_k2[j, i]
        result[0, 0, j, i] = (-1j*y)*transverse
        result[0, 1, j, i] = (1j*x)*transverse
        result[1, 0, j, i] = (-1j*y)*emf
        result[1, 1, j, i] = (1j*x)*emf


@njit(cache=True)
def projected_flux(flux: ComplexArray, kx: RealArray, ky: RealArray,
                   inverse_k2: RealArray, mask: NDArray[np.bool_], scale: float) -> ComplexArray:
    _, ny, nk = flux.shape
    result = np.empty((2, 2, ny, nk), dtype=np.complex128)
    for j in range(ny):
        _project_flux_row(flux, kx, ky, inverse_k2, mask, scale, result, j)
    return result


@njit(cache=True, parallel=True)
def projected_flux_parallel(flux: ComplexArray, kx: RealArray, ky: RealArray,
                            inverse_k2: RealArray, mask: NDArray[np.bool_], scale: float) -> ComplexArray:
    _, ny, nk = flux.shape
    result = np.empty((2, 2, ny, nk), dtype=np.complex128)
    for j in prange(ny):  # type: ignore[attr-defined]
        _project_flux_row(flux, kx, ky, inverse_k2, mask, scale, result, j)
    return result


@njit(inline='always')
def _physical_absmax_block(fields: RealArray, plane: int, start: int, stop: int) -> float:
    largest = 0.
    for i in range(start, stop):
        value = abs(fields[plane, i])
        if np.isnan(value):
            return np.nan
        largest = max(largest, value)
    return largest


@njit(cache=True, parallel=True)
def physical_absmax_parallel(fields: RealArray) -> RealArray:
    """One read-only sweep of every physical grid point; propagate NaNs."""
    planes, size = fields.shape
    blocks = (size+_BLOCK_SIZE-1)//_BLOCK_SIZE
    maxima = np.empty((planes, blocks), dtype=np.float64)
    for index in prange(planes*blocks):  # type: ignore[attr-defined]
        plane, block = divmod(np.int64(index), blocks)
        start = block*_BLOCK_SIZE
        maxima[plane, block] = _physical_absmax_block(
            fields, plane, start, min(start+_BLOCK_SIZE, size),
        )
    result = np.empty(planes, dtype=np.float64)
    for plane in range(planes):
        largest = 0.
        for block in range(blocks):
            maximum = maxima[plane, block]
            if np.isnan(maximum):
                largest = np.nan
                break
            largest = max(largest, maximum)
        result[plane] = largest
    return result


@njit(inline='always')
def _shifted_row(rhs: ComplexArray, diagonal: RealArray, inverse: RealArray,
                 kx: RealArray, ky: RealArray, mask: NDArray[np.bool_], div: ComplexArray,
                 result: ComplexArray, field: int, j: int) -> tuple[float, float, bool]:
    rhs_max2 = residual_max2 = 0.
    invalid = False
    dfield = 0 if diagonal.shape[0] == 1 else field
    for i in range(rhs.shape[3]):
        ax, ay = rhs[field, 0, j, i], rhs[field, 1, j, i]
        if not mask[j, i] and (ax != 0. or ay != 0.):
            invalid = True
        d, inv = diagonal[dfield, j, i], inverse[dfield, j, i]
        vx = inv*ax
        vy = inv*ay
        result[field, 0, j, i] = vx
        result[field, 1, j, i] = vy
        div[field, j, i] = 1j*(kx[j, i]*vx+ky[j, i]*vy)
        rx, ry = d*vx-ax, d*vy-ay
        a2 = ax.real*ax.real+ax.imag*ax.imag
        b2 = ay.real*ay.real+ay.imag*ay.imag
        if np.isnan(a2) or np.isnan(b2):
            invalid = True
        rhs_max2 = max(rhs_max2, a2, b2)
        ex = rx.real*rx.real+rx.imag*rx.imag
        ey = ry.real*ry.real+ry.imag*ry.imag
        if np.isnan(ex) or np.isnan(ey):
            residual_max2 = np.inf
        residual_max2 = max(residual_max2, ex, ey)
    return rhs_max2, residual_max2, invalid


@njit(cache=True)
def shifted_column(rhs: ComplexArray, diagonal: RealArray, inverse: RealArray,
                   kx: RealArray, ky: RealArray, mask: NDArray[np.bool_], div: ComplexArray
                   ) -> tuple[ComplexArray, float, float, bool]:
    """Solve and check band, finite loads and the original equation on every mode."""
    _, _, ny, nk = rhs.shape
    result = np.empty((2, 2, ny, nk), dtype=np.complex128)
    rhs_max2 = residual_max2 = 0.
    invalid = False
    for field in range(2):
        for j in range(ny):
            a2, e2, bad = _shifted_row(rhs, diagonal, inverse, kx, ky, mask, div, result, field, j)
            rhs_max2 = max(rhs_max2, a2)
            residual_max2 = max(residual_max2, e2)
            invalid = invalid or bad
    return result, rhs_max2, residual_max2, invalid or not np.isfinite(rhs_max2)


@njit(cache=True, parallel=True)
def shifted_column_parallel(rhs: ComplexArray, diagonal: RealArray, inverse: RealArray,
                            kx: RealArray, ky: RealArray, mask: NDArray[np.bool_], div: ComplexArray
                            ) -> tuple[ComplexArray, float, float, bool]:
    _, _, ny, nk = rhs.shape
    result = np.empty((2, 2, ny, nk), dtype=np.complex128)
    maxima = np.empty((2*ny, 2), dtype=np.float64)
    bad = np.empty(2*ny, dtype=np.bool_)
    for row in prange(2*ny):  # type: ignore[attr-defined]
        field, j = divmod(np.int64(row), ny)
        maxima[row, 0], maxima[row, 1], bad[row] = _shifted_row(
            rhs, diagonal, inverse, kx, ky, mask, div, result, field, j,
        )
    rhs_max2 = residual_max2 = 0.
    invalid = False
    for row in range(2*ny):
        rhs_max2 = max(rhs_max2, maxima[row, 0])
        residual_max2 = max(residual_max2, maxima[row, 1])
        invalid = invalid or bad[row]
    return result, rhs_max2, residual_max2, invalid or not np.isfinite(rhs_max2)


@njit(inline='always')
def _weighted_row(left: ComplexArray, right: ComplexArray, weights: RealArray, c: int, j: int) -> float:
    row = 0.
    for i in range(left.shape[2]):
        a, b = left[c, j, i], right[c, j, i]
        row += weights[j, i]*(a.real*b.real+a.imag*b.imag)
    return row


@njit(cache=True)
def weighted_pair(left: ComplexArray, right: ComplexArray, weights: RealArray) -> float:
    total = 0.
    for c in range(left.shape[0]):
        for j in range(left.shape[1]):
            total += _weighted_row(left, right, weights, c, j)
    return total


@njit(cache=True, parallel=True)
def weighted_pair_parallel(left: ComplexArray, right: ComplexArray, weights: RealArray) -> float:
    ny = left.shape[1]
    rows = np.empty(left.shape[0]*ny, dtype=np.float64)
    for row in prange(rows.size):  # type: ignore[attr-defined]
        c, j = divmod(np.int64(row), ny)
        rows[row] = _weighted_row(left, right, weights, c, j)
    # Fold rows in the original (component, y) order, independent of the thread mask.
    total = 0.
    for row in range(rows.size):
        total += rows[row]
    return total


@njit(inline='always')
def _weighted_response_row(load: ComplexArray, first: ComplexArray, second: ComplexArray,
                           weights: RealArray, c: int, j: int) -> tuple[float, float]:
    row_a = row_b = 0.
    for i in range(load.shape[2]):
        a, v, w = load[c, j, i], first[c, j, i], second[c, j, i]
        weight = weights[j, i]
        row_a += weight*(a.real*v.real+a.imag*v.imag)
        row_b += weight*(a.real*w.real+a.imag*w.imag)
    return row_a, row_b


@njit(cache=True)
def weighted_response_pairs(load: ComplexArray, first: ComplexArray, second: ComplexArray,
                            weights: RealArray) -> tuple[float, float]:
    """Use the same row reductions as two weighted_pair calls, sharing the load."""
    alpha = beta = 0.
    for c in range(load.shape[0]):
        for j in range(load.shape[1]):
            row_a, row_b = _weighted_response_row(load, first, second, weights, c, j)
            alpha += row_a
            beta += row_b
    return alpha, beta


@njit(cache=True, parallel=True)
def weighted_response_pairs_parallel(load: ComplexArray, first: ComplexArray, second: ComplexArray,
                                     weights: RealArray) -> tuple[float, float]:
    ny = load.shape[1]
    count = load.shape[0]*ny
    rows = np.empty((count, 2), dtype=np.float64)
    for row in prange(count):  # type: ignore[attr-defined]
        c, j = divmod(np.int64(row), ny)
        rows[row, 0], rows[row, 1] = _weighted_response_row(load, first, second, weights, c, j)
    alpha = beta = 0.
    for row in range(count):
        alpha += rows[row, 0]
        beta += rows[row, 1]
    return alpha, beta
