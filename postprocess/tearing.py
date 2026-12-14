"""Read-only diagnostics for a single Fourier–Legendre tearing snapshot.

Flux rows are mean, cosines and sines, orthonormal in X=x/height. Columns
multiply ordinary Legendre polynomials in z=y/height. All returned lengths,
positions and currents are physical. No time tracking is performed here.
"""
from functools import lru_cache
from typing import NamedTuple

import numpy as np
from contourpy import contour_generator
from numpy.polynomial.legendre import legder, legvander
from scipy.fft import irfft


@lru_cache(maxsize=3)
def _legendre(ny: int, degree: int) -> np.ndarray:
    return legvander(np.linspace(-1., 1., ny+1), degree)


def _synthesize(coefficients: np.ndarray, basis: np.ndarray, length: float, nx: int) -> np.ndarray:
    """Fold cosine/sine pairs into positive frequencies, then zero-pad in x."""
    values = basis @ coefficients.T
    modes = coefficients.shape[0]//2
    spectrum = np.empty((len(values), modes+1), dtype=complex)
    spectrum[:, 0] = values[:, 0]/np.sqrt(length)
    spectrum[:, 1:].real = values[:, 1:modes+1]
    spectrum[:, 1:].imag = -values[:, modes+1:]
    spectrum[:, 1:] /= np.sqrt(2*length)
    return irfft(spectrum, n=nx, axis=1, norm='forward')


def fields(flux: np.ndarray, *, k: float = .6, height: float = 4., nx: int = 1344,
           ny: int = 1024) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return x, y, A and J=-ΔA. Arrays are [y,x] with both walls and no repeated x."""
    return _sample(flux, k, height, nx, ny)[:4]


def _sample(flux: np.ndarray, k: float, height: float, nx: int, ny: int
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    a = np.asarray(flux)
    if (a.ndim != 2 or not a.size or a.shape[0] % 2 != 1 or a.dtype.kind not in 'fiu'
            or not np.isfinite(a).all()):
        raise ValueError('Expected finite, real mean/cosine/sine rows of Legendre coefficients')
    if (type(nx) is not int or type(ny) is not int or nx < max(3, a.shape[0]) or ny < 2
            or not np.isfinite([k, height]).all() or min(k, height) <= 0):
        raise ValueError('Invalid geometry or insufficient Fourier sampling')
    length = 2*np.pi/k
    x = np.arange(nx)*(length/nx)
    y = np.linspace(-height, height, ny+1)
    basis = _legendre(ny, a.shape[1]-1)
    # Differentiate the original polynomial and Fourier modes before sampling.
    waves = np.arange(1, a.shape[0]//2+1)*k
    j = np.r_[0., waves, waves][:, None]**2 * a
    dyy = legder(a, m=2, scl=1/height, axis=1)
    j[:, :dyy.shape[1]] -= dyy
    return x, y, _synthesize(a, basis, length/height, nx), _synthesize(j, basis, length/height, nx), j


def _encloses_origin(line: np.ndarray) -> bool:
    """A closed loop contains the O point if the positive x ray crosses it oddly."""
    if not np.array_equal(line[0], line[-1]):
        return False
    x, y = line.T
    i = np.flatnonzero((y[:-1] > 0.) != (y[1:] > 0.))
    crossings = x[i] - y[i]*(x[i+1]-x[i])/(y[i+1]-y[i])
    return bool(np.count_nonzero(crossings > 0.) % 2)


def _loop(a: np.ndarray, o: int, level: float) -> tuple[float, float] | None:
    """Place the periodic seam opposite O. Contour coordinates are in grid cells."""
    rows, nx = a.shape
    start = (o-nx//2) % nx
    centered = np.empty((rows, nx+1))
    centered[:, :nx-start] = a[:, start:]
    centered[:, nx-start:] = a[:, :start+1]
    contours = contour_generator(x=np.arange(nx+1)-nx//2, y=np.arange(rows)-rows//2,
                                 z=centered, line_type='Separate')
    for line in contours.lines(level):
        assert isinstance(line, np.ndarray)  # Separate emits one vertex array per line.
        if _encloses_origin(line):
            return float(np.ptp(line[:, 0])), float(np.ptp(line[:, 1]))
    return None


class _Island(NamedTuple):
    o: int
    saddle: int
    depth: float
    span_x: float
    span_y: float
    both_saddles: bool


def _candidate(a: np.ndarray, o: int, minima: np.ndarray, concave: np.ndarray,
               primary: bool) -> _Island | None:
    row = a[len(a)//2]
    if not concave[o] or not minima.size:
        return None
    left = minima[np.argmin((o-minima) % row.size)]
    right = minima[np.argmin((minima-o) % row.size)]
    saddle = left if row[left] >= row[right] else right
    depth = float(row[o]-row[saddle])
    if depth <= 0. or (primary and not concave[saddle]) or (not primary and depth < 5.e-5):
        return None
    spans = _loop(a, o, row[o]-.5*depth)
    if spans is None:
        return None
    return _Island(o, int(saddle), depth, *spans, bool(concave[left] and concave[right]))


def _crossings(profile: np.ndarray, peak: int, dy: float) -> tuple[float, float]:
    """Connected half-height crossings about the selected peak in physical y."""
    if not 0 < peak < len(profile)-1 or profile[peak] < max(profile[peak-1], profile[peak+1]):
        return np.nan, np.nan
    half = .5*profile[peak]
    below = np.flatnonzero(profile < half)
    left, right = below[below < peak], below[below > peak]
    if not (left.size and right.size):
        return np.nan, np.nan
    i, j = left[-1], right[0]
    mid = len(profile)//2
    return (float((i-mid+(half-profile[i])/(profile[i+1]-profile[i]))*dy),
            float((j-mid-(half-profile[j])/(profile[j-1]-profile[j]))*dy))


@lru_cache(maxsize=1)
def _cut_basis(radius: int, mid: int, degree: int) -> np.ndarray:
    return legvander(np.arange(-16*radius, 16*radius+1)/(16*mid), degree)


def _refined_crossings(profile: np.ndarray, offset: int, dy: float,
                       factor: int) -> tuple[float, float]:
    """Re-locate the same peak within one original grid cell on the fixed column."""
    center = len(profile)//2+offset*factor
    start = max(0, center-factor)
    peak = start+int(profile[start:center+factor+1].argmax())
    return _crossings(profile, peak, dy/factor)


def _sheet(j: np.ndarray, saddles: np.ndarray, dx: float, dy: float,
           coefficients: np.ndarray) -> dict[str, float]:
    """Strongest |J| within 0.5 of any X and 0.25 of the centerline."""
    out = dict.fromkeys(('peak_current', 'sheet_width', 'current_saddle_x', 'current_peak_x',
                         'current_peak_y', 'signed_current', 'saddle_spacing', 'sheet_width_8x',
                         'sheet_width_16x', 'sheet_lower', 'sheet_upper'), float('nan'))
    if not saddles.size:
        return out
    mid, nx = len(j)//2, j.shape[1]
    distance = np.abs((np.arange(nx)-saddles[:, None]+nx//2) % nx-nx//2)
    columns = np.flatnonzero(distance.min(axis=0)*dx <= .5)
    half = min(mid, int(.25/dy))
    window = np.abs(j[mid-half:mid+half+1, columns])
    iy, ix = np.unravel_index(window.argmax(), window.shape)
    col = columns[ix]
    radius = min(mid, int(1./dy))
    profile = np.abs(j[mid-radius:mid+radius+1, col])
    offset = int(iy-half)
    lower, upper = _crossings(profile, radius+offset, dy)
    nearest = saddles[distance[:, col].argmin()]
    out.update(peak_current=float(window[iy, ix]), sheet_width=upper-lower,
               current_saddle_x=float(nearest*dx), current_peak_x=float(col*dx),
               current_peak_y=float(offset*dy), signed_current=float(j[mid+offset, col]))
    if len(saddles) > 1:
        out['saddle_spacing'] = float(distance[saddles != nearest, nearest].min()*dx)
    if not np.isfinite(upper):
        return out

    # Evaluate the original spectral polynomial on one column. Every second
    # sample of the 16x cut is also an exact evaluation on the 8x grid.
    phase = (2*np.pi*col/nx)*np.arange(1, len(coefficients)//2+1)
    weights = np.r_[1/np.sqrt(2.), np.cos(phase), np.sin(phase)]*np.sqrt(2*mid*dy/(nx*dx))
    cut = _cut_basis(radius, mid, coefficients.shape[1]-1) @ (weights @ coefficients)
    fine = np.abs(cut)
    lo8, hi8 = _refined_crossings(fine[::2], offset, dy, 8)
    lo16, hi16 = _refined_crossings(fine, offset, dy, 16)
    out.update(sheet_width_8x=hi8-lo8, sheet_width_16x=hi16-lo16,
               sheet_lower=lo16, sheet_upper=hi16)
    return out


def measure(flux: np.ndarray, *, k: float = .6, height: float = 4., nx: int = 1344,
            ny: int = 1024, previous_o: float | None = None) -> dict[str, float]:
    """Measure closed centerline islands and transverse sheet thickness.

    With previous_o, choose the deepest secondary loop within periodic distance
    0.65 of that physical x coordinate. Apply the report's three-cell cutoff on
    the reference 1344 by 1024 grid even if the diagnostic grid is refined.
    Peak coordinates and signed current refer to the original grid. Spacing
    is the periodic distance from that peak's saddle to the next closest saddle.
    The two refined widths use the same x column, with crossings from the 16x cut.
    Missing or unresolved quantities are NaN. Branch continuity is up to the caller.
    """
    if ny % 2 or (previous_o is not None and not np.isfinite(previous_o)):
        raise ValueError('Need a sampled centerline and a finite previous O coordinate')
    x, _, a, j, coefficients = _sample(flux, k, height, nx, ny)
    length, dx, dy = 2*np.pi/k, x[1], 2*height/ny
    mid = ny//2
    row = a[mid]
    left, right = np.roll(row, 1), np.roll(row, -1)
    concave = a[mid-1]+a[mid+1] < 2*row
    minima = np.flatnonzero((row <= left) & (row < right))
    maxima = np.flatnonzero((row >= left) & (row > right))
    out = _sheet(j, minima[concave[minima]], dx, dy, coefficients)

    main = int(maxima[np.argmax(row[maxima])]) if maxima.size else int(row.argmax())
    primary = _candidate(a, main, minima, concave, True)
    loops = [item for o in maxima if o != main
             if (item := _candidate(a, int(o), minima, concave, False)) is not None]
    near = [item for item in loops if previous_o is None
            or abs((x[item.o]-previous_o+.5*length) % length-.5*length) <= .65]
    out.update(secondary_candidates=float(len(loops)), secondary_near_candidates=float(len(near)))
    secondary = max(near, key=lambda island: island.depth, default=None)
    if secondary is not None and (not secondary.both_saddles
                                  or secondary.span_x*dx < 3*length/1344
                                  or secondary.span_y*dy < 6*height/1024):
        secondary = None
    for key, island in (('primary', primary), ('secondary', secondary)):
        out[key+'_depth'] = island.depth if island else np.nan
        out[key+'_width'] = island.span_y*dy if island else np.nan
        out[key+'_o'] = float(x[island.o]) if island else np.nan
        out[key+'_x'] = float(x[island.saddle]) if island else np.nan
    return out
