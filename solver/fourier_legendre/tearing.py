"""Free wall tearing in Alfvén units, with the original physical time and energy."""
from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import legvander
from scipy.special import roots_legendre

from ._compact_fields import CompactTransforms
from ._compact_modes import CompactModes
from .model import ChannelState, FourierLegendreMHD
from .modes import apply_rows
from .space import Array, ChannelSpace, Fields


@dataclass(frozen=True)
class TearingParameters:
    """Physical coordinates x in one period, y in [-4,4]. No applied wall field."""

    k: float = .6
    nu: float = 2.8e-4
    eta: float = 2.8e-4
    perturbation: float = 1.e-3
    half_height: float = 4.

    def __post_init__(self) -> None:
        values = self.k, self.nu, self.eta, self.perturbation, self.half_height
        if (not np.isfinite(values).all() or min(self.k, self.nu, self.eta) <= 0
                or self.half_height != 4. or self.perturbation < 0):
            raise ValueError('Invalid tearing parameters for the tapered layer on [-4,4]')

    def space(self, kmax: int, n: int) -> ChannelSpace:
        return ChannelSpace(kmax, n, self.k*self.half_height)


class TearingModel(FourierLegendreMHD):
    """Use X=x/h, Z=y/h, U=h*u, H=h*B and a=A. Coefficients retain physical energy.

    The area element decreases by h². Both nonlinear coefficients and both
    diffusivities scale by 1/h². The trial time, scalar and energy norm are unchanged.
    """

    def __init__(self, space: ChannelSpace, parameters: TearingParameters = TearingParameters(),
                 *, tolerance: float = 1.e-10, compact: bool = False) -> None:
        h = parameters.half_height
        if (space.kmax < 2 or space.kappa != h*parameters.k
                or not np.isfinite(tolerance) or tolerance <= 0):
            raise ValueError('Tearing requires both harmonics, kappa=h*k and a positive tolerance')
        self.parameters = parameters
        self.Q = self.beta = None
        self._build(space, nu=parameters.nu/h**2, eta=parameters.eta/h**2,
                    c=1/h**2, m=1/h**2, drive=0., wall_amplitude=0., tolerance=tolerance,
                    compact=compact)

    def initial(self) -> ChannelState:
        """Project in magnetic energy using (grad A,grad phi)=(A,-Delta phi).

        Split at the two taper joins. Integrate the three Fourier weights
        analytically to avoid injecting noise into the other modes.
        """
        space = self.space
        xi, w = roots_legendre(space.n+32)
        integral = np.zeros(space.n+4)
        for left, right in ((-1., -.75), (-.75, .75), (.75, 1.)):
            z = (left+right)/2 + (right-left)/2*xi
            y = self.parameters.half_height*z
            s = np.maximum(0., np.abs(y)-3.)
            taper = (1-s)**3*(1+3*s+6*s*s)
            integral += (w*(right-left)/2*taper/np.cosh(y)**2)@legvander(z, space.n+3)
        eps = self.parameters.perturbation
        q = np.zeros(space.shape)
        for row, value in ((0, 3*np.sqrt(3.)/4), (1, eps), (space.kmax+2, eps**2)):
            norm = np.sqrt(space.length if row == 0 else space.length/2)
            curl = (self.modes.map(1, row, 'curl') if isinstance(self.modes, CompactModes)
                    else self.modes.curl[1, row])
            q[1, row] = value*norm*(curl@integral)
        return self.state(0., q.ravel())

    def canonical(self, vector: Array) -> tuple[Array, Array]:
        """Portable stream and flux coefficients, including the axial velocity mean."""
        if isinstance(self.transforms, CompactTransforms):
            return self.transforms.canonical(vector)
        assert not isinstance(self.modes, CompactModes)
        q = vector.reshape(self.space.shape)
        stream, flux = apply_rows(q, self.modes.potential)
        stream[0] = q[0, 0]@self.modes.axial[0, 0]
        return stream, flux

    def physical_fields(self, state: ChannelState, x: Array, y: Array) -> Fields:
        """Return velocity, magnetic field, vorticity and signed J=-Delta A on [x,y]."""
        h = self.parameters.half_height
        u, v, bx, by, omega, j = self.evaluate(state, x/h, y/h)
        return Fields(u/h, v/h, bx/h, by/h, omega/h**2, j/h**2)

    def flux(self, state: ChannelState, x: Array, y: Array) -> Array:
        """Reconstruct the zero-wall potential including the mean streamwise mode."""
        h = self.parameters.half_height
        if (x.ndim != 1 or y.ndim != 1 or not np.isfinite(x).all()
                or not np.isfinite(y).all() or np.any(abs(y) > h)):
            raise ValueError('Expected finite axes with y in [-4,4]')
        coefficients = self.canonical(self.vector(state))[1]
        return self.space.fourier(x/h)@coefficients@legvander(y/h, self.space.n+3).T
