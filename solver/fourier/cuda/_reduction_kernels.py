"""CUDA sources for half-spectrum reductions, compiled by _reductions.

COMMON supplies a warp/block reduction. DOT provides half-spectrum multiplicity,
also used by FORCED_DIAGNOSTICS. NS_STAGE and MHD_STAGE write the same four
maxima (defect, load, convection, solution) and the linear action for later stages.
"""

# The ten output rows of fourier_forced_diagnostics, before the four zero-mode means.
FORCED_MOMENTS = (
    'kinetic', 'magnetic', 'power_u', 'power_B', 'potential_squared', 'power_Q',
    'dissipation_E_small', 'dissipation_Q_small', 'dissipation_E_large', 'dissipation_Q_large',
)

COMMON = r'''
__device__ inline double checked_max(double a, double b) {
    return isnan(a) || a > b ? a : b;
}

__device__ inline double modulus(double x, double y) {
    if (x == 0.) return fabs(y);
    if (y == 0.) return fabs(x);
    // Preserve hypot at extreme magnitudes and for nonfinite inputs.
    const double hi = fmax(fabs(x), fabs(y));
    return hi >= 1.e-150 && hi <= 1.e150 && !isnan(x) && !isnan(y)
        ? sqrt(x*x + y*y) : hypot(x, y);
}

template<bool Maximum>
__device__ inline double merge(double a, double b) {
    return Maximum ? checked_max(a, b) : a + b;
}

template<int N, bool Maximum>
__device__ void store_block(double (&values)[N], double* partial, int blocks, int tile) {
    constexpr int warps = THREADS / 32;
    __shared__ double scratch[N][warps];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        double value = values[i];
        for (int s = 16; s > 0; s >>= 1)
            value = merge<Maximum>(value, __shfl_down_sync(0xffffffff, value, s));
        if (lane == 0) scratch[i][warp] = value;
    }
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int i = 0; i < N; ++i) {
            double value = lane < warps ? scratch[i][lane] : 0.;
            for (int s = warps / 2; s > 0; s >>= 1)
                value = merge<Maximum>(value, __shfl_down_sync(0xffffffff, value, s));
            if (lane == 0) partial[i * blocks + tile] = value;
        }
    }
}
'''

DOT = r'''
__device__ inline double multiplicity(size_t i) {
    const int column = i % WIDTH;
    return column == 0 || column == NYQUIST ? 1. : 2.;
}

extern "C" __global__ void fourier_pair(const double2* a, const double2* b,
                                         size_t count, double* partial) {
    double values[1] = {0.};
    for (size_t i = size_t(blockIdx.x) * THREADS + threadIdx.x;
         i < count; i += size_t(gridDim.x) * THREADS) {
        const double2 x = a[i], y = b[i];
        values[0] += multiplicity(i) * (x.x * y.x + x.y * y.y);
    }
    store_block<1, false>(values, partial, gridDim.x, blockIdx.x);
}

extern "C" __global__ void fourier_sav_pairs(const double2* load, const double2* v,
        const double2* w, size_t count, double* partial
        #if NS_LOAD
        , const double* kx, const double* ky
        #endif
        ) {
    double values[4] = {0., 0., 0., 0.};
    for (size_t i = size_t(blockIdx.x) * THREADS + threadIdx.x;
         i < count; i += size_t(gridDim.x) * THREADS) {
        const double2 a = v[i], b = w[i];
        #if NS_LOAD
        // Contract the two Cartesian loads directly. Retain the full load
        // norm for the Cauchy bound, including its longitudinal component.
        const double2 u = load[i], y = load[count+i];
        const double xk = kx[i%WIDTH], yk = ky[i/WIDTH];
        const double r = i ? sqrt(1./(xk*xk+yk*yk)) : 0.;
        const double2 g = i ? make_double2((xk*y.y-yk*u.y)*r, (yk*u.x-xk*y.x)*r)
                            : make_double2(u.x, y.x);
        const double norm2 = u.x*u.x+u.y*u.y+y.x*y.x+y.y*y.y;
        #else
        const double2 g = load[i];
        const double norm2 = g.x*g.x+g.y*g.y;
        #endif
        const double weight = multiplicity(i);
        values[0] += weight * (g.x * a.x + g.y * a.y);
        values[1] += weight * (g.x * b.x + g.y * b.y);
        values[2] += weight * norm2;
        values[3] += weight * (b.x * b.x + b.y * b.y);
    }
    store_block<4, false>(values, partial, gridDim.x, blockIdx.x);
}
'''

RESPONSE = r'''
extern "C" __global__ void fourier_response_metrics(const double2* z, const double2* p,
        const double2* rhs, const double* damping, const double* kx, const double* ky,
        double mass, double shift, int blocks, double* partial) {
    constexpr size_t modes = MODES;
    // Each load has two planes. NS returns one transverse plane and pressure.
    constexpr size_t stride = 2 * modes;
    const size_t column = blockIdx.x / blocks;
    const int tile = blockIdx.x % blocks;
    z += column * (IS_MHD ? stride : modes);
    rhs += column * stride;
    double values[3] = {0., 0., 0.};
    for (size_t i = size_t(tile) * THREADS + threadIdx.x; i < stride; i += size_t(blocks) * THREADS) {
        const size_t j = i % modes;
        const size_t k = SPLIT_DAMPING ? i : j;
        const double diagonal = mass + shift * damping[k];
        const double2 a = z[IS_MHD ? i : j], f = rhs[i];
        double2 v = a;
        if (!IS_MHD) {
            // Decode the component tested against this Cartesian RHS plane.
            if (j == 0) {
                v = make_double2(i < modes ? a.x : a.y, 0.);
            } else {
                const double kxj = kx[j % WIDTH], kyj = ky[j / WIDTH];
                const double e = (i < modes ? -kyj : kxj) * sqrt(1./(kxj*kxj + kyj*kyj));
                v = make_double2(-e*a.y, e*a.x);
            }
        }
        double x = diagonal * v.x - f.x, y = diagonal * v.y - f.y;
        if (!IS_MHD) {
            const double2 pi = p[column * modes + j];
            const double wave = i < modes ? kx[j % WIDTH] : ky[j / WIDTH];
            x -= wave * pi.y;
            y += wave * pi.x;
        }
        values[0] = checked_max(values[0], modulus(x, y));
        values[1] = checked_max(values[1], modulus(f.x, f.y));
        values[2] = checked_max(values[2], modulus(v.x, v.y));
    }
    store_block<3, true>(values, partial + column * 3 * blocks, blocks, tile);
}
'''


NS_STAGE = r'''
extern "C" __global__ void fourier_ns_stage(const double2* z, const double2* p,
        const double2* rhs, const double2* convection, const double* k2,
        const double* kx, const double* ky, double shift, double dt, const double* response,
        double2* linear, double* partial) {
    constexpr size_t modes = MODES;
    const double c = *response;
    double values[4] = {};
    for (size_t i = size_t(blockIdx.x)*THREADS + threadIdx.x; i < modes;
         i += size_t(gridDim.x)*THREADS) {
        const double2 a = z[i], pressure = p[i];
        const double k = k2[i], x = kx[i % WIDTH], y = ky[i / WIDTH];
        const double2 l = make_double2(k*a.x, k*a.y);
        linear[i] = l;
        const double2 h = make_double2(a.x + shift*l.x, a.y + shift*l.y);
        const double inv = i == 0 ? 0. : sqrt(1./k);
        // Expand the shifted velocity once per mode. At zero h packs two real means.
        #pragma unroll
        for (int d = 0; d < 2; ++d) {
            const double wave = d == 0 ? x : y;
            const double e = (d == 0 ? -y : x)*inv;
            const double2 v = i == 0 ? make_double2(d == 0 ? h.x : h.y, 0.)
                                     : make_double2(-e*h.y, e*h.x);
            const size_t j = i + d*modes;
            const double2 f = rhs[j], g = convection[j];
            const double re = v.x - dt*(wave*pressure.y) - f.x + c*g.x;
            const double im = v.y + dt*(wave*pressure.x) - f.y + c*g.y;
            values[0] = checked_max(values[0], modulus(re, im));
            values[1] = checked_max(values[1], modulus(f.x, f.y));
            values[2] = checked_max(values[2], modulus(g.x, g.y));
        }
        values[3] = checked_max(values[3], modulus(a.x, a.y));
    }
    store_block<4, true>(values, partial, gridDim.x, blockIdx.x);
}
'''


MHD_STAGE = r'''
extern "C" __global__ void fourier_mhd_stage(const double2* z, const double2* rhs,
        const double2* convection, const double* damping, double shift, const double* coupling,
        double2* linear, double* partial) {
    constexpr size_t modes = MODES;
    const double c = *coupling;
    double values[4] = {};
    for (size_t i = size_t(blockIdx.x)*THREADS + threadIdx.x; i < 2*modes;
         i += size_t(gridDim.x)*THREADS) {
        const size_t j = i % modes;
        const double k = damping[SPLIT_DAMPING ? i : j];
        const double2 v = z[i], f = rhs[i], g = convection[i];
        const double2 l = make_double2(k*v.x, k*v.y);
        // Retain only the strict band while checking every full-grid mode.
        #if BAND_X
        const size_t x_idx = j % WIDTH, y_idx = j / WIDTH;
        constexpr size_t half = BAND_Y/2;
        if (x_idx < BAND_X && (y_idx <= half || y_idx >= NY-half)) {
            const size_t row = y_idx <= half ? y_idx : y_idx+size_t(BAND_Y)-NY;
            linear[(i/modes*BAND_Y+row)*BAND_X+x_idx] = l;
        }
        #else
        linear[i] = l;
        #endif
        const double x = v.x + shift*l.x - f.x + c*g.x;
        const double y = v.y + shift*l.y - f.y + c*g.y;
        values[0] = checked_max(values[0], modulus(x, y));
        values[1] = checked_max(values[1], modulus(f.x, f.y));
        values[2] = checked_max(values[2], modulus(g.x, g.y));
        values[3] = checked_max(values[3], modulus(v.x, v.y));
    }
    store_block<4, true>(values, partial, gridDim.x, blockIdx.x);
}
'''

FORCED_DIAGNOSTICS = r'''
__device__ inline double conjugate_pair(double2 a, double2 b) {
    return a.x*b.x + a.y*b.y;
}

extern "C" __global__ void fourier_forced_diagnostics(const double2* z, const double2* f,
    const double* inverse, const double* small, const double* large,
    size_t count, double* partial) {
    double sums[10] = {};
    for (size_t i = size_t(blockIdx.x)*THREADS + threadIdx.x; i < count;
         i += size_t(gridDim.x)*THREADS) {
        const double w = multiplicity(i);
        const double2 u = z[i], b = z[count+i];
        // The real pair includes both Cartesian means in the packed origin.
        const double eu = w*conjugate_pair(u,u), eb = w*conjugate_pair(b,b);
        const double pb = w*conjugate_pair(b,f[count+i]);
        // a = -b/|k| and g_a = -f_B/|k|. Their products use |k|^-2, zero at k=0.
        const double inv = inverse[i], q = eb*inv, e = eu+eb;
        sums[0] += .5*eu;
        sums[1] += .5*eb;
        sums[2] += w*conjugate_pair(u,f[i]);
        sums[3] += pb;
        sums[4] += .5*q;
        sums[5] += pb*inv;
        sums[6] += small[i]*e;
        sums[7] += small[i]*q;
        if (HAS_INVERSE) {
            sums[8] += large[i]*e;
            sums[9] += large[i]*q;
        }
    }
    store_block<10, false>(sums, partial, gridDim.x, blockIdx.x);
}
'''


PHYSICAL_MAX = r'''
extern "C" __global__ void fourier_physical_max(const double* z, size_t count,
                                                int blocks, double* partial) {
    const size_t plane = blockIdx.x / blocks;
    const int tile = blockIdx.x % blocks;
    z += plane * count;
    double values[1] = {};
    for (size_t i = size_t(tile)*THREADS + threadIdx.x; i < count;
         i += size_t(blocks)*THREADS) {
        values[0] = checked_max(values[0], fabs(z[i]));
    }
    store_block<1, true>(values, partial + plane*blocks, blocks, tile);
}
'''


MHD_DIVERGENCE = r'''
extern "C" __global__ void fourier_mhd_divergence(const double2* z, const double* kx,
        const double* ky, double2* out, double* partial) {
    constexpr size_t plane = NY*WIDTH;
    double values[1] = {};
    for (size_t i = size_t(blockIdx.x)*THREADS+threadIdx.x; i < 2*plane;
         i += size_t(gridDim.x)*THREADS) {
        const double x = kx[i%WIDTH], y = ky[i%plane/WIDTH];
        // Differentiate the decoded components, retaining roundoff in k dot u.
        const double k2 = x*x + y*y;
        const double inv = k2 == 0. ? 0. : sqrt(1./k2);
        const double ex = -y*inv, ey = x*inv;
        const double2 a = z[i];
        const double2 u = make_double2(-ex*a.y, ex*a.x);
        const double2 v = make_double2(-ey*a.y, ey*a.x);
        const double re = -(x*u.y+y*v.y), im = x*u.x+y*v.x;
        out[i] = make_double2(re, im);
        values[0] = checked_max(values[0], modulus(re, im));
    }
    store_block<1, true>(values, partial, gridDim.x, blockIdx.x);
}
'''
