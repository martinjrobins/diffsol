// The logistic model `dy/dt = r y (1 - y)`, `y(0) = 0.1`, with one state and one parameter `r`,
// as CUDA kernels. Each kernel has `_f32` and `_f64` entry points with C linkage, to load by name
// from the PTX.
//
// One thread computes one lane. The lanes are the grid `[nk, nb]`: `nb` is the number of batch
// lanes, and `nk` is the number of products for each batch lane (1, except in sensitivity and
// adjoint solves). Lane `(k, b)` of each operand `a` is at `a[k * a_sk + b * a_sb]`. For a diffsol
// vector with `nbatch` lanes, `nk = 1`, `nb = nbatch`, and `a_sb = nstates` (1 here); a stride of
// 0 broadcasts an operand over the lanes.

typedef unsigned int u32;

#define IN(T, a) const T *__restrict__ a, u32 a##_sk, u32 a##_sb
#define OUT(T, a) T *__restrict__ a, u32 a##_sk, u32 a##_sb
#define AT(a) a[(size_t)k * a##_sk + (size_t)b * a##_sb]
#define LANE                                                                                  \
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;                                          \
    if (idx >= nk * nb) return;                                                               \
    u32 k = idx % nk, b = idx / nk;

#define LOGISTIC_KERNELS(T, S)                                                                \
    /* y = r x (1 - x) */                                                                     \
    extern "C" __global__ void logistic_rhs_##S(u32 nk, u32 nb, IN(T, x), IN(T, p),           \
                                                OUT(T, y)) {                                  \
        LANE                                                                                  \
        T xv = AT(x);                                                                         \
        AT(y) = AT(p) * xv * (1 - xv);                                                        \
    }                                                                                         \
    /* y = J v = r (1 - 2 x) v */                                                             \
    extern "C" __global__ void logistic_rhs_jac_##S(u32 nk, u32 nb, IN(T, x), IN(T, p),       \
                                                    IN(T, v), OUT(T, y)) {                    \
        LANE                                                                                  \
        AT(y) = AT(p) * (1 - 2 * AT(x)) * AT(v);                                              \
    }                                                                                         \
    /* y = J_p v = x (1 - x) v */                                                             \
    extern "C" __global__ void logistic_rhs_sens_##S(u32 nk, u32 nb, IN(T, x), IN(T, p),      \
                                                     IN(T, v), OUT(T, y)) {                   \
        LANE                                                                                  \
        T xv = AT(x);                                                                         \
        AT(y) = xv * (1 - xv) * AT(v);                                                        \
    }                                                                                         \
    /* y = -J^T v */                                                                          \
    extern "C" __global__ void logistic_rhs_adjoint_##S(u32 nk, u32 nb, IN(T, x), IN(T, p),   \
                                                        IN(T, v), OUT(T, y)) {                \
        LANE                                                                                  \
        AT(y) = -AT(p) * (1 - 2 * AT(x)) * AT(v);                                             \
    }                                                                                         \
    /* y = -J_p^T v */                                                                        \
    extern "C" __global__ void logistic_rhs_sens_adjoint_##S(                                 \
        u32 nk, u32 nb, IN(T, x), IN(T, p), IN(T, v), OUT(T, y)) {                            \
        LANE                                                                                  \
        T xv = AT(x);                                                                         \
        AT(y) = -xv * (1 - xv) * AT(v);                                                       \
    }                                                                                         \
    /* y = y0 = 0.1 */                                                                        \
    extern "C" __global__ void logistic_init_##S(u32 nk, u32 nb, IN(T, p), OUT(T, y)) {       \
        LANE                                                                                  \
        AT(y) = (T)0.1;                                                                       \
    }                                                                                         \
    /* y = (dy0/dp) v = 0, and the same for the adjoint */                                    \
    extern "C" __global__ void logistic_init_sens_##S(u32 nk, u32 nb, IN(T, p), IN(T, v),     \
                                                      OUT(T, y)) {                            \
        LANE                                                                                  \
        AT(y) = 0;                                                                            \
    }

LOGISTIC_KERNELS(double, f64)
LOGISTIC_KERNELS(float, f32)
